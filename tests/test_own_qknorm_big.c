/* test_own_qknorm_big.c -- board test: fused qknorm+rope large rows
 * (D=128, rows=32/64/128/256) on packed binary.mul buckets.
 *
 * Reference = f64 rstd (with eps=1e-6) -> f16 norm -> f16 rope ops, same
 * model as tests/test_own_qknorm.c.  Also cross-checks rows=32 against
 * isa's rows=16 s600_own_qknorm_* (two 16-row runs) for bit identity.
 */
#include "s600own.h"
#include "s600own_qknorm_big.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN
#define EPS 1e-6
#define D 128

static int g_fail;
static uint32_t g_state = 0x1234567u;

static void *xalign(size_t sz)
{
    void *p = aligned_alloc(64, (sz + 63u) & ~(size_t)63u);
    if (!p) { fprintf(stderr, "alloc %zu failed\n", sz); exit(1); }
    memset(p, 0, sz);
    return p;
}

static double urand(void)
{
    g_state ^= g_state << 13;
    g_state ^= g_state >> 17;
    g_state ^= g_state << 5;
    return ((double)(g_state & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}

static uint16_t f32_to_f16(float f)
{
    uint32_t u, sign, man, m, rem;
    int e;
    memcpy(&u, &f, 4);
    sign = (u >> 16) & 0x8000u;
    e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    man = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    m = man >> 13;
    rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) { m = 0; e++; if (e >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}

static double f16_to_f64(uint16_t h)
{
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    double v;
    if (e == 0) v = ((double)m / 1024.0) / 16384.0;
    else if (e == 31) v = 0.0;
    else {
        v = 1.0 + (double)m / 1024.0;
        if (e >= 15) v *= (double)(1u << (unsigned)(e - 15));
        else v /= (double)(1u << (unsigned)(15 - e));
    }
    return s ? -v : v;
}

static double ulp16(double v)
{
    double a = v < 0 ? -v : v;
    int e = 0;
    if (a < 6.103515625e-05) return 5.960464477539063e-08;
    while (a >= 2.0) { a *= 0.5; ++e; }
    while (a < 1.0) { a *= 2.0; --e; }
    if (e >= 10) return (double)(1u << (unsigned)(e - 10));
    return 1.0 / (double)(1u << (unsigned)(10 - e));
}

static uint16_t rd16(const uint8_t *p, int i) { return (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8)); }
static void wr16(uint8_t *p, int i, uint16_t v) { p[2 * i] = (uint8_t)(v & 0xFF); p[2 * i + 1] = (uint8_t)(v >> 8); }

static int test_rows(s600_ctx *ctx, int rows, uint8_t *img)
{
    size_t bs = s600_own_qknorm_big_bufsize(rows);
    uint8_t *xb, *tb, *out, *x0, *t0;
    s600_kernel_t k;
    const void *ins[2];
    uint16_t w[D];
    uint16_t *cosb, *sinb;
    double *xv, *y1;
    int rc, r, i, nin = 0, bad_large = 0, bad_mid = 0, bad_small = 0, bad_ge01 = 0;
    int bad_strict = 0;
    double us = 0.0, maxerr = 0.0, maxulp = 0.0, maxulp_big = 0.0, maxerr_small = 0.0;
    double maxulk_ge01 = 0.0, maxref_u2 = 0.0;

    if (bs != (size_t)rows * 256 ||
        s600_own_qknorm_big_make_rows(rows, &k, img) != 0) {
        printf("FAIL make rows=%d bs=%zu\n", rows, bs);
        return 1;
    }
    xb = xalign(bs); tb = xalign(bs); out = xalign(bs);
    x0 = xalign(bs); t0 = xalign(bs);
    cosb = malloc((size_t)(rows / 4) * D * sizeof(uint16_t));
    sinb = malloc((size_t)(rows / 4) * D * sizeof(uint16_t));
    xv = malloc((size_t)rows * D * sizeof(double));
    y1 = malloc((size_t)rows * D * sizeof(double));
    if (!cosb || !sinb || !xv || !y1) { fprintf(stderr, "alloc failed\n"); exit(1); }

    for (i = 0; i < D; ++i) {
        w[i] = f32_to_f16((float)(0.5 + 0.5 * urand()));
    }
    for (r = 0; r < rows / 4; ++r) {
        double thbase = (r % 7) * 0.13;
        for (i = 0; i < D; ++i) {
            double th = (i % 64) * 0.017 * 2.0 + thbase;
            cosb[r * D + i] = f32_to_f16((float)__builtin_cos(th));
            sinb[r * D + i] = f32_to_f16((float)__builtin_sin(th));
        }
    }
    /* a few rows with very small inputs to exercise near-zero tolerance */
    for (i = 0; i < D; ++i) {
        wr16(xb, 0 * D + i, f32_to_f16((float)urand() * 1e-3f));
        wr16(xb, (rows - 1) * D + i, f32_to_f16((float)urand() * 1e-4f));
    }
    for (r = 1; r < rows - 1; ++r)
        for (i = 0; i < D; ++i) {
            uint16_t hx = f32_to_f16((float)urand() * 2.0);
            wr16(xb, r * D + i, hx);
        }
    for (r = 0; r < rows; ++r)
        for (i = 0; i < D; ++i) {
            uint16_t hx = rd16(xb, r * D + i);
            xv[r * D + i] = f16_to_f64(hx);
        }
    s600_own_qknorm_big_fill_table(tb, rows, w, cosb, sinb);
    memset(out, 0x5a, bs);
    memcpy(x0, xb, bs); memcpy(t0, tb, bs);
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = xb; ins[1] = tb;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) { printf("FAIL run rows=%d rc=%d\n", rows, rc); return 1; }
    if (memcmp(x0, xb, bs) != 0 || memcmp(t0, tb, bs) != 0) {
        printf("FAIL input modified rows=%d\n", rows); ++g_fail;
    }
    for (r = 0; r < rows; ++r) {
        double ss = 0.0, rstd;
        for (i = 0; i < D; ++i) ss += xv[r * D + i] * xv[r * D + i];
        rstd = 1.0 / __builtin_sqrt(ss / (double)D + EPS);
        for (i = 0; i < D; ++i)
            y1[r * D + i] = f16_to_f64(f32_to_f16((float)(xv[r * D + i] * rstd * f16_to_f64(w[i]))));
        for (i = 0; i < D; ++i) {
            int blk = r / 4;
            double cf = f16_to_f64(cosb[blk * D + i]);
            double sf = f16_to_f64(sinb[blk * D + i]);
            double a = f16_to_f64(f32_to_f16((float)(y1[r * D + i] * cf)));
            double yr = (i < 64) ? -y1[r * D + ((i + 64) & 127)] : y1[r * D + ((i + 64) & 127)];
            double bv = f16_to_f64(f32_to_f16((float)(yr * sf)));
            double ref = f16_to_f64(f32_to_f16((float)(a + bv)));
            double got = f16_to_f64(rd16(out, r * D + i));
            double e = got - ref, u;
            double ar;
            if (e < 0.0) e = -e;
            ar = ref < 0.0 ? -ref : ref;
            if (e > maxerr) maxerr = e;
            u = e / ulp16(ref);
            if (u > maxulp) maxulp = u;
            if (ar < 1e-3) {
                if (e > maxerr_small) maxerr_small = e;
                if (e > 2e-3) ++bad_small;
            } else if (ar < 1.0) {
                if (ar >= 0.01) {
                    if (u > maxulk_ge01) maxulk_ge01 = u;
                    if (u > 2.0 + 1e-6) ++bad_ge01;
                }
                if (u > 2.0 + 1e-6) {
                    ++bad_mid;
                    if (ar > maxref_u2) maxref_u2 = ar;
                }
            } else {
                if (u > maxulp_big) maxulp_big = u;
                if (u > 2.0 + 1e-6) ++bad_large;
            }
            /* lead acceptance: per element maxulp<=2, small absolute error
             * allowed near zero/ropes cancellation */
            if (!(u <= 2.0 + 1e-6 || (ar < 1e-2 && e <= 2e-3) || e <= 1e-4))
                ++bad_strict;
        }
    }
    printf("%s qknorm_big rows=%3d buf=%5zu task_us=%7.2f maxerr=%.6f maxulp=%.2f maxulp_ge1=%.2f maxulp_ge01=%.2f maxref_u2=%.4f maxerr_small=%.2e bad_large=%d bad_mid=%d bad_ge01=%d bad_small=%d bad_strict=%d\n",
           (bad_large == 0 && bad_small == 0 && bad_strict == 0 && maxerr <= 2e-3) ? "OK  " : "FAIL",
           rows, bs, us, maxerr, maxulp, maxulp_big, maxulk_ge01, maxref_u2,
           maxerr_small, bad_large, bad_mid, bad_ge01, bad_small, bad_strict);
    if (bad_large || bad_small || bad_strict || maxerr > 2e-3) ++g_fail;
    free(xb); free(tb); free(out); free(x0); free(t0);
    free(cosb); free(sinb); free(xv); free(y1);
    return 0;
}

/* For every rows in {32,64,128,256}, run our kernel once and run isa's
 * accepted rows=16 kernel on each 16-row slice; outputs must be bit-identical. */
static void cross_check_isa_16(s600_ctx *ctx, uint8_t *img)
{
    static const int rows_list[] = { 32, 64, 128, 256 };
    uint8_t *xb = xalign(65536), *tb = xalign(65536), *out = xalign(65536);
    uint8_t *xi = xalign(4096), *ti = xalign(4096), *oi = xalign(4096);
    uint8_t *imgb = xalign(IMG_LEN), *imgi = xalign(IMG_LEN);
    s600_kernel_t kb, ki;
    const void *ins[2];
    size_t ri;
    uint16_t w[D];
    uint16_t *cosb = malloc(256 / 4 * D * sizeof(uint16_t));
    uint16_t *sinb = malloc(256 / 4 * D * sizeof(uint16_t));
    int r, i, sl, diff;
    double us = 0.0;

    if (!cosb || !sinb) { fprintf(stderr, "alloc failed\n"); exit(1); }
    for (i = 0; i < D; ++i) w[i] = f32_to_f16((float)(0.4 + 0.5 * urand()));
    for (r = 0; r < 256 / 4; ++r) for (i = 0; i < D; ++i) {
        cosb[r * D + i] = f32_to_f16((float)__builtin_cos((i % 64) * 0.034 + r * 0.07));
        sinb[r * D + i] = f32_to_f16((float)__builtin_sin((i % 64) * 0.034 + r * 0.07));
    }
    (void)img;
    if (s600_own_qknorm_make_rows(16, &ki, imgi) != 0) {
        printf("FAIL xcheck isa make\n"); ++g_fail; goto done;
    }
    for (ri = 0; ri < sizeof(rows_list) / sizeof(rows_list[0]); ++ri) {
        int rows = rows_list[ri];
        size_t bs = s600_own_qknorm_big_bufsize(rows);
        diff = 0;
        for (r = 0; r < rows; ++r) for (i = 0; i < D; ++i)
            wr16(xb, r * D + i, f32_to_f16((float)urand() * 2.0));
        s600_own_qknorm_big_fill_table(tb, rows, w, cosb, sinb);
        memset(out, 0, bs);
        if (s600_own_qknorm_big_make_rows(rows, &kb, imgb) != 0) {
            printf("FAIL xcheck big make rows=%d\n", rows); ++g_fail; continue;
        }
        ins[0] = xb; ins[1] = tb;
        if (s600_run(ctx, &kb, ins, 2, out, bs, &us) != 0) {
            printf("FAIL xcheck big run rows=%d\n", rows); ++g_fail; continue;
        }
        s600_reset(ctx);
        for (sl = 0; sl < rows / 16; ++sl) {
            memcpy(xi, xb + (size_t)sl * 4096, 4096);
            memcpy(ti, tb + (size_t)sl * 4096, 4096);
            memset(oi, 0, 4096);
            ins[0] = xi; ins[1] = ti;
            if (s600_run(ctx, &ki, ins, 2, oi, 4096, &us) != 0) {
                printf("FAIL xcheck isa run rows=%d sl=%d\n", rows, sl); ++g_fail; continue;
            }
            s600_reset(ctx);
            for (i = 0; i < 4096; ++i)
                if (out[(size_t)sl * 4096 + i] != oi[i]) ++diff;
        }
        printf("%s cross-check rows=%3d vs isa rows=16 slices: bit_diff=%d\n",
               diff ? "FAIL" : "OK  ", rows, diff);
        if (diff) ++g_fail;
    }
done:
    free(cosb); free(sinb);
    free(xb); free(tb); free(out); free(xi); free(ti); free(oi);
    free(imgb); free(imgi);
}

int main(void)
{
    static const int rows_list[] = { 32, 64, 128, 256 };
    s600_ctx *ctx;
    uint8_t *img;
    size_t i;
    ctx = s600_open();
    img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    if (s600_own_qknorm_big_bufsize(16) != 0 ||
        s600_own_qknorm_big_bufsize(512) != 0 ||
        s600_own_qknorm_big_make_rows(16, NULL, img) == 0) {
        printf("FAIL invalid-rows validation\n");
        ++g_fail;
    }
    cross_check_isa_16(ctx, img);
    for (i = 0; i < sizeof(rows_list) / sizeof(rows_list[0]); ++i)
        test_rows(ctx, rows_list[i], img);
    s600_close(ctx);
    free(img);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
