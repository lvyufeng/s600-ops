/*
 * test_own_multiadd.c -- board test for multi-row f16 add (D=1024) and
 * fused add+RMSNorm (if compiled in).
 *
 * add: h = f16(x + residual), bit-exact vs correctly-rounded f16 add.
 */
#include "s600own_multiadd.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN
#define D 1024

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

static double f16_ulp(double v)
{
    double a = v < 0.0 ? -v : v;
    int e;
    if (a < 6.103515625e-05) return 5.960464477539063e-08;
    e = 0;
    while (a >= 2.0) { a *= 0.5; ++e; }
    while (a < 1.0) { a *= 2.0; --e; }
    if (e >= 10) return (double)(1u << (unsigned)(e - 10));
    return 1.0 / (double)(1u << (unsigned)(10 - e));
}

static uint16_t rd16(const uint8_t *p, int i) { return (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8)); }
static void wr16(uint8_t *p, int i, uint16_t v) { p[2 * i] = (uint8_t)(v & 0xFF); p[2 * i + 1] = (uint8_t)(v >> 8); }

static int test_add_rows(s600_ctx *ctx, int rows, uint8_t *img)
{
    s600_kernel_t k;
    size_t bs = s600_own_add_rows_bufsize(rows);
    uint8_t *xb, *rb, *out, *x0, *r0;
    const void *ins[2];
    int rc, i, nin = 0, bad = 0, touched = 0;
    double us = 0.0;
    size_t n = (size_t)rows * D;

    if (bs != (size_t)rows * 2048 || s600_own_add_rows_make(rows, &k, img) != 0) {
        printf("FAIL add rows=%d make/bufsize bs=%zu\n", rows, bs);
        return 1;
    }
    xb = xalign(bs);
    rb = xalign(bs);
    out = xalign(bs);
    x0 = xalign(bs);
    r0 = xalign(bs);
    for (i = 0; i < (int)n; ++i) {
        wr16(xb, i, f32_to_f16((float)urand() * 2.0));
        wr16(rb, i, f32_to_f16((float)urand() * 2.0));
    }
    memset(out, 0x5a, bs);
    memcpy(x0, xb, bs);
    memcpy(r0, rb, bs);
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = xb;
    ins[1] = rb;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) {
        printf("FAIL add rows=%d s600_run rc=%d\n", rows, rc);
        free(xb); free(rb); free(out); free(x0); free(r0);
        return 1;
    }
    if (memcmp(x0, xb, bs) != 0 || memcmp(r0, rb, bs) != 0) touched = 1;
    for (i = 0; i < (int)n; ++i) {
        uint16_t hx = rd16(xb, i), hr = rd16(rb, i), hg = rd16(out, i);
        uint16_t he = f32_to_f16((float)(f16_to_f64(hx) + f16_to_f64(hr)));
        if (hg != he) ++bad;
    }
    printf("%s add_rows rows=%2d buf=%5zu task_us=%7.2f bit_mismatch=%d%s\n",
           (bad == 0 && !touched) ? "OK  " : "FAIL", rows, bs, us, bad,
           touched ? " INPUT_MODIFIED" : "");
    if (bad != 0 || touched) ++g_fail;
    free(xb); free(rb); free(out); free(x0); free(r0);
    return 0;
}

static int test_add_rmsnorm(s600_ctx *ctx, int rows, uint8_t *img)
{
    s600_kernel_t k;
    size_t bs = s600_own_add_rmsnorm_rows_bufsize(rows);
    uint8_t *in, *wb, *out, *in0, *w0;
    const void *ins[2];
    uint16_t *x, *r, w[D];
    int rc, i, rr, nin = 0, hbad = 0, touched = 0;
    double maxerr = 0.0, maxulp = 0.0, sumulp = 0.0, us = 0.0;

    if (bs != (size_t)rows * 4096 ||
        s600_own_add_rmsnorm_make_rows(rows, &k, img) != 0) {
        printf("FAIL add_rmsnorm rows=%d make/bufsize bs=%zu\n", rows, bs);
        return 1;
    }
    x = malloc((size_t)rows * D * sizeof(uint16_t));
    r = malloc((size_t)rows * D * sizeof(uint16_t));
    if (!x || !r) { fprintf(stderr, "alloc failed\n"); exit(1); }
    for (i = 0; i < rows * D; ++i) {
        x[i] = f32_to_f16((float)urand() * 2.0);
        r[i] = f32_to_f16((float)urand() * 2.0);
    }
    for (i = 0; i < D; ++i)
        w[i] = f32_to_f16((float)(0.5 + 0.5 * (urand() * 0.5 + 0.5)));
    in = xalign(bs);
    wb = xalign(bs);
    out = xalign(bs);
    in0 = xalign(bs);
    w0 = xalign(bs);
    s600_own_add_rmsnorm_fill_in(in, rows, x, r);
    s600_own_add_rmsnorm_fill_w(wb, rows, w);
    memset(out, 0x5a, bs);
    memcpy(in0, in, bs);
    memcpy(w0, wb, bs);
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = in;
    ins[1] = wb;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) {
        printf("FAIL add_rmsnorm s600_run rc=%d\n", rc);
        free(x); free(r);
        free(in); free(wb); free(out); free(in0); free(w0);
        return 1;
    }
    if (memcmp(in0, in, bs) != 0 || memcmp(w0, wb, bs) != 0) touched = 1;
    for (rr = 0; rr < rows; ++rr) {
        double hf[D], ss = 0.0, rstd;
        const uint8_t *orow = out + (size_t)rr * 4096;
        for (i = 0; i < D; ++i) {
            uint16_t he = f32_to_f16((float)(f16_to_f64(x[rr * D + i]) +
                                             f16_to_f64(r[rr * D + i])));
            uint16_t hg = rd16(orow, i);
            if (hg != he) ++hbad;
            hf[i] = f16_to_f64(he);
            ss += hf[i] * hf[i];
        }
        rstd = 1.0 / __builtin_sqrt(ss / (double)D + 1e-6);
        for (i = 0; i < D; ++i) {
            double ref = hf[i] * rstd * f16_to_f64(w[i]);
            double got = f16_to_f64(rd16(orow, D + i));
            double e = got - ref;
            double u;
            if (e < 0.0) e = -e;
            if (e > maxerr) maxerr = e;
            u = e / f16_ulp(ref);
            if (u > maxulp) maxulp = u;
            sumulp += u;
        }
    }
    printf("%s add_rmsnorm rows=%d buf=%zu task_us=%7.2f h_bit_mismatch=%d maxerr=%.6f maxulp=%.2f meanulp=%.3f%s\n",
           (hbad == 0 && maxulp <= 1.0 && !touched) ? "OK  " : "FAIL",
           rows, bs, us, hbad, maxerr, maxulp, sumulp / (double)(rows * D),
           touched ? " INPUT_MODIFIED" : "");
    if (hbad != 0 || maxulp > 1.0 || touched) ++g_fail;
    free(x); free(r);
    free(in); free(wb); free(out); free(in0); free(w0);
    return 0;
}

int main(void)
{
    static const int rows_list[] = { 1, 2, 4, 8, 16, 32 };
    s600_ctx *ctx;
    uint8_t *img;
    size_t i;
    ctx = s600_open();
    img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    /* invalid row counts must be rejected */
    if (s600_own_add_rows_bufsize(3) != 0 || s600_own_add_rows_bufsize(0) != 0 ||
        s600_own_add_rows_make(3, NULL, img) == 0) {
        printf("FAIL invalid-rows validation\n");
        ++g_fail;
    }
    if (s600_own_add_rmsnorm_rows_bufsize(3) != 0 ||
        s600_own_add_rmsnorm_rows_bufsize(32) != 0 ||
        s600_own_add_rmsnorm_make_rows(3, NULL, img) == 0) {
        printf("FAIL invalid-rows validation (add_rmsnorm)\n");
        ++g_fail;
    }
    for (i = 0; i < sizeof(rows_list) / sizeof(rows_list[0]); ++i)
        test_add_rows(ctx, rows_list[i], img);
    {
        static const int arm_rows[] = { 1, 2, 4, 8, 16 };
        for (i = 0; i < sizeof(arm_rows) / sizeof(arm_rows[0]); ++i)
            test_add_rmsnorm(ctx, arm_rows[i], img);
    }
    s600_close(ctx);
    free(img);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
