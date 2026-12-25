/* test_own_add_rmsnorm.c -- board test: separate-pointer rows x 1024 f16
 * add_rmsnorm (own VPU kernels).
 *
 *   h = f16(x + residual)              (bit-exact)
 *   y = f16(h * rstd * w),  rstd = 1/sqrt(mean(h^2)+1e-6)
 *
 * Two parts:
 *   1. rmsnorm_rows kernel alone via s600_run (COPY path, host buffers).
 *   2. full separate-pointer path via device buffers + s600_run_ext:
 *      x_dev, residual_dev, w_rep_dev -> h_dev, y_dev  (2 VPU tasks, no host
 *      data copies), with board timing (rows=16, rows=1, rows=64).
 */
#include "s600own_add_rmsnorm.h"
#include "s600own_multiadd.h"
#include "s600ops.h"
#include "s600vpu.h"
#include <hb_bpu_mem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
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
    else if (e == 31) v = (m == 0) ? 1e30 : 0.0;
    else v = ((double)(1024 + m) / 1024.0) * __builtin_pow(2.0, e - 15);
    return s ? -v : v;
}

static double f16_ulp(double x)
{
    double a = x < 0 ? -x : x;
    int e;
    if (a == 0.0) return 2.0 / 16777216.0;
    e = (int)__builtin_floor(__builtin_log2(a));
    if (e < -14) return 2.0 / 16777216.0;
    return __builtin_pow(2.0, e - 10);
}

static uint16_t rd16(const uint8_t *base, int i)
{
    return (uint16_t)(base[2 * i] | ((uint16_t)base[2 * i + 1] << 8));
}

static void flush_dev(void *p, size_t n)
{
    if (hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)p))
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)p, (uint64_t)n, BPU_MEM_CLEAN);
}

/* ---- reference: h and y for rows*D elements (in -> h_ref, y_ref) ------- */
static void ref_ar(const uint16_t *x, const uint16_t *r, const uint16_t *w,
                   int rows, uint16_t *h_ref, uint16_t *y_ref)
{
    int rr, i;
    for (rr = 0; rr < rows; ++rr) {
        double ss = 0.0, rstd;
        double hf[D];
        for (i = 0; i < D; ++i) {
            uint16_t he = f32_to_f16((float)(f16_to_f64(x[rr * D + i]) +
                                             f16_to_f64(r[rr * D + i])));
            h_ref[rr * D + i] = he;
            hf[i] = f16_to_f64(he);
            ss += hf[i] * hf[i];
        }
        rstd = 1.0 / __builtin_sqrt(ss / (double)D + 1e-6);
        for (i = 0; i < D; ++i) {
            double ref = hf[i] * rstd * f16_to_f64(w[i]);
            y_ref[rr * D + i] = f32_to_f16((float)ref);
        }
    }
}

static void fill_w_rep(uint8_t *wb, int rows, const uint16_t *w)
{
    int r;
    for (r = 0; r < rows; ++r) memcpy(wb + (size_t)r * 2048u, w, 2048u);
}

/* ---- 1. rmsnorm_rows kernel alone (s600_run COPY path, host buffers) --- */
static int test_kernel(s600_ctx *ctx, int rows, uint8_t *img)
{
    s600_kernel_t k;
    size_t bs = s600_own_add_rmsnorm_sep_bufsize(rows);
    uint8_t *h, *wb, *out;
    const void *ins[2];
    uint16_t *hv, *wv, *yref;
    int rc, i, rr, nin = 0;
    double maxerr = 0.0, maxulp = 0.0, sumulp = 0.0, us = 0.0;

    if (bs != (size_t)rows * 2048 ||
        s600_own_add_rmsnorm_sep_rmsnorm_make_rows(rows, &k, img) != 0) {
        printf("FAIL rmsnorm kernel rows=%d make/bufsize bs=%zu\n", rows, bs);
        return 1;
    }
    hv = malloc((size_t)rows * D * sizeof(uint16_t));
    wv = malloc((size_t)D * sizeof(uint16_t));
    yref = malloc((size_t)rows * D * sizeof(uint16_t));
    if (!hv || !wv || !yref) { fprintf(stderr, "alloc failed\n"); exit(1); }
    for (i = 0; i < rows * D; ++i) hv[i] = f32_to_f16((float)urand() * 2.0);
    for (i = 0; i < D; ++i) wv[i] = f32_to_f16((float)(0.5 + 0.5 * (urand() * 0.5 + 0.5)));
    h = xalign(bs); wb = xalign(bs); out = xalign(bs);
    memcpy(h, hv, (size_t)rows * D * 2u);
    fill_w_rep(wb, rows, wv);
    memset(out, 0x5a, bs);
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = h;
    ins[1] = wb;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) {
        printf("FAIL rmsnorm kernel rows=%d s600_run rc=%d\n", rows, rc);
        free(hv); free(wv); free(yref); free(h); free(wb); free(out);
        return 1;
    }
    for (rr = 0; rr < rows; ++rr) {
        double ss = 0.0, rstd;
        double hf[D];
        for (i = 0; i < D; ++i) {
            hf[i] = f16_to_f64(hv[rr * D + i]);
            ss += hf[i] * hf[i];
        }
        rstd = 1.0 / __builtin_sqrt(ss / (double)D + 1e-6);
        for (i = 0; i < D; ++i) {
            double ref = hf[i] * rstd * f16_to_f64(wv[i]);
            double got = f16_to_f64(rd16(out + (size_t)rr * 2048u, i));
            double e = got - ref, u;
            if (e < 0.0) e = -e;
            if (e > maxerr) maxerr = e;
            u = e / f16_ulp(ref);
            if (u > maxulp) maxulp = u;
            sumulp += u;
        }
    }
    {
        int bad = 0; double worst = 0.0;
        for (rr = 0; rr < rows; ++rr) {
            double ss = 0.0, rstd; double hf[D];
            for (i = 0; i < D; ++i) { hf[i] = f16_to_f64(hv[rr * D + i]); ss += hf[i] * hf[i]; }
            rstd = 1.0 / __builtin_sqrt(ss / (double)D + 1e-6);
            for (i = 0; i < D; ++i) {
                double ref = hf[i] * rstd * f16_to_f64(wv[i]);
                double got = f16_to_f64(rd16(out + (size_t)rr * 2048u, i));
                double e = got - ref, tol = 2.0 * f16_ulp(ref) + 2e-3 * (ref < 0 ? -ref : ref) + 1.3e-4;
                if (e < 0.0) e = -e;
                if (e > tol) { ++bad; if (e > worst) worst = e; }
            }
        }
        printf("%s rmsnorm_kernel rows=%2d buf=%5zu task_us=%7.2f maxerr=%.6f maxulp=%.2f meanulp=%.3f tol_bad=%d\n",
               bad == 0 ? "OK  " : "FAIL", rows, bs, us, maxerr, maxulp,
               sumulp / (double)(rows * D), bad);
        if (bad != 0) ++g_fail;
    }
    free(hv); free(wv); free(yref); free(h); free(wb); free(out);
    return 0;
}

/* ---- 2. full separate-pointer path: device buffers, zero host copies --- */
static int test_sep(s600_ctx *ctx, int rows, int iters)
{
    size_t bs = s600_own_add_rmsnorm_sep_bufsize(rows);
    s600_add_rmsnorm_sep *st = NULL;
    uint8_t *x_dev, *r_dev, *w_dev, *h_dev, *y_dev;
    uint16_t *x, *r, *w, *h_ref, *y_ref, *wrep;
    int rc, i, badh = 0;
    double maxerr = 0.0, maxulp = 0.0, sumulp = 0.0, us = 0.0, best = 1e18;

    if (bs != (size_t)rows * 2048u || s600_own_add_rmsnorm_sep_bufsize(64) != 64u * 2048u) {
        printf("FAIL sep rows=%d bufsize=%zu\n", rows, bs);
        return 1;
    }
    x = malloc((size_t)rows * D * 2u);
    r = malloc((size_t)rows * D * 2u);
    w = malloc((size_t)D * 2u);
    h_ref = malloc((size_t)rows * D * 2u);
    y_ref = malloc((size_t)rows * D * 2u);
    wrep = malloc(bs);
    if (!x || !r || !w || !h_ref || !y_ref || !wrep) { fprintf(stderr, "alloc failed\n"); exit(1); }
    for (i = 0; i < rows * D; ++i) {
        x[i] = f32_to_f16((float)urand() * 2.0);
        r[i] = f32_to_f16((float)urand() * 2.0);
    }
    for (i = 0; i < D; ++i) w[i] = f32_to_f16((float)(0.5 + 0.5 * (urand() * 0.5 + 0.5)));
    fill_w_rep((uint8_t *)wrep, rows, w);
    ref_ar(x, r, w, rows, h_ref, y_ref);
    x_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bs, 0);
    r_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bs, 0);
    w_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bs, 0);
    h_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bs, 0);
    y_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bs, 0);
    if (!x_dev || !r_dev || !w_dev || !h_dev || !y_dev) {
        printf("FAIL sep rows=%d alloc\n", rows); return 1;
    }
    memcpy(x_dev, x, bs); flush_dev(x_dev, bs);
    memcpy(r_dev, r, bs); flush_dev(r_dev, bs);
    memcpy(w_dev, wrep, bs); flush_dev(w_dev, bs);
    memset(h_dev, 0x5a, bs); flush_dev(h_dev, bs);
    memset(y_dev, 0x5a, bs); flush_dev(y_dev, bs);
    rc = s600_own_add_rmsnorm_sep_create(ctx, rows, &st);
    if (rc != 0) { printf("FAIL sep rows=%d create rc=%d\n", rows, rc); return 1; }
    for (i = 0; i < iters; ++i) {
        rc = s600_own_add_rmsnorm_sep_run(st, x_dev, r_dev, w_dev, h_dev, y_dev, &us);
        if (rc != 0) { printf("FAIL sep rows=%d run rc=%d\n", rows, rc); break; }
        if (us < best) best = us;
    }
    s600_reset(ctx);
    for (i = 0; i < rows * D; ++i) {
        uint16_t hg = rd16(h_dev, i);
        uint16_t yg = rd16(y_dev, i);
        double ref = f16_to_f64(y_ref[i]);
        double got = f16_to_f64(yg);
        double e = got - ref, u;
        if (hg != h_ref[i]) ++badh;
        if (e < 0.0) e = -e;
        if (e > maxerr) maxerr = e;
        u = e / f16_ulp(ref);
        if (u > maxulp) maxulp = u;
        sumulp += u;
    }
    {
        /* ULP is unstable near 0 (f16 ulp == value there) and the f32->f16
         * CVT flushes f16 subnormals (< 2^-14) to zero, which is exactly what
         * the existing packed OwnAddRmsnormOut kernel does too.  Acceptance:
         * h bit-exact; |y-ref| <= 2 ulp(ref) + 2e-3*|ref| + 2^-13. */
        int bad = 0, strict = 0, subflush = 0, shown = 0;
        double worst = 0.0;
        for (i = 0; i < rows * D; ++i) {
            double ref = f16_to_f64(y_ref[i]);
            double got = f16_to_f64(rd16(y_dev, i));
            double e = got - ref;
            double tol = 2.0 * f16_ulp(ref) + 2e-3 * (ref < 0 ? -ref : ref) + 1.3e-4;
            if (e < 0.0) e = -e;
            if (e > tol) { ++bad; if (e > worst) worst = e; }
            /* diagnostic: strict (no subnormal allowance) offenders */
            if (e > 2.0 * f16_ulp(ref) + 2e-3 * (ref < 0 ? -ref : ref)) {
                ++strict;
                if ((ref < 0 ? -ref : ref) < 1.0 / 16384.0) ++subflush;
                if (shown < 4) {
                    printf("     DIAG rows=%2d r=%2d c=%4d ref=%.6g got=%.6g abs=%.3g%s\n",
                           rows, (int)(i / D), (int)(i % D), ref, got, e,
                           ((ref < 0 ? -ref : ref) < 1.0 / 16384.0) ? " [subnormal|ref|<2^-14]" : "");
                    ++shown;
                }
            }
        }
        printf("     sep rows=%2d strict_offenders=%d of which |ref|<2^-14 (f16 subnormal band): %d\n",
               rows, strict, subflush);
        printf("%s sep rows=%2d bs=%5zu run_us=%7.2f (best of %d) h_bad=%d maxerr=%.6f maxulp=%.2f meanulp=%.3f tol_bad=%d\n",
               (badh == 0 && bad == 0) ? "OK  " : "FAIL", rows, bs, best, iters,
               badh, maxerr, maxulp, sumulp / (double)(rows * D), bad);
        if (badh != 0 || bad != 0) ++g_fail;
    }
    if (rows == 16) {
        printf("INFO rows=16: %.2f us/call -> 28 layers x 2 calls = %.3f ms (was 33.78 ms with host pack/unpack)\n",
               best, best * 56.0 / 1000.0);
    }
    s600_own_add_rmsnorm_sep_destroy(st);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)x_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)r_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)w_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)h_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)y_dev);
    free(x); free(r); free(w); free(h_ref); free(y_ref); free(wrep);
    return 0;
}

int main(void)
{
    static const int rows_list[] = { 1, 2, 4, 8, 16, 32 };
    static const int sep_list[] = { 1, 16, 64 };
    s600_ctx *ctx;
    uint8_t *img;
    size_t i;

    ctx = s600_open();
    img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    if (s600_own_add_rmsnorm_sep_bufsize(3) != 0 ||
        s600_own_add_rmsnorm_sep_rmsnorm_make_rows(3, NULL, img) == 0) {
        printf("FAIL invalid-rows validation\n");
        ++g_fail;
    }
    for (i = 0; i < sizeof(rows_list) / sizeof(rows_list[0]); ++i)
        test_kernel(ctx, rows_list[i], img);
    for (i = 0; i < sizeof(sep_list) / sizeof(sep_list[0]); ++i)
        test_sep(ctx, sep_list[i], (sep_list[i] == 16) ? 8 : 4);
    s600_close(ctx);
    free(img);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
