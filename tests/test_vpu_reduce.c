/* Tests for high-level VPU row reduce / row softmax / bmm APIs.
 * Runs on the board; CPU is used only for the reference values and timing. */
#define _POSIX_C_SOURCE 200809L
#include "s600ops.h"
#include "s600vpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__has_include)
# if __has_include(<hb_bpu_mem.h>)
#  include <hb_bpu_mem.h>
#  define TEST_HAVE_BPU_MEM 1
# endif
#endif

static int g_fail, g_cases;

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static float frand(unsigned *s)
{
    *s = *s * 1664525u + 1013904223u;
    return ((float)((int)(*s >> 8) % 20001) - 10000.0f) / 5000.0f;
}

static void fill_mat(float *x, size_t n, unsigned seed)
{
    size_t i;
    for (i = 0; i < n; ++i)
        x[i] = frand(&seed);
}

static int is_bad(double got, double ref, double atol, double rtol)
{
    return fabs(got - ref) > atol + rtol * fabs(ref);
}

/* ---- reduce ----------------------------------------------------------- */
static void test_reduce(s600_ctx *ctx)
{
    static const int rows_list[] = { 1, 8, 16, 128, 256 };
    static const int cols_list[] = { 64, 128, 1024 };
    static const int extra_r[] = { 16, 256, 17, 128, 2048, 2048, 16,
                                   272, 512 };
    static const int extra_c[] = { 17, 16, 128, 17, 16, 64, 17,
                                   128, 128 };
    static const char *kinds[] = { "sum", "mean", "max" };
    int ki, ri, ci, ei;
    float *x = malloc(2048u * 128u * sizeof(float));
    float *y = malloc(2048u * sizeof(float));
    double maxerr = 0.0, maxrel = 0.0;
    int fails0 = g_fail;

    if (!x || !y) { printf("FAIL alloc\n"); ++g_fail; return; }
    for (ki = 0; ki < 3; ++ki) {
        for (ci = 0; ci < 3; ++ci) {
            int cols = cols_list[ci];
            for (ri = 0; ri < 5; ++ri) {
                int rows = rows_list[ri];
                size_t n = (size_t)rows * (size_t)cols, r;
                double ma = 0.0, mr = 0.0;
                fill_mat(x, n, 0x1234u + (unsigned)(ri * 97 + ci * 13 + ki));
                memset(y, 0xa5, (size_t)rows * sizeof(float));
                int rc = s600_vpu_reduce_f32(ctx, kinds[ki], rows, cols, x, y);
                ++g_cases;
                if (rc != 0) {
                    printf("FAIL reduce %s %dx%d rc=%d\n", kinds[ki], rows, cols, rc);
                    ++g_fail; continue;
                }
                for (r = 0; r < (size_t)rows; ++r) {
                    double s = 0.0, mx = -INFINITY;
                    size_t c;
                    for (c = 0; c < (size_t)cols; ++c) {
                        double v = x[r * (size_t)cols + c];
                        s += v; if (v > mx) mx = v;
                    }
                    double ref = !strcmp(kinds[ki], "sum") ? s :
                                 !strcmp(kinds[ki], "mean") ? s / cols : mx;
                    double got = (double)y[r];
                    double e = fabs(got - ref), rel = fabs(ref) > 1e-12 ? e / fabs(ref) : e;
                    if (e > ma) ma = e;
                    if (rel > mr) mr = rel;
                    if (is_bad(got, ref, !strcmp(kinds[ki], "max") ? 1e-6 : 2e-5,
                               !strcmp(kinds[ki], "max") ? 1e-6 : 2e-5)) {
                        if (g_fail < 5)
                            printf("FAIL reduce %s %dx%d row=%zu got=%.9g ref=%.9g\n",
                                   kinds[ki], rows, cols, r, got, ref);
                        ++g_fail;
                        break;
                    }
                }
                if (ma > maxerr) maxerr = ma;
                if (mr > maxrel) maxrel = mr;
            }
        }
    }
    /* extra captured shapes (sum only, plus mean/max where present) */
    for (ei = 0; ei < (int)(sizeof(extra_r) / sizeof(extra_r[0])); ++ei) {
        int rows = extra_r[ei], cols = extra_c[ei];
        size_t n = (size_t)rows * (size_t)cols, r;
        fill_mat(x, n, 0x777u + (unsigned)ei);
        int rc = s600_vpu_reduce_f32(ctx, "sum", rows, cols, x, y);
        ++g_cases;
        if (rc != 0) { printf("FAIL reduce sum %dx%d rc=%d\n", rows, cols, rc); ++g_fail; continue; }
        for (r = 0; r < (size_t)rows; ++r) {
            double s = 0.0; size_t c;
            for (c = 0; c < (size_t)cols; ++c) s += x[r * (size_t)cols + c];
            if (is_bad(y[r], s, 2e-5, 2e-5)) {
                if (g_fail < 8)
                    printf("FAIL reduce sum %dx%d row=%zu got=%.9g ref=%.9g\n",
                           rows, cols, r, (double)y[r], s);
                ++g_fail; break;
            }
        }
    }
    /* unsupported combinations must fail cleanly */
    ++g_cases;
    if (s600_vpu_reduce_f32(ctx, "sum", 3, 7, x, y) == 0) {
        printf("FAIL reduce unexpected success 3x7\n"); ++g_fail;
    }
    if (g_fail == fails0)
        printf("reduce: PASS (%d shapes, max_abs=%.3e max_rel=%.3e)\n",
               g_cases, maxerr, maxrel);
    /* representative timings (warm session, avg of 20 calls) */
    {
        struct { const char *kind; int rows, cols; } tc[] = {
            { "mean", 16, 1024 }, { "mean", 1, 1024 }, { "mean", 256, 128 },
            { "mean", 16, 128 }, { "sum", 256, 128 }, { "sum", 2048, 16 },
        };
        int ti, it;
        for (ti = 0; ti < (int)(sizeof(tc) / sizeof(tc[0])); ++ti) {
            int rows = tc[ti].rows, cols = tc[ti].cols;
            size_t n = (size_t)rows * (size_t)cols;
            double t0, t1;
            fill_mat(x, n, 0x900u + (unsigned)ti);
            (void)s600_vpu_reduce_f32(ctx, tc[ti].kind, rows, cols, x, y);
            t0 = now_us();
            for (it = 0; it < 20; ++it)
                (void)s600_vpu_reduce_f32(ctx, tc[ti].kind, rows, cols, x, y);
            t1 = now_us();
            printf("TIME reduce %-5s %dx%d : %.1f us/call\n",
                   tc[ti].kind, rows, cols, (t1 - t0) / 20.0);
        }
    }
    free(x); free(y);
}

/* ---- softmax ---------------------------------------------------------- */
static void test_softmax(s600_ctx *ctx)
{
    struct { int rows, cols; } cases[] = {
        { 16, 17 }, { 256, 16 }, { 1, 64 }, { 8, 33 }, { 128, 64 }, { 300, 17 }
    };
    int ci, r, c;
    double maxerr = 0.0;
    int fails0 = g_fail;
    for (ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ++ci) {
        int rows = cases[ci].rows, cols = cases[ci].cols;
        size_t n = (size_t)rows * (size_t)cols;
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        fill_mat(x, n, 0xbeefu + (unsigned)ci);
        /* put a few -inf entries in row 0 (but not all) */
        if (rows > 0 && cols > 1) { x[0] = -INFINITY; x[cols - 1] = -INFINITY; }
        int rc = s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, 1);
        ++g_cases;
        if (rc != 0) { printf("FAIL softmax %dx%d rc=%d\n", rows, cols, rc); ++g_fail; free(x); free(y); continue; }
        for (r = 0; r < rows; ++r) {
            double mx = -INFINITY, s = 0.0, e[64];
            int k;
            for (c = 0; c < cols; ++c) {
                double v = x[(size_t)r * cols + c];
                if (v > mx) mx = v;
            }
            for (c = 0; c < cols; ++c) {
                double v = x[(size_t)r * cols + c];
                if (mx == -INFINITY) { e[c] = 0.0; }
                else { e[c] = exp(v - mx); s += e[c]; }
            }
            for (c = 0; c < cols; ++c) {
                double ref = mx == -INFINITY ? NAN : e[c] / s;
                double got = y[(size_t)r * cols + c];
                if (isnan(ref)) {
                    if (!isnan(got)) { ++g_fail; if (g_fail < 5) printf("FAIL softmax nan row\n"); break; }
                } else {
                    double er = fabs(got - ref);
                    if (er > maxerr) maxerr = er;
                    if (is_bad(got, ref, 2e-5, 2e-5)) {
                        if (g_fail < 5)
                            printf("FAIL softmax %dx%d r=%d c=%d got=%.9g ref=%.9g\n",
                                   rows, cols, r, c, got, ref);
                        ++g_fail; break;
                    }
                }
            }
            (void)k;
        }
        free(x); free(y);
    }
    /* safe softmax: all -inf rows must produce NaN */
    {
        int rows = 16, cols = 17;
        size_t n = (size_t)rows * cols;
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        fill_mat(x, n, 0x55u);
        for (r = 0; r < rows; ++r) {
            if (r % 3 == 0) {
                for (c = 0; c < cols; ++c) x[(size_t)r * cols + c] = -INFINITY;
            }
        }
        int rc = s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, 1);
        ++g_cases;
        if (rc != 0) { printf("FAIL softmax safe rc=%d\n", rc); ++g_fail; }
        else {
            for (r = 0; r < rows; ++r) {
                if (r % 3 == 0) {
                    for (c = 0; c < cols; ++c)
                        if (!isnan(y[(size_t)r * cols + c])) {
                            printf("FAIL safe softmax row %d col %d = %g (want NaN)\n",
                                   r, c, (double)y[(size_t)r * cols + c]);
                            ++g_fail; break;
                        }
                }
            }
        }
        free(x); free(y);
    }
    if (g_fail == fails0)
        printf("softmax: PASS (%d cases, max_abs=%.3e)\n", g_cases, maxerr);
    /* softmax timings: Qwen3 prefill (256x16), decode (16x17), 300x17 */
    {
        struct { int rows, cols; } tc[] = { { 256, 16 }, { 16, 17 }, { 300, 17 } };
        int ti, it;
        for (ti = 0; ti < 3; ++ti) {
            int rows = tc[ti].rows, cols = tc[ti].cols;
            size_t n = (size_t)rows * cols;
            float *x = malloc(n * sizeof(float));
            float *y = malloc(n * sizeof(float));
            double t0, t1;
            fill_mat(x, n, 0xaa00u + (unsigned)ti);
            (void)s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, 1);
            t0 = now_us();
            for (it = 0; it < 20; ++it)
                (void)s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, 1);
            t1 = now_us();
            printf("TIME softmax %dx%d : %.1f us/call (blocks=%d, fused 1 dispatch/block)\n",
                   rows, cols, (t1 - t0) / 20.0, (rows + 255) / 256);
            free(x); free(y);
        }
    }
}

/* Check one arbitrary (rows, cols) softmax case against a CPU double
 * reference; includes partial -inf and one all -inf row when rows > 3. */
static void softmax_long_check_case(s600_ctx *ctx, int rows, int cols,
                                    unsigned seed, const char *tag)
{
    size_t n = (size_t)rows * (size_t)cols;
    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    double *e = malloc((size_t)cols * sizeof(double));
    double err2 = 0.0, ref2 = 0.0, maxabs = 0.0;
    int r, c, rc, bad = 0;
    if (!x || !y || !e) { printf("FAIL alloc softmax long %s\n", tag); ++g_fail; free(x); free(y); free(e); return; }
    fill_mat(x, n, seed);
    x[0] = -INFINITY;
    x[cols - 1] = -INFINITY;
    if (rows > 3)
        for (c = 0; c < cols; ++c)
            x[(size_t)3 * (size_t)cols + (size_t)c] = -INFINITY;
    rc = s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, 1);
    ++g_cases;
    if (rc != 0) {
        printf("FAIL softmax long %s rc=%d\n", tag, rc);
        ++g_fail; free(x); free(y); free(e); return;
    }
    for (r = 0; r < rows && !bad; ++r) {
        double mx = -INFINITY, sum = 0.0;
        int all = 1;
        for (c = 0; c < cols; ++c) {
            double v = x[(size_t)r * (size_t)cols + (size_t)c];
            if (v != -INFINITY) all = 0;
            if (v > mx) mx = v;
        }
        if (all) {
            for (c = 0; c < cols; ++c)
                if (!isnan(y[(size_t)r * (size_t)cols + (size_t)c])) {
                    printf("FAIL softmax long %s NaN row %d col %d got=%g\n",
                           tag, r, c, (double)y[(size_t)r * (size_t)cols + (size_t)c]);
                    ++g_fail; bad = 1; break;
                }
            continue;
        }
        for (c = 0; c < cols; ++c) {
            double v = x[(size_t)r * (size_t)cols + (size_t)c];
            e[c] = (v == -INFINITY) ? 0.0 : exp(v - mx);
            sum += e[c];
        }
        for (c = 0; c < cols; ++c) {
            double ref = e[c] / sum;
            double got = y[(size_t)r * (size_t)cols + (size_t)c];
            double d = got - ref, ad = fabs(d);
            err2 += d * d; ref2 += ref * ref;
            if (ad > maxabs) maxabs = ad;
            if (ad > 2e-5) {
                if (g_fail < 5)
                    printf("FAIL softmax long %s r=%d c=%d got=%.9g ref=%.9g\n",
                           tag, r, c, got, ref);
                ++g_fail; bad = 1; break;
            }
        }
    }
    if (!bad) {
        double rel = sqrt(err2 / (ref2 + 1e-300));
        if (rel >= 1e-5) {
            printf("FAIL softmax long %s relL2=%.3e\n", tag, rel);
            ++g_fail;
        } else {
            printf("OK   softmax long %-10s relL2=%.3e max_abs=%.3e\n", tag, rel, maxabs);
        }
    }
    free(x); free(y); free(e);
}

/* Long-column row softmax (cols 65..2048) via the existing VPU bucket
 * composition; compared with a CPU double reference. */
static void test_softmax_long(s600_ctx *ctx)
{
    const int lens[] = { 64, 65, 128, 129, 256, 1024, 1025, 2048 };
    int li, fails0 = g_fail;
    double maxrel = 0.0, maxabs = 0.0;

    for (li = 0; li < (int)(sizeof(lens) / sizeof(lens[0])); ++li) {
        int cols = lens[li], rows = 16;
        size_t n = (size_t)rows * (size_t)cols;
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        double *e = malloc((size_t)cols * sizeof(double));
        double err2 = 0.0, ref2 = 0.0;
        int r, c;
        if (!x || !y || !e) { printf("FAIL alloc softmax long\n"); ++g_fail; free(x); free(y); free(e); continue; }
        fill_mat(x, n, 0x10c0u + (unsigned)li);
        /* Partial -inf entries in row 0, all -inf row 3. */
        x[0] = -INFINITY;
        x[cols - 1] = -INFINITY;
        for (c = 0; c < cols; ++c)
            x[(size_t)3 * cols + c] = -INFINITY;
        int rc = s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, 1);
        ++g_cases;
        if (rc != 0) {
            printf("FAIL softmax long 16x%d rc=%d\n", cols, rc);
            ++g_fail;
            free(x); free(y); free(e); continue;
        }
        for (r = 0; r < rows; ++r) {
            double mx = -INFINITY, s = 0.0;
            int all = 1;
            for (c = 0; c < cols; ++c) {
                double v = x[(size_t)r * cols + c];
                if (v != -INFINITY) all = 0;
                if (v > mx) mx = v;
            }
            if (all) {
                for (c = 0; c < cols; ++c)
                    if (!isnan(y[(size_t)r * cols + c])) {
                        printf("FAIL softmax long 16x%d NaN row %d col %d got=%g\n",
                               cols, r, c, (double)y[(size_t)r * cols + c]);
                        ++g_fail; break;
                    }
                continue;
            }
            for (c = 0; c < cols; ++c) {
                double v = x[(size_t)r * cols + c];
                e[c] = (v == -INFINITY) ? 0.0 : exp(v - mx);
                s += e[c];
            }
            for (c = 0; c < cols; ++c) {
                double ref = e[c] / s;
                double got = y[(size_t)r * cols + c];
                double d = got - ref;
                double ad = fabs(d);
                err2 += d * d;
                ref2 += ref * ref;
                if (ad > maxabs) maxabs = ad;
                if (ad > 2e-5) {
                    if (g_fail < 5)
                        printf("FAIL softmax long 16x%d r=%d c=%d got=%.9g ref=%.9g\n",
                               cols, r, c, got, ref);
                    ++g_fail;
                }
            }
        }
        {
            double rel = sqrt(err2 / (ref2 + 1e-300));
            if (rel > maxrel) maxrel = rel;
            if (rel >= 1e-5) {
                printf("FAIL softmax long 16x%d relL2=%.3e\n", cols, rel);
                ++g_fail;
            }
        }
        free(x); free(y); free(e);
    }
    /* Non-multiple-of-16 rows (17 x 65): last block has 1 row. */
    {
        int rows = 17, cols = 65;
        size_t n = (size_t)rows * (size_t)cols;
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        int r, c;
        fill_mat(x, n, 0x77u);
        for (c = 0; c < cols; ++c)
            x[(size_t)5 * cols + c] = -INFINITY;
        int rc = s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, 1);
        ++g_cases;
        if (rc != 0) { printf("FAIL softmax long 17x65 rc=%d\n", rc); ++g_fail; }
        else {
            for (r = 0; r < rows; ++r) {
                double mx = -INFINITY, s = 0.0;
                int all = 1;
                for (c = 0; c < cols; ++c) {
                    double v = x[(size_t)r * cols + c];
                    if (v != -INFINITY) all = 0;
                    if (v > mx) mx = v;
                }
                if (all) {
                    for (c = 0; c < cols; ++c)
                        if (!isnan(y[(size_t)r * cols + c])) { ++g_fail; break; }
                    continue;
                }
                for (c = 0; c < cols; ++c) {
                    double v = x[(size_t)r * cols + c];
                    s += (v == -INFINITY) ? 0.0 : exp(v - mx);
                }
                for (c = 0; c < cols; ++c) {
                    double v = x[(size_t)r * cols + c];
                    double ref = ((v == -INFINITY) ? 0.0 : exp(v - mx)) / s;
                    double got = y[(size_t)r * cols + c];
                    if (is_bad(got, ref, 2e-5, 2e-5)) {
                        if (g_fail < 5)
                            printf("FAIL softmax long 17x65 r=%d c=%d got=%.9g ref=%.9g\n",
                                   r, c, got, ref);
                        ++g_fail; break;
                    }
                }
            }
        }
        free(x); free(y);
    }
    /* All -inf rows must be NaN for both safe=1 and safe=0 (existing API
     * behavior: torch.softmax also yields NaN for all -inf rows). */
    {
        int cols = 129, rows = 16, safe, r, c;
        size_t n = (size_t)rows * (size_t)cols;
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        for (c = 0; c < (int)n; ++c)
            x[c] = -INFINITY;
        for (safe = 0; safe <= 1; ++safe) {
            int rc = s600_vpu_row_softmax_f32(ctx, rows, cols, x, y, safe);
            ++g_cases;
            if (rc != 0) { printf("FAIL softmax long all -inf safe=%d rc=%d\n", safe, rc); ++g_fail; continue; }
            for (r = 0; r < rows; ++r)
                for (c = 0; c < cols; ++c)
                    if (!isnan(y[(size_t)r * cols + c])) {
                        printf("FAIL softmax long all -inf safe=%d r=%d c=%d got=%g\n",
                               safe, r, c, (double)y[(size_t)r * cols + c]);
                        ++g_fail; r = rows; break;
                    }
        }
        free(x); free(y);
    }
    if (g_fail == fails0) {
        printf("softmax long: PASS (%d cases, max relL2=%.3e, max_abs=%.3e)\n",
               g_cases, maxrel, maxabs);
    }
    /* Timing for representative long kv_len (16 rows, one block). */
    {
        const int tl[] = { 64, 256, 1024, 2048 };
        int ti, it;
        for (ti = 0; ti < 4; ++ti) {
            int cols = tl[ti];
            size_t n = 16u * (size_t)cols;
            float *x = malloc(n * sizeof(float));
            float *y = malloc(n * sizeof(float));
            double t0, t1;
            fill_mat(x, n, 0x3300u + (unsigned)ti);
            (void)s600_vpu_row_softmax_f32(ctx, 16, cols, x, y, 1);
            t0 = now_us();
            for (it = 0; it < 10; ++it)
                (void)s600_vpu_row_softmax_f32(ctx, 16, cols, x, y, 1);
            t1 = now_us();
            printf("TIME softmax 16x%d : %.1f us/call (async-batched existing buckets)\n",
                   cols, (t1 - t0) / 10.0);
            free(x); free(y);
        }
    }
    /* Timing for Qwen3 prefill rows=256 x kv_len. */
    {
        const int tl[] = { 64, 128, 256, 512, 1024, 2048 };
        int ti, it;
        for (ti = 0; ti < 6; ++ti) {
            int cols = tl[ti];
            size_t n = 256u * (size_t)cols;
            float *x = malloc(n * sizeof(float));
            float *y = malloc(n * sizeof(float));
            double t0, t1;
            fill_mat(x, n, 0x5500u + (unsigned)ti);
            (void)s600_vpu_row_softmax_f32(ctx, 256, cols, x, y, 1);
            t0 = now_us();
            for (it = 0; it < 10; ++it)
                (void)s600_vpu_row_softmax_f32(ctx, 256, cols, x, y, 1);
            t1 = now_us();
            printf("TIME softmax 256x%d : %.1f us/call (existing buckets)\n",
                   cols, (t1 - t0) / 10.0);
            free(x); free(y);
        }
    }
    /* Rows=256 / non-multiple-of-16 / rows>256 numerical cases. */
    {
        const int c256[] = { 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048 };
        char tag[32];
        int i;
        for (i = 0; i < (int)(sizeof(c256) / sizeof(c256[0])); ++i) {
            snprintf(tag, sizeof(tag), "256x%d", c256[i]);
            softmax_long_check_case(ctx, 256, c256[i], 0x7000u + (unsigned)i, tag);
        }
        softmax_long_check_case(ctx, 300, 129, 0x7100u, "300x129");
        softmax_long_check_case(ctx, 17, 129, 0x7101u, "17x129");
    }
}

/* ---- bmm -------------------------------------------------------------- */
static double rel_l2(const float *got, const double *ref, size_t n)
{
    double diff = 0.0, norm = 0.0;
    size_t i;
    for (i = 0; i < n; ++i) {
        double d = (double)got[i] - ref[i];
        diff += d * d; norm += ref[i] * ref[i];
    }
    return norm > 0.0 ? sqrt(diff / norm) : sqrt(diff);
}

static void bmm_one(s600_ctx *ctx, int B, int M, int K, int N,
                    const char *label, int iters, int ndisp)
{
    size_t an = (size_t)B * M * K, bn = (size_t)B * K * N, cn = (size_t)B * M * N;
    float *a = malloc(an * sizeof(float));
    float *b = malloc(bn * sizeof(float));
    float *c = malloc(cn * sizeof(float));
    double *ref = malloc(cn * sizeof(double));
    int rc, bi, i, j, k;
    double t0, t1, us;
    fill_mat(a, an, 0x1111u); fill_mat(b, bn, 0x2222u);
    for (bi = 0; bi < B; ++bi) {
        for (i = 0; i < M; ++i) {
            for (j = 0; j < N; ++j) {
                double s = 0.0;
                for (k = 0; k < K; ++k)
                    s += (double)a[((size_t)bi * M + i) * K + k] *
                         (double)b[((size_t)bi * K + k) * N + j];
                ref[((size_t)bi * M + i) * N + j] = s;
            }
        }
    }
    rc = s600_vpu_bmm_f32(ctx, B, M, K, N, a, b, c); /* warmup */
    ++g_cases;
    if (rc != 0) {
        printf("FAIL bmm %s rc=%d\n", label, rc); ++g_fail;
        free(a); free(b); free(c); free(ref); return;
    }
    t0 = now_us();
    for (i = 0; i < iters; ++i)
        rc = s600_vpu_bmm_f32(ctx, B, M, K, N, a, b, c);
    t1 = now_us();
    us = (t1 - t0) / iters;
    if (rc != 0) { printf("FAIL bmm %s iter rc=%d\n", label, rc); ++g_fail; }
    else {
        double rl = rel_l2(c, ref, cn);
        if (rl > 1e-4) {
            printf("FAIL bmm %s relL2=%.3e (>1e-4)\n", label, rl); ++g_fail;
        } else {
            if (ndisp > 0)
                printf("OK   bmm %-26s relL2=%.3e  %.1f us/call (%d dispatches)\n",
                       label, rl, us, ndisp);
            else
                printf("OK   bmm %-26s relL2=%.3e  %.1f us/call (copy path)\n",
                       label, rl, us);
        }
    }
    free(a); free(b); free(c); free(ref);
}

/* Device-memory benchmark: a/b/c live in flag-0 BPU memory (as passed by
 * torch_fl).  Verifies the merged/bmm path with the same memory type used by
 * the real model and reports the device-memory timing. */
#ifdef TEST_HAVE_BPU_MEM
static void bmm_one_devmem(s600_ctx *ctx, int B, int M, int K, int N,
                           const char *label, int iters, int ndisp)
{
    size_t an = (size_t)B * M * K, bn = (size_t)B * K * N;
    size_t cn = (size_t)B * M * N;
    float *a = malloc(an * sizeof(float));
    float *b = malloc(bn * sizeof(float));
    float *c = malloc(cn * sizeof(float));
    double *ref = malloc(cn * sizeof(double));
    bpu_addr_t da = 0, db = 0, dc = 0;
    int rc = -1, bi, i, j, k;
    double t0, t1, us, rl;
    fill_mat(a, an, 0x3333u);
    fill_mat(b, bn, 0x4444u);
    for (bi = 0; bi < B; ++bi)
        for (i = 0; i < M; ++i)
            for (j = 0; j < N; ++j) {
                double s = 0.0;
                for (k = 0; k < K; ++k)
                    s += (double)a[((size_t)bi * M + i) * K + k] *
                         (double)b[((size_t)bi * K + k) * N + j];
                ref[((size_t)bi * M + i) * N + j] = s;
            }
    da = hb_bpu_mem_alloc((uint64_t)(an * sizeof(float)), 0);
    db = hb_bpu_mem_alloc((uint64_t)(bn * sizeof(float)), 0);
    dc = hb_bpu_mem_alloc((uint64_t)(cn * sizeof(float)), 0);
    if (!da || !db || !dc) {
        printf("SKIP devmem bmm %s (alloc failed)\n", label);
        goto out;
    }
    memcpy((void *)(uintptr_t)da, a, an * sizeof(float));
    memcpy((void *)(uintptr_t)db, b, bn * sizeof(float));
    rc = s600_vpu_bmm_f32(ctx, B, M, K, N,
                          (const float *)(uintptr_t)da,
                          (const float *)(uintptr_t)db,
                          (float *)(uintptr_t)dc);
    ++g_cases;
    if (rc != 0) {
        printf("FAIL devmem bmm %s rc=%d\n", label, rc);
        ++g_fail;
        goto out;
    }
    t0 = now_us();
    for (i = 0; i < iters; ++i)
        rc = s600_vpu_bmm_f32(ctx, B, M, K, N,
                              (const float *)(uintptr_t)da,
                              (const float *)(uintptr_t)db,
                              (float *)(uintptr_t)dc);
    t1 = now_us();
    us = (t1 - t0) / iters;
    memcpy(c, (const void *)(uintptr_t)dc, cn * sizeof(float));
    rl = rel_l2(c, ref, cn);
    if (rc != 0 || rl > 1e-4) {
        printf("FAIL devmem bmm %s rc=%d relL2=%.3e\n", label, rc, rl);
        ++g_fail;
    } else {
        printf("OK   devmem bmm %-22s relL2=%.3e  %.1f us/call (%d dispatches)\n",
               label, rl, us, ndisp);
    }
out:
    if (da) hb_bpu_mem_free(da);
    if (db) hb_bpu_mem_free(db);
    if (dc) hb_bpu_mem_free(dc);
    free(a); free(b); free(c); free(ref);
}
#else
static void bmm_one_devmem(s600_ctx *ctx, int B, int M, int K, int N,
                           const char *label, int iters, int ndisp)
{
    (void)ctx; (void)B; (void)M; (void)K; (void)N;
    (void)label; (void)iters; (void)ndisp;
}
#endif

static void test_bmm(s600_ctx *ctx)
{
    bmm_one(ctx, 16, 16, 128, 16, "(16,16,128)x(16,128,16)", 10, 5);
    bmm_one(ctx, 16, 16, 16, 128, "(16,16,16)x(16,16,128)", 10, 5);
    bmm_one(ctx, 16, 1, 128, 17, "(16,1,128)x(16,128,17)", 10, 2);
    bmm_one(ctx, 16, 1, 17, 128, "(16,1,17)x(16,17,128)", 10, 3);
    /* generic non-Qwen3 shape: exercises the merged host-copy path */
    bmm_one(ctx, 2, 3, 5, 7, "(2,3,5)x(2,5,7)", 10, 0);
    bmm_one_devmem(ctx, 16, 16, 128, 16, "(16,16,128)x(16,128,16)", 10, 5);
    bmm_one_devmem(ctx, 16, 16, 16, 128, "(16,16,16)x(16,16,128)", 10, 5);
    bmm_one_devmem(ctx, 16, 1, 128, 17, "(16,1,128)x(16,128,17)", 10, 2);
    bmm_one_devmem(ctx, 16, 1, 17, 128, "(16,1,17)x(16,17,128)", 10, 3);
}

#ifdef TEST_HAVE_BPU_MEM
static void test_softmax_devmem(s600_ctx *ctx)
{
    struct { int rows, cols; } cases[] = {
        { 256, 16 }, { 16, 17 }, { 256, 128 }, { 256, 129 }, { 256, 256 }
    };
    int ci;
    for (ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ++ci) {
        int rows = cases[ci].rows, cols = cases[ci].cols;
        size_t n = (size_t)rows * cols;
        float *x = malloc(n * sizeof(float)), *yref = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        bpu_addr_t dx, dy;
        double t0, t1, us, maxerr = 0.0;
        int rc, i;
        size_t j;
        fill_mat(x, n, 0x91u + (unsigned)ci);
        rc = s600_vpu_row_softmax_f32(ctx, rows, cols, x, yref, 1);
        dx = hb_bpu_mem_alloc((uint64_t)(n * sizeof(float)), 0);
        dy = hb_bpu_mem_alloc((uint64_t)(n * sizeof(float)), 0);
        if (rc != 0 || !dx || !dy) {
            printf("SKIP devmem softmax %dx%d\n", rows, cols);
            if (dx) hb_bpu_mem_free(dx);
            if (dy) hb_bpu_mem_free(dy);
            free(x); free(yref); free(y);
            continue;
        }
        memcpy((void *)(uintptr_t)dx, x, n * sizeof(float));
        (void)s600_vpu_row_softmax_f32(ctx, rows, cols,
                                       (const float *)(uintptr_t)dx,
                                       (float *)(uintptr_t)dy, 1);
        t0 = now_us();
        for (i = 0; i < 20; ++i)
            rc = s600_vpu_row_softmax_f32(ctx, rows, cols,
                                          (const float *)(uintptr_t)dx,
                                          (float *)(uintptr_t)dy, 1);
        t1 = now_us();
        us = (t1 - t0) / 20.0;
        memcpy(y, (const void *)(uintptr_t)dy, n * sizeof(float));
        for (j = 0; j < n; ++j) {
            double e = fabs((double)y[j] - (double)yref[j]);
            if (e > maxerr) maxerr = e;
        }
        ++g_cases;
        if (rc != 0 || maxerr > 2e-5) {
            printf("FAIL devmem softmax %dx%d rc=%d max_abs=%.3e\n",
                   rows, cols, rc, maxerr);
            ++g_fail;
        } else {
            printf("OK   devmem softmax %dx%d  max_abs=%.3e  %.1f us/call\n",
                   rows, cols, maxerr, us);
        }
        hb_bpu_mem_free(dx); hb_bpu_mem_free(dy);
        free(x); free(yref); free(y);
    }
}
#endif

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) { printf("s600_open failed\n"); return 1; }
    test_reduce(ctx);
    test_softmax(ctx);
    test_softmax_long(ctx);
    test_bmm(ctx);
#ifdef TEST_HAVE_BPU_MEM
    test_softmax_devmem(ctx);
#endif
    s600_close(ctx);
    if (g_fail) { printf("REDUCE_TEST_FAIL failures=%d cases=%d\n", g_fail, g_cases); return 1; }
    printf("REDUCE_TEST_PASS cases=%d\n", g_cases);
    return 0;
}
