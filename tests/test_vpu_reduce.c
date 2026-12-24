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
    static const int extra_r[] = { 16, 256, 17, 128, 2048, 2048, 16 };
    static const int extra_c[] = { 17, 16, 128, 17, 16, 64, 17 };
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
            printf("TIME softmax %dx%d : %.1f us/call (blocks=%d, 5 dispatches/block)\n",
                   rows, cols, (t1 - t0) / 20.0, (rows + 255) / 256);
            free(x); free(y);
        }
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
                    const char *label, int iters)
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
            printf("OK   bmm %-18s relL2=%.3e  %.1f us/call (2*B=%d dispatches)\n",
                   label, rl, us, 2 * B);
        }
    }
    free(a); free(b); free(c); free(ref);
}

static void test_bmm(s600_ctx *ctx)
{
    bmm_one(ctx, 16, 16, 128, 16, "(16,16,128)x(16,128,16)", 10);
    bmm_one(ctx, 16, 16, 16, 128, "(16,16,16)x(16,16,128)", 10);
    bmm_one(ctx, 16, 1, 128, 17, "(16,1,128)x(16,128,17)", 10);
    bmm_one(ctx, 16, 1, 17, 128, "(16,1,17)x(16,17,128)", 10);
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) { printf("s600_open failed\n"); return 1; }
    test_reduce(ctx);
    test_softmax(ctx);
    test_bmm(ctx);
    s600_close(ctx);
    if (g_fail) { printf("REDUCE_TEST_FAIL failures=%d cases=%d\n", g_fail, g_cases); return 1; }
    printf("REDUCE_TEST_PASS cases=%d\n", g_cases);
    return 0;
}
