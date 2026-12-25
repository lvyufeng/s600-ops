/* tests/test_tae_bmm_long.c -- long-context TAE bmm + prepared/async plan.
 *
 * Exercises the chunked decode QK^T (M=1,K=128,N=kv_len) and PV
 * (M=1,K=kv_len,N=128) paths that reuse the captured prefill kernels, plus
 * the prepared/async plan API.  Both the generic 16-head packing and the
 * GQA-paired 2-heads-per-slot packing are checked against a CPU double
 * reference.  No new kernels are used.
 *
 * Build: make bin/tests/test_tae_bmm_long
 */
#include "s600ops.h"
#include "s600tae.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static uint64_t g_seed = 0x9e3779b97f4a7c15ull;
static double urand(void)
{
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return (double)(g_seed >> 11) / (double)(1ull << 53);
}

static double rel_l2(const float *a, const float *b, size_t n)
{
    double e = 0.0, s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        e += d * d;
        s += (double)b[i] * (double)b[i];
    }
    return sqrt(e / (s + 1e-300));
}

static int test_qk(s600_ctx *ctx, int L, int gqa, float *out)
{
    size_t an = 16u * 128u, bn = 16u * 128u * (size_t)L;
    float *a = (float *)malloc(an * sizeof(float));
    float *b = (float *)malloc(bn * sizeof(float));
    float *ref = (float *)malloc(16u * (size_t)L * sizeof(float));
    float *c = (float *)malloc(16u * (size_t)L * sizeof(float));
    if (!a || !b || !ref || !c) {
        free(a); free(b); free(ref); free(c);
        return -1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
    for (size_t i = 0; i < bn; ++i)
        b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
    if (gqa) {
        size_t blk = 128u * (size_t)L;
        for (int g = 0; g < 8; ++g)
            memcpy(b + (size_t)(2 * g + 1) * blk,
                   b + (size_t)(2 * g) * blk, blk * sizeof(float));
    }
    for (int h = 0; h < 16; ++h)
        for (int n = 0; n < L; ++n) {
            double s = 0.0;
            for (int k = 0; k < 128; ++k)
                s += (double)a[h * 128 + k] *
                     (double)b[((size_t)h * 128 + k) * (size_t)L + n];
            ref[(size_t)h * (size_t)L + n] = (float)s;
        }
    /* warmup + correctness */
    int rc = 0;
    for (int it = 0; it < 2; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, 128, L, a, b, c);
    double t0 = now_ms();
    int iters = L <= 128 ? 20 : 5;
    for (int it = 0; it < iters; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, 128, L, a, b, c);
    double ms = (now_ms() - t0) / iters;
    double rel = rel_l2(c, ref, 16u * (size_t)L);
    printf("  QK L=%4d %s relL2=%.3e wall=%.3f ms rc=%d\n", L,
           gqa ? "gqa " : "gen ", rel, ms, rc);
    if (out)
        memcpy(out, c, 16u * (size_t)L * sizeof(float));
    free(a); free(b); free(ref); free(c);
    return (rc == 0 && rel < 5e-4) ? 0 : 1;
}

static int test_pv(s600_ctx *ctx, int L, int gqa, float *out)
{
    size_t an = 16u * (size_t)L, bn = 16u * (size_t)L * 128u;
    float *a = (float *)malloc(an * sizeof(float));
    float *b = (float *)malloc(bn * sizeof(float));
    float *ref = (float *)malloc(16u * 128u * sizeof(float));
    float *c = (float *)malloc(16u * 128u * sizeof(float));
    if (!a || !b || !ref || !c) {
        free(a); free(b); free(ref); free(c);
        return -1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = (float)(urand() * 0.1);
    for (size_t i = 0; i < bn; ++i)
        b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
    if (gqa) {
        size_t blk = (size_t)L * 128u;
        for (int g = 0; g < 8; ++g)
            memcpy(b + (size_t)(2 * g + 1) * blk,
                   b + (size_t)(2 * g) * blk, blk * sizeof(float));
    }
    for (int h = 0; h < 16; ++h)
        for (int d = 0; d < 128; ++d) {
            double s = 0.0;
            for (int k = 0; k < L; ++k)
                s += (double)a[(size_t)h * (size_t)L + k] *
                     (double)b[((size_t)h * (size_t)L + k) * 128 + d];
            ref[h * 128 + d] = (float)s;
        }
    int rc = 0;
    for (int it = 0; it < 2; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, L, 128, a, b, c);
    double t0 = now_ms();
    int iters = L <= 128 ? 20 : 5;
    for (int it = 0; it < iters; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, L, 128, a, b, c);
    double ms = (now_ms() - t0) / iters;
    double rel = rel_l2(c, ref, 16u * 128u);
    printf("  PV L=%4d %s relL2=%.3e wall=%.3f ms rc=%d\n", L,
           gqa ? "gqa " : "gen ", rel, ms, rc);
    if (out)
        memcpy(out, c, 16u * 128u * sizeof(float));
    free(a); free(b); free(ref); free(c);
    return (rc == 0 && rel < 5e-4) ? 0 : 1;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    s600_stream *stream = NULL;
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    stream = s600_stream_create(ctx);
    if (!stream) {
        fprintf(stderr, "s600_stream_create failed\n");
        s600_close(ctx);
        return 1;
    }
    int rc = 0;
    const int lens[] = { 18, 19, 64, 128, 129, 256 };
    printf("== long-context TAE bmm (existing kernels only) ==\n");
    for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); ++i) {
        rc |= test_qk(ctx, lens[i], 0, NULL);
        rc |= test_qk(ctx, lens[i], 1, NULL);
        rc |= test_pv(ctx, lens[i], 0, NULL);
        rc |= test_pv(ctx, lens[i], 1, NULL);
    }
    printf("== prepared/async plan API ==\n");
    struct { int M, K, N, gqa; const char *name; } cases[] = {
        { 1, 128, 17, 1, "exact_qk17" },
        { 1, 17, 128, 1, "exact_pv17" },
        { 1, 128, 19, 1, "gqa_qk19" },
        { 1, 19, 128, 1, "gqa_pv19" },
        { 1, 128, 128, 1, "gqa_qk128" },
        { 1, 128, 128, 1, "gqa_pv128" },
        { 1, 128, 19, 0, "gen_qk19" },
        { 1, 19, 128, 0, "gen_pv19" },
        { 1, 128, 129, 1, "gqa_qk129" },
        { 1, 129, 128, 1, "gqa_pv129" },
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        int M = cases[ci].M, K = cases[ci].K, N = cases[ci].N;
        size_t an = (size_t)16 * M * K, bn = (size_t)16 * K * N;
        size_t cn = (size_t)16 * M * N;
        float *a = (float *)malloc(an * sizeof(float));
        float *b = (float *)malloc(bn * sizeof(float));
        float *c1 = (float *)malloc(cn * sizeof(float));
        float *c2 = (float *)malloc(cn * sizeof(float));
        if (!a || !b || !c1 || !c2) {
            free(a); free(b); free(c1); free(c2);
            rc = 1;
            break;
        }
        for (size_t i = 0; i < an; ++i)
            a[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
        for (size_t i = 0; i < bn; ++i)
            b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
        if (cases[ci].gqa) {
            size_t blk = (size_t)K * (size_t)N;
            for (int g = 0; g < 8; ++g)
                memcpy(b + (size_t)(2 * g + 1) * blk,
                       b + (size_t)(2 * g) * blk, blk * sizeof(float));
        }
        s600_tae_bmm_plan_t *p = NULL;
        int prc = s600_tae_bmm_plan_create(16, M, K, N, &p);
        if (prc != 0) {
            printf("  %-12s plan_create rc=%d\n", cases[ci].name, prc);
            rc = 1;
            free(a); free(b); free(c1); free(c2);
            continue;
        }
        for (int it = 0; it < 2; ++it) {
            rc |= s600_tae_bmm_plan_submit(p, ctx, stream, a, b);
            rc |= s600_tae_bmm_plan_finish(p, c1);
        }
        double t0 = now_ms();
        int iters = 10;
        for (int it = 0; it < iters; ++it) {
            rc |= s600_tae_bmm_plan_submit(p, ctx, stream, a, b);
            rc |= s600_tae_bmm_plan_finish(p, c1);
        }
        double tplan = (now_ms() - t0) / iters;
        t0 = now_ms();
        for (int it = 0; it < iters; ++it)
            rc |= s600_tae_bmm_f32(ctx, 16, M, K, N, a, b, c2);
        double tbase = (now_ms() - t0) / iters;
        double rel = rel_l2(c1, c2, cn);
        printf("  %-12s plan=%.3f ms base=%.3f ms rel=%.3e\n",
               cases[ci].name, tplan, tbase, rel);
        if (rel > 1e-5)
            rc = 1;
        s600_tae_bmm_plan_destroy(p);
        free(a); free(b); free(c1); free(c2);
    }
    s600_stream_destroy(stream);
    s600_close(ctx);
    printf("%s\n", rc ? "FAIL" : "PASS");
    return rc ? 1 : 0;
}
