/* tests/test_tae_bmm_prefill_multi.c -- multi-context prefill bmm.
 *
 * Checks s600_tae_bmm_f32_multi (QK key/query split, PV key/query split +
 * host partial reduction) against s600_tae_bmm_f32 and a CPU double
 * reference for prompt lengths 16/64/128/256 and chunked prefill, and
 * reports single vs multi times.
 *
 * Build: make bin/tests/test_tae_bmm_prefill_multi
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

static uint64_t g_seed = 0xfeedfacecafebeefull;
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

static void cpu_ref(int M, int K, int N, const float *a, const float *b,
                    float *ref)
{
    for (int h = 0; h < 16; ++h)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k)
                    s += (double)a[((size_t)h * M + m) * K + k] *
                         (double)b[((size_t)h * K + k) * N + n];
                ref[((size_t)h * M + m) * N + n] = (float)s;
            }
}

static int run_case(s600_ctx *const *ctxs, int ncores, const char *tag,
                    int M, int K, int N, int is_pv)
{
    size_t an = 16u * (size_t)M * (size_t)K;
    size_t bn = 16u * (size_t)K * (size_t)N;
    size_t cn = 16u * (size_t)M * (size_t)N;
    float *a = (float *)malloc(an * 4), *b = (float *)malloc(bn * 4);
    float *c1 = (float *)malloc(cn * 4), *cm = (float *)malloc(cn * 4);
    float *ref = (float *)malloc(cn * 4);
    if (!a || !b || !c1 || !cm || !ref) {
        free(a); free(b); free(c1); free(cm); free(ref);
        return -1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = is_pv ? (float)(urand() * 0.2)
                     : (float)((urand() * 2.0 - 1.0) * 0.5);
    for (size_t i = 0; i < bn; ++i)
        b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
    cpu_ref(M, K, N, a, b, ref);
    int rc = 0;
    for (int it = 0; it < 2; ++it) {
        rc |= s600_tae_bmm_f32(ctxs[0], 16, M, K, N, a, b, c1);
        rc |= s600_tae_bmm_f32_multi(ctxs, ncores, 16, M, K, N, a, b, cm);
    }
    int iters = (M <= 64 && N <= 128) ? 5 : 3;
    double t0 = now_ms();
    for (int it = 0; it < iters; ++it)
        s600_tae_bmm_f32(ctxs[0], 16, M, K, N, a, b, c1);
    double t1 = (now_ms() - t0) / iters;
    t0 = now_ms();
    for (int it = 0; it < iters; ++it)
        rc |= s600_tae_bmm_f32_multi(ctxs, ncores, 16, M, K, N, a, b, cm);
    double tm = (now_ms() - t0) / iters;
    double r1 = rel_l2(c1, ref, cn), rm = rel_l2(cm, ref, cn);
    double rd = rel_l2(cm, c1, cn);
    printf("  %-4s %-2s M=%3d K=%4d N=%4d rel1=%.2e relM=%.2e M-vs-1=%.2e "
           "single=%.3fms multi=%.3fms x%.2f rc=%d\n",
           tag, is_pv ? "PV" : "QK", M, K, N, r1, rm, rd, t1, tm,
           tm > 0 ? t1 / tm : 0, rc);
    if (rc != 0 || rm > 5e-4 || rd > 5e-5)
        rc = 1;
    else
        rc = 0;
    free(a); free(b); free(c1); free(cm); free(ref);
    return rc;
}

int main(void)
{
    s600_ctx *ctxs[S600_MAX_CORES];
    int ncores = s600_open_multi(0, ctxs);
    if (ncores < 1) {
        fprintf(stderr, "s600_open_multi failed\n");
        return 1;
    }
    int rc = 0;
    printf("== multi-core prefill bmm (ncores=%d) ==\n", ncores);
    int ps[] = { 16, 64, 128, 256 };
    for (int i = 0; i < 4; ++i) {
        int L = ps[i];
        rc |= run_case(ctxs, ncores, "prm", L, 128, L, 0);
        rc |= run_case(ctxs, ncores, "prm", L, L, 128, 1);
    }
    rc |= run_case(ctxs, ncores, "chk", 16, 128, 128, 0);
    rc |= run_case(ctxs, ncores, "chk", 16, 128, 128, 1);
    rc |= run_case(ctxs, ncores, "chk", 16, 128, 256, 0);
    rc |= run_case(ctxs, ncores, "chk", 16, 256, 128, 1);
    rc |= run_case(ctxs, ncores, "chk", 32, 128, 256, 0);
    rc |= run_case(ctxs, ncores, "chk", 32, 256, 128, 1);
    for (int i = 0; i < ncores; ++i)
        s600_close(ctxs[i]);
    printf("%s\n", rc ? "FAIL" : "PASS");
    return rc ? 1 : 0;
}
