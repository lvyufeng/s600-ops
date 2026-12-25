/* tests/test_tae_bmm_prefill.c -- arbitrary-M prefill TAE bmm.
 *
 * Validates s600_tae_bmm_f32 prefill support:
 *   QK: (16, M, 128) x (16, 128, N) -> (16, M, N) using bmm48_m16_k128_n64
 *   PV: (16, M, K)   x (16, K, 128) -> (16, M, 128) using bmm48_m16_k64_n128
 * M is blocked in 16-row tiles (tail zero-padded), keys in 64-key blocks;
 * M=1 still uses the existing decode path.  Covers prompt 2..256, kv_len
 * 1..2048, chunked prefill (kv_len > q_len), and flag-0 operands.
 *
 * Build: make bin/tests/test_tae_bmm_prefill
 */
#include "s600ops.h"
#include "s600tae.h"

#include <hb_bpu_mem.h>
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

static uint64_t g_seed = 0x123456789abcdefull;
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

static void *alloc_f0(size_t bytes)
{
    bpu_addr_t a = hb_bpu_mem_alloc((uint64_t)bytes, 0);
    return (void *)(uintptr_t)a;
}

/* CPU double reference for generic B=16 [M,K] @ [K,N]. */
static void cpu_bmm_ref(int M, int K, int N, const float *a, const float *b,
                        float *ref)
{
    for (int h = 0; h < 16; ++h) {
        const float *ah = a + (size_t)h * (size_t)M * (size_t)K;
        const float *bh = b + (size_t)h * (size_t)K * (size_t)N;
        float *rh = ref + (size_t)h * (size_t)M * (size_t)N;
        for (int m = 0; m < M; ++m) {
            const float *arow = ah + (size_t)m * (size_t)K;
            float *rrow = rh + (size_t)m * (size_t)N;
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k)
                    s += (double)arow[k] *
                         (double)bh[(size_t)k * (size_t)N + n];
                rrow[n] = (float)s;
            }
        }
    }
}

static int test_prefill_case(s600_ctx *ctx, const char *name, int M, int K,
                             int N, int is_pv)
{
    size_t an = 16u * (size_t)M * (size_t)K;
    size_t bn = 16u * (size_t)K * (size_t)N;
    size_t cn = 16u * (size_t)M * (size_t)N;
    float *a = (float *)malloc(an * sizeof(float));
    float *b = (float *)malloc(bn * sizeof(float));
    float *c = (float *)malloc(cn * sizeof(float));
    float *ref = (float *)malloc(cn * sizeof(float));
    if (!a || !b || !c || !ref) {
        free(a); free(b); free(c); free(ref);
        return -1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = is_pv ? (float)(urand() * 0.2)
                     : (float)((urand() * 2.0 - 1.0) * 0.5);
    for (size_t i = 0; i < bn; ++i)
        b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
    cpu_bmm_ref(M, K, N, a, b, ref);
    int rc = 0;
    rc |= s600_tae_bmm_f32(ctx, 16, M, K, N, a, b, c);
    double rel = rel_l2(c, ref, cn);
    int iters = (M <= 16 && N <= 64) ? 10 : 3;
    double t0 = now_ms();
    for (int it = 0; it < iters; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, M, K, N, a, b, c);
    double ms = (now_ms() - t0) / iters;
    printf("  %-5s M=%3d K=%4d N=%4d relL2=%.3e wall=%.3f ms rc=%d\n",
           name, M, K, N, rel, ms, rc);
    if (rc != 0 || rel > 5e-4)
        rc = 1;
    else
        rc = 0;
    free(a); free(b); free(c); free(ref);
    return rc;
}

static int test_flag0_prefill(s600_ctx *ctx, int M, int K, int N, int is_pv)
{
    size_t an = 16u * (size_t)M * (size_t)K;
    size_t bn = 16u * (size_t)K * (size_t)N;
    size_t cn = 16u * (size_t)M * (size_t)N;
    float *a = (float *)malloc(an * 4), *b = (float *)malloc(bn * 4);
    float *got = (float *)malloc(cn * 4), *ref = (float *)malloc(cn * 4);
    void *ad = alloc_f0(an * 4), *bd = alloc_f0(bn * 4), *cd = alloc_f0(cn * 4);
    if (!a || !b || !got || !ref || !ad || !bd || !cd) {
        free(a); free(b); free(got); free(ref);
        if (ad) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ad);
        if (bd) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bd);
        if (cd) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)cd);
        return -1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = is_pv ? (float)(urand() * 0.2)
                     : (float)((urand() * 2.0 - 1.0) * 0.5);
    for (size_t i = 0; i < bn; ++i)
        b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
    memcpy(ad, a, an * 4);
    memcpy(bd, b, bn * 4);
    memset(cd, 0, cn * 4);
    cpu_bmm_ref(M, K, N, a, b, ref);
    int rc = s600_tae_bmm_f32(ctx, 16, M, K, N,
                              (const float *)ad, (const float *)bd,
                              (float *)cd);
    memcpy(got, cd, cn * 4);
    double rel = rel_l2(got, ref, cn);
    printf("  flag0 %-4s M=%3d K=%4d N=%4d relL2=%.3e rc=%d\n",
           is_pv ? "PV" : "QK", M, K, N, rel, rc);
    if (rc != 0 || rel > 5e-4)
        rc = 1;
    else
        rc = 0;
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ad);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)cd);
    free(a); free(b); free(got); free(ref);
    return rc;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    int rc = 0;
    printf("== prefill QK: M x 128 x N ==\n");
    struct { int M, N; } qk[] = {
        { 2, 7 }, { 5, 17 }, { 16, 16 }, { 16, 17 }, { 16, 32 },
        { 16, 64 }, { 16, 128 }, { 16, 256 }, { 16, 2048 },
        { 17, 17 }, { 17, 64 }, { 32, 32 }, { 32, 64 }, { 32, 256 },
        { 64, 64 }, { 64, 128 }, { 128, 128 }, { 256, 256 },
    };
    for (size_t i = 0; i < sizeof(qk) / sizeof(qk[0]); ++i)
        rc |= test_prefill_case(ctx, "QK", qk[i].M, 128, qk[i].N, 0);

    printf("== prefill PV: M x K x 128 ==\n");
    struct { int M, K; } pv[] = {
        { 2, 7 }, { 5, 17 }, { 16, 16 }, { 16, 17 }, { 16, 32 },
        { 16, 64 }, { 16, 128 }, { 16, 256 }, { 16, 2048 },
        { 17, 17 }, { 17, 64 }, { 32, 32 }, { 32, 64 }, { 32, 256 },
        { 64, 64 }, { 64, 128 }, { 128, 128 }, { 256, 256 },
    };
    for (size_t i = 0; i < sizeof(pv) / sizeof(pv[0]); ++i)
        rc |= test_prefill_case(ctx, "PV", pv[i].M, pv[i].K, 128, 1);

    printf("== flag-0 prefill operands ==\n");
    rc |= test_flag0_prefill(ctx, 16, 128, 64, 0);
    rc |= test_flag0_prefill(ctx, 16, 64, 128, 1);
    rc |= test_flag0_prefill(ctx, 17, 128, 129, 0);
    rc |= test_flag0_prefill(ctx, 17, 129, 128, 1);

    s600_close(ctx);
    printf("%s\n", rc ? "FAIL" : "PASS");
    return rc ? 1 : 0;
}
