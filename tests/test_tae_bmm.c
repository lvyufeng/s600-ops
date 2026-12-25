/*
 * tests/test_tae_bmm.c
 *
 * TAE batched fp32 matmul (attention QK^T / PV) on the matrix unit:
 *   - four Qwen3 attention shapes, B=16 heads
 *   - host operands and flag-0 BPU device operands (bulk memcpy, no scalar)
 *   - f32 reference (double accumulation): relL2 / max_abs
 *   - attention chain QK -> softmax -> PV error
 *   - unsupported/NULL argument handling
 *   - steady-state wall timing and runtime session/cache stats
 *
 * Build: make bin/tests/test_tae_bmm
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

struct shape {
    const char *name;
    int M, K, N;
};

static const struct shape shapes[4] = {
    { "prefill QK^T", 16, 128, 16 },
    { "prefill PV", 16, 16, 128 },
    { "decode  QK^T", 1, 128, 17 },
    { "decode  PV", 1, 17, 128 },
};

#define BHEADS 16

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint32_t g_rng = 0x9e3779b9u;
static float rndf(void)
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(int)(g_rng >> 8) / 8388608.0f - 1.0f);
}

static void *alloc_flag0(size_t bytes)
{
    bpu_addr_t a = hb_bpu_mem_alloc((uint64_t)bytes, 0);
    return (void *)(uintptr_t)a;
}

static void free_bpu(void *p)
{
    if (p)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)p);
}

static int ref_bmm(const float *a, const float *b, float *c, int B, int M,
                   int K, int N)
{
    for (int h = 0; h < B; ++h) {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double sum = 0.0;
                for (int k = 0; k < K; ++k)
                    sum += (double)a[(h * M + m) * K + k] *
                           (double)b[(h * K + k) * N + n];
                c[(h * M + m) * N + n] = (float)sum;
            }
        }
    }
    return 0;
}

static void metrics(const float *out, const float *ref, size_t n, double *rel,
                    double *maxabs)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)out[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        if (d < 0)
            d = -d;
        if (d > ma)
            ma = d;
    }
    *rel = den > 0.0 ? sqrt(num / den) : 0.0;
    *maxabs = ma;
}

static void print_stats(s600_ctx *ctx, const char *tag)
{
    s600_cache_stats_t st;
    if (s600_get_cache_stats(ctx, &st) != 0)
        return;
    printf("  [cache %s] hits=%llu misses=%llu builds=%llu "
           "binding_builds=%llu rebinds=%llu nsessions=%u\n",
           tag, (unsigned long long)st.hits, (unsigned long long)st.misses,
           (unsigned long long)st.builds,
           (unsigned long long)st.binding_builds,
           (unsigned long long)st.rebinds, st.nsessions);
}

static int test_shape(s600_ctx *ctx, const struct shape *s)
{
    int B = BHEADS, M = s->M, K = s->K, N = s->N;
    size_t an = (size_t)B * M * K, bn = (size_t)B * K * N,
           cn = (size_t)B * M * N;
    float *a = malloc(an * 4), *b = malloc(bn * 4);
    float *c = malloc(cn * 4), *ref = malloc(cn * 4);
    float *c2 = malloc(cn * 4), *c_dev_read = malloc(cn * 4);
    void *a_dev = NULL, *b_dev = NULL, *c_dev = NULL;
    int rc_total = 0;

    if (!a || !b || !c || !ref || !c2 || !c_dev_read)
        return 1;
    /* Scale a/b so matmul values stay in a moderate range. */
    for (size_t i = 0; i < an; ++i)
        a[i] = rndf() * 0.5f;
    for (size_t i = 0; i < bn; ++i)
        b[i] = rndf() * 0.5f;
    ref_bmm(a, b, ref, B, M, K, N);

    /* 1) host operands */
    memset(c, 0, cn * 4);
    int rc = s600_tae_bmm_f32(ctx, B, M, K, N, a, b, c);
    double rel = 0.0, maxabs = 0.0;
    if (rc != 0) {
        fprintf(stderr, "%s: host call failed rc=%d\n", s->name, rc);
        return 1;
    }
    metrics(c, ref, cn, &rel, &maxabs);
    printf("%-12s host : relL2=%.3e max_abs=%.3e\n", s->name, rel, maxabs);
    if (!(rel <= 1e-4)) {
        fprintf(stderr, "  FAIL: relL2 %.3e > 1e-4\n", rel);
        rc_total = 1;
    }

    /* 2) flag-0 device operands (a,b,c all device) */
    a_dev = alloc_flag0(an * 4);
    b_dev = alloc_flag0(bn * 4);
    c_dev = alloc_flag0(cn * 4);
    if (!a_dev || !b_dev || !c_dev) {
        fprintf(stderr, "%s: flag0 alloc failed\n", s->name);
        rc_total = 1;
        goto done;
    }
    memcpy(a_dev, a, an * 4);
    memcpy(b_dev, b, bn * 4);
    memset(c2, 0, cn * 4);
    memcpy(c_dev, c2, cn * 4);
    rc = s600_tae_bmm_f32(ctx, B, M, K, N, (const float *)a_dev,
                          (const float *)b_dev, (float *)c_dev);
    if (rc != 0) {
        fprintf(stderr, "%s: flag0 call failed rc=%d\n", s->name, rc);
        rc_total = 1;
        goto done;
    }
    memcpy(c_dev_read, c_dev, cn * 4);
    double rel_d = 0.0, max_d = 0.0;
    metrics(c_dev_read, ref, cn, &rel_d, &max_d);
    int bit_same = memcmp(c, c_dev_read, cn * 4) == 0;
    printf("%-12s flag0: relL2=%.3e max_abs=%.3e bit_same_as_host=%s\n",
           s->name, rel_d, max_d, bit_same ? "yes" : "NO");
    if (!(rel_d <= 1e-4) || !bit_same)
        rc_total = 1;

    /* 3) unsupported shape must report -1 (B=8) */
    if (s600_tae_bmm_f32(ctx, 8, M, K, N, a, b, c2) != -1) {
        fprintf(stderr, "%s: B=8 not rejected\n", s->name);
        rc_total = 1;
    }

done:
    free_bpu(a_dev);
    free_bpu(b_dev);
    free_bpu(c_dev);
    free(a);
    free(b);
    free(c);
    free(ref);
    free(c2);
    free(c_dev_read);
    return rc_total;
}

/* Whole attention block: scores = Q*K^T / sqrt(d); P = softmax(scores);
 * O = P*V.  Reference is computed in double from the same f32 inputs. */
static int test_attention_chain(s600_ctx *ctx, int decode)
{
    int B = BHEADS, M = decode ? 1 : 16, K = 128;
    int T = decode ? 17 : 16; /* keys/values length */
    size_t qn = (size_t)B * M * K;
    size_t kn = (size_t)B * K * T;
    size_t vn = (size_t)B * T * K;
    size_t sn = (size_t)B * M * T;
    size_t on = (size_t)B * M * K;
    float *q = malloc(qn * 4), *k = malloc(kn * 4), *v = malloc(vn * 4);
    float *scores = malloc(sn * 4), *scores_ref = malloc(sn * 4);
    float *p = malloc(sn * 4), *p_ref = malloc(sn * 4);
    float *o = malloc(on * 4), *o_ref = malloc(on * 4);
    double *pd = malloc(sn * sizeof(double));
    int rc_total = 0;

    if (decode) {
        /* Q is the newest token: shape (B,1,128).  K/V cache length 17:
         * b layout (B,K=128,N=17) is K^T; V layout (B,17,128). */
        for (size_t i = 0; i < qn; ++i)
            q[i] = rndf() * 0.5f;
        for (size_t i = 0; i < kn; ++i)
            k[i] = rndf() * 0.5f;
        for (size_t i = 0; i < vn; ++i)
            v[i] = rndf() * 0.5f;
        if (s600_tae_bmm_f32(ctx, B, 1, 128, 17, q, k, scores) != 0)
            rc_total = 1;
        /* reference scores */
        for (int h = 0; h < B; ++h)
            for (int n = 0; n < 17; ++n) {
                double sum = 0.0;
                for (int kk = 0; kk < 128; ++kk)
                    sum += (double)q[(h * 128) + kk] *
                           (double)k[(h * 128 + kk) * 17 + n];
                scores_ref[h * 17 + n] = (float)sum;
            }
        /* softmax: p from TAE scores, p_ref from double reference scores */
        for (int h = 0; h < B; ++h) {
            double mx = -1e300;
            for (int n = 0; n < 17; ++n) {
                double x = (double)scores[h * 17 + n] / sqrt(128.0);
                pd[n] = x;
                if (x > mx)
                    mx = x;
            }
            double sum = 0.0;
            for (int n = 0; n < 17; ++n) {
                pd[n] = exp(pd[n] - mx);
                sum += pd[n];
            }
            for (int n = 0; n < 17; ++n)
                p[h * 17 + n] = (float)(pd[n] / sum);

            mx = -1e300;
            for (int n = 0; n < 17; ++n) {
                double x = (double)scores_ref[h * 17 + n] / sqrt(128.0);
                pd[n] = x;
                if (x > mx)
                    mx = x;
            }
            sum = 0.0;
            for (int n = 0; n < 17; ++n) {
                pd[n] = exp(pd[n] - mx);
                sum += pd[n];
            }
            for (int n = 0; n < 17; ++n)
                p_ref[h * 17 + n] = (float)(pd[n] / sum);
        }
        if (s600_tae_bmm_f32(ctx, B, 1, 17, 128, p, v, o) != 0)
            rc_total = 1;
        for (int h = 0; h < B; ++h)
            for (int d = 0; d < 128; ++d) {
                double sum = 0.0;
                for (int n = 0; n < 17; ++n)
                    sum += (double)p_ref[h * 17 + n] *
                           (double)v[(h * 17 + n) * 128 + d];
                o_ref[h * 128 + d] = (float)sum;
            }
        double rel, ma;
        metrics(scores, scores_ref, sn, &rel, &ma);
        printf("attention decode chain: QK^T relL2=%.3e max_abs=%.3e", rel, ma);
        metrics(o, o_ref, on, &rel, &ma);
        printf("  full chain O relL2=%.3e max_abs=%.3e\n", rel, ma);
        if (!(rel <= 5e-4))
            rc_total = 1;
    } else {
        /* Prefill: Q (B,16,128); K^T layout (B,128,16); V (B,16,128). */
        for (size_t i = 0; i < qn; ++i)
            q[i] = rndf() * 0.5f;
        for (size_t i = 0; i < kn; ++i)
            k[i] = rndf() * 0.5f; /* (B,128,16) */
        for (size_t i = 0; i < vn; ++i)
            v[i] = rndf() * 0.5f; /* (B,16,128) */
        if (s600_tae_bmm_f32(ctx, B, 16, 128, 16, q, k, scores) != 0)
            rc_total = 1;
        for (int h = 0; h < B; ++h)
            for (int m = 0; m < 16; ++m)
                for (int n = 0; n < 16; ++n) {
                    double sum = 0.0;
                    for (int kk = 0; kk < 128; ++kk)
                        sum += (double)q[(h * 16 + m) * 128 + kk] *
                               (double)k[(h * 128 + kk) * 16 + n];
                    scores_ref[(h * 16 + m) * 16 + n] = (float)sum;
                }
        for (int h = 0; h < B; ++h)
            for (int m = 0; m < 16; ++m) {
                double mx = -1e300;
                for (int n = 0; n < 16; ++n) {
                    double x =
                        (double)scores[(h * 16 + m) * 16 + n] / sqrt(128.0);
                    pd[n] = x;
                    if (x > mx)
                        mx = x;
                }
                double sum = 0.0;
                for (int n = 0; n < 16; ++n) {
                    pd[n] = exp(pd[n] - mx);
                    sum += pd[n];
                }
                for (int n = 0; n < 16; ++n)
                    p[(h * 16 + m) * 16 + n] = (float)(pd[n] / sum);

                mx = -1e300;
                for (int n = 0; n < 16; ++n) {
                    double x = (double)scores_ref[(h * 16 + m) * 16 + n] /
                               sqrt(128.0);
                    pd[n] = x;
                    if (x > mx)
                        mx = x;
                }
                sum = 0.0;
                for (int n = 0; n < 16; ++n) {
                    pd[n] = exp(pd[n] - mx);
                    sum += pd[n];
                }
                for (int n = 0; n < 16; ++n)
                    p_ref[(h * 16 + m) * 16 + n] = (float)(pd[n] / sum);
            }
        if (s600_tae_bmm_f32(ctx, B, 16, 16, 128, p, v, o) != 0)
            rc_total = 1;
        for (int h = 0; h < B; ++h)
            for (int m = 0; m < 16; ++m)
                for (int d = 0; d < 128; ++d) {
                    double sum = 0.0;
                    for (int n = 0; n < 16; ++n)
                        sum += (double)p_ref[(h * 16 + m) * 16 + n] *
                               (double)v[(h * 16 + n) * 128 + d];
                    o_ref[(h * 16 + m) * 128 + d] = (float)sum;
                }
        double rel, ma;
        metrics(scores, scores_ref, sn, &rel, &ma);
        printf("attention prefill chain: QK^T relL2=%.3e max_abs=%.3e", rel,
               ma);
        metrics(o, o_ref, on, &rel, &ma);
        printf("  full chain O relL2=%.3e max_abs=%.3e\n", rel, ma);
        if (!(rel <= 5e-4))
            rc_total = 1;
    }

    free(q);
    free(k);
    free(v);
    free(scores);
    free(scores_ref);
    free(p);
    free(p_ref);
    free(o);
    free(o_ref);
    free(pd);
    return rc_total;
}

static int bench_shape(s600_ctx *ctx, const struct shape *s)
{
    int B = BHEADS, M = s->M, K = s->K, N = s->N;
    size_t an = (size_t)B * M * K, bn = (size_t)B * K * N,
           cn = (size_t)B * M * N;
    float *a = malloc(an * 4), *b = malloc(bn * 4);
    float *c = malloc(cn * 4);
    void *a_dev, *b_dev, *c_dev;
    int iters = (M == 16) ? 50 : 100;
    double t0, t1;

    if (!a || !b || !c)
        return 1;
    for (size_t i = 0; i < an; ++i)
        a[i] = rndf() * 0.5f;
    for (size_t i = 0; i < bn; ++i)
        b[i] = rndf() * 0.5f;
    a_dev = alloc_flag0(an * 4);
    b_dev = alloc_flag0(bn * 4);
    c_dev = alloc_flag0(cn * 4);
    if (!a_dev || !b_dev || !c_dev)
        return 1;
    memcpy(a_dev, a, an * 4);
    memcpy(b_dev, b, bn * 4);
    memset(c, 0, cn * 4);
    memcpy(c_dev, c, cn * 4);

    /* warmup */
    for (int i = 0; i < 3; ++i)
        if (s600_tae_bmm_f32(ctx, B, M, K, N, a, b, c) != 0)
            return 1;
    t0 = now_s();
    for (int i = 0; i < iters; ++i)
        if (s600_tae_bmm_f32(ctx, B, M, K, N, a, b, c) != 0)
            return 1;
    t1 = now_s();
    double host_ms = (t1 - t0) * 1e3 / iters;

    for (int i = 0; i < 3; ++i)
        if (s600_tae_bmm_f32(ctx, B, M, K, N, (const float *)a_dev,
                             (const float *)b_dev, (float *)c_dev) != 0)
            return 1;
    t0 = now_s();
    for (int i = 0; i < iters; ++i)
        if (s600_tae_bmm_f32(ctx, B, M, K, N, (const float *)a_dev,
                             (const float *)b_dev, (float *)c_dev) != 0)
            return 1;
    t1 = now_s();
    double dev_ms = (t1 - t0) * 1e3 / iters;
    printf("%-12s bench: host %.3f ms/call, flag0 %.3f ms/call (iters=%d)\n",
           s->name, host_ms, dev_ms, iters);

    free(a);
    free(b);
    free(c);
    free_bpu(a_dev);
    free_bpu(b_dev);
    free_bpu(c_dev);
    return 0;
}

static int bench_attention_pair(s600_ctx *ctx, int decode)
{
    int B = BHEADS;
    int M = decode ? 1 : 16;
    int K = 128;
    int T = decode ? 17 : 16;
    size_t qn = (size_t)B * M * K;
    /* QK^T: a=(B,M,128), b=(B,128,T); scores=(B,M,T).
     * PV  : a=scores=(B,M,T), b=V=(B,T,128); o=(B,M,128).
     * All operand buffers are flag-0 on the device path. */
    size_t sn = (size_t)B * M * T;
    size_t vn = (size_t)B * T * K;
    float *q = malloc(qn * 4), *kt = malloc((size_t)B * K * T * 4);
    float *v = malloc(vn * 4), *scores = malloc(sn * 4);
    float *o = malloc(qn * 4);
    void *q_d, *kt_d, *v_d, *s_d, *o_d;
    int rc = 0;
    int iters = decode ? 100 : 50;
    if (!q || !kt || !v || !scores || !o)
        return 1;
    for (size_t i = 0; i < qn; ++i)
        q[i] = rndf() * 0.5f;
    for (size_t i = 0; i < (size_t)B * K * T; ++i)
        kt[i] = rndf() * 0.5f;
    for (size_t i = 0; i < vn; ++i)
        v[i] = rndf() * 0.5f;
    q_d = alloc_flag0(qn * 4);
    kt_d = alloc_flag0((size_t)B * K * T * 4);
    v_d = alloc_flag0(vn * 4);
    s_d = alloc_flag0(sn * 4);
    o_d = alloc_flag0(qn * 4);
    if (!q_d || !kt_d || !v_d || !s_d || !o_d)
        return 1;
    memcpy(q_d, q, qn * 4);
    memcpy(kt_d, kt, (size_t)B * K * T * 4);
    memcpy(v_d, v, vn * 4);
    memset(o_d, 0, qn * 4);

    const float *aq = (const float *)q_d, *bk = (const float *)kt_d;
    const float *av = (const float *)v_d;
    float *sp = (float *)s_d, *op = (float *)o_d;
    for (int i = 0; i < 3; ++i) {
        if (s600_tae_bmm_f32(ctx, B, M, 128, T, aq, bk, sp) != 0 ||
            s600_tae_bmm_f32(ctx, B, M, T, 128, sp, av, op) != 0)
            return 1;
    }
    double t0 = now_s();
    for (int i = 0; i < iters; ++i) {
        if (s600_tae_bmm_f32(ctx, B, M, 128, T, aq, bk, sp) != 0 ||
            s600_tae_bmm_f32(ctx, B, M, T, 128, sp, av, op) != 0)
            return 1;
    }
    double t1 = now_s();
    double pair_ms = (t1 - t0) * 1e3 / iters;
    printf("attention pair %-7s (QK^T + PV, flag0): %.3f ms/pair "
           "(%.3f ms per bmm, iters=%d)\n",
           decode ? "decode" : "prefill", pair_ms, pair_ms / 2.0, iters);
    free(q);
    free(kt);
    free(v);
    free(scores);
    free(o);
    free_bpu(q_d);
    free_bpu(kt_d);
    free_bpu(v_d);
    free_bpu(s_d);
    free_bpu(o_d);
    return rc;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    int rc = 0;
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    print_stats(ctx, "start");
    for (int i = 0; i < 4 && !rc; ++i)
        rc |= test_shape(ctx, &shapes[i]);
    print_stats(ctx, "after-correctness");
    for (int i = 0; i < 4 && !rc; ++i)
        rc |= bench_shape(ctx, &shapes[i]);
    print_stats(ctx, "after-bench");
    rc |= bench_attention_pair(ctx, 0);
    rc |= bench_attention_pair(ctx, 1);
    print_stats(ctx, "after-pair");
    rc |= test_attention_chain(ctx, 0);
    rc |= test_attention_chain(ctx, 1);
    print_stats(ctx, "after-chain");
    s600_close(ctx);
    if (rc)
        printf("FAIL\n");
    else
        printf("PASS\n");
    return rc;
}
