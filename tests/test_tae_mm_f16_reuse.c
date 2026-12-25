/* tests/test_tae_mm_f16_reuse.c -- repeated weight_prepare/run/free reuse.
 *
 * Regression for the stale runtime-binding/IOVA hazard when BPU weight
 * buffers are freed and reallocated at the same VA with a different IOVA:
 * TAE now recycles BPU blocks by exact size instead of hb_bpu_mem_free().
 *
 * Covered:
 *   - M=1 K=N=1024, 30 prepare -> f32out -> free cycles (10 fixed-data
 *     cycles check bit-identical output, 20 fresh random cycles check CPU
 *     double reference);
 *   - mixed supported shapes (q/k/o/gate/down) 10 rounds, all handles
 *     prepared then freed each round, checks bit-identical output vs round 0
 *     and CPU reference;
 *   - M=16 K=N=1024, 10 reuse cycles (CPU double reference);
 *   - batch path 1 job K=N=1024, 10 prepare/free cycles;
 *   - 4 threads concurrently doing prepare/run/free on separate ctxs.
 *
 * Build: make bin/tests/test_tae_mm_f16_reuse
 */
#include "s600ops.h"
#include "s600tae.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_seed = 0x9e3779b97f4a7c15ull;
static double urand(void)
{
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return (double)(g_seed >> 11) / (double)(1ull << 53);
}

static uint16_t f2h(float x)
{
    _Float16 v = (_Float16)x;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
}

static float h2f(uint16_t h)
{
    _Float16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static float *cpu_ref(int M, int K, int N, const uint16_t *a,
                      const uint16_t *b)
{
    float *ref = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (!ref)
        return NULL;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k)
                s += (double)h2f(a[(size_t)m * K + k]) *
                     (double)h2f(b[(size_t)n * K + k]);
            ref[(size_t)m * N + n] = (float)s;
        }
    return ref;
}

static double rel_l2(const float *x, const float *ref, size_t n)
{
    double e = 0.0, s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)x[i] - (double)ref[i];
        e += d * d;
        s += (double)ref[i] * (double)ref[i];
    }
    return sqrt(e / (s + 1e-300));
}

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > m)
            m = d;
    }
    return m;
}

static void fill_a(uint16_t *a, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        a[i] = f2h((float)((urand() * 2.0 - 1.0) * 0.9));
}

static void fill_b(uint16_t *b, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        b[i] = f2h((float)((urand() * 2.0 - 1.0) * 0.08));
}

static int test_repeat_shape(const char *tag, int M, int K, int N, int cycles,
                             int refresh_data)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        printf("  %-18s open failed\n", tag);
        return 1;
    }
    s600_tae_mm_f16_set_terms(5);
    size_t an = (size_t)M * K, bn = (size_t)K * N, cn = (size_t)M * N;
    uint16_t *a = (uint16_t *)malloc(an * 2);
    uint16_t *b = (uint16_t *)malloc(bn * 2);
    float *out = (float *)malloc(cn * 4);
    float *first = (float *)malloc(cn * 4);
    float *ref = NULL;
    int fail = 0;
    double worst_rel = 0.0;
    float worst_diff = 0.0f;
    if (!a || !b || !out || !first) {
        fail = 1;
        goto done;
    }
    fill_a(a, an);
    fill_b(b, bn);
    ref = cpu_ref(M, K, N, a, b);
    if (!ref) {
        fail = 1;
        goto done;
    }
    for (int it = 0; it < cycles; ++it) {
        if (refresh_data && it > 0) {
            fill_a(a, an);
            fill_b(b, bn);
            free(ref);
            ref = cpu_ref(M, K, N, a, b);
            if (!ref) {
                fail = 1;
                break;
            }
        }
        s600_tae_mm_f16_weight_t *w = NULL;
        int rc = s600_tae_mm_f16_weight_prepare(K, N, b, 1, &w);
        if (rc != 0 || !w) {
            printf("  %-18s prepare failed at cycle %d rc=%d\n", tag, it, rc);
            fail = 1;
            break;
        }
        rc = s600_tae_mm_f16_f32out(ctx, M, K, N, a, w, out, NULL);
        if (rc != 0) {
            printf("  %-18s run failed at cycle %d rc=%d\n", tag, it, rc);
            s600_tae_mm_f16_weight_free(w);
            fail = 1;
            break;
        }
        s600_tae_mm_f16_weight_free(w);
        double rel = rel_l2(out, ref, cn);
        if (rel > worst_rel)
            worst_rel = rel;
        if (it == 0) {
            memcpy(first, out, cn * 4);
        } else if (!refresh_data) {
            float md = max_abs_diff(out, first, cn);
            if (md > worst_diff)
                worst_diff = md;
            if (md != 0.0f) {
                printf("  %-18s cycle %d not bit-identical: maxdiff=%.3e\n",
                       tag, it, md);
                fail = 1;
            }
        }
        if (!(rel < 5e-4)) {
            printf("  %-18s cycle %d bad rel=%.3e\n", tag, it, rel);
            fail = 1;
        }
    }
    printf("  %-18s M=%d K=%4d N=%4d cycles=%2d worst_rel=%.2e "
           "fixed_maxdiff=%.1e %s\n",
           tag, M, K, N, cycles, worst_rel, worst_diff, fail ? "FAIL" : "OK");
done:
    free(ref);
    free(first);
    free(out);
    free(b);
    free(a);
    s600_close(ctx);
    return fail;
}

static int test_mixed_rounds(void)
{
    static const int sh[][2] = {
        { 1024, 2048 }, { 1024, 1024 }, { 2048, 1024 },
        { 1024, 3072 }, { 3072, 1024 },
    };
    const int ns = (int)(sizeof(sh) / sizeof(sh[0]));
    s600_ctx *ctx = s600_open();
    if (!ctx)
        return 1;
    s600_tae_mm_f16_set_terms(5);
    uint16_t *a[5], *b[5];
    float *out[5], *first[5], *ref[5];
    int fail = 0;
    double worst_rel = 0.0;
    for (int s = 0; s < ns; ++s) {
        a[s] = (uint16_t *)malloc((size_t)sh[s][0] * 2);
        b[s] = (uint16_t *)malloc((size_t)sh[s][0] * sh[s][1] * 2);
        out[s] = (float *)malloc((size_t)sh[s][1] * 4);
        first[s] = (float *)malloc((size_t)sh[s][1] * 4);
        ref[s] = NULL;
        if (!a[s] || !b[s] || !out[s] || !first[s]) {
            fail = 1;
            continue;
        }
        fill_a(a[s], (size_t)sh[s][0]);
        fill_b(b[s], (size_t)sh[s][0] * sh[s][1]);
        ref[s] = cpu_ref(1, sh[s][0], sh[s][1], a[s], b[s]);
        if (!ref[s])
            fail = 1;
    }
    for (int round = 0; round < 10 && !fail; ++round) {
        s600_tae_mm_f16_weight_t *w[5] = { 0 };
        for (int s = 0; s < ns; ++s) {
            if (s600_tae_mm_f16_weight_prepare(sh[s][0], sh[s][1], b[s], 1,
                                               &w[s]) != 0 || !w[s]) {
                printf("  mixed prepare failed shape %d round %d\n", s,
                       round);
                fail = 1;
                break;
            }
        }
        for (int s = 0; s < ns && !fail; ++s) {
            int rc = s600_tae_mm_f16_f32out(ctx, 1, sh[s][0], sh[s][1],
                                            a[s], w[s], out[s], NULL);
            if (rc != 0) {
                printf("  mixed run failed shape %d round %d rc=%d\n", s,
                       round, rc);
                fail = 1;
                break;
            }
            double rel = rel_l2(out[s], ref[s], (size_t)sh[s][1]);
            if (rel > worst_rel)
                worst_rel = rel;
            if (rel >= 5e-4) {
                printf("  mixed shape %d round %d bad rel=%.3e\n", s, round,
                       rel);
                fail = 1;
            }
            if (round == 0)
                memcpy(first[s], out[s], (size_t)sh[s][1] * 4);
            else {
                float md = max_abs_diff(out[s], first[s], (size_t)sh[s][1]);
                if (md != 0.0f) {
                    printf("  mixed shape %d round %d maxdiff=%.3e\n", s,
                           round, md);
                    fail = 1;
                }
            }
        }
        for (int s = 0; s < ns; ++s)
            if (w[s])
                s600_tae_mm_f16_weight_free(w[s]);
    }
    printf("  %-18s shapes=5 rounds=10 worst_rel=%.2e %s\n", "mixed-rounds",
           worst_rel, fail ? "FAIL" : "OK");
    for (int s = 0; s < ns; ++s) {
        free(ref[s]);
        free(first[s]);
        free(out[s]);
        free(b[s]);
        free(a[s]);
    }
    s600_close(ctx);
    return fail;
}

static int test_batch_reuse(void)
{
    s600_ctx *ctxs[S600_MAX_CORES];
    int ncores = s600_open_multi(0, ctxs);
    if (ncores < 1)
        return 1;
    s600_tae_mm_f16_set_terms(5);
    int K = 1024, N = 1024;
    uint16_t *a = (uint16_t *)malloc((size_t)K * 2);
    uint16_t *b = (uint16_t *)malloc((size_t)K * N * 2);
    float *out = (float *)malloc((size_t)N * 4);
    float *first = (float *)malloc((size_t)N * 4);
    int fail = 0;
    fill_a(a, K);
    fill_b(b, (size_t)K * N);
    float *ref = cpu_ref(1, K, N, a, b);
    double worst_rel = 0.0;
    float worst_diff = 0.0f;
    for (int it = 0; it < 10; ++it) {
        s600_tae_mm_f16_weight_t *w = NULL;
        if (s600_tae_mm_f16_weight_prepare(K, N, b, 1, &w) != 0 || !w) {
            fail = 1;
            break;
        }
        s600_tae_mm_f16_job_t job = {
            .M = 1, .K = K, .N = N, .a_f16 = a, .w = w,
            .c_f16 = NULL, .c_f32 = out,
        };
        int rc = s600_tae_mm_f16_batch(ctxs, ncores, 1, &job, NULL);
        s600_tae_mm_f16_weight_free(w);
        if (rc != 0) {
            printf("  batch run failed cycle %d rc=%d\n", it, rc);
            fail = 1;
            break;
        }
        double rel = rel_l2(out, ref, N);
        if (rel > worst_rel)
            worst_rel = rel;
        if (rel >= 5e-4)
            fail = 1;
        if (it == 0)
            memcpy(first, out, (size_t)N * 4);
        else {
            float md = max_abs_diff(out, first, N);
            if (md > worst_diff)
                worst_diff = md;
            if (md != 0.0f)
                fail = 1;
        }
    }
    printf("  %-18s K=%4d N=%4d cycles=10 worst_rel=%.2e "
           "fixed_maxdiff=%.1e %s\n",
           "batch-reuse", K, N, worst_rel, worst_diff, fail ? "FAIL" : "OK");
    free(ref);
    free(first);
    free(out);
    free(b);
    free(a);
    for (int i = 0; i < ncores; ++i)
        s600_close(ctxs[i]);
    return fail;
}

struct thr_arg {
    s600_ctx *ctx;
    int id;
    int fail;
    double worst_rel;
};

static void *thread_fn(void *varg)
{
    struct thr_arg *t = (struct thr_arg *)varg;
    int K = 1024, N = 1024;
    s600_tae_mm_f16_set_terms(5);
    uint16_t *a = (uint16_t *)malloc((size_t)K * 2);
    uint16_t *b = (uint16_t *)malloc((size_t)K * N * 2);
    float *out = (float *)malloc((size_t)N * 4);
    if (!a || !b || !out) {
        t->fail = 1;
        free(a); free(b); free(out);
        return NULL;
    }
    for (int it = 0; it < 8; ++it) {
        fill_a(a, K);
        fill_b(b, (size_t)K * N);
        float *ref = cpu_ref(1, K, N, a, b);
        s600_tae_mm_f16_weight_t *w = NULL;
        int rc = s600_tae_mm_f16_weight_prepare(K, N, b, 1, &w);
        if (rc == 0 && w)
            rc = s600_tae_mm_f16_f32out(t->ctx, 1, K, N, a, w, out, NULL);
        if (w)
            s600_tae_mm_f16_weight_free(w);
        if (rc != 0 || !ref) {
            t->fail = 1;
            free(ref);
            break;
        }
        double rel = rel_l2(out, ref, N);
        if (rel > t->worst_rel)
            t->worst_rel = rel;
        if (!(rel < 5e-4))
            t->fail = 1;
        free(ref);
    }
    free(a); free(b); free(out);
    return NULL;
}

static int test_threads(void)
{
    s600_ctx *ctxs[S600_MAX_CORES];
    int ncores = s600_open_multi(0, ctxs);
    if (ncores < 2)
        return 0;
    if (ncores > 4)
        ncores = 4;
    pthread_t th[4];
    struct thr_arg args[4];
    int fail = 0;
    double worst = 0.0;
    for (int i = 0; i < ncores; ++i) {
        args[i].ctx = ctxs[i];
        args[i].id = i;
        args[i].fail = 0;
        args[i].worst_rel = 0.0;
        if (pthread_create(&th[i], NULL, thread_fn, &args[i]) != 0) {
            printf("  thread create failed %d\n", i);
            fail = 1;
            args[i].fail = 1;
        }
    }
    for (int i = 0; i < ncores; ++i) {
        pthread_join(th[i], NULL);
        if (args[i].fail)
            fail = 1;
        if (args[i].worst_rel > worst)
            worst = args[i].worst_rel;
    }
    printf("  %-18s threads=%d cycles/thread=8 worst_rel=%.2e %s\n",
           "threads", ncores, worst, fail ? "FAIL" : "OK");
    for (int i = 0; i < ncores; ++i)
        s600_close(ctxs[i]);
    return fail;
}

int main(void)
{
    int fail = 0;
    printf("== tae_mm_f16 repeated prepare/run/free (BPU pool) ==\n");
    fail |= test_repeat_shape("repeat-1024", 1, 1024, 1024, 30, 0);
    fail |= test_repeat_shape("repeat-1024-random", 1, 1024, 1024, 20, 1);
    fail |= test_mixed_rounds();
    fail |= test_repeat_shape("repeat-m16-1024", 16, 1024, 1024, 10, 0);
    fail |= test_batch_reuse();
    fail |= test_threads();
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
