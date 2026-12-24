/*
 * tests/test_tae_prepare_bench.c
 *
 * Simulates the torch_fl / flagos environment:
 *   - fp16 weight source buffers live in hb_bpu_mem_alloc(K*N*2, 0), i.e.
 *     non-cacheable flag-0 device memory (scalar reads from it are ~100x
 *     slower than host memory).
 *   - A and C also come from flag-0 device memory.
 *
 * Part 1 times s600_tae_mm_f16_weight_prepare() for the 8 named Qwen3 linear
 * shapes and estimates / measures the full 196 projections + lm_head total.
 * Part 2 measures mm calls (M=1 and M=16) and a 28-layer mixed sequence with
 * flag-0 A/C; run with S600_TAE_MM_MODE=copy|ext|auto to compare paths.
 *
 * Build: make bin/tests/test_tae_prepare_bench   (needs -pthread)
 * Run:   ./bin/tests/test_tae_prepare_bench [--prepare-only|--mm-only]
 */
#include "s600ops.h"
#include "s600tae.h"

#include <hb_bpu_mem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct named_shape {
    const char *name;
    int K, N;
};

/* Qwen3-0.6B: 7 projections per layer + lm_head. */
static const struct named_shape shapes[8] = {
    { "q", 1024, 2048 },
    { "k", 1024, 1024 },
    { "v", 1024, 1024 },
    { "o", 2048, 1024 },
    { "gate", 1024, 3072 },
    { "up", 1024, 3072 },
    { "down", 3072, 1024 },
    { "lm_head", 1024, 151936 },
};

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint32_t g_rng = 0x12345678u;
static uint32_t rnd(void)
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static uint16_t f2h(float f)
{
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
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

static uint64_t fnv64(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

/* ------------------------------------------------------------------ */
/* Part 1: weight_prepare from flag-0 device memory                   */
/* ------------------------------------------------------------------ */

static int run_prepare_bench(void)
{
    uint16_t *src_host[8];
    void *src_dev[8];
    double times_ms[8];
    double t0, t1;

    for (int i = 0; i < 8; ++i) {
        size_t elems = (size_t)shapes[i].K * (size_t)shapes[i].N;
        src_host[i] = (uint16_t *)malloc(elems * 2);
        if (!src_host[i]) {
            fprintf(stderr, "oom\n");
            return 1;
        }
        for (size_t j = 0; j < elems; ++j)
            src_host[i][j] =
                f2h(((float)(int)(rnd() & 0xffff) / 32768.0f - 1.0f) * 0.06f);
        src_dev[i] = alloc_flag0(elems * 2);
        if (!src_dev[i]) {
            fprintf(stderr, "flag0 alloc failed for %s\n", shapes[i].name);
            return 1;
        }
        /* host -> flag0 bulk copy (fast, ~15 GB/s) */
        memcpy(src_dev[i], src_host[i], elems * 2);
    }

    /* Warm up the worker pool and weight_prepare code (not timed). */
    {
        s600_tae_mm_f16_weight_t *w = NULL;
        int rc = s600_tae_mm_f16_weight_prepare(
            shapes[0].K, shapes[0].N, (const uint16_t *)src_dev[0], 1, &w);
        if (rc != 0) {
            fprintf(stderr, "warmup prepare failed rc=%d\n", rc);
            return 1;
        }
        s600_tae_mm_f16_weight_free(w);
    }

    printf("== weight_prepare from flag-0 device memory (b_nk=1) ==\n");
    for (int i = 0; i < 8; ++i) {
        int K = shapes[i].K, N = shapes[i].N;
        size_t elems = (size_t)K * (size_t)N;
        s600_tae_mm_f16_weight_t *w = NULL;
        t0 = now_s();
        int rc = s600_tae_mm_f16_weight_prepare(
            K, N, (const uint16_t *)src_dev[i], 1, &w);
        t1 = now_s();
        if (rc != 0) {
            fprintf(stderr, "prepare %s failed rc=%d\n", shapes[i].name, rc);
            return 1;
        }
        times_ms[i] = (t1 - t0) * 1e3;
        printf("  %-8s %4dx%-6d  %8.3f ms  %7.1f Melem/s\n", shapes[i].name,
               K, N, times_ms[i], (double)elems / (times_ms[i] * 1e3));
        s600_tae_mm_f16_weight_free(w);
    }
    double est = 28.0 *
                     (times_ms[0] + times_ms[1] + times_ms[2] + times_ms[3] +
                      times_ms[4] + times_ms[5] + times_ms[6]) +
                 times_ms[7];
    printf("  estimated full model (28 x 7 projections + lm_head): %.3f ms\n",
           est);

    /* Actual full-model prepare loop (197 handles allocate/free'd in order),
     * including BPU allocation/free overhead. */
    t0 = now_s();
    for (int layer = 0; layer < 28; ++layer) {
        for (int i = 0; i < 7; ++i) {
            s600_tae_mm_f16_weight_t *w = NULL;
            int rc = s600_tae_mm_f16_weight_prepare(
                shapes[i].K, shapes[i].N, (const uint16_t *)src_dev[i], 1, &w);
            if (rc != 0) {
                fprintf(stderr, "full prepare %s failed rc=%d\n",
                        shapes[i].name, rc);
                return 1;
            }
            s600_tae_mm_f16_weight_free(w);
        }
    }
    {
        s600_tae_mm_f16_weight_t *w = NULL;
        int rc = s600_tae_mm_f16_weight_prepare(
            shapes[7].K, shapes[7].N, (const uint16_t *)src_dev[7], 1, &w);
        if (rc != 0) {
            fprintf(stderr, "full prepare lm_head failed rc=%d\n", rc);
            return 1;
        }
        s600_tae_mm_f16_weight_free(w);
    }
    t1 = now_s();
    printf("  actual full model prepare loop (197 weights): %.3f ms\n",
           (t1 - t0) * 1e3);
    printf("  (BPU/driver init and thread-pool creation excluded by warmup; "
           "b_nk=0 verified separately by test_tae_mm_f16)\n");

    for (int i = 0; i < 8; ++i) {
        free(src_host[i]);
        free_bpu(src_dev[i]);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Part 2: mm with flag-0 A/C                                         */
/* ------------------------------------------------------------------ */

struct mm_shape_ctx {
    s600_tae_mm_f16_weight_t *w;
    uint16_t *a_host;
    void *a_dev;
    size_t a_bytes;
    int K, N;
};

static void print_cache_stats(s600_ctx *ctx, const char *tag)
{
    s600_cache_stats_t st;
    if (s600_get_cache_stats(ctx, &st) != 0)
        return;
    fprintf(stderr, "  [stats %s] hits=%llu misses=%llu builds=%llu "
                    "binding_builds=%llu rebinds=%llu evictions=%llu "
                    "nsessions=%u\n", tag,
            (unsigned long long)st.hits, (unsigned long long)st.misses,
            (unsigned long long)st.builds,
            (unsigned long long)st.binding_builds,
            (unsigned long long)st.rebinds,
            (unsigned long long)st.evictions, st.nsessions);
}

static int run_mm_bench(void)
{
    const char *mode = getenv("S600_TAE_MM_MODE");
    s600_ctx *ctx = s600_open();
    struct mm_shape_ctx s[8];
    uint16_t *src_host[8] = { 0 };
    void *src_dev[8] = { 0 };
    void *c_dev = NULL;
    uint16_t *c_host = NULL;
    uint16_t *c_read = NULL;
    size_t max_c16_bytes = (size_t)16 * 151936 * 2;
    void *c32_dev = NULL;
    float *c32_host = NULL, *c32_read = NULL;
    size_t max_c32_bytes = (size_t)16 * 151936 * 4;
    int rc_total = 0;

    if (!ctx)
        return 1;
    memset(s, 0, sizeof(s));

    for (int i = 0; i < 8; ++i) {
        int K = shapes[i].K, N = shapes[i].N;
        size_t elems = (size_t)K * (size_t)N;
        src_host[i] = (uint16_t *)malloc(elems * 2);
        src_dev[i] = alloc_flag0(elems * 2);
        if (!src_host[i] || !src_dev[i])
            return 1;
        for (size_t j = 0; j < elems; ++j)
            src_host[i][j] =
                f2h(((float)(int)(rnd() & 0xffff) / 32768.0f - 1.0f) *
                    0.06f);
        memcpy(src_dev[i], src_host[i], elems * 2);
        s[i].K = K;
        s[i].N = N;
        if (s600_tae_mm_f16_weight_prepare(
                K, N, (const uint16_t *)src_dev[i], 1, &s[i].w) != 0) {
            fprintf(stderr, "mm prepare %s failed\n", shapes[i].name);
            return 1;
        }
        s[i].a_host = (uint16_t *)malloc((size_t)16 * K * 2);
        s[i].a_dev = alloc_flag0((size_t)16 * K * 2);
        if (!s[i].a_host || !s[i].a_dev)
            return 1;
        s[i].a_bytes = (size_t)16 * K * 2;
        /* fill A with deterministic values; copy to flag0 via memcpy */
        for (int j = 0; j < 16 * K; ++j)
            s[i].a_host[j] =
                f2h(((float)(int)(rnd() & 0xffff) / 32768.0f - 1.0f) * 0.8f);
        memcpy(s[i].a_dev, s[i].a_host, s[i].a_bytes);
    }
    c_dev = alloc_flag0(max_c16_bytes);
    c_host = (uint16_t *)malloc(max_c16_bytes);
    c_read = (uint16_t *)malloc(max_c16_bytes);
    c32_dev = alloc_flag0(max_c32_bytes);
    c32_host = (float *)malloc(max_c32_bytes);
    c32_read = (float *)malloc(max_c32_bytes);
    if (!c_dev || !c_host || !c_read || !c32_dev || !c32_host || !c32_read)
        return 1;

    printf("\n== mm with flag-0 A/C (mode=%s) ==\n",
           mode ? mode : "default(ext)");

    for (int M = 1; M <= 16; M *= 16) {
        /* correctness: flag-0 A/C vs host A/C must be bit-identical */
        int all_ok = 1;
        int all_ok32 = 1;
        for (int i = 0; i < 8; ++i) {
            size_t out_bytes = (size_t)M * s[i].N * 2;
            uint64_t h_dev, h_host;
            memset(c_host, 0x00, out_bytes);
            memset(c_read, 0x00, out_bytes);
            memcpy(c_dev, c_host, out_bytes);
            if (s600_tae_mm_f16(ctx, M, s[i].K, s[i].N, s[i].a_host,
                                s[i].w, c_host, NULL) != 0)
                all_ok = 0;
            if (s600_tae_mm_f16(ctx, M, s[i].K, s[i].N,
                                (const uint16_t *)s[i].a_dev, s[i].w,
                                (uint16_t *)c_dev, NULL) != 0)
                all_ok = 0;
            memcpy(c_read, c_dev, out_bytes);
            h_dev = fnv64(c_read, out_bytes);
            h_host = fnv64(c_host, out_bytes);
            if (h_dev != h_host || memcmp(c_read, c_host, out_bytes) != 0) {
                all_ok = 0;
                fprintf(stderr, "  mismatch M=%d shape=%s\n", M,
                        shapes[i].name);
            }
            /* also check the f32-output entry point with flag-0 A/C */
            size_t out32_bytes = (size_t)M * s[i].N * 4;
            memset(c32_host, 0x00, out32_bytes);
            memset(c32_read, 0x00, out32_bytes);
            memcpy(c32_dev, c32_host, out32_bytes);
            if (s600_tae_mm_f16_f32out(ctx, M, s[i].K, s[i].N,
                                       s[i].a_host, s[i].w, c32_host,
                                       NULL) != 0)
                all_ok32 = 0;
            if (s600_tae_mm_f16_f32out(
                    ctx, M, s[i].K, s[i].N,
                    (const uint16_t *)s[i].a_dev, s[i].w, (float *)c32_dev,
                    NULL) != 0)
                all_ok32 = 0;
            memcpy(c32_read, c32_dev, out32_bytes);
            if (memcmp(c32_read, c32_host, out32_bytes) != 0)
                all_ok32 = 0;
        }
        printf("  M=%2d flag-0 A/C == host A/C bit-identical: f16=%s f32=%s\n",
               M, all_ok ? "yes" : "NO", all_ok32 ? "yes" : "NO");

        printf("  per-shape (A/C flag-0, f16 output):\n");
        for (int i = 0; i < 8; ++i) {
            int K = s[i].K, N = s[i].N;
            int iters = (N == 151936) ? (M == 16 ? 3 : 5) : 20;
            double sum_wall = 0.0, sum_dev = 0.0;
            for (int it = 0; it < iters; ++it) {
                double t;
                double t0 = now_s();
                int rc = s600_tae_mm_f16(ctx, M, K, N,
                                         (const uint16_t *)s[i].a_dev,
                                         s[i].w, (uint16_t *)c_dev, &t);
                double t1 = now_s();
                if (rc != 0)
                    return 1;
                sum_wall += (t1 - t0) * 1e3;
                sum_dev += t / 1e3;
            }
            printf("    %-8s wall %8.3f ms  dev %8.3f ms  (iters=%d)\n",
                   shapes[i].name, sum_wall / iters, sum_dev / iters, iters);
        }
        print_cache_stats(ctx, "before-seq");

        /* mixed 28-layer sequence + lm_head once (warm sessions) */
        {
            int reps = (M == 16) ? 3 : 3;
            double sum_wall = 0.0, sum_dev = 0.0;
            for (int r = 0; r < reps; ++r) {
                double dev_sum = 0.0;
                double t0 = now_s();
                for (int layer = 0; layer < 28; ++layer) {
                    for (int i = 0; i < 7; ++i) {
                        double t;
                        int rc = s600_tae_mm_f16(
                            ctx, M, s[i].K, s[i].N,
                            (const uint16_t *)s[i].a_dev, s[i].w,
                            (uint16_t *)c_dev, &t);
                        if (rc != 0)
                            return 1;
                        dev_sum += t;
                    }
                }
                {
                    double t;
                    int rc = s600_tae_mm_f16(
                        ctx, M, s[7].K, s[7].N,
                        (const uint16_t *)s[7].a_dev, s[7].w,
                        (uint16_t *)c_dev, &t);
                    if (rc != 0)
                        return 1;
                    dev_sum += t;
                }
                double t1 = now_s();
                sum_wall += (t1 - t0) * 1e3;
                sum_dev += dev_sum / 1e3;
            }
            print_cache_stats(ctx, "after-seq");
            printf("  per-token (28 layers + lm_head): wall %.3f ms  dev %.3f ms\n",
                   sum_wall / reps, sum_dev / reps);
        }
    }

    for (int i = 0; i < 8; ++i) {
        s600_tae_mm_f16_weight_free(s[i].w);
        free(s[i].a_host);
        free_bpu(s[i].a_dev);
        free(src_host[i]);
        free_bpu(src_dev[i]);
    }
    free_bpu(c_dev);
    free(c_host);
    free(c_read);
    free_bpu(c32_dev);
    free(c32_host);
    free(c32_read);
    s600_close(ctx);
    return rc_total;
}

int main(int argc, char **argv)
{
    int do_prepare = 1, do_mm = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--prepare-only") == 0)
            do_mm = 0;
        else if (strcmp(argv[i], "--mm-only") == 0)
            do_prepare = 0;
    }
    if (do_prepare && run_prepare_bench() != 0)
        return 1;
    if (do_mm && run_mm_bench() != 0)
        return 1;
    return 0;
}
