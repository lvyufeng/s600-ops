/* tests/test_runtime_multi.c -- multi-core runtime checks.
 *
 * Verifies:
 *   1. s600_open_multi()/s600_open_on_core() bind one ctx to each BPU core and
 *      every hb_bpu_mem_alloc() buffer has a non-zero device IOVA on all cores.
 *   2. A VPU kernel produces the right answer on every core (both ext and copy
 *      paths), exercising per-core DEV/HOST/IMGDEV/IMGHOST blob patches.
 *   3. Independent core-bound streams/threads run in parallel (wall time stays
 *      ~1x instead of ~Nx for the same per-thread work).
 *
 * Build: make bin/tests/test_runtime_multi
 * Run:   ./bin/tests/test_runtime_multi
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <hb_bpu_mem.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_failures;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "CHECK failed %s:%d: ", __FILE__, __LINE__);     \
            fprintf(stderr, __VA_ARGS__);                                    \
            fprintf(stderr, "\n");                                           \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int fill_mul_bufs(void *a, void *b, void *o, size_t bytes,
                         float av, float bv)
{
    memset(a, 0, bytes);
    memset(b, 0, bytes);
    memset(o, 0, bytes);
    float *fa = a, *fb = b;
    for (size_t i = 0; i < bytes / sizeof(float); ++i) {
        fa[i] = av;
        fb[i] = bv;
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, bytes, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, bytes, BPU_MEM_CLEAN);
    return 1;
}

static void test_open_and_correctness(s600_ctx **ctxs, int nc)
{
    const s600_kernel_t *k = &s600_kernel_vpu_mul;
    const uint64_t bpu_flag = 0; /* per-core IOVA test: non-shared memory */

    printf("== correctness on %d core(s) ==\n", nc);
    for (int i = 0; i < nc; ++i) {
        void *b[3];
        for (int j = 0; j < 3; ++j) {
            b[j] = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, bpu_flag);
            CHECK(b[j] != NULL, "core %d buffer %d alloc failed", i, j);
        }
        if (!b[0] || !b[1] || !b[2])
            continue;
        float av = 2.0f + (float)i, bv = 3.0f;
        CHECK(fill_mul_bufs(b[0], b[1], b[2], 4096, av, bv),
              "core %d fill/flush failed", i);
        for (int c = 0; c < nc; ++c) {
            uint64_t dev = hb_bpu_mem_device_iova(
                (bpu_addr_t)(uintptr_t)b[0], (uint32_t)c);
            uint64_t host = hb_bpu_mem_host_iova(
                (bpu_addr_t)(uintptr_t)b[0], (uint32_t)c);
            CHECK(dev != 0, "core %d buffer device iova %d is 0", i, c);
            CHECK(host != 0, "core %d buffer host iova %d is 0", i, c);
            if (i == c)
                printf("  core%d: dev_iova=0x%llx host_iova=0x%llx\n", c,
                       (unsigned long long)dev, (unsigned long long)host);
        }

        int rc = s600_run_ext_ex(ctxs[i], k, b, 3, 0, 1ull << 2, NULL);
        CHECK(rc == 0, "core %d ext run failed rc=%d", i, rc);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b[2], 4096,
                               BPU_MEM_INVALIDATE);
        float out = ((float *)b[2])[0];
        CHECK(out > av * bv - 1e-4f && out < av * bv + 1e-4f,
              "core %d ext wrong: got %.4f expected %.4f", i, out, av * bv);
        printf("  core%d ext mul: out=%.2f (expect %.2f)\n", i, out, av * bv);

        /* COPY path: runtime allocates data buffers and patches per core. */
        float in0[1024], in1[1024], out_host[1024];
        for (int t = 0; t < 1024; ++t) {
            in0[t] = av;
            in1[t] = bv;
        }
        const void *ins[2] = { in0, in1 };
        memset(out_host, 0, sizeof(out_host));
        rc = s600_run(ctxs[i], k, ins, 2, out_host, sizeof(out_host), NULL);
        CHECK(rc == 0, "core %d copy run failed rc=%d", i, rc);
        CHECK(out_host[0] > av * bv - 1e-4f && out_host[0] < av * bv + 1e-4f,
              "core %d copy wrong: got %.4f expected %.4f", i, out_host[0],
              av * bv);
        for (int j = 0; j < 3; ++j)
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b[j]);
    }
}

#define NSETS 8
#define ROUNDS 12

typedef struct {
    int core;
    int rounds;
    double ms;
} worker_arg_t;

static s600_kernel_t g_big_k;
static size_t g_bs;
static s600_ctx *g_ctxs[S600_MAX_CORES];
static s600_stream *g_streams[S600_MAX_CORES];
static void *g_bufs[S600_MAX_CORES][NSETS][3];

static void *parallel_worker(void *arg)
{
    worker_arg_t *wa = arg;
    double t0 = now_ms();
    for (int r = 0; r < wa->rounds; ++r) {
        for (int s = 0; s < NSETS; ++s) {
            if (s600_run_ext_async(g_streams[wa->core], &g_big_k,
                                   g_bufs[wa->core][s], 3, 0,
                                   1ull << 2) != 0) {
                wa->ms = -1.0;
                return NULL;
            }
        }
        if (s600_stream_sync(g_streams[wa->core]) != 0) {
            wa->ms = -1.0;
            return NULL;
        }
    }
    wa->ms = now_ms() - t0;
    return NULL;
}

static void test_parallel(s600_ctx **ctxs, int nc)
{
    const int n = 16384;
    const char *ops[4] = { "mul", "mul", "mul", "mul" };
    uint8_t *img = calloc(1, S600_VPU_IMAGE_LEN);
    CHECK(img != NULL, "image alloc failed");
    if (!img)
        return;
    if (s600_vpu_binary_make_n(ops, n, &g_big_k, img) != 0) {
        CHECK(0, "s600_vpu_binary_make_n(%d) failed", n);
        free(img);
        return;
    }
    g_bs = s600_vpu_buffer_size("binary", n);
    printf("== parallel: VPU mul n=%d, %d sets/core, %d rounds, %d cores ==\n",
           n, NSETS, ROUNDS, nc);

    for (int i = 0; i < nc; ++i) {
        g_ctxs[i] = ctxs[i];
        g_streams[i] = s600_stream_create(ctxs[i]);
        CHECK(g_streams[i] != NULL, "core %d stream create failed", i);
        for (int s = 0; s < NSETS; ++s) {
            for (int j = 0; j < 3; ++j) {
                g_bufs[i][s][j] =
                    (void *)(uintptr_t)hb_bpu_mem_alloc(g_bs, 0);
                CHECK(g_bufs[i][s][j] != NULL,
                      "core %d set %d buf %d alloc failed", i, s, j);
            }
            if (g_bufs[i][s][0] && g_bufs[i][s][1] && g_bufs[i][s][2]) {
                float av = (float)(i + 2);
                CHECK(fill_mul_bufs(g_bufs[i][s][0], g_bufs[i][s][1],
                                    g_bufs[i][s][2], g_bs, av, 3.0f),
                      "core %d fill failed", i);
            }
        }
        if (g_streams[i] && g_bufs[i][0][0] && g_bufs[i][0][1] &&
            g_bufs[i][0][2]) {
            int rc = s600_run_ext_async(g_streams[i], &g_big_k,
                                        g_bufs[i][0], 3, 0, 1ull << 2);
            CHECK(rc == 0, "core %d warmup enqueue failed rc=%d", i, rc);
            rc = s600_stream_sync(g_streams[i]);
            CHECK(rc == 0, "core %d warmup sync failed rc=%d", i, rc);
        }
    }

    /* Single-thread baseline on core 0 (one thread, same per-thread work). */
    worker_arg_t one = { .core = 0, .rounds = ROUNDS, .ms = 0 };
    parallel_worker(&one);
    CHECK(one.ms > 0, "single-thread worker failed");

    /* One thread per core, all cores running concurrently. */
    pthread_t th[S600_MAX_CORES];
    worker_arg_t wa[S600_MAX_CORES];
    int nthr = 0;
    double t0 = now_ms();
    for (int i = 0; i < nc; ++i) {
        if (!g_streams[i])
            continue;
        wa[i].core = i;
        wa[i].rounds = ROUNDS;
        wa[i].ms = 0;
        if (pthread_create(&th[i], NULL, parallel_worker, &wa[i]) == 0)
            nthr++;
        else
            wa[i].ms = -1.0;
    }
    for (int i = 0; i < nthr; ++i)
        pthread_join(th[i], NULL);
    double wall_multi = now_ms() - t0;

    double max_worker = 0;
    int failed = 0;
    for (int i = 0; i < nthr; ++i) {
        if (wa[i].ms < 0)
            failed = 1;
        if (wa[i].ms > max_worker)
            max_worker = wa[i].ms;
    }
    printf("  single-thread work=%.2f ms; %d-thread wall=%.2f ms (workers max %.2f ms)\n",
           one.ms, nthr, wall_multi, max_worker);
    CHECK(!failed, "a parallel worker failed");
    if (nthr >= 2 && one.ms > 0 && wall_multi > 0) {
        double speedup = one.ms * (double)nthr / wall_multi;
        printf("  parallel speedup = %.2fx for %d cores (single-thread enqueue baseline)\n",
               speedup, nthr);
        CHECK(speedup > 1.5, "multi-core speedup too low: %.2fx", speedup);
    }

    for (int i = 0; i < nc; ++i) {
        if (g_bufs[i][0][2]) {
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_bufs[i][0][2],
                                   g_bs, BPU_MEM_INVALIDATE);
            float out = ((float *)g_bufs[i][0][2])[0];
            float exp = (float)(i + 2) * 3.0f;
            CHECK(out > exp - 1e-3f && out < exp + 1e-3f,
                  "core %d parallel output %.2f expected %.2f", i, out, exp);
        }
        if (g_streams[i]) {
            s600_stream_destroy(g_streams[i]);
            g_streams[i] = NULL;
        }
        for (int s = 0; s < NSETS; ++s) {
            for (int j = 0; j < 3; ++j) {
                if (g_bufs[i][s][j])
                    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_bufs[i][s][j]);
                g_bufs[i][s][j] = NULL;
            }
        }
    }
    free(img);
}

#define QS_N 112
#define QS_BYTES (3u * 4096u)
typedef struct {
    int core;
    uint8_t *arena;
    s600_stream *st;
    int fail;
} qs_arg_t;

static qs_arg_t g_qs[S600_MAX_CORES];
static uint8_t *g_qs_arena[S600_MAX_CORES];

static void *qs_worker(void *arg)
{
    qs_arg_t *a = arg;
    int bad = 0;
    double t0 = now_ms();
    for (int i = 0; i < QS_N; ++i) {
        uint8_t *base = a->arena + (size_t)i * QS_BYTES;
        void *bufs[3] = { base, base + 4096, base + 8192 };
        if (s600_run_ext_async(a->st, &s600_kernel_vpu_mul, bufs, 3, 0, 0) != 0)
            bad++;
    }
    if (s600_stream_sync(a->st) != 0)
        bad++;
    double ms = now_ms() - t0;
    for (int i = 0; i < QS_N; ++i) {
        uint8_t *base = a->arena + (size_t)i * QS_BYTES;
        float exp = (2.0f + (float)(i % 5)) * 3.0f;
        float got = ((float *)(base + 8192))[0];
        if (!(got > exp - 1e-4f && got < exp + 1e-4f))
            bad++;
    }
    printf("  core%d: %d async tasks, enqueue+sync %.2f ms, bad=%d\n",
           a->core, QS_N, ms, bad);
    a->fail = bad;
    return NULL;
}

static void test_queue_stress(s600_ctx **ctxs, int nc)
{
    printf("== queue stress: %d prewarmed async tasks per core (%d cores) ==\n",
           QS_N, nc);
    for (int i = 0; i < nc; ++i) {
        g_qs_arena[i] = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc(
            (uint64_t)QS_N * QS_BYTES, 0);
        CHECK(g_qs_arena[i] != NULL, "core %d queue arena alloc", i);
        if (!g_qs_arena[i])
            continue;
        memset(g_qs_arena[i], 0, (size_t)QS_N * QS_BYTES);
        for (int s = 0; s < QS_N; ++s) {
            uint8_t *base = g_qs_arena[i] + (size_t)s * QS_BYTES;
            float *a = (float *)base;
            float *b = (float *)(base + 4096);
            for (int t = 0; t < 1024; ++t) {
                a[t] = 2.0f + (float)(s % 5);
                b[t] = 3.0f;
            }
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, 4096,
                                   BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, 4096,
                                   BPU_MEM_CLEAN);
        }
        g_qs[i].core = i;
        g_qs[i].arena = g_qs_arena[i];
        g_qs[i].st = s600_stream_create(ctxs[i]);
        g_qs[i].fail = 0;
        CHECK(g_qs[i].st != NULL, "core %d queue stream", i);
        for (int s = 0; s < QS_N && g_qs[i].st; ++s) {
            uint8_t *base = g_qs_arena[i] + (size_t)s * QS_BYTES;
            void *bufs[3] = { base, base + 4096, base + 8192 };
            int rc = s600_run_ext_ex(ctxs[i], &s600_kernel_vpu_mul, bufs, 3,
                                     0, 0, NULL);
            CHECK(rc == 0, "core %d queue warmup %d failed", i, s);
        }
    }
    pthread_t th[S600_MAX_CORES];
    int created[S600_MAX_CORES] = { 0 };
    for (int i = 0; i < nc; ++i) {
        if (!g_qs[i].st)
            continue;
        if (pthread_create(&th[i], NULL, qs_worker, &g_qs[i]) == 0)
            created[i] = 1;
        else
            g_qs[i].fail = 1;
    }
    for (int i = 0; i < nc; ++i) {
        if (created[i])
            pthread_join(th[i], NULL);
        if (g_qs[i].st) {
            CHECK(g_qs[i].fail == 0, "core %d queue stress fail=%d", i,
                  g_qs[i].fail);
            s600_stream_destroy(g_qs[i].st);
        }
        if (g_qs_arena[i]) {
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_qs_arena[i]);
            g_qs_arena[i] = NULL;
        }
    }
}

int main(void)
{
    s600_ctx *ctxs[S600_MAX_CORES] = { 0 };
    printf("S600_MAX_CORES=%d\n", S600_MAX_CORES);

    CHECK(s600_open_multi(0, NULL) == -1, "open_multi(NULL) should fail");
    CHECK(s600_open_on_core((uint32_t)S600_MAX_CORES) == NULL,
          "open_on_core(out of range) should fail");
    CHECK(s600_ctx_core(NULL) == UINT32_MAX, "ctx_core(NULL) should be invalid");

    int nc = s600_open_multi(0, ctxs);
    printf("s600_open_multi(0) -> %d\n", nc);
    CHECK(nc >= 1 && nc <= S600_MAX_CORES, "unexpected core count %d", nc);
    if (nc < 1)
        return 1;

    for (int i = 0; i < nc; ++i) {
        CHECK(ctxs[i] != NULL, "ctx[%d] is NULL", i);
        CHECK(ctxs[i] && s600_ctx_core(ctxs[i]) == (uint32_t)i,
              "ctx[%d] core mismatch: %u", i,
              ctxs[i] ? s600_ctx_core(ctxs[i]) : 999u);
    }

    /* Default s600_open() stays bound to core 0 (legacy behaviour). */
    s600_ctx *legacy = s600_open();
    CHECK(legacy != NULL, "s600_open failed");
    CHECK(legacy && s600_ctx_core(legacy) == 0, "s600_open not bound to core 0");
    if (legacy)
        s600_close(legacy);

    test_open_and_correctness(ctxs, nc);
    if (nc >= 2)
        test_parallel(ctxs, nc);
    test_queue_stress(ctxs, nc);

    for (int i = 0; i < nc; ++i)
        s600_close(ctxs[i]);

    if (g_failures) {
        printf("MULTI TEST FAIL (%d failure(s))\n", g_failures);
        return 1;
    }
    printf("MULTI TEST PASS\n");
    return 0;
}
