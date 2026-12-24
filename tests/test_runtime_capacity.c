/* tests/test_runtime_capacity.c
 *
 * Board-side capacity / eviction tests for the runtime session+binding caches:
 *   a) one kernel x 200 distinct pointer sets: all bindings stay cached,
 *      rebinds == 0, ntasks == 200, second pass is all hits.
 *   b) 1 kernel x 1500 distinct pointer sets (> S600_MAX_BINDINGS and
 *      S600_MAX_TASKS) and 2 kernels x 600 sets (> S600_MAX_TASKS):
 *      numerically correct on every call, ntasks <= S600_MAX_TASKS, no task
 *      leak, reset returns ntasks to 0.
 *   c) Qwen3-like simulation: 6 kernels each for M=1 and M=16 with
 *      56/56/28/28/28/1 weight handles x 3 hi/lo pointer sets (591 per group,
 *      1182 total), alternated; all outputs numerically verified while the
 *      task budget forces cross-session eviction.
 *   d) 100 distinct kernel sessions (> old S600_MAX_SESSIONS=64): no session
 *      eviction / rebuild (evictions == 0), second pass all session hits.
 *
 * Build: make bin/tests/test_runtime_capacity
 * Run:   ./bin/tests/test_runtime_capacity
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <hb_bpu.h>
#include <hb_bpu_mem.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ++g_fail;                                                          \
            printf("FAIL: ");                                                  \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
        }                                                                      \
    } while (0)

static void *bpu_alloc(uint64_t bytes, const char *who)
{
    bpu_addr_t a = hb_bpu_mem_alloc(bytes, BPU_CACHEABLE);
    if (!a)
        printf("FAIL: hb_bpu_mem_alloc(%llu) failed for %s\n",
               (unsigned long long)bytes, who);
    return (void *)(uintptr_t)a;
}

static void bpu_free(void *p)
{
    if (p)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)p);
}

/* Carve many distinct, valid BPU pointers out of one allocation.  Interior
 * pointers work with hb_bpu_mem_*_iova / cache flush / s600_run_ext, and this
 * avoids hitting the board's ~1024 open-fd limit with thousands of separate
 * hb_bpu_mem_alloc handles. */
typedef struct {
    uint8_t *base;
    size_t size;
    size_t used;
} bpu_arena_t;

static int arena_init(bpu_arena_t *a, size_t bytes, const char *who)
{
    memset(a, 0, sizeof(*a));
    a->base = (uint8_t *)bpu_alloc((uint64_t)bytes, who);
    if (!a->base)
        return -1;
    a->size = bytes;
    return 0;
}

static void *arena_alloc(bpu_arena_t *a, size_t bytes, size_t align)
{
    if (!a || !a->base)
        return NULL;
    size_t off = (a->used + align - 1u) & ~(align - 1u);
    if (off + bytes > a->size) {
        printf("FAIL: arena out of memory (%zu + %zu > %zu)\n", off, bytes,
               a->size);
        ++g_fail;
        return NULL;
    }
    a->used = off + bytes;
    return a->base + off;
}

static void arena_free(bpu_arena_t *a)
{
    if (a && a->base)
        bpu_free(a->base);
    if (a)
        memset(a, 0, sizeof(*a));
}

static void fill_f32(void *p, size_t bytes, float v)
{
    float *f = (float *)p;
    size_t n = bytes / sizeof(float);
    for (size_t i = 0; i < n; ++i)
        f[i] = v;
}

static int check_f32_const(const void *p, size_t bytes, float expected,
                           float tol, const char *what)
{
    const float *f = (const float *)p;
    size_t n = bytes / sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        float d = f[i] - expected;
        if (d < 0)
            d = -d;
        if (d > tol) {
            printf("FAIL: %s: elem %zu got %g expected %g (tol %g)\n",
                   what, i, (double)f[i], (double)expected, (double)tol);
            ++g_fail;
            return -1;
        }
    }
    return 0;
}

static float ref_op(int op, float x, float y)
{
    switch (op) {
    case 0: return x + y;
    case 1: return x - y;
    case 2: return x * y;
    case 3: return x > y ? x : y;
    default: return x < y ? x : y;
    }
}

/* Find the two IN indices (sorted ascending) and first OUT index. */
static int kernel_io(const s600_kernel_t *k, int in[2], int *out, int *nbuf)
{
    int nin = 0, outi = -1, maxidx = 0;
    for (size_t i = 0; i < k->nbufs; ++i) {
        const s600_buf_desc_t *d = &k->bufs[i];
        if ((int)d->idx + 1 > maxidx)
            maxidx = (int)d->idx + 1;
        if (d->usage == S600_USAGE_IN) {
            if (nin < 2)
                in[nin] = (int)d->idx;
            ++nin;
        } else if (d->usage == S600_USAGE_OUT && outi < 0) {
            outi = (int)d->idx;
        }
    }
    if (nin != 2 || outi < 0)
        return -1;
    if (in[0] > in[1]) {
        int t = in[0];
        in[0] = in[1];
        in[1] = t;
    }
    *out = outi;
    *nbuf = maxidx;
    return 0;
}

static void print_stats(const s600_ctx *ctx, const char *tag)
{
    s600_cache_stats_t st;
    if (s600_get_cache_stats((s600_ctx *)ctx, &st) != 0)
        return;
    printf("  [stats %-16s] hits=%llu misses=%llu builds=%llu "
           "binding_builds=%llu rebinds=%llu task_evictions=%llu "
           "evictions=%llu nsessions=%u ntasks=%llu\n",
           tag, (unsigned long long)st.hits, (unsigned long long)st.misses,
           (unsigned long long)st.builds,
           (unsigned long long)st.binding_builds,
           (unsigned long long)st.rebinds,
           (unsigned long long)st.task_evictions,
           (unsigned long long)st.evictions, st.nsessions,
           (unsigned long long)st.ntasks);
}

/* ================================================================== */
/* a) one kernel, 200 pointer sets: all cached, rebinds == 0          */
/* ================================================================== */
static void test_a_200_sets(void)
{
    printf("\n== a) single kernel x 200 pointer sets ==\n");
#if S600_MAX_BINDINGS < 200 || S600_MAX_TASKS < 200
    printf("  skipped (needs S600_MAX_BINDINGS>=200 and S600_MAX_TASKS>=200)\n");
    return;
#else
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "s600_open failed");
    if (!ctx)
        return;

    const s600_kernel_t *k = &s600_kernel_vpu_mul;
    int in[2], out, nbuf;
    CHECK(kernel_io(k, in, &out, &nbuf) == 0, "kernel_io failed");
    const size_t out_bytes = 4096;
    const int nsets = 200;
    bpu_arena_t arena;
    CHECK(arena_init(&arena, (size_t)(nsets + 2) * 4096u, "a-arena") == 0,
          "arena init failed");
    void *A[200];
    for (int i = 0; i < nsets; ++i) {
        A[i] = arena_alloc(&arena, 4096, 4096);
        CHECK(A[i] != NULL, "A alloc %d failed", i);
        if (A[i])
            fill_f32(A[i], 4096, 1.0f + 0.125f * (float)i);
    }
    void *B = arena_alloc(&arena, 4096, 4096);
    void *O = arena_alloc(&arena, 4096, 4096);
    CHECK(B && O, "B/O alloc failed");
    if (B)
        fill_f32(B, 4096, 2.0f);

    s600_cache_stats_t st0, st1, st2;
    CHECK(s600_get_cache_stats(ctx, &st0) == 0, "stats failed");

    for (int i = 0; i < nsets; ++i) {
        void *bufs[8] = { 0 };
        bufs[in[0]] = A[i];
        bufs[in[1]] = B;
        bufs[out] = O;
        CHECK(s600_run_ext(ctx, k, bufs, (size_t)nbuf, NULL) == 0,
              "set %d run failed", i);
        CHECK(check_f32_const(O, out_bytes, (1.0f + 0.125f * (float)i) * 2.0f,
                              1e-5f, "a pass1") == 0,
              "set %d wrong", i);
    }
    CHECK(s600_get_cache_stats(ctx, &st1) == 0, "stats failed");
    print_stats(ctx, "after-200");
    CHECK(st1.binding_builds == (uint64_t)nsets,
          "expected %d binding builds, got %llu", nsets,
          (unsigned long long)st1.binding_builds);
    CHECK(st1.rebinds == 0, "expected 0 rebinds, got %llu",
          (unsigned long long)st1.rebinds);
    CHECK(st1.task_evictions == 0, "expected 0 task evictions, got %llu",
          (unsigned long long)st1.task_evictions);
    CHECK(st1.ntasks == (uint64_t)nsets, "expected ntasks=%d, got %llu",
          nsets, (unsigned long long)st1.ntasks);
    CHECK(st1.nsessions == 1, "expected 1 session, got %u", st1.nsessions);

    /* Second pass in reverse order must be all hits, no builds/rebinds. */
    for (int i = nsets - 1; i >= 0; --i) {
        void *bufs[8] = { 0 };
        bufs[in[0]] = A[i];
        bufs[in[1]] = B;
        bufs[out] = O;
        CHECK(s600_run_ext(ctx, k, bufs, (size_t)nbuf, NULL) == 0,
              "set %d rerun failed", i);
        CHECK(check_f32_const(O, out_bytes, (1.0f + 0.125f * (float)i) * 2.0f,
                              1e-5f, "a pass2") == 0,
              "set %d rerun wrong", i);
    }
    CHECK(s600_get_cache_stats(ctx, &st2) == 0, "stats failed");
    print_stats(ctx, "after-rerun-200");
    CHECK(st2.binding_builds == st1.binding_builds,
          "rerun built bindings: %llu -> %llu",
          (unsigned long long)st1.binding_builds,
          (unsigned long long)st2.binding_builds);
    CHECK(st2.rebinds == st1.rebinds, "rerun rebound");
    CHECK(st2.task_evictions == st1.task_evictions, "rerun evicted tasks");
    CHECK(st2.ntasks == st1.ntasks, "rerun changed ntasks");
    CHECK(st2.hits - st1.hits == (uint64_t)nsets,
          "expected %d session hits on rerun, got %llu", nsets,
          (unsigned long long)(st2.hits - st1.hits));

    s600_reset(ctx);
    CHECK(s600_get_cache_stats(ctx, &st2) == 0, "stats failed");
    CHECK(st2.ntasks == 0 && st2.nsessions == 0,
          "reset leaked: ntasks=%llu nsessions=%u",
          (unsigned long long)st2.ntasks, st2.nsessions);
    print_stats(ctx, "after-reset");
    s600_close(ctx);
    arena_free(&arena);
#endif
}

/* ================================================================== */
/* b) over-capacity pointer-set loops                                 */
/* ================================================================== */
static void test_b_single_1500(void)
{
    printf("\n== b1) single kernel x 1500 pointer sets ==\n");
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "s600_open failed");
    if (!ctx)
        return;

    const s600_kernel_t *k = &s600_kernel_vpu_mul;
    int in[2], out, nbuf;
    CHECK(kernel_io(k, in, &out, &nbuf) == 0, "kernel_io failed");
    const int nsets = 1500;
    bpu_arena_t arena;
    int alloc_fail = 0;
    if (arena_init(&arena, (size_t)(nsets + 2) * 4096u, "b1-arena") != 0)
        alloc_fail = 1;
    void **A = calloc((size_t)nsets, sizeof(*A));
    CHECK(A != NULL, "A array alloc failed");
    for (int i = 0; i < nsets && !alloc_fail; ++i) {
        A[i] = arena_alloc(&arena, 4096, 4096);
        if (!A[i]) {
            alloc_fail = 1;
            break;
        }
        fill_f32(A[i], 4096, 0.125f + 0.0625f * (float)(i % 97));
    }
    void *B = alloc_fail ? NULL : arena_alloc(&arena, 4096, 4096);
    void *O = alloc_fail ? NULL : arena_alloc(&arena, 4096, 4096);
    CHECK(B && O, "B/O alloc failed");
    if (B)
        fill_f32(B, 4096, 2.0f);

    int expected_initial = nsets;
    if (expected_initial > S600_MAX_BINDINGS)
        expected_initial = S600_MAX_BINDINGS;
    if (expected_initial > S600_MAX_TASKS)
        expected_initial = S600_MAX_TASKS;

    if (!alloc_fail && A && B && O) {
        for (int i = 0; i < nsets; ++i) {
            void *bufs[8] = { 0 };
            bufs[in[0]] = A[i];
            bufs[in[1]] = B;
            bufs[out] = O;
            CHECK(s600_run_ext(ctx, k, bufs, (size_t)nbuf, NULL) == 0,
                  "b1 set %d failed", i);
            CHECK(check_f32_const(O, 4096,
                                  (0.125f + 0.0625f * (float)(i % 97)) * 2.0f,
                                  1e-5f, "b1") == 0,
                  "b1 set %d wrong", i);
            if ((i & 127) == 127) {
                s600_cache_stats_t s;
                s600_get_cache_stats(ctx, &s);
                CHECK(s.ntasks <= (uint64_t)S600_MAX_TASKS,
                      "b1 ntasks %llu > %d at set %d",
                      (unsigned long long)s.ntasks, S600_MAX_TASKS, i);
            }
        }
        s600_cache_stats_t st;
        s600_get_cache_stats(ctx, &st);
        print_stats(ctx, "after-1500");
        CHECK(st.ntasks <= (uint64_t)S600_MAX_TASKS,
              "b1 ntasks %llu > %d", (unsigned long long)st.ntasks,
              S600_MAX_TASKS);
        CHECK(st.ntasks == (uint64_t)expected_initial,
              "b1 expected ntasks=%d, got %llu", expected_initial,
              (unsigned long long)st.ntasks);
        CHECK(st.rebinds == (uint64_t)(nsets - expected_initial),
              "b1 expected rebinds=%d, got %llu",
              nsets - expected_initial, (unsigned long long)st.rebinds);
        CHECK(st.binding_builds == (uint64_t)expected_initial,
              "b1 expected builds=%d, got %llu", expected_initial,
              (unsigned long long)st.binding_builds);
        s600_reset(ctx);
        s600_get_cache_stats(ctx, &st);
        CHECK(st.ntasks == 0, "b1 reset leaked ntasks=%llu",
              (unsigned long long)st.ntasks);
    }
    s600_close(ctx);
    free(A);
    arena_free(&arena);
}

static void test_b_two_kernels_1200(void)
{
    printf("\n== b2) two kernels x 600 pointer sets (global task budget) ==\n");
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "s600_open failed");
    if (!ctx)
        return;

    const s600_kernel_t *k1 = &s600_kernel_vpu_mul;
    const s600_kernel_t *k2 = &s600_kernel_vpu_add;
    int in1[2], out1, nb1, in2[2], out2, nb2;
    CHECK(kernel_io(k1, in1, &out1, &nb1) == 0, "kernel_io1 failed");
    CHECK(kernel_io(k2, in2, &out2, &nb2) == 0, "kernel_io2 failed");
    const int nsets = 600;
    bpu_arena_t arena;
    int alloc_fail = 0;
    if (arena_init(&arena, (size_t)(nsets + 3) * 4096u, "b2-arena") != 0)
        alloc_fail = 1;
    void **A = calloc((size_t)nsets, sizeof(*A));
    for (int i = 0; i < nsets && !alloc_fail; ++i) {
        A[i] = arena_alloc(&arena, 4096, 4096);
        if (!A[i]) {
            alloc_fail = 1;
            break;
        }
        fill_f32(A[i], 4096, 0.125f + 0.0625f * (float)(i % 89));
    }
    void *B1 = alloc_fail ? NULL : arena_alloc(&arena, 4096, 4096);
    void *B2 = alloc_fail ? NULL : arena_alloc(&arena, 4096, 4096);
    void *O = alloc_fail ? NULL : arena_alloc(&arena, 4096, 4096);
    CHECK(B1 && B2 && O, "alloc failed");
    if (B1)
        fill_f32(B1, 4096, 2.0f);
    if (B2)
        fill_f32(B2, 4096, 3.0f);

    if (!alloc_fail) {
        for (int pass = 0; pass < 2; ++pass) {
            const s600_kernel_t *k = pass == 0 ? k1 : k2;
            int *in = pass == 0 ? in1 : in2;
            int out = pass == 0 ? out1 : out2;
            int nbuf = pass == 0 ? nb1 : nb2;
            for (int i = 0; i < nsets; ++i) {
                void *bufs[8] = { 0 };
                bufs[in[0]] = A[i];
                bufs[in[1]] = (pass == 0) ? B1 : B2;
                bufs[out] = O;
                float a = 0.125f + 0.0625f * (float)(i % 89);
                float exp = (pass == 0) ? a * 2.0f : a + 3.0f;
                CHECK(s600_run_ext(ctx, k, bufs, (size_t)nbuf, NULL) == 0,
                      "b2 pass%d set%d failed", pass, i);
                CHECK(check_f32_const(O, 4096, exp, 1e-5f, "b2") == 0,
                      "b2 pass%d set%d wrong", pass, i);
            }
        }
        s600_cache_stats_t st;
        s600_get_cache_stats(ctx, &st);
        print_stats(ctx, "after-1200");
        CHECK(st.ntasks <= (uint64_t)S600_MAX_TASKS,
              "b2 ntasks %llu > %d", (unsigned long long)st.ntasks,
              S600_MAX_TASKS);
#if S600_MAX_BINDINGS >= 600
        if (S600_MAX_TASKS < 1200) {
            CHECK(st.ntasks == (uint64_t)S600_MAX_TASKS,
                  "b2 expected ntasks=%d, got %llu", S600_MAX_TASKS,
                  (unsigned long long)st.ntasks);
            CHECK(st.task_evictions == (uint64_t)(1200 - S600_MAX_TASKS),
                  "b2 expected task_evictions=%d, got %llu",
                  1200 - S600_MAX_TASKS,
                  (unsigned long long)st.task_evictions);
            CHECK(st.evictions == 0,
                  "b2 unexpected session evictions=%llu",
                  (unsigned long long)st.evictions);
            CHECK(st.rebinds == 0, "b2 unexpected rebinds=%llu",
                  (unsigned long long)st.rebinds);
        }
#endif
        s600_reset(ctx);
        s600_get_cache_stats(ctx, &st);
        CHECK(st.ntasks == 0, "b2 reset leaked ntasks=%llu",
              (unsigned long long)st.ntasks);
    }
    s600_close(ctx);
    free(A);
    arena_free(&arena);
}

/* ================================================================== */
/* c) Qwen3-like simulation: 6 kernels x 168/84/3 sets, M=1 + M=16    */
/* ================================================================== */
typedef struct {
    s600_kernel_t k;
    uint8_t *img;
    int op;
    int n;
    size_t buf_sz;
    int in[2];
    int out;
    int nweights;
    void **bhi;
    void **blo;
    void *ahi;
    void *alo;
    void *outp;
} sim_kernel_t;

static const int g_sim_weights[6] = { 56, 56, 28, 28, 28, 1 };
static const int g_sim_ops[6] = { 0, 1, 2, 3, 4, 0 };
static const char *const g_op_names[5] = { "add", "sub", "mul", "max", "min" };

static int sim_setup(sim_kernel_t *k, int op, int n, const char *who)
{
    (void)who;
    memset(k, 0, sizeof(*k));
    k->op = op;
    k->n = n;
    const char *ops[4] = { g_op_names[op], g_op_names[op], g_op_names[op],
                           g_op_names[op] };
    k->img = calloc(1, S600_VPU_IMAGE_LEN);
    if (!k->img)
        return -1;
    if (s600_vpu_binary_make_n(ops, n, &k->k, k->img) != 0)
        return -1;
    int nbuf = 0;
    if (kernel_io(&k->k, k->in, &k->out, &nbuf) != 0)
        return -1;
    k->buf_sz = s600_vpu_buffer_size("binary", n);
    if (!k->buf_sz)
        return -1;
    return 0;
}

static int sim_alloc_buffers(sim_kernel_t *k, bpu_arena_t *arena)
{
    size_t sz = k->buf_sz;
    k->bhi = calloc((size_t)k->nweights, sizeof(void *));
    k->blo = calloc((size_t)k->nweights, sizeof(void *));
    if (!k->bhi || !k->blo)
        return -1;
    for (int w = 0; w < k->nweights; ++w) {
        k->bhi[w] = arena_alloc(arena, sz, 4096);
        k->blo[w] = arena_alloc(arena, sz, 4096);
        if (!k->bhi[w] || !k->blo[w])
            return -1;
        fill_f32(k->bhi[w], sz, 0.5f + 0.001f * (float)w);
        fill_f32(k->blo[w], sz, 0.25f + 0.0005f * (float)w);
    }
    k->ahi = arena_alloc(arena, sz, 4096);
    k->alo = arena_alloc(arena, sz, 4096);
    k->outp = arena_alloc(arena, sz, 4096);
    if (!k->ahi || !k->alo || !k->outp)
        return -1;
    fill_f32(k->ahi, sz, 2.0f);
    fill_f32(k->alo, sz, 1.5f);
    memset(k->outp, 0, sz);
    return 0;
}

static void sim_inner_free(sim_kernel_t *k)
{
    free(k->bhi);
    free(k->blo);
    free(k->img);
    k->bhi = NULL;
    k->blo = NULL;
    k->img = NULL;
}

static void test_c_qwen3_sim(void)
{
    printf("\n== c) Qwen3-like: 6 kernels x 591 sets, M=1 + M=16 ==\n");
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "s600_open failed");
    if (!ctx)
        return;

    enum { NK = 6, NG = 2 };
    sim_kernel_t sim[NG][NK];
    bpu_arena_t arenas[NG];
    memset(sim, 0, sizeof(sim));
    memset(arenas, 0, sizeof(arenas));
    int setup_ok = 1;
    for (int g = 0; g < NG && setup_ok; ++g) {
        int n = (g == 0) ? 1024 : 2048;
        /* 197 weights x 2 inputs + 6 x 3 shared = 412 buffers per group. */
        size_t stride = (g == 0) ? 4096u : 8192u;
        if (arena_init(&arenas[g], (size_t)(2 * 197 + 3 * NK) * stride,
                       "sim-arena") != 0) {
            setup_ok = 0;
            break;
        }
        for (int i = 0; i < NK; ++i) {
            if (sim_setup(&sim[g][i], g_sim_ops[i], n, "sim") != 0) {
                printf("FAIL: sim setup g%d k%d failed\n", g, i);
                ++g_fail;
                setup_ok = 0;
                break;
            }
            sim[g][i].nweights = g_sim_weights[i];
            if (sim_alloc_buffers(&sim[g][i], &arenas[g]) != 0) {
                printf("FAIL: sim buffers g%d k%d failed\n", g, i);
                ++g_fail;
                setup_ok = 0;
                break;
            }
        }
    }
    if (setup_ok) {
        unsigned calls = 0;
        for (int round = 0; round < 2; ++round) {
            for (int g = 0; g < NG; ++g) {
                for (int ki = 0; ki < NK; ++ki) {
                    sim_kernel_t *sk = &sim[g][ki];
                    for (int w = 0; w < sk->nweights; ++w) {
                        for (int t = 0; t < 3; ++t) {
                            void *p0 = (t == 0) ? sk->bhi[w]
                                      : (t == 1) ? sk->blo[w]
                                                 : sk->bhi[w];
                            void *p1 = (t == 2) ? sk->alo : sk->ahi;
                            float v0 = (t == 0) ? (0.5f + 0.001f * (float)w)
                                      : (t == 1) ? (0.25f + 0.0005f * (float)w)
                                                 : (0.5f + 0.001f * (float)w);
                            float v1 = (t == 2) ? 1.5f : 2.0f;
                            float exp = ref_op(sk->op, v0, v1);
                            void *bufs[8] = { 0 };
                            bufs[sk->in[0]] = p0;
                            bufs[sk->in[1]] = p1;
                            bufs[sk->out] = sk->outp;
                            int nbuf = (sk->in[1] > sk->out ? sk->in[1]
                                                            : sk->out) + 1;
                            CHECK(s600_run_ext(ctx, &sk->k, bufs,
                                               (size_t)nbuf, NULL) == 0,
                                  "sim r%d g%d k%d w%d t%d failed",
                                  round, g, ki, w, t);
                            CHECK(check_f32_const(sk->outp,
                                                  (size_t)sk->n * 4u, exp,
                                                  1e-4f, "sim") == 0,
                                  "sim r%d g%d k%d w%d t%d wrong",
                                  round, g, ki, w, t);
                            ++calls;
                        }
                    }
                    if ((calls % 168u) == 0) {
                        s600_cache_stats_t s;
                        s600_get_cache_stats(ctx, &s);
                        CHECK(s.ntasks <= (uint64_t)S600_MAX_TASKS,
                              "sim ntasks %llu > %d at call %u",
                              (unsigned long long)s.ntasks, S600_MAX_TASKS,
                              calls);
                    }
                }
            }
            print_stats(ctx, round == 0 ? "after-round0" : "after-round1");
        }
        s600_cache_stats_t st;
        s600_get_cache_stats(ctx, &st);
        CHECK(st.ntasks <= (uint64_t)S600_MAX_TASKS,
              "sim ntasks %llu > %d", (unsigned long long)st.ntasks,
              S600_MAX_TASKS);
#if S600_MAX_BINDINGS >= 168
        if (S600_MAX_TASKS < 1182 && S600_MAX_SESSIONS >= 12) {
            CHECK(st.ntasks == (uint64_t)S600_MAX_TASKS,
                  "sim expected ntasks=%d, got %llu", S600_MAX_TASKS,
                  (unsigned long long)st.ntasks);
            CHECK(st.task_evictions > 0,
                  "sim expected task_evictions > 0, got %llu",
                  (unsigned long long)st.task_evictions);
        }
#endif
        s600_reset(ctx);
        s600_get_cache_stats(ctx, &st);
        CHECK(st.ntasks == 0 && st.nsessions == 0,
              "sim reset leaked: ntasks=%llu nsessions=%u",
              (unsigned long long)st.ntasks, st.nsessions);
    }
    for (int g = 0; g < NG; ++g) {
        for (int i = 0; i < NK; ++i) {
            sim_inner_free(&sim[g][i]);
        }
        arena_free(&arenas[g]);
    }
    s600_close(ctx);
}

/* ================================================================== */
/* d) 100 distinct sessions (> old 64): no cache thrashing            */
/* ================================================================== */
static void test_d_100_sessions(void)
{
    printf("\n== d) 100 distinct kernel sessions ==\n");
#if S600_MAX_SESSIONS < 100 || S600_MAX_TASKS < 100
    printf("  skipped (needs S600_MAX_SESSIONS>=100 and S600_MAX_TASKS>=100)\n");
    return;
#else
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "s600_open failed");
    if (!ctx)
        return;

    enum { NK = 100, MAX_BUF = 8192 };
    s600_kernel_t k[NK];
    uint8_t *img[NK];
    int kn[NK], kop[NK];
    memset(k, 0, sizeof(k));
    memset(img, 0, sizeof(img));
    const int ns[9] = { 8, 16, 32, 64, 128, 256, 512, 1024, 2048 };
    int setup_ok = 1;
    for (int i = 0; i < NK; ++i) {
        kop[i] = i % 5;
        kn[i] = ns[(i / 5) % 9];
        img[i] = calloc(1, S600_VPU_IMAGE_LEN);
        if (!img[i]) {
            setup_ok = 0;
            break;
        }
        const char *ops[4] = { g_op_names[kop[i]], g_op_names[kop[i]],
                               g_op_names[kop[i]], g_op_names[kop[i]] };
        if (s600_vpu_binary_make_n(ops, kn[i], &k[i], img[i]) != 0) {
            printf("FAIL: d build kernel %d failed\n", i);
            ++g_fail;
            setup_ok = 0;
            break;
        }
    }
    void *A = NULL, *B = NULL, *O = NULL;
    if (setup_ok) {
        A = bpu_alloc(MAX_BUF, "dA");
        B = bpu_alloc(MAX_BUF, "dB");
        O = bpu_alloc(MAX_BUF, "dO");
        if (!A || !B || !O)
            setup_ok = 0;
        else {
            fill_f32(A, MAX_BUF, 2.0f);
            fill_f32(B, MAX_BUF, 3.0f);
        }
    }
    if (setup_ok) {
        s600_cache_stats_t st0, st1, st2;
        s600_get_cache_stats(ctx, &st0);
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < NK; ++i) {
                int in[2], out, nbuf;
                CHECK(kernel_io(&k[i], in, &out, &nbuf) == 0,
                      "d kernel_io %d failed", i);
                void *bufs[8] = { 0 };
                bufs[in[0]] = A;
                bufs[in[1]] = B;
                bufs[out] = O;
                CHECK(s600_run_ext(ctx, &k[i], bufs, (size_t)nbuf, NULL) == 0,
                      "d pass%d k%d failed", pass, i);
                float exp = ref_op(kop[i], 2.0f, 3.0f);
                CHECK(check_f32_const(O, (size_t)kn[i] * 4u, exp, 1e-5f,
                                      "d") == 0,
                      "d pass%d k%d wrong", pass, i);
            }
            if (pass == 0) {
                s600_get_cache_stats(ctx, &st1);
                print_stats(ctx, "after-100");
            }
        }
        s600_get_cache_stats(ctx, &st2);
        print_stats(ctx, "after-200");
        CHECK(st2.ntasks <= (uint64_t)S600_MAX_TASKS,
              "d ntasks %llu > %d", (unsigned long long)st2.ntasks,
              S600_MAX_TASKS);
#if S600_MAX_SESSIONS >= 100
        CHECK(st1.nsessions == NK, "d expected %d sessions, got %u", NK,
              st1.nsessions);
        CHECK(st1.evictions == 0, "d expected 0 evictions, got %llu",
              (unsigned long long)st1.evictions);
        CHECK(st1.builds == NK, "d expected %d builds, got %llu", NK,
              (unsigned long long)st1.builds);
        CHECK(st2.builds == st1.builds, "d second pass rebuilt sessions");
        CHECK(st2.evictions == 0, "d second pass evicted sessions");
        CHECK(st2.ntasks == st1.ntasks, "d second pass changed ntasks");
        CHECK(st2.hits - st1.hits == (uint64_t)NK,
              "d expected %d hits on second pass, got %llu", NK,
              (unsigned long long)(st2.hits - st1.hits));
#else
        (void)st1;
#endif
        s600_reset(ctx);
        s600_get_cache_stats(ctx, &st2);
        CHECK(st2.ntasks == 0 && st2.nsessions == 0,
              "d reset leaked: ntasks=%llu nsessions=%u",
              (unsigned long long)st2.ntasks, st2.nsessions);
    }
    bpu_free(A);
    bpu_free(B);
    bpu_free(O);
    for (int i = 0; i < NK; ++i)
        free(img[i]);
    s600_close(ctx);
#endif
}

int main(void)
{
    printf("capacity config: S600_MAX_SESSIONS=%d S600_MAX_BINDINGS=%d "
           "S600_MAX_TASKS=%d\n", S600_MAX_SESSIONS, S600_MAX_BINDINGS,
           S600_MAX_TASKS);
    test_a_200_sets();
    test_b_single_1500();
    test_b_two_kernels_1200();
    test_c_qwen3_sim();
    test_d_100_sessions();
    printf("\n%s (failures=%d)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
