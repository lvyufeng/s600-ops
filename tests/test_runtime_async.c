/* tests/test_runtime_async.c
 *
 * Runtime async submission / stream tests.
 *
 * Build: make bin/tests/test_runtime_async
 */
#include "s600ops.h"
#include "s600vpu.h"
#include "s600tae.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fails;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                    \
            fprintf(stderr, "\n");                                           \
            g_fails++;                                                       \
        }                                                                    \
    } while (0)

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void *bpu_alloc0(size_t n)
{
    bpu_addr_t a = hb_bpu_mem_alloc((uint64_t)n, 0);
    return (void *)(uintptr_t)a;
}

static void bpu_free(void *p)
{
    if (p)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)p);
}

static void fill_f32(void *p, size_t n, float v)
{
    float *f = (float *)p;
    for (size_t i = 0; i < n; ++i)
        f[i] = v;
}

static int closef(float a, float b)
{
    return fabsf(a - b) <= 1e-5f;
}

typedef struct {
    void *buf[3];
    size_t nbytes;
} ext_job_t;

static ext_job_t ext_job(float a, float b)
{
    ext_job_t j;
    j.nbytes = 4096;
    for (int i = 0; i < 3; ++i) {
        j.buf[i] = bpu_alloc0(j.nbytes);
        memset(j.buf[i], 0, j.nbytes);
    }
    fill_f32(j.buf[0], 1024, a);
    fill_f32(j.buf[1], 1024, b);
    return j;
}

static void ext_free(ext_job_t *j)
{
    for (int i = 0; i < 3; ++i) {
        bpu_free(j->buf[i]);
        j->buf[i] = NULL;
    }
}

static int ext_enqueue(s600_stream *st, const s600_kernel_t *k, ext_job_t *j)
{
    void *bufs[3] = { j->buf[0], j->buf[1], j->buf[2] };
    return s600_run_ext_async(st, k, bufs, 3, 0, 0);
}

static float ext_out(ext_job_t *j)
{
    return ((float *)j->buf[2])[0];
}

/* ------------------------------------------------------------------ */
/* tests                                                               */
/* ------------------------------------------------------------------ */

static void test_dependency_chain(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== dependency chain A->B->C (same image, one sync) ==\n");
    ext_job_t a = ext_job(2.0f, 3.0f);       /* X = 2*3 = 6 */
    ext_job_t b = ext_job(0.0f, 2.0f);       /* Z = X*2 = 12 */
    ext_job_t c = ext_job(0.0f, 3.0f);       /* T = Z*3 = 36 */
    bpu_free(b.buf[0]);
    b.buf[0] = a.buf[2];                     /* B reads A's output */
    bpu_free(c.buf[0]);
    c.buf[0] = b.buf[2];                     /* C reads B's output */

    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &a) == 0, "enqueue A");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &b) == 0, "enqueue B");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &c) == 0, "enqueue C");
    CHECK(s600_stream_sync(st) == 0, "sync chain");
    printf("  X=%g (exp 6) Z=%g (exp 12) T=%g (exp 36)\n",
           (double)ext_out(&a), (double)ext_out(&b), (double)ext_out(&c));
    CHECK(closef(ext_out(&a), 6.0f), "A result");
    CHECK(closef(ext_out(&b), 12.0f), "B result");
    CHECK(closef(ext_out(&c), 36.0f), "C result");
    /* b.buf[0] aliases a.buf[2], c.buf[0] aliases b.buf[2]; clear the
     * aliases so each BPU allocation is freed exactly once. */
    b.buf[0] = NULL;
    c.buf[0] = NULL;
    ext_free(&a);
    ext_free(&b);
    ext_free(&c);
    s600_reset(ctx);
}

static void test_same_pointer_set(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== same pointer set queued 4x while in flight ==\n");
    ext_job_t j = ext_job(2.0f, 3.0f);
    for (int i = 0; i < 4; ++i)
        CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &j) == 0, "enqueue %d", i);
    CHECK(s600_stream_sync(st) == 0, "sync same set");
    printf("  out=%g (exp 6)\n", (double)ext_out(&j));
    CHECK(closef(ext_out(&j), 6.0f), "same pointer set result");
    ext_free(&j);
    s600_reset(ctx);
}

static void test_image_alternation(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== image alternation (mul/add/mul/add) ==\n");
    ext_job_t m1 = ext_job(2.0f, 3.0f);
    ext_job_t a1 = ext_job(2.0f, 3.0f);
    ext_job_t m2 = ext_job(4.0f, 5.0f);
    ext_job_t a2 = ext_job(4.0f, 5.0f);
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &m1) == 0, "enqueue m1");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_add, &a1) == 0, "enqueue a1");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &m2) == 0, "enqueue m2");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_add, &a2) == 0, "enqueue a2");
    CHECK(s600_stream_sync(st) == 0, "sync alternation");
    printf("  m1=%g (6) a1=%g (5) m2=%g (20) a2=%g (9)\n",
           (double)ext_out(&m1), (double)ext_out(&a1),
           (double)ext_out(&m2), (double)ext_out(&a2));
    CHECK(closef(ext_out(&m1), 6.0f), "m1");
    CHECK(closef(ext_out(&a1), 5.0f), "a1");
    CHECK(closef(ext_out(&m2), 20.0f), "m2");
    CHECK(closef(ext_out(&a2), 9.0f), "a2");
    ext_free(&m1);
    ext_free(&a1);
    ext_free(&m2);
    ext_free(&a2);
    s600_reset(ctx);
}

static void test_cross_kernel_dependency(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== cross-kernel dependency mul->add->mul (one sync, no drain) ==\n");
    ext_job_t a = ext_job(2.0f, 3.0f); /* X = 6 */
    ext_job_t b = ext_job(0.0f, 4.0f); /* Y = X + 4 = 10 */
    ext_job_t c = ext_job(0.0f, 2.0f); /* Z = Y * 2 = 20 */
    bpu_free(b.buf[0]);
    b.buf[0] = a.buf[2];
    bpu_free(c.buf[0]);
    c.buf[0] = b.buf[2];
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &a) == 0, "enqueue mul A");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_add, &b) == 0, "enqueue add B");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &c) == 0, "enqueue mul C");
    CHECK(s600_stream_sync(st) == 0, "sync cross-kernel chain");
    printf("  X=%g (exp 6) Y=%g (exp 10) Z=%g (exp 20)\n",
           (double)ext_out(&a), (double)ext_out(&b), (double)ext_out(&c));
    CHECK(closef(ext_out(&a), 6.0f), "cross A");
    CHECK(closef(ext_out(&b), 10.0f), "cross B");
    CHECK(closef(ext_out(&c), 20.0f), "cross C");
    ext_free(&a);
    ext_free(&b);
    ext_free(&c);
    s600_reset(ctx);
}

static void test_legacy_arena_interop(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== legacy (reloc=NULL) <-> arena reloc interop ==\n");
    s600_kernel_t leg = s600_kernel_vpu_mul;
    leg.reloc = NULL;
    leg.nreloc = 0;
    ext_job_t a1 = ext_job(2.0f, 3.0f);
    ext_job_t l1 = ext_job(2.0f, 3.0f);
    ext_job_t a2 = ext_job(2.0f, 3.0f);
    ext_job_t l2 = ext_job(2.0f, 3.0f);
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &a1) == 0, "enqueue arena a1");
    CHECK(ext_enqueue(st, &leg, &l1) == 0, "enqueue legacy l1");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &a2) == 0, "enqueue arena a2");
    CHECK(ext_enqueue(st, &leg, &l2) == 0, "enqueue legacy l2");
    CHECK(s600_stream_sync(st) == 0, "sync legacy/arena mix");
    printf("  a1=%g l1=%g a2=%g l2=%g (exp 6)\n",
           (double)ext_out(&a1), (double)ext_out(&l1),
           (double)ext_out(&a2), (double)ext_out(&l2));
    CHECK(closef(ext_out(&a1), 6.0f), "a1");
    CHECK(closef(ext_out(&l1), 6.0f), "l1");
    CHECK(closef(ext_out(&a2), 6.0f), "a2");
    CHECK(closef(ext_out(&l2), 6.0f), "l2");
    ext_free(&a1);
    ext_free(&l1);
    ext_free(&a2);
    ext_free(&l2);
    s600_reset(ctx);
}

static void test_hash_stale_after_reset(s600_ctx *ctx)
{
    printf("\n== image hash refresh after s600_reset (reused img buffer, same kernel tuple) ==\n");
    const int n = 128;
    size_t bs = s600_vpu_buffer_size("leaky_relu", n);
    float *in = calloc(1, bs);
    float *out = calloc(1, bs);
    uint8_t *img = calloc(1, S600_VPU_IMAGE_LEN);
    s600_kernel_t k1, k2;
    if (!in || !out || !img) {
        fprintf(stderr, "hash test allocation failed\n");
        g_fails++;
        goto done;
    }
    for (int i = 0; i < n; ++i)
        in[i] = -4.0f + 8.0f * ((float)i + 0.5f) / (float)n;
    if (s600_vpu_leaky_relu_make_n_slope(0.2f, n, &k1, img) != 0) {
        CHECK(0, "make slope 0.2");
        goto done;
    }
    CHECK(s600_run(ctx, &k1, (const void *const *)&in, 1, out, bs, NULL) == 0,
          "run slope 0.2");
    float bad = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ref = in[i] >= 0.0f ? in[i] : 0.2f * in[i];
        if (!closef(out[i], ref))
            bad += 1.0f;
    }
    CHECK(bad == 0.0f, "slope 0.2 values bad=%g", (double)bad);
    s600_reset(ctx);
    memset(out, 0, bs);
    if (s600_vpu_leaky_relu_make_n_slope(0.5f, n, &k2, img) != 0) {
        CHECK(0, "make slope 0.5");
        goto done;
    }
    CHECK(s600_run(ctx, &k2, (const void *const *)&in, 1, out, bs, NULL) == 0,
          "run slope 0.5");
    bad = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ref = in[i] >= 0.0f ? in[i] : 0.5f * in[i];
        if (!closef(out[i], ref))
            bad += 1.0f;
    }
    printf("  slope 0.2 then 0.5: bad=%g (exp 0)\n", (double)bad);
    CHECK(bad == 0.0f, "slope 0.5 values bad=%g", (double)bad);
done:
    free(in);
    free(out);
    free(img);
    s600_reset(ctx);
}

/* Cache-maintenance modes: the runtime only flushes buffers that need it.
 * BPU_NON_CACHEABLE (flag 0) buffers are coherent for the CPU and need no
 * CLEAN/INVALIDATE at all; cacheable (BPU_CACHEABLE) buffers still honour
 * the caller's CLEAN/INVALIDATE masks.  Tight loops catch stale views. */
static void test_cache_maintenance_modes(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== cache maintenance: flag0 needs none, flag1 needs masks ==\n");
    float in0[1024], in1[1024], out[1024];
    const void *ins[2] = { in0, in1 };
    int bad = 0;
    for (int it = 0; it < 100; ++it) {
        float av = 0.5f + (float)(it % 7) * 0.25f;
        float bv = 1.0f + (float)(it % 5);
        fill_f32(in0, 1024, av);
        fill_f32(in1, 1024, bv);
        fill_f32(out, 1024, -1.0f);
        if (s600_run(ctx, &s600_kernel_vpu_mul, ins, 2, out, sizeof(out),
                     NULL) != 0 ||
            !closef(out[0], av * bv) || !closef(out[1023], av * bv))
            bad++;
    }
    CHECK(bad == 0, "copy-path flag0 x100 bad=%d", bad);
    printf("  copy-path flag0 x100 bad=%d\n", bad);

    for (int fi = 0; fi < 2; ++fi) {
        uint32_t flag = fi == 0 ? 0u : (uint32_t)BPU_CACHEABLE;
        void *a = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, flag);
        void *b = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, flag);
        void *o = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, flag);
        CHECK(a && b && o, "cache mode alloc flag=%u", flag);
        if (!a || !b || !o) {
            bpu_free(a);
            bpu_free(b);
            bpu_free(o);
            continue;
        }
        void *bufs[3] = { a, b, o };
        /* flag 0: no CLEAN/INVALIDATE requested (runtime skips them anyway);
         * flag 1: explicit CLEAN all + INVALIDATE out, as a caller must. */
        uint64_t clean = fi == 0 ? 0ull : 7ull;
        uint64_t inv = fi == 0 ? 0ull : 4ull;
        int ebad = 0;
        for (int it = 0; it < 50; ++it) {
            float av = 0.5f + (float)(it % 5) * 0.5f;
            float bv = 1.0f + (float)(it % 3) * 2.0f;
            fill_f32(a, 1024, av);
            fill_f32(b, 1024, bv);
            fill_f32(o, 1024, -1.0f);
            if (s600_run_ext_ex(ctx, &s600_kernel_vpu_mul, bufs, 3, clean,
                                inv, NULL) != 0 ||
                !closef(((float *)o)[0], av * bv))
                ebad++;
        }
        CHECK(ebad == 0, "ext flag=%u clean=%llu inv=%llu x50 bad=%d", flag,
              (unsigned long long)clean, (unsigned long long)inv, ebad);
        printf("  ext flag=%u clean=%llu inv=%llu x50 bad=%d\n", flag,
               (unsigned long long)clean, (unsigned long long)inv, ebad);
        bpu_free(a);
        bpu_free(b);
        bpu_free(o);
        s600_reset(ctx);
    }
    (void)st;
}

static void test_cacheable_masks(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== ext async CLEAN/INVALIDATE masks with cacheable buffers ==\n");
    void *a = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, BPU_CACHEABLE);
    void *b = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, BPU_CACHEABLE);
    void *o = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, BPU_CACHEABLE);
    CHECK(a && b && o, "cacheable alloc");
    if (!a || !b || !o) {
        bpu_free(a);
        bpu_free(b);
        bpu_free(o);
        return;
    }
    fill_f32(a, 1024, 2.0f);
    fill_f32(b, 1024, 3.0f);
    fill_f32(o, 1024, 0.0f);
    void *bufs[3] = { a, b, o };
    /* CLEAN all three cacheable buffers (the output was touched by the CPU
     * while zeroing it), then INVALIDATE the output after completion. */
    CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, bufs, 3,
                             (1ull << 0) | (1ull << 1) | (1ull << 2),
                             1ull << 2) == 0,
          "enqueue cacheable masks");
    CHECK(s600_stream_sync(st) == 0, "sync cacheable masks");
    float *fo = (float *)o;
    CHECK(closef(fo[0], 6.0f) && closef(fo[1023], 6.0f),
          "cacheable output after invalidate: first=%g last=%g",
          (double)fo[0], (double)fo[1023]);
    printf("  cacheable out first=%g last=%g (exp 6)\n", (double)fo[0],
           (double)fo[1023]);
    s600_reset(ctx);
    bpu_free(a);
    bpu_free(b);
    bpu_free(o);
}

static void test_copy_ring(s600_ctx *ctx, s600_stream *st)
{
    (void)ctx;
    enum { N = 16 };
    printf("\n== copy-path ring: %d async calls + one sync ==\n", N);
    float *in0 = calloc((size_t)N * 1024, sizeof(float));
    float *in1 = calloc((size_t)N * 1024, sizeof(float));
    float *out = calloc((size_t)N * 1024, sizeof(float));
    CHECK(in0 && in1 && out, "alloc ring host buffers");
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < 1024; ++k) {
            in0[(size_t)i * 1024 + k] = (float)(i + 1);
            in1[(size_t)i * 1024 + k] = 2.0f;
        }
        void *ins[2] = { &in0[(size_t)i * 1024], &in1[(size_t)i * 1024] };
        int rc = s600_run_async(st, &s600_kernel_vpu_mul, ins, 2,
                                &out[(size_t)i * 1024], 4096);
        CHECK(rc == 0, "run_async %d rc=%d", i, rc);
    }
    /* Inputs are copied at enqueue time; overwriting them now must not
     * affect the queued tasks. */
    for (int i = 0; i < N * 1024; ++i) {
        in0[i] = 99.0f;
        in1[i] = 99.0f;
    }
    CHECK(s600_stream_sync(st) == 0, "sync copy ring");
    for (int i = 0; i < N; ++i) {
        float expect = (float)(i + 1) * 2.0f;
        CHECK(closef(out[(size_t)i * 1024], expect) &&
              closef(out[(size_t)i * 1024 + 1023], expect),
              "copy ring job %d first=%g last=%g exp=%g", i,
              (double)out[(size_t)i * 1024],
              (double)out[(size_t)i * 1024 + 1023], (double)expect);
    }
    printf("  all %d outputs correct after inputs overwritten\n", N);
    free(in0);
    free(in1);
    free(out);
}

static void test_mix_sync_async(s600_ctx *ctx, s600_stream *st)
{
    printf("\n== mixing async ext / sync copy / async copy ==\n");
    ext_job_t j = ext_job(2.0f, 3.0f);
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &j) == 0, "async ext");
    float a[1024], b[1024], o[1024];
    for (int i = 0; i < 1024; ++i) {
        a[i] = 3.0f;
        b[i] = 4.0f;
        o[i] = 0.0f;
    }
    void *ins[2] = { a, b };
    double us = 0.0;
    CHECK(s600_run(ctx, &s600_kernel_vpu_mul, (const void *const *)ins, 2, o, 4096, &us) == 0,
          "sync run mixed after async");
    CHECK(closef(ext_out(&j), 6.0f), "async ext completed by sync run: %g",
          (double)ext_out(&j));
    CHECK(closef(o[0], 12.0f), "sync run result: %g", (double)o[0]);
    printf("  async ext out=%g (6), sync copy out=%g (12), sync us=%.1f\n",
           (double)ext_out(&j), (double)o[0], us);

    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &j) == 0, "async ext 2");
    void *ins2[2] = { a, b };
    CHECK(s600_run_async(st, &s600_kernel_vpu_mul, ins2, 2, o, 4096) == 0,
          "async copy after async ext");
    CHECK(s600_stream_sync(st) == 0, "sync mixed");
    CHECK(closef(o[0], 12.0f), "async copy result: %g", (double)o[0]);
    ext_free(&j);
    s600_reset(ctx);
}

static void test_multistream(s600_ctx *ctx)
{
    printf("\n== multiple streams ==\n");
    s600_stream *s1 = s600_stream_create(ctx);
    s600_stream *s2 = s600_stream_create(ctx);
    CHECK(s1 && s2, "stream create");
    ext_job_t a = ext_job(2.0f, 3.0f);
    ext_job_t b = ext_job(5.0f, 7.0f);
    CHECK(ext_enqueue(s1, &s600_kernel_vpu_mul, &a) == 0, "enqueue s1");
    CHECK(ext_enqueue(s2, &s600_kernel_vpu_mul, &b) == 0, "enqueue s2");
    CHECK(s600_stream_sync(s1) == 0, "sync s1");
    CHECK(closef(ext_out(&a), 6.0f), "s1 result %g", (double)ext_out(&a));
    CHECK(s600_ctx_sync(ctx) == 0, "ctx sync");
    CHECK(closef(ext_out(&b), 35.0f), "s2 result %g", (double)ext_out(&b));
    printf("  s1=%g (6) s2=%g (35)\n", (double)ext_out(&a), (double)ext_out(&b));

    /* Cross-stream image switches: s1 mul -> s2 add -> s1 mul. */
    ext_job_t c = ext_job(2.0f, 3.0f);
    ext_job_t d = ext_job(2.0f, 3.0f);
    ext_job_t e = ext_job(4.0f, 5.0f);
    CHECK(ext_enqueue(s1, &s600_kernel_vpu_mul, &c) == 0, "enqueue c");
    CHECK(ext_enqueue(s2, &s600_kernel_vpu_add, &d) == 0, "enqueue d");
    CHECK(ext_enqueue(s1, &s600_kernel_vpu_mul, &e) == 0, "enqueue e");
    CHECK(s600_ctx_sync(ctx) == 0, "sync mixed streams");
    CHECK(closef(ext_out(&c), 6.0f), "c=%g", (double)ext_out(&c));
    CHECK(closef(ext_out(&d), 5.0f), "d=%g", (double)ext_out(&d));
    CHECK(closef(ext_out(&e), 20.0f), "e=%g", (double)ext_out(&e));
    printf("  cross-stream image switch: c=%g (6) d=%g (5) e=%g (20)\n",
           (double)ext_out(&c), (double)ext_out(&d), (double)ext_out(&e));

    /* Destroying s1 must complete s1's work without freeing s2's pending
     * job/stream state. */
    ext_job_t x = ext_job(2.0f, 3.0f);
    ext_job_t y = ext_job(5.0f, 7.0f);
    CHECK(ext_enqueue(s1, &s600_kernel_vpu_mul, &x) == 0, "enqueue x");
    CHECK(ext_enqueue(s2, &s600_kernel_vpu_mul, &y) == 0, "enqueue y");
    CHECK(s600_stream_destroy(s1) == 0, "destroy s1 with in-flight");
    CHECK(closef(ext_out(&x), 6.0f), "x=%g", (double)ext_out(&x));
    CHECK(s600_stream_sync(s2) == 0, "sync s2 after s1 destroyed");
    CHECK(closef(ext_out(&y), 35.0f), "y=%g", (double)ext_out(&y));
    CHECK(s600_stream_destroy(s2) == 0, "destroy s2");
    ext_free(&a);
    ext_free(&b);
    ext_free(&c);
    ext_free(&d);
    ext_free(&e);
    ext_free(&x);
    ext_free(&y);
    s600_reset(ctx);
}

static void test_destroy_reset_close(void)
{
    printf("\n== destroy / reset / close with in-flight work ==\n");
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "open");
    s600_stream *st = s600_stream_create(ctx);
    ext_job_t j = ext_job(2.0f, 3.0f);
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &j) == 0, "enqueue before destroy");
    CHECK(s600_stream_destroy(st) == 0, "destroy with in-flight");
    CHECK(closef(ext_out(&j), 6.0f), "destroy completed in-flight: %g",
          (double)ext_out(&j));
    ext_free(&j);

    st = s600_stream_create(ctx);
    float a[1024], b[1024], o[1024];
    for (int i = 0; i < 1024; ++i) { a[i] = 2.0f; b[i] = 3.0f; o[i] = 0.0f; }
    void *ins[2] = { a, b };
    CHECK(s600_run_async(st, &s600_kernel_vpu_mul, ins, 2, o, 4096) == 0,
          "async before reset");
    s600_reset(ctx);
    CHECK(closef(o[0], 6.0f), "reset completed in-flight: %g", (double)o[0]);
    s600_cache_stats_t stats;
    CHECK(s600_get_cache_stats(ctx, &stats) == 0, "stats after reset");
    CHECK(stats.nsessions == 0 && stats.ntasks == 0,
          "reset leaves no sessions/tasks (nsessions=%u ntasks=%llu)",
          stats.nsessions, (unsigned long long)stats.ntasks);
    printf("  after reset: nsessions=%u ntasks=%llu\n", stats.nsessions,
           (unsigned long long)stats.ntasks);

    /* close with in-flight work must complete and copy out before the ctx
     * (and its sessions) are gone. */
    s600_ctx *ctx2 = s600_open();
    s600_stream *st2 = s600_stream_create(ctx2);
    float o2[1024];
    memset(o2, 0, sizeof(o2));
    CHECK(s600_run_async(st2, &s600_kernel_vpu_mul, ins, 2, o2, 4096) == 0,
          "async before close");
    s600_close(ctx2);
    CHECK(closef(o2[0], 6.0f), "close completed in-flight: %g", (double)o2[0]);
    printf("  close completed in-flight out=%g (exp 6)\n", (double)o2[0]);
}

static void test_errors(s600_ctx *ctx, s600_stream *st)
{
    (void)ctx;
    printf("\n== error paths ==\n");
    float a[1024], b[1024], o[1024];
    memset(a, 0, sizeof(a));
    memset(b, 0, sizeof(b));
    memset(o, 0, sizeof(o));
    void *ins[2] = { a, b };
    ext_job_t j = ext_job(2.0f, 3.0f);
    void *bufs[3] = { j.buf[0], j.buf[1], j.buf[2] };

    CHECK(s600_stream_create(NULL) == NULL, "create NULL ctx");
    CHECK(s600_stream_destroy(NULL) == -1, "destroy NULL");
    CHECK(s600_stream_sync(NULL) == -1, "sync NULL stream");
    CHECK(s600_ctx_sync(NULL) == -1, "sync NULL ctx");
    CHECK(s600_run_ext_async(NULL, &s600_kernel_vpu_mul, bufs, 3, 0, 0) == -1,
          "async ext NULL stream");
    CHECK(s600_run_ext_async(st, NULL, bufs, 3, 0, 0) == -1,
          "async ext NULL kernel");
    CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, bufs, 2, 0, 0) == -1,
          "async ext nbufs too small");
    CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, NULL, 3, 0, 0) == -1,
          "async ext NULL bufs");
    CHECK(s600_run_async(st, &s600_kernel_vpu_mul, ins, 2, o, 16) == -1,
          "async copy output too small");
    CHECK(s600_run_async(st, &s600_kernel_vpu_mul, ins, 1, o, 4096) == -1,
          "async copy not enough inputs");
    CHECK(s600_run_async(st, &s600_kernel_vpu_mul, NULL, 2, o, 4096) == -1,
          "async copy NULL inputs");
    CHECK(s600_run_async(NULL, &s600_kernel_vpu_mul, ins, 2, o, 4096) == -1,
          "async copy NULL stream");
    CHECK(s600_stream_sync(st) == 0, "sync after errors");
    CHECK(ext_enqueue(st, &s600_kernel_vpu_mul, &j) == 0, "valid after errors");
    CHECK(s600_stream_sync(st) == 0, "sync valid after errors");
    CHECK(closef(ext_out(&j), 6.0f), "valid result after errors");
    ext_free(&j);
    s600_reset(ctx);
}


/* ------------------------------------------------------------------ */
/* async budget + Qwen3-like mixed sequence benchmark                  */
/* ------------------------------------------------------------------ */

static uint64_t mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void host_prep_us(int us)
{
    uint64_t t0 = mono_ns();
    uint64_t d = (uint64_t)us * 1000ull;
    while (mono_ns() - t0 < d) {
        __asm__ __volatile__("" ::: "memory");
    }
}

static void test_async_task_budget(s600_ctx *ctx)
{
    printf("\n== async task budget / in-flight eviction (S600_MAX_TASKS=%d, "
           "S600_MAX_BINDINGS=%d) ==\n", S600_MAX_TASKS, S600_MAX_BINDINGS);
    size_t nsets = (size_t)S600_MAX_TASKS + 16u;
    if (nsets < 16)
        nsets = 16;
    if (nsets > 1200)
        nsets = 1200;
    size_t set_bytes = 3 * 4096;
    unsigned char *arena = bpu_alloc0(nsets * set_bytes);
    CHECK(arena != NULL, "budget arena alloc (%zu bytes)", nsets * set_bytes);
    if (!arena)
        return;
    for (size_t i = 0; i < nsets; ++i) {
        float *p = (float *)(arena + i * set_bytes);
        fill_f32(p, 1024, 2.0f);
        fill_f32(p + 1024, 1024, 3.0f);
        fill_f32(p + 2048, 1024, 0.0f);
    }
    size_t n1 = nsets / 2;
    size_t n2 = nsets - n1;
    s600_stream *st = s600_stream_create(ctx);
    CHECK(st != NULL, "budget stream");
    if (!st) {
        bpu_free(arena);
        return;
    }
    for (size_t i = 0; i < n1; ++i) {
        unsigned char *base = arena + i * set_bytes;
        void *bufs[3] = { base, base + 4096, base + 8192 };
        CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, bufs, 3, 0, 0) == 0,
              "budget mul enqueue %zu", i);
    }
    CHECK(s600_stream_sync(st) == 0, "budget mul sync");
    int bad = 0;
    for (size_t i = 0; i < n1; ++i) {
        float *out = (float *)(arena + i * set_bytes + 8192);
        if (!closef(out[0], 6.0f))
            bad++;
    }
    CHECK(bad == 0, "budget mul outputs bad=%d", bad);
    for (size_t i = 0; i < n2; ++i) {
        unsigned char *base = arena + i * set_bytes;
        void *bufs[3] = { base, base + 4096, base + 8192 };
        CHECK(s600_run_ext_async(st, &s600_kernel_vpu_add, bufs, 3, 0, 0) == 0,
              "budget add enqueue %zu", i);
    }
    CHECK(s600_stream_sync(st) == 0, "budget add sync");
    bad = 0;
    for (size_t i = 0; i < n2; ++i) {
        float *out = (float *)(arena + i * set_bytes + 8192);
        if (!closef(out[0], 5.0f))
            bad++;
    }
    CHECK(bad == 0, "budget add outputs bad=%d", bad);
    s600_cache_stats_t stats;
    CHECK(s600_get_cache_stats(ctx, &stats) == 0, "budget stats");
    printf("  sets=%zu+%zu stats: ntasks=%llu task_evictions=%llu "
           "rebinds=%llu nsessions=%u\n", n1, n2,
           (unsigned long long)stats.ntasks,
           (unsigned long long)stats.task_evictions,
           (unsigned long long)stats.rebinds, stats.nsessions);
    CHECK(stats.ntasks <= (uint64_t)S600_MAX_TASKS, "ntasks %llu <= max %d",
          (unsigned long long)stats.ntasks, S600_MAX_TASKS);
#if S600_MAX_TASKS >= 32 && S600_MAX_BINDINGS >= 16
    CHECK(stats.task_evictions > 0 || stats.rebinds > 0,
          "budget pressure should reclaim/retarget tasks");
#endif
    CHECK(s600_stream_destroy(st) == 0, "budget destroy");
    bpu_free(arena);
    s600_reset(ctx);
}

/* Free/realloc the three 4 KiB BPU buffers used by the stale-binding test
 * until hb_bpu_mem_alloc returns the *same CPU VA* set with a *different*
 * device or host IOVA (the libbpu allocator does this after free/realloc).
 * If the allocator returns a different VA, run the kernel once with that set
 * so the runtime caches a binding for it, then retry. */
static int make_stale_buffers(s600_ctx *ctx, uint32_t core, bpu_addr_t p[3])
{
    const size_t sz = 4096;
    for (int attempt = 0; attempt < 64; ++attempt) {
        bpu_addr_t dev[3], host[3];
        for (int j = 0; j < 3; ++j) {
            dev[j] = hb_bpu_mem_device_iova(p[j], core);
            host[j] = hb_bpu_mem_host_iova(p[j], core);
        }
        for (int j = 0; j < 3; ++j)
            hb_bpu_mem_free(p[j]);
        bpu_addr_t np[3] = { 0, 0, 0 };
        for (int j = 0; j < 3; ++j)
            np[j] = hb_bpu_mem_alloc((uint64_t)sz, 0);
        if (!np[0] || !np[1] || !np[2]) {
            for (int j = 0; j < 3; ++j)
                if (np[j]) hb_bpu_mem_free(np[j]);
            for (int j = 0; j < 3; ++j)
                p[j] = 0;
            return 0;
        }
        int same = 1, changed = 0;
        for (int j = 0; j < 3; ++j) {
            if (np[j] != p[j]) same = 0;
            bpu_addr_t d = hb_bpu_mem_device_iova(np[j], core);
            bpu_addr_t h = hb_bpu_mem_host_iova(np[j], core);
            if (d != dev[j] || h != host[j]) changed = 1;
        }
        memcpy(p, np, sizeof(np));
        if (same && changed)
            return 1;
        /* Adopt current VA set and cache a binding for it. */
        void *bufs[3] = { (void *)(uintptr_t)p[0], (void *)(uintptr_t)p[1],
                          (void *)(uintptr_t)p[2] };
        fill_f32(bufs[0], 1024, 2.0f);
        fill_f32(bufs[1], 1024, 3.0f);
        fill_f32(bufs[2], 1024, 0.0f);
        hb_bpu_mem_cache_flush(p[0], (uint64_t)sz, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush(p[1], (uint64_t)sz, BPU_MEM_CLEAN);
        if (s600_run_ext_ex(ctx, &s600_kernel_vpu_mul, bufs, 3, 0x3, 0x4,
                            NULL) != 0)
            return 0;
    }
    return 0;
}

static void test_stale_binding_iova(void)
{
    printf("\n== stale EXT binding: free/realloc same VA new IOVA ==\n");
    const size_t sz = 4096;
    s600_ctx *sctx = s600_open();
    CHECK(sctx != NULL, "stale test ctx open");
    if (!sctx)
        return;
    uint32_t core = s600_ctx_core(sctx);
    if (core == UINT32_MAX)
        core = 0;
    bpu_addr_t p[3] = { 0, 0, 0 };
    for (int j = 0; j < 3; ++j) {
        p[j] = hb_bpu_mem_alloc((uint64_t)sz, 0);
        CHECK(p[j] != 0, "stale test alloc %d", j);
    }
    void *bufs[3] = { (void *)(uintptr_t)p[0], (void *)(uintptr_t)p[1],
                      (void *)(uintptr_t)p[2] };
    fill_f32(bufs[0], 1024, 2.0f);
    fill_f32(bufs[1], 1024, 3.0f);
    fill_f32(bufs[2], 1024, 0.0f);
    hb_bpu_mem_cache_flush(p[0], (uint64_t)sz, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush(p[1], (uint64_t)sz, BPU_MEM_CLEAN);
    CHECK(s600_run_ext_ex(sctx, &s600_kernel_vpu_mul, bufs, 3, 0x3, 0x4,
                          NULL) == 0, "stale warmup run");
    CHECK(closef(((float *)bufs[2])[0], 6.0f), "stale warmup output=%g",
          (double)((float *)bufs[2])[0]);

    /* Cycle 1: auto detection, sync path (no explicit purge). */
    if (make_stale_buffers(sctx, core, p) != 1) {
        CHECK(0, "allocator never returned same VA with changed IOVA");
        goto stale_cleanup;
    }
    bufs[0] = (void *)(uintptr_t)p[0];
    bufs[1] = (void *)(uintptr_t)p[1];
    bufs[2] = (void *)(uintptr_t)p[2];
    fill_f32(bufs[0], 1024, 4.0f);
    fill_f32(bufs[1], 1024, 5.0f);
    fill_f32(bufs[2], 1024, 0.0f);
    hb_bpu_mem_cache_flush(p[0], (uint64_t)sz, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush(p[1], (uint64_t)sz, BPU_MEM_CLEAN);
    s600_cache_stats_t st0, st1;
    CHECK(s600_get_cache_stats(sctx, &st0) == 0, "stale stats0");
    CHECK(s600_run_ext_ex(sctx, &s600_kernel_vpu_mul, bufs, 3, 0x3, 0x4,
                          NULL) == 0, "stale auto-sync run");
    CHECK(s600_get_cache_stats(sctx, &st1) == 0, "stale stats1");
    CHECK(closef(((float *)bufs[2])[0], 20.0f),
          "auto-detect sync output=%g (expected 20, stale IOVA would give 6/0)",
          (double)((float *)bufs[2])[0]);
    CHECK(st1.rebinds > st0.rebinds,
          "auto-detect sync did not count a rebind (%llu -> %llu)",
          (unsigned long long)st0.rebinds, (unsigned long long)st1.rebinds);
    printf("  auto-detect sync: output=%.1f rebinds %llu->%llu\n",
           (double)((float *)bufs[2])[0],
           (unsigned long long)st0.rebinds, (unsigned long long)st1.rebinds);

    /* Cycle 2: auto detection on async ext path (no explicit purge). */
    if (make_stale_buffers(sctx, core, p) != 1) {
        CHECK(0, "cycle2 allocator never returned same VA with changed IOVA");
        goto stale_cleanup;
    }
    bufs[0] = (void *)(uintptr_t)p[0];
    bufs[1] = (void *)(uintptr_t)p[1];
    bufs[2] = (void *)(uintptr_t)p[2];
    fill_f32(bufs[0], 1024, 6.0f);
    fill_f32(bufs[1], 1024, 7.0f);
    fill_f32(bufs[2], 1024, 0.0f);
    hb_bpu_mem_cache_flush(p[0], (uint64_t)sz, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush(p[1], (uint64_t)sz, BPU_MEM_CLEAN);
    s600_stream *sst = s600_stream_create(sctx);
    CHECK(sst != NULL, "stale async stream create");
    if (sst) {
        CHECK(s600_run_ext_async(sst, &s600_kernel_vpu_mul, bufs, 3, 0x3, 0x4)
              == 0, "stale auto-async enqueue");
        CHECK(s600_stream_sync(sst) == 0, "stale auto-async sync");
        CHECK(closef(((float *)bufs[2])[0], 42.0f),
              "auto-detect async output=%g (expected 42)",
              (double)((float *)bufs[2])[0]);
        printf("  auto-detect async: output=%.1f\n",
               (double)((float *)bufs[2])[0]);
        CHECK(s600_stream_destroy(sst) == 0, "stale async stream destroy");
    }

    /* Cycle 3: explicit s600_purge_bindings() removes EXT sessions/bindings
     * (and their tasks) without touching the core/image; next run rebuilds. */
    if (make_stale_buffers(sctx, core, p) != 1) {
        CHECK(0, "cycle3 allocator never returned same VA with changed IOVA");
        goto stale_cleanup;
    }
    bufs[0] = (void *)(uintptr_t)p[0];
    bufs[1] = (void *)(uintptr_t)p[1];
    bufs[2] = (void *)(uintptr_t)p[2];
    s600_cache_stats_t sp;
    CHECK(s600_get_cache_stats(sctx, &sp) == 0, "purge pre-stats");
    CHECK(sp.nsessions > 0 && sp.ntasks > 0, "expected cached EXT session/tasks");
    CHECK(s600_purge_bindings(sctx) == 0, "purge bindings");
    CHECK(s600_get_cache_stats(sctx, &sp) == 0, "purge post-stats");
    CHECK(sp.nsessions == 0, "purge left %u sessions", sp.nsessions);
    CHECK(sp.ntasks == 0, "purge left %llu tasks",
          (unsigned long long)sp.ntasks);
    fill_f32(bufs[0], 1024, 8.0f);
    fill_f32(bufs[1], 1024, 9.0f);
    fill_f32(bufs[2], 1024, 0.0f);
    hb_bpu_mem_cache_flush(p[0], (uint64_t)sz, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush(p[1], (uint64_t)sz, BPU_MEM_CLEAN);
    CHECK(s600_run_ext_ex(sctx, &s600_kernel_vpu_mul, bufs, 3, 0x3, 0x4,
                          NULL) == 0, "post-purge run");
    CHECK(closef(((float *)bufs[2])[0], 72.0f), "post-purge output=%g",
          (double)((float *)bufs[2])[0]);
    printf("  explicit purge: nsessions/ntasks cleared, output=%.1f\n",
           (double)((float *)bufs[2])[0]);

    /* Cycle 4: purge with an in-flight async job must drain it before
     * freeing the binding/task (result must still be produced). */
    fill_f32(bufs[0], 1024, 10.0f);
    fill_f32(bufs[1], 1024, 11.0f);
    fill_f32(bufs[2], 1024, 0.0f);
    hb_bpu_mem_cache_flush(p[0], (uint64_t)sz, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush(p[1], (uint64_t)sz, BPU_MEM_CLEAN);
    s600_stream *pst = s600_stream_create(sctx);
    CHECK(pst != NULL, "purge-inflight stream create");
    if (pst) {
        CHECK(s600_run_ext_async(pst, &s600_kernel_vpu_mul, bufs, 3, 0x3, 0x4)
              == 0, "purge-inflight enqueue");
        CHECK(s600_purge_bindings(sctx) == 0,
              "purge with in-flight async job");
        CHECK(closef(((float *)bufs[2])[0], 110.0f),
              "purge-inflight output=%g (expected 110)",
              (double)((float *)bufs[2])[0]);
        printf("  purge with in-flight job: output=%.1f\n",
               (double)((float *)bufs[2])[0]);
        CHECK(s600_stream_destroy(pst) == 0, "purge-inflight stream destroy");
    }

stale_cleanup:
    for (int j = 0; j < 3; ++j)
        if (p[j]) hb_bpu_mem_free(p[j]);
    s600_close(sctx);
}

static void test_queue_backpressure(void)
{
    printf("\n== queue backpressure: prewarmed >64 async ext + multistream + "
           "copy ring (S600_MAX_INFLIGHT=%d) ==\n", S600_MAX_INFLIGHT);
    enum { N = 112 };
    const size_t set_bytes = 3 * 4096;
    s600_ctx *qctx = s600_open();
    s600_stream *qst = qctx ? s600_stream_create(qctx) : NULL;
    unsigned char *arena = bpu_alloc0((size_t)N * set_bytes);
    CHECK(qctx && qst && arena, "queue test setup failed");
    if (!qctx || !qst || !arena) {
        if (qst) s600_stream_destroy(qst);
        if (qctx) s600_close(qctx);
        bpu_free(arena);
        return;
    }
    memset(arena, 0, (size_t)N * set_bytes);
    for (int i = 0; i < N; ++i) {
        unsigned char *base = arena + (size_t)i * set_bytes;
        float *a = (float *)base;
        float *b = (float *)(base + 4096);
        float *o = (float *)(base + 8192);
        for (int t = 0; t < 1024; ++t) {
            a[t] = 2.0f + (float)(i % 5);
            b[t] = 3.0f;
            o[t] = 0.0f;
        }
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, 4096, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, 4096, BPU_MEM_CLEAN);
    }
    /* Warm up all N pointer sets synchronously so their bindings/tasks are
     * already cached.  Only then can enqueueing outrun the 64-deep hardware
     * queue and exercise the runtime's in-flight backpressure. */
    for (int i = 0; i < N; ++i) {
        unsigned char *base = arena + (size_t)i * set_bytes;
        void *bufs[3] = { base, base + 4096, base + 8192 };
        CHECK(s600_run_ext_ex(qctx, &s600_kernel_vpu_mul, bufs, 3, 0, 0,
                              NULL) == 0, "queue warmup %d failed", i);
    }
    double t0 = now_ms();
    int enq_bad = 0;
    for (int i = 0; i < N; ++i) {
        unsigned char *base = arena + (size_t)i * set_bytes;
        void *bufs[3] = { base, base + 4096, base + 8192 };
        if (s600_run_ext_async(qst, &s600_kernel_vpu_mul, bufs, 3, 0, 0) != 0)
            enq_bad++;
    }
    CHECK(enq_bad == 0, "%d/%d async enqueues failed", enq_bad, N);
    CHECK(s600_stream_sync(qst) == 0, "queue stress stream sync");
    double t1 = now_ms();
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        unsigned char *base = arena + (size_t)i * set_bytes;
        float exp = (2.0f + (float)(i % 5)) * 3.0f;
        if (!closef(((float *)(base + 8192))[0], exp))
            bad++;
    }
    CHECK(bad == 0, "queue stress outputs bad=%d/%d", bad, N);
    printf("  single stream ext: %d tasks enqueued (cap=%d), wall %.2f ms, "
           "bad=%d\n", N, S600_MAX_INFLIGHT > 56 ? 56 : S600_MAX_INFLIGHT,
           t1 - t0, bad);

    /* Two streams on the same ctx: enqueues alternate between them; both
     * must complete and all outputs must be correct. */
    s600_stream *qst2 = s600_stream_create(qctx);
    CHECK(qst2 != NULL, "second stream create");
    if (qst2) {
        for (int i = 0; i < N; ++i) {
            unsigned char *base = arena + (size_t)i * set_bytes;
            void *bufs[3] = { base, base + 4096, base + 8192 };
            s600_stream *st = (i & 1) ? qst2 : qst;
            if (s600_run_ext_async(st, &s600_kernel_vpu_mul, bufs, 3, 0, 0) != 0)
                enq_bad++;
        }
        CHECK(enq_bad == 0, "multistream async enqueues failed=%d", enq_bad);
        CHECK(s600_stream_sync(qst) == 0, "multistream sync st");
        CHECK(s600_stream_sync(qst2) == 0, "multistream sync st2");
        bad = 0;
        for (int i = 0; i < N; ++i) {
            unsigned char *base = arena + (size_t)i * set_bytes;
            float exp = (2.0f + (float)(i % 5)) * 3.0f;
            if (!closef(((float *)(base + 8192))[0], exp))
                bad++;
        }
        CHECK(bad == 0, "multistream outputs bad=%d/%d", bad, N);
        printf("  two streams shared ctx: %d tasks, bad=%d\n", N, bad);
        CHECK(s600_stream_destroy(qst2) == 0, "destroy second stream");
    }

    /* Copy-path async stress: 80 submissions through the 4-slot ring. */
    enum { NCOPY = 80 };
    float *in0 = malloc((size_t)NCOPY * 1024 * sizeof(float));
    float *in1 = malloc((size_t)NCOPY * 1024 * sizeof(float));
    float *out = malloc((size_t)NCOPY * 1024 * sizeof(float));
    CHECK(in0 && in1 && out, "copy stress host alloc");
    if (in0 && in1 && out) {
        for (int i = 0; i < NCOPY; ++i) {
            for (int t = 0; t < 1024; ++t) {
                in0[(size_t)i * 1024 + t] = 2.0f + (float)(i % 4);
                in1[(size_t)i * 1024 + t] = 4.0f;
                out[(size_t)i * 1024 + t] = 0.0f;
            }
        }
        int copy_bad = 0;
        for (int i = 0; i < NCOPY; ++i) {
            void *ins[2] = { in0 + (size_t)i * 1024, in1 + (size_t)i * 1024 };
            if (s600_run_async(qst, &s600_kernel_vpu_mul, ins, 2,
                               out + (size_t)i * 1024, 4096) != 0)
                copy_bad++;
        }
        CHECK(copy_bad == 0, "copy async enqueues failed=%d", copy_bad);
        CHECK(s600_stream_sync(qst) == 0, "copy async sync");
        bad = 0;
        for (int i = 0; i < NCOPY; ++i) {
            float exp = (2.0f + (float)(i % 4)) * 4.0f;
            if (!closef(out[(size_t)i * 1024], exp))
                bad++;
        }
        CHECK(bad == 0, "copy async outputs bad=%d/%d", bad, NCOPY);
        printf("  copy ring async: %d tasks, bad=%d\n", NCOPY, bad);
    }
    free(in0);
    free(in1);
    free(out);

    CHECK(s600_stream_destroy(qst) == 0, "destroy queue stream");
    s600_close(qctx);
    bpu_free(arena);
}

#define BENCH_LAYERS 28
#define BENCH_REPS 3
#define BENCH_PREP_US 50
#define BENCH_MM64_SETS 12
#define BENCH_MM128_SETS 6
#define BENCH_MUL_SETS 2
#define BENCH_EXP_SETS 4
#define BENCH_ADD_SETS 2

typedef struct {
    unsigned char *arena;
    size_t arena_bytes;
    void *bufs[16][3];
    int nbuf;
    int nsets;
    size_t bsz;
} bench_pool_t;

static int bench_pool_init(bench_pool_t *p, int nsets, int nbuf, size_t bsz,
                           int fill_mode)
{
    memset(p, 0, sizeof(*p));
    p->nbuf = nbuf;
    p->nsets = nsets;
    p->bsz = bsz;
    p->arena_bytes = (size_t)nsets * (size_t)nbuf * bsz;
    p->arena = bpu_alloc0(p->arena_bytes);
    if (!p->arena)
        return -1;
    memset(p->arena, 0, p->arena_bytes);
    for (int i = 0; i < nsets; ++i) {
        for (int j = 0; j < nbuf; ++j) {
            p->bufs[i][j] = p->arena + ((size_t)i * nbuf + j) * bsz;
            float *f = (float *)p->bufs[i][j];
            size_t nf = bsz / sizeof(float);
            if (fill_mode == 1) {
                /* TAE: small finite values */
                fill_f32(f, nf, 0.1f);
            } else if (fill_mode == 2) {
                /* binary VPU: 2*3 */
                fill_f32(f, nf, j == 0 ? 2.0f : (j == 1 ? 3.0f : 0.0f));
            } else if (fill_mode == 3) {
                /* unary VPU: 0 -> exp=1 */
                fill_f32(f, nf, j == 0 ? 0.0f : 0.0f);
            }
        }
    }
    return 0;
}

static void bench_pool_free(bench_pool_t *p)
{
    bpu_free(p->arena);
    p->arena = NULL;
}

typedef struct {
    bench_pool_t mm64, mm128, mul, exp, add;
    float *copy_in0[BENCH_MUL_SETS];
    float *copy_in1[BENCH_MUL_SETS];
    float *copy_out[BENCH_MUL_SETS];
} bench_data_t;

static int bench_data_init(bench_data_t *d)
{
    memset(d, 0, sizeof(*d));
    if (bench_pool_init(&d->mm64, BENCH_MM64_SETS, 3, S600_TAE_MM64_BYTES, 1))
        return -1;
    if (bench_pool_init(&d->mm128, BENCH_MM128_SETS, 3, S600_TAE_MM128_BYTES, 1))
        return -1;
    if (bench_pool_init(&d->mul, BENCH_MUL_SETS, 3, 4096, 2))
        return -1;
    if (bench_pool_init(&d->exp, BENCH_EXP_SETS, 2, 4096, 3))
        return -1;
    if (bench_pool_init(&d->add, BENCH_ADD_SETS, 3, 4096, 2))
        return -1;
    for (int i = 0; i < BENCH_MUL_SETS; ++i) {
        d->copy_in0[i] = calloc(1024, sizeof(float));
        d->copy_in1[i] = calloc(1024, sizeof(float));
        d->copy_out[i] = calloc(1024, sizeof(float));
        if (!d->copy_in0[i] || !d->copy_in1[i] || !d->copy_out[i])
            return -1;
        fill_f32(d->copy_in0[i], 1024, 2.0f);
        fill_f32(d->copy_in1[i], 1024, 3.0f);
    }
    return 0;
}

static void bench_data_free(bench_data_t *d)
{
    bench_pool_free(&d->mm64);
    bench_pool_free(&d->mm128);
    bench_pool_free(&d->mul);
    bench_pool_free(&d->exp);
    bench_pool_free(&d->add);
    for (int i = 0; i < BENCH_MUL_SETS; ++i) {
        free(d->copy_in0[i]);
        free(d->copy_in1[i]);
        free(d->copy_out[i]);
    }
}

/* One Qwen3-like layer: TAE mm64 x12 (4 projections x3 terms), TAE mm128 x6
 * (2 attention/bmm projections x3 terms), VPU mul ext x2 + copy x2, exp x4,
 * add x2 = 28 dispatches.  With per-kernel relocation tables all five images
 * live in distinct arena slots, so the dispatches are interleaved and queued
 * back-to-back across different kernels with no image-switch drain; one
 * stream sync completes the whole token. */
static int bench_one_token(s600_ctx *ctx, s600_stream *st, bench_data_t *d,
                           int async_mode, int verify)
{
    for (int layer = 0; layer < BENCH_LAYERS; ++layer) {
        for (int k = 0; k < BENCH_MM128_SETS; ++k) {
            int rc;
            /* 2 TAE mm64 terms */
            for (int j = 0; j < 2; ++j) {
                int i = 2 * k + j;
                host_prep_us(BENCH_PREP_US);
                if (async_mode)
                    rc = s600_run_ext_async(st, &s600_kernel_tae_mm64_si8,
                                            d->mm64.bufs[i], 3, 0, 1ull << 2);
                else
                    rc = s600_run_ext_ex(ctx, &s600_kernel_tae_mm64_si8,
                                         d->mm64.bufs[i], 3, 0, 1ull << 2,
                                         NULL);
                if (rc)
                    return -1;
            }
            /* 1 TAE mm128 term */
            host_prep_us(BENCH_PREP_US);
            if (async_mode)
                rc = s600_run_ext_async(st, &s600_kernel_tae_mm128_si8,
                                        d->mm128.bufs[k], 3, 0, 1ull << 2);
            else
                rc = s600_run_ext_ex(ctx, &s600_kernel_tae_mm128_si8,
                                     d->mm128.bufs[k], 3, 0, 1ull << 2, NULL);
            if (rc)
                return -1;
            /* VPU mul ext + copy for the first two iterations */
            if (k < BENCH_MUL_SETS) {
                host_prep_us(BENCH_PREP_US);
                if (async_mode)
                    rc = s600_run_ext_async(st, &s600_kernel_vpu_mul,
                                            d->mul.bufs[k], 3, 0, 1ull << 2);
                else
                    rc = s600_run_ext_ex(ctx, &s600_kernel_vpu_mul,
                                         d->mul.bufs[k], 3, 0, 1ull << 2,
                                         NULL);
                if (rc)
                    return -1;
                host_prep_us(BENCH_PREP_US);
                void *ins[2] = { d->copy_in0[k], d->copy_in1[k] };
                if (async_mode)
                    rc = s600_run_async(st, &s600_kernel_vpu_mul, ins, 2,
                                        d->copy_out[k], 4096);
                else
                    rc = s600_run(ctx, &s600_kernel_vpu_mul,
                                  (const void *const *)ins, 2,
                                  d->copy_out[k], 4096, NULL);
                if (rc)
                    return -1;
            }
            /* VPU exp for the first four iterations */
            if (k < BENCH_EXP_SETS) {
                host_prep_us(BENCH_PREP_US);
                if (async_mode)
                    rc = s600_run_ext_async(st, &s600_kernel_vpu_exp,
                                            d->exp.bufs[k], 2, 0, 1ull << 1);
                else
                    rc = s600_run_ext_ex(ctx, &s600_kernel_vpu_exp,
                                         d->exp.bufs[k], 2, 0, 1ull << 1,
                                         NULL);
                if (rc)
                    return -1;
            }
            /* VPU add for the first two iterations */
            if (k < BENCH_ADD_SETS) {
                host_prep_us(BENCH_PREP_US);
                if (async_mode)
                    rc = s600_run_ext_async(st, &s600_kernel_vpu_add,
                                            d->add.bufs[k], 3, 0, 1ull << 2);
                else
                    rc = s600_run_ext_ex(ctx, &s600_kernel_vpu_add,
                                         d->add.bufs[k], 3, 0, 1ull << 2,
                                         NULL);
                if (rc)
                    return -1;
            }
        }
    }
    if (async_mode) {
        if (s600_stream_sync(st) != 0)
            return -1;
    }
    if (verify) {
        for (int i = 0; i < BENCH_MUL_SETS; ++i) {
            float *mout = (float *)d->mul.bufs[i][2];
            if (!closef(mout[0], 6.0f) || !closef(d->copy_out[i][0], 6.0f))
                return -1;
        }
        for (int i = 0; i < BENCH_EXP_SETS; ++i) {
            float *eout = (float *)d->exp.bufs[i][1];
            if (!closef(eout[0], 1.0f))
                return -1;
        }
        for (int i = 0; i < BENCH_ADD_SETS; ++i) {
            float *aout = (float *)d->add.bufs[i][2];
            if (!closef(aout[0], 5.0f))
                return -1;
        }
    }
    return 0;
}

static void bench_qwen3_like(void)
{
    printf("\n== Qwen3-like mixed sequence: sync vs async ==\n");
    printf("  per layer: TAE mm64 x12 (4 projections x3 terms) + "
           "TAE mm128 x6 (2 bmm x3) + VPU mul ext x2 + copy x2 + "
           "exp x4 + add x2 = 28 dispatches, interleaved across 5 arena slots\n");
    printf("  host prep %d us before every enqueue; %d layers/token; %d reps\n",
           BENCH_PREP_US, BENCH_LAYERS, BENCH_REPS);
    bench_data_t data;
    if (bench_data_init(&data) != 0) {
        fprintf(stderr, "bench data init failed\n");
        g_fails++;
        return;
    }
    s600_ctx *cs = s600_open();
    s600_ctx *ca = s600_open();
    s600_stream *st = s600_stream_create(ca);
    if (!cs || !ca || !st) {
        fprintf(stderr, "bench ctx/stream create failed\n");
        g_fails++;
        return;
    }
    /* warmup (also creates copy ring slots / TAE sessions) */
    if (bench_one_token(cs, NULL, &data, 0, 1) != 0 ||
        bench_one_token(ca, st, &data, 1, 1) != 0) {
        fprintf(stderr, "bench warmup failed\n");
        g_fails++;
        return;
    }
    double sync_ms = 0.0, async_ms = 0.0;
    for (int r = 0; r < BENCH_REPS; ++r) {
        double t0 = now_ms();
        if (bench_one_token(cs, NULL, &data, 0, 0) != 0) {
            fprintf(stderr, "sync bench failed\n");
            g_fails++;
            return;
        }
        double t1 = now_ms();
        if (bench_one_token(ca, st, &data, 1, 0) != 0) {
            fprintf(stderr, "async bench failed\n");
            g_fails++;
            return;
        }
        double t2 = now_ms();
        sync_ms += t1 - t0;
        async_ms += t2 - t1;
    }
    sync_ms /= BENCH_REPS;
    async_ms /= BENCH_REPS;
    int dispatches = BENCH_LAYERS * 28;
    printf("  dispatches/token=%d; host prep/token=%.1f ms\n", dispatches,
           (double)dispatches * BENCH_PREP_US / 1000.0);
    printf("  sync : %.2f ms/token (%.1f us/dispatch)\n", sync_ms,
           sync_ms * 1000.0 / dispatches);
    printf("  async: %.2f ms/token (%.1f us/dispatch)\n", async_ms,
           async_ms * 1000.0 / dispatches);
    printf("  speedup: %.1f%% (async %.2f ms faster/token)\n",
           sync_ms > 0 ? (sync_ms - async_ms) / sync_ms * 100.0 : 0.0,
           sync_ms - async_ms);
    s600_cache_stats_t ss, as;
    s600_get_cache_stats(cs, &ss);
    s600_get_cache_stats(ca, &as);
    printf("  sync  stats: hits=%llu misses=%llu binding_builds=%llu "
           "rebinds=%llu task_evictions=%llu nsessions=%u ntasks=%llu\n",
           (unsigned long long)ss.hits, (unsigned long long)ss.misses,
           (unsigned long long)ss.binding_builds,
           (unsigned long long)ss.rebinds,
           (unsigned long long)ss.task_evictions, ss.nsessions,
           (unsigned long long)ss.ntasks);
    printf("  async stats: hits=%llu misses=%llu binding_builds=%llu "
           "rebinds=%llu task_evictions=%llu nsessions=%u ntasks=%llu\n",
           (unsigned long long)as.hits, (unsigned long long)as.misses,
           (unsigned long long)as.binding_builds,
           (unsigned long long)as.rebinds,
           (unsigned long long)as.task_evictions, as.nsessions,
           (unsigned long long)as.ntasks);
    s600_stream_destroy(st);
    s600_close(cs);
    s600_close(ca);
    bench_data_free(&data);
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    s600_stream *st = s600_stream_create(ctx);
    if (!st) {
        fprintf(stderr, "s600_stream_create failed\n");
        return 1;
    }
    test_dependency_chain(ctx, st);
    test_same_pointer_set(ctx, st);
    test_image_alternation(ctx, st);
    test_cross_kernel_dependency(ctx, st);
    test_legacy_arena_interop(ctx, st);
    test_hash_stale_after_reset(ctx);
    test_cache_maintenance_modes(ctx, st);
    test_cacheable_masks(ctx, st);
    test_copy_ring(ctx, st);
    test_mix_sync_async(ctx, st);
    test_multistream(ctx);
    test_errors(ctx, st);
    test_async_task_budget(ctx);
    test_queue_backpressure();
    test_stale_binding_iova();
    test_destroy_reset_close();
    bench_qwen3_like();

    CHECK(s600_stream_destroy(st) == 0, "destroy main stream");
    s600_cache_stats_t stats;
    CHECK(s600_get_cache_stats(ctx, &stats) == 0, "stats");
    printf("\nasync stats: hits=%llu misses=%llu builds=%llu binding_builds=%llu "
           "rebinds=%llu task_evictions=%llu nsessions=%u ntasks=%llu\n",
           (unsigned long long)stats.hits, (unsigned long long)stats.misses,
           (unsigned long long)stats.builds,
           (unsigned long long)stats.binding_builds,
           (unsigned long long)stats.rebinds,
           (unsigned long long)stats.task_evictions, stats.nsessions,
           (unsigned long long)stats.ntasks);
    s600_close(ctx);
    if (g_fails == 0) {
        printf("ASYNC TEST PASS\n");
        return 0;
    }
    printf("ASYNC TEST FAIL (failures=%d)\n", g_fails);
    return 1;
}
