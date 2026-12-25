/* tests/test_runtime_engine.c
 *
 * Runtime engine tests: unified BPU memory manager, device copy engine,
 * events and prebuilt device command graphs.
 *
 * Build: make bin/tests/test_runtime_engine
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <pthread.h>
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

static void *dev_alloc(size_t bytes, uint32_t flags, s600_mem_category_t cat)
{
    return s600_mem_alloc(bytes, flags, cat);
}

/* ------------------------------------------------------------------ */
/* 1) unified BPU memory manager                                       */
/* ------------------------------------------------------------------ */
static void *mem_thread_main(void *arg)
{
    int id = (int)(intptr_t)arg;
    for (int i = 0; i < 100; ++i) {
        size_t sz = (i & 1) ? 4096u : 8192u;
        s600_mem_category_t cat = (s600_mem_category_t)(
            S600_MEM_CAT_ACTIVATION + (id & 1));
        void *p = s600_mem_alloc(sz, 0, cat);
        if (!p)
            return (void *)(intptr_t)1;
        memset(p, (unsigned char)(i + id), 64);
        if (s600_mem_free(p) != 0)
            return (void *)(intptr_t)2;
    }
    return NULL;
}

static void test_mem_manager(void)
{
    printf("\n== unified BPU memory manager ==\n");
    s600_mem_stats_t s0, s1, s2;
    CHECK(s600_mem_stats(&s0) == 0, "mem stats0");
    CHECK(s600_mem_stats(NULL) == -1, "mem stats NULL should fail");

    CHECK(s600_mem_alloc(0, 0, S600_MEM_CAT_USER) == NULL,
          "zero-size alloc should fail");
    CHECK(s600_mem_alloc(4096, 0, (s600_mem_category_t)999) == NULL,
          "invalid category should fail");

    /* keep runtime thread's arrays initialized below */
    s600_mem_set_pool_limit(1u * 1024u * 1024u);
    void *w = s600_mem_alloc(8192, S600_MEM_FLAG_NON_CACHEABLE,
                             S600_MEM_CAT_WEIGHT);
    void *kv = s600_mem_alloc(16384, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_KV);
    CHECK(w && kv, "weight/KV allocation");
    CHECK(s600_mem_stats(&s1) == 0, "mem stats1");
    CHECK(s1.in_use_bytes >= s0.in_use_bytes + 24576,
          "in_use did not grow by weight+KV (%llu -> %llu)",
          (unsigned long long)s0.in_use_bytes,
          (unsigned long long)s1.in_use_bytes);
    CHECK(s1.cat[S600_MEM_CAT_WEIGHT].in_use_bytes >= 8192,
          "weight category not accounted");
    CHECK(s1.cat[S600_MEM_CAT_KV].in_use_bytes >= 16384,
          "KV category not accounted");
    CHECK(s1.peak_in_use_bytes >= s1.in_use_bytes, "peak below current");
    CHECK(s1.n_allocs >= s0.n_allocs + 2, "n_allocs");

    CHECK(s600_mem_free(w) == 0, "free weight");
    CHECK(s600_mem_free(kv) == 0, "free KV");
    CHECK(s600_mem_stats(&s2) == 0, "mem stats2");
    CHECK(s2.pooled_bytes >= 24576, "freed blocks not pooled (%llu)",
          (unsigned long long)s2.pooled_bytes);
    uint64_t reuses0 = s2.n_reuses;
    void *w2 = s600_mem_alloc(8192, S600_MEM_FLAG_NON_CACHEABLE,
                              S600_MEM_CAT_WEIGHT);
    CHECK(w2 == w, "pool did not reuse the 8KiB block at the same address");
    CHECK(s600_mem_stats(&s2) == 0, "mem stats after reuse");
    CHECK(s2.n_reuses > reuses0, "n_reuses did not increment");
    CHECK(s600_mem_free(w2) == 0, "free reused weight");
    void *kv2 = s600_mem_alloc(16384, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_KV);
    CHECK(kv2 == kv, "pool did not reuse the 16KiB block");
    CHECK(s600_mem_free(kv2) == 0, "free reused KV");

    /* Raw libbpu pointer must not be accepted by s600_mem_free. */
    bpu_addr_t raw = hb_bpu_mem_alloc(4096, 0);
    CHECK(raw != 0, "raw alloc");
    CHECK(s600_mem_free((void *)(uintptr_t)raw) == -1,
          "s600_mem_free must reject raw hb_bpu_mem_alloc pointer");
    hb_bpu_mem_free(raw);

    /* Hard limit + OOM diagnostics; purge pool first so no pooled block
     * can satisfy the request. */
    CHECK(s600_mem_purge_pool() == 0, "purge pool");
    CHECK(s600_mem_stats(&s2) == 0, "stats before limit");
    CHECK(s2.pooled_bytes == 0, "pool not empty after purge");
    uint64_t limit = s2.mapped_bytes + 1024;
    CHECK(s600_mem_set_limit(limit) == 0, "set limit");
    uint64_t oom0 = s2.n_oom;
    void *over = s600_mem_alloc(4096, 0, S600_MEM_CAT_USER);
    CHECK(over == NULL, "alloc above limit unexpectedly succeeded");
    CHECK(s600_mem_stats(&s2) == 0, "stats after OOM");
    CHECK(s2.n_oom == oom0 + 1, "n_oom did not increment");
    CHECK(s600_mem_set_limit(0) == 0, "clear limit");

    /* Runtime internal allocations (arena/blob/COPY) are tracked. */
    uint64_t base_after_runtime = 0;
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "ctx open");
    if (ctx) {
        void *a = dev_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        void *b = dev_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        void *o = dev_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        fill_f32(a, 1024, 2.0f);
        fill_f32(b, 1024, 3.0f);
        fill_f32(o, 1024, 0.0f);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, 4096, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, 4096, BPU_MEM_CLEAN);
        void *bufs[3] = { a, b, o };
        CHECK(s600_run_ext_ex(ctx, &s600_kernel_vpu_mul, bufs, 3, 0x3, 0x4,
                              NULL) == 0, "mem test ext run");
        s600_mem_stats_t sr;
        CHECK(s600_mem_stats(&sr) == 0, "stats with runtime");
        CHECK(sr.cat[S600_MEM_CAT_ARENA].in_use_bytes >= 4u * 1024u * 1024u,
              "arena not accounted (%llu)",
              (unsigned long long)sr.cat[S600_MEM_CAT_ARENA].in_use_bytes);
        CHECK(sr.cat[S600_MEM_CAT_BLOB].in_use_bytes > 0,
              "blob pool not accounted");
        CHECK(sr.mapped_bytes >= sr.in_use_bytes, "mapped < in_use");
        CHECK(closef(((float *)o)[0], 6.0f), "mem ext output");
        s600_close(ctx);
        CHECK(s600_mem_stats(&sr) == 0, "stats after close");
        printf("  categories: weight=%llu kv=%llu arena=%llu blob=%llu "
               "copy=%llu; in_use=%llu pooled=%llu peak=%llu\n",
               (unsigned long long)sr.cat[S600_MEM_CAT_WEIGHT].in_use_bytes,
               (unsigned long long)sr.cat[S600_MEM_CAT_KV].in_use_bytes,
               (unsigned long long)sr.cat[S600_MEM_CAT_ARENA].in_use_bytes,
               (unsigned long long)sr.cat[S600_MEM_CAT_BLOB].in_use_bytes,
               (unsigned long long)sr.cat[S600_MEM_CAT_COPY].in_use_bytes,
               (unsigned long long)sr.in_use_bytes,
               (unsigned long long)sr.pooled_bytes,
               (unsigned long long)sr.peak_in_use_bytes);
        void *frees[3] = { a, b, o };
        for (int i = 0; i < 3; ++i)
            CHECK(s600_mem_free(frees[i]) == 0, "free mem test buffer %d", i);
        s600_mem_stats_t sb;
        CHECK(s600_mem_stats(&sb) == 0, "stats baseline");
        base_after_runtime = sb.in_use_bytes;
    }

    /* Thread safety: 4 threads doing alloc/free concurrently. */
    pthread_t th[4];
    for (int i = 0; i < 4; ++i)
        pthread_create(&th[i], NULL, mem_thread_main, (void *)(intptr_t)i);
    for (int i = 0; i < 4; ++i) {
        void *r = NULL;
        pthread_join(th[i], &r);
        CHECK(r == NULL, "mem worker %d failed rc=%ld", i, (long)(intptr_t)r);
    }
    CHECK(s600_mem_set_pool_limit(16u * 1024u * 1024u) == 0,
          "restore pool limit");
    s600_mem_stats_t se;
    CHECK(s600_mem_stats(&se) == 0, "final mem stats");
    CHECK(se.in_use_bytes <= base_after_runtime + 4096u,
          "leaked in_use bytes after mem test: %llu (base %llu)",
          (unsigned long long)se.in_use_bytes,
          (unsigned long long)base_after_runtime);
    printf("  allocs=%llu frees=%llu reuses=%llu oom=%llu in_use=%llu "
           "pooled=%llu peak=%llu\n",
           (unsigned long long)se.n_allocs, (unsigned long long)se.n_frees,
           (unsigned long long)se.n_reuses, (unsigned long long)se.n_oom,
           (unsigned long long)se.in_use_bytes,
           (unsigned long long)se.pooled_bytes,
           (unsigned long long)se.peak_in_use_bytes);
}

/* ------------------------------------------------------------------ */
/* 2) device copy engine                                               */
/* ------------------------------------------------------------------ */
static void test_copy_engine(void)
{
    printf("\n== device copy engine (DMA / gather / stream ordering) ==\n");
    const size_t sz = 4096;
    s600_ctx *ctx = s600_open();
    s600_stream *st = ctx ? s600_stream_create(ctx) : NULL;
    CHECK(ctx && st, "copy ctx/stream");
    if (!ctx || !st) {
        if (st) s600_stream_destroy(st);
        if (ctx) s600_close(ctx);
        return;
    }
    void *src = dev_alloc(65536, S600_MEM_FLAG_NON_CACHEABLE, S600_MEM_CAT_USER);
    void *dst = dev_alloc(65536, S600_MEM_FLAG_NON_CACHEABLE, S600_MEM_CAT_USER);
    void *a = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    void *b = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    void *o = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    void *d = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    CHECK(src && dst && a && b && o && d, "copy buffers alloc");
    if (!(src && dst && a && b && o && d))
        goto copy_done;

    unsigned char *sp = src, *dp = dst;
    for (size_t i = 0; i < 65536; ++i)
        sp[i] = (unsigned char)(i * 13u + 7u);
    memset(dp, 0, 65536);
    CHECK(s600_copy(ctx, dst, src, 65536) == 0, "sync copy");
    CHECK(memcmp(sp, dp, 65536) == 0, "sync copy mismatch");
    for (size_t i = 0; i < 65536; ++i)
        sp[i] = (unsigned char)(i * 29u + 3u);
    memset(dp, 0, 65536);
    CHECK(s600_copy_async(st, dst, src, 65536) == 0, "async copy enqueue");
    CHECK(s600_stream_sync(st) == 0, "async copy sync");
    CHECK(memcmp(sp, dp, 65536) == 0, "async copy mismatch");

    /* Embedding gather: 4 rows x 1024B, select rows 3,1,0. */
    const size_t row = 1024;
    void *table = dev_alloc(4 * row, 0, S600_MEM_CAT_USER);
    void *gout = dev_alloc(3 * row, 0, S600_MEM_CAT_USER);
    CHECK(table && gout, "gather alloc");
    if (table && gout) {
        for (size_t r = 0; r < 4; ++r) {
            unsigned char *rp = (unsigned char *)table + r * row;
            memset(rp, (int)(0x10 + r), row);
        }
        uint64_t idx[3] = { 3, 1, 0 };
        memset(gout, 0, 3 * row);
        CHECK(s600_gather_rows(ctx, gout, table, idx, 3, row) == 0,
              "sync gather");
        CHECK(((unsigned char *)gout)[0] == 0x13 &&
              ((unsigned char *)gout)[row] == 0x11 &&
              ((unsigned char *)gout)[2 * row] == 0x10,
              "sync gather mismatch");
        uint64_t idx2[3] = { 2, 3, 1 };
        CHECK(s600_gather_rows_async(st, gout, table, idx2, 3, row) == 0,
              "async gather enqueue");
        CHECK(s600_stream_sync(st) == 0, "async gather sync");
        CHECK(((unsigned char *)gout)[0] == 0x12 &&
              ((unsigned char *)gout)[row] == 0x13 &&
              ((unsigned char *)gout)[2 * row] == 0x11,
              "async gather mismatch");
        CHECK(s600_mem_free(table) == 0 && s600_mem_free(gout) == 0,
              "gather free");
    }

    /* Copy before a BPU task: task must wait for the copied input. */
    fill_f32(src, 1024, 4.0f);
    fill_f32(b, 1024, 5.0f);
    fill_f32(a, 1024, 0.0f);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
    CHECK(s600_copy_async(st, a, src, sz) == 0, "copy->BPU copy enqueue");
    void *bufs[3] = { a, b, o };
    CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, bufs, 3, 0, 0) == 0,
          "copy->BPU task enqueue");
    CHECK(s600_stream_sync(st) == 0, "copy->BPU sync");
    CHECK(closef(((float *)o)[0], 20.0f),
          "copy->BPU output=%g (expected 20)",
          (double)((float *)o)[0]);

    /* BPU task before a copy: copy must see the task's output. */
    fill_f32(a, 1024, 6.0f);
    fill_f32(b, 1024, 7.0f);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, sz, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
    CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, bufs, 3, 0, 0) == 0,
          "BPU->copy task enqueue");
    CHECK(s600_copy_async(st, d, o, sz) == 0, "BPU->copy copy enqueue");
    CHECK(s600_stream_sync(st) == 0, "BPU->copy sync");
    CHECK(closef(((float *)d)[0], 42.0f),
          "BPU->copy output=%g (expected 42)",
          (double)((float *)d)[0]);

    /* Multi-segment scatter copy (one job): 4 x 256B segments, reversed /
     * non-contiguous destinations. */
    {
        void *ssrc = dev_alloc(4096, 0, S600_MEM_CAT_USER);
        void *sdst = dev_alloc(4096, 0, S600_MEM_CAT_USER);
        CHECK(ssrc && sdst, "segs buffers");
        if (ssrc && sdst) {
            memset(ssrc, 0, 4096);
            memset(sdst, 0, 4096);
            for (int i = 0; i < 4; ++i)
                memset((uint8_t *)ssrc + i * 256, 0x40 + i, 256);
            s600_copy_seg_t segs[5];
            for (int i = 0; i < 4; ++i) {
                segs[i].src = (uint8_t *)ssrc + i * 256;
                segs[i].dst = (uint8_t *)sdst + (3 - i) * 1024 + 128;
                segs[i].bytes = 256;
            }
            segs[4].src = ssrc;
            segs[4].dst = sdst;
            segs[4].bytes = 0; /* skipped */
            CHECK(s600_copy_segs_async(NULL, segs, 4) == -1,
                  "segs invalid stream");
            CHECK(s600_copy_segs_async(st, NULL, 4) == -1,
                  "segs NULL array");
            CHECK(s600_copy_segs_async(st, segs, 0) == 0,
                  "segs zero count no-op");
            s600_copy_seg_t bad = { NULL, ssrc, 16 };
            CHECK(s600_copy_segs_async(st, &bad, 1) == -1,
                  "segs NULL dst");
            CHECK(s600_copy_segs_async(st, segs, 5) == 0,
                  "segs enqueue");
            CHECK(s600_stream_sync(st) == 0, "segs sync");
            int ok = 1;
            for (int i = 0; i < 4; ++i) {
                uint8_t *d = (uint8_t *)sdst + (3 - i) * 1024 + 128;
                for (int j = 0; j < 256; ++j)
                    if (d[j] != (uint8_t)(0x40 + i)) ok = 0;
            }
            CHECK(ok, "segs scatter data mismatch");
            CHECK(((uint8_t *)sdst)[0] == 0 && ((uint8_t *)sdst)[4095] == 0,
                  "segs wrote outside target ranges");
            s600_mem_free(ssrc);
            s600_mem_free(sdst);
        }
    }

    /* Contiguous segments are coalesced (4 x 2KiB adjacent src/dst). */
    {
        void *csrc = dev_alloc(8192, S600_MEM_FLAG_NON_CACHEABLE, S600_MEM_CAT_USER);
        void *cdst = dev_alloc(8192, S600_MEM_FLAG_NON_CACHEABLE, S600_MEM_CAT_USER);
        CHECK(csrc && cdst, "coalesce buffers");
        if (csrc && cdst) {
            uint8_t *sp = csrc, *dp = cdst;
            for (int i = 0; i < 8192; ++i)
                sp[i] = (uint8_t)(i * 7 + 3);
            memset(dp, 0, 8192);
            s600_copy_seg_t cs[4];
            for (int i = 0; i < 4; ++i) {
                cs[i].src = sp + i * 2048;
                cs[i].dst = dp + i * 2048;
                cs[i].bytes = 2048;
            }
            CHECK(s600_copy_segs_async(st, cs, 4) == 0, "coalesce enqueue");
            CHECK(s600_stream_sync(st) == 0, "coalesce sync");
            CHECK(memcmp(sp, dp, 8192) == 0, "coalesce data mismatch");
        }
        s600_mem_free(csrc);
        s600_mem_free(cdst);
    }

    /* Cacheable segments through the CPU fast path (INVALIDATE src + CLEAN
     * dst): CPU-written cacheable source, then BPU->cacheable copy and
     * cacheable copy->BPU interleaving. */
    {
        void *csrc = dev_alloc(4096, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_USER);
        void *cdst = dev_alloc(4096, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_USER);
        void *ca = dev_alloc(sz, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_USER);
        void *cb = dev_alloc(sz, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_USER);
        void *co = dev_alloc(sz, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_USER);
        CHECK(csrc && cdst && ca && cb && co, "cacheable copy buffers");
        if (csrc && cdst && ca && cb && co) {
            uint8_t *sp = csrc, *dp = cdst;
            for (int i = 0; i < 4096; ++i)
                sp[i] = (uint8_t)(i * 11 + 5);
            memset(dp, 0, 4096);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)csrc, 4096,
                                   BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)cdst, 4096,
                                   BPU_MEM_CLEAN);
            CHECK(s600_copy_async(st, cdst, csrc, 4096) == 0,
                  "cacheable copy enqueue");
            CHECK(s600_stream_sync(st) == 0, "cacheable copy sync");
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)cdst, 4096,
                                   BPU_MEM_INVALIDATE);
            CHECK(memcmp(sp, dp, 4096) == 0, "cacheable copy mismatch");

            void *cbufs[3] = { ca, cb, co };
            fill_f32(ca, 1024, 6.0f);
            fill_f32(cb, 1024, 7.0f);
            memset(co, 0, sz); /* stale CPU cache lines for co */
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ca, sz,
                                   BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)cb, sz,
                                   BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)co, sz,
                                   BPU_MEM_CLEAN);
            /* BPU writes cacheable co; copy cacheable->noncacheable must
             * invalidate co before the CPU read. */
            CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, cbufs, 3, 0, 0) == 0,
                  "cacheable BPU run enqueue");
            CHECK(s600_copy_async(st, d, co, sz) == 0,
                  "cacheable BPU->copy enqueue");
            CHECK(s600_stream_sync(st) == 0, "cacheable BPU->copy sync");
            CHECK(closef(((float *)d)[0], 42.0f),
                  "cacheable BPU->copy output=%g (expected 42)",
                  (double)((float *)d)[0]);
            /* Noncacheable src -> cacheable ca (CPU path CLEANs dst); BPU
             * must see the copied input. */
            fill_f32(src, 1024, 4.0f);
            CHECK(s600_copy_async(st, ca, src, sz) == 0,
                  "copy->cacheable BPU enqueue");
            CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul, cbufs, 3, 0, 0) == 0,
                  "cacheable copy->BPU run enqueue");
            CHECK(s600_copy_async(st, d, co, sz) == 0,
                  "cacheable copy->BPU readback enqueue");
            CHECK(s600_stream_sync(st) == 0, "cacheable copy->BPU sync");
            CHECK(closef(((float *)d)[0], 28.0f),
                  "cacheable copy->BPU output=%g (expected 28)",
                  (double)((float *)d)[0]);
        }
        s600_mem_free(csrc);
        s600_mem_free(cdst);
        s600_mem_free(ca);
        s600_mem_free(cb);
        s600_mem_free(co);
    }

    CHECK(s600_copy_async(NULL, dst, src, 16) == -1, "copy invalid stream");
    CHECK(s600_copy_async(st, NULL, src, 16) == -1, "copy NULL dst");
    CHECK(s600_copy_async(st, dst, src, 0) == -1, "copy zero bytes");
    CHECK(s600_copy(NULL, dst, src, 16) == -1, "sync copy invalid ctx");

copy_done:
    s600_stream_destroy(st);
    s600_close(ctx);
    void *frees[] = { src, dst, a, b, o, d };
    for (size_t i = 0; i < sizeof(frees) / sizeof(frees[0]); ++i)
        if (frees[i])
            s600_mem_free(frees[i]);
}

/* ------------------------------------------------------------------ */
/* 3) events / per-stream ordering / cross-core                        */
/* ------------------------------------------------------------------ */
static void test_events(void)
{
    printf("\n== events / cross-core dependencies ==\n");
    s600_ctx *c0 = s600_open_on_core(0);
    s600_ctx *c1 = s600_open_on_core(1);
    CHECK(c0 && c1, "event ctxs");
    if (!c0 || !c1) {
        if (c0) s600_close(c0);
        if (c1) s600_close(c1);
        return;
    }
    s600_stream *s0a = s600_stream_create(c0);
    s600_stream *s0b = s600_stream_create(c0);
    s600_stream *s1 = s600_stream_create(c1);
    CHECK(s0a && s0b && s1, "event streams");
    void *a = dev_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
    void *b = dev_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
    void *x = dev_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
    void *y = dev_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
    CHECK(a && b && x && y, "event buffers");
    if (!(a && b && x && y)) {
        s600_stream_destroy(s0a);
        s600_stream_destroy(s0b);
        s600_stream_destroy(s1);
        s600_close(c0);
        s600_close(c1);
        return;
    }
    fill_f32(a, 1024, 2.0f);
    fill_f32(b, 1024, 3.0f);
    fill_f32(x, 1024, 0.0f);
    fill_f32(y, 1024, 0.0f);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, 4096, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, 4096, BPU_MEM_CLEAN);

    s600_event *ev = s600_event_create(c0);
    CHECK(ev != NULL, "event create");
    CHECK(s600_event_query(ev) == -1, "unrecorded event query should fail");
    CHECK(s600_event_sync(ev, 10) == -1, "unrecorded event sync should fail");
    void *b0[3] = { a, b, x };
    void *b1[3] = { x, b, y };
    CHECK(s600_run_ext_async(s0a, &s600_kernel_vpu_mul, b0, 3, 0, 0) == 0,
          "event producer enqueue");
    CHECK(s600_event_record(ev, s0a) == 0, "event record");
    /* Same ctx: wait_event is FIFO ordering, no host block. */
    CHECK(s600_stream_wait_event(s0b, ev) == 0, "same-ctx wait_event");
    CHECK(s600_run_ext_async(s0b, &s600_kernel_vpu_add, b1, 3, 0, 0) == 0,
          "event consumer enqueue");
    CHECK(s600_stream_sync(s0b) == 0, "same-ctx sync");
    CHECK(closef(((float *)x)[0], 6.0f), "same-ctx x=%g",
          (double)((float *)x)[0]);
    CHECK(closef(((float *)y)[0], 9.0f), "same-ctx y=%g",
          (double)((float *)y)[0]);
    CHECK(s600_event_query(ev) == 1, "event not complete after sync");

    /* Cross-core: producer on core0, consumer graph/stream on core1. */
    fill_f32(a, 1024, 4.0f);
    fill_f32(b, 1024, 5.0f);
    fill_f32(x, 1024, 0.0f);
    fill_f32(y, 1024, 0.0f);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, 4096, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, 4096, BPU_MEM_CLEAN);
    s600_event *ev_x = s600_event_create(c0);
    CHECK(ev_x != NULL, "cross event create");
    CHECK(s600_run_ext_async(s0a, &s600_kernel_vpu_mul, b0, 3, 0, 0) == 0,
          "cross producer enqueue");
    CHECK(s600_event_record(ev_x, s0a) == 0, "cross event record");
    CHECK(s600_stream_wait_event(s1, ev_x) == 0, "cross wait_event");
    CHECK(s600_event_query(ev_x) == 1, "cross event not complete after wait");
    CHECK(s600_run_ext_async(s1, &s600_kernel_vpu_add, b1, 3, 0, 0) == 0,
          "cross consumer enqueue");
    CHECK(s600_stream_sync(s1) == 0, "cross consumer sync");
    CHECK(closef(((float *)y)[0], 25.0f), "cross y=%g (expected 25)",
          (double)((float *)y)[0]);
    CHECK(s600_event_sync(ev_x, 0) == 0, "cross event_sync timeout 0");

    CHECK(s600_stream_wait_event(NULL, ev) == -1, "wait invalid stream");
    CHECK(s600_event_record(ev, s1) == -1, "record wrong ctx stream");
    s600_event_destroy(ev);
    s600_event_destroy(ev_x);
    s600_stream_destroy(s0a);
    s600_stream_destroy(s0b);
    s600_stream_destroy(s1);
    s600_close(c0);
    s600_close(c1);
    void *frees[] = { a, b, x, y };
    for (size_t i = 0; i < sizeof(frees) / sizeof(frees[0]); ++i)
        if (frees[i])
            s600_mem_free(frees[i]);
}

/* ------------------------------------------------------------------ */
/* 3b) static-offset arena helper                                      */
/* ------------------------------------------------------------------ */
static void test_arena_helper(void)
{
    printf("\n== static-offset arena helper ==\n");
    const size_t sz = 1u * 1024u * 1024u;
    s600_arena *a = s600_arena_create(sz, 0, S600_MEM_CAT_ACTIVATION);
    CHECK(a != NULL, "arena create");
    if (!a)
        return;
    void *p0 = NULL, *p1 = NULL, *p2 = NULL;
    size_t o0 = 0, o1 = 0, o2 = 0;
    CHECK(s600_arena_alloc(a, 4096, 4096, &p0, &o0) == 0, "arena alloc0");
    CHECK(o0 == 0, "arena first offset %zu", o0);
    CHECK(s600_arena_alloc(a, 128, 0, &p1, &o1) == 0, "arena alloc1");
    CHECK(o1 == 4096 && ((uintptr_t)p1 - (uintptr_t)p0) == 4096,
          "arena default align/contig off=%zu", o1);
    CHECK(s600_arena_alloc(a, 8192, 4096, &p2, &o2) == 0, "arena alloc2");
    CHECK(o2 == 8192, "arena align4096 off=%zu", o2);
    size_t asz = 0, used = 0, peak = 0, nblk = 0;
    CHECK(s600_arena_stats(a, &asz, &used, &peak, &nblk) == 0, "arena stats");
    CHECK(asz == sz && used == 16384 && peak == 16384 && nblk == 3,
          "arena stats sz=%zu used=%zu peak=%zu nblk=%zu", asz, used, peak,
          nblk);
    CHECK(s600_arena_alloc(a, 128, 3, &p0, &o0) == -1,
          "non-power-of-two align should fail");
    void *over = NULL;
    size_t oover = 0;
    CHECK(s600_arena_alloc(a, sz, 64, &over, &oover) == -1,
          "oversize arena alloc should fail");
    CHECK(s600_arena_stats(a, NULL, &used, NULL, &nblk) == 0 &&
          used == 16384 && nblk == 3, "failed alloc changed used/blocks");
    /* Interior pointers write/read directly and via DMA copy. */
    unsigned char *b0 = (unsigned char *)p0;
    for (int i = 0; i < 64; ++i)
        b0[i] = (unsigned char)(i + 1);
    void *dst = NULL;
    CHECK(s600_arena_alloc(a, 1024, 64, &dst, NULL) == 0, "arena alloc3");
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "arena ctx");
    if (ctx && dst) {
        CHECK(s600_copy(ctx, dst, p0, 64) == 0, "arena->arena copy");
        CHECK(memcmp(dst, p0, 64) == 0, "arena copy mismatch");
        s600_close(ctx);
    }
    CHECK(s600_arena_reset(a) == 0, "arena reset");
    CHECK(s600_arena_stats(a, NULL, &used, &peak, &nblk) == 0,
          "arena stats after reset");
    CHECK(used == 0 && nblk == 0 && peak >= 16384,
          "arena reset stats used=%zu peak=%zu nblk=%zu", used, peak, nblk);
    /* Per-layer 8-head KV helper: 8 heads x 16 pos x 32 dim x 2 bytes. */
    void *kv_k = NULL, *kv_v = NULL;
    size_t kv_bytes = 0;
    CHECK(s600_arena_alloc_kv_layer(a, 8, 16, 32, 2, &kv_k, &kv_v,
                                   &kv_bytes) == 0, "kv layer alloc");
    CHECK(kv_bytes == 2u * 8u * 16u * 32u * 2u, "kv layer bytes %zu",
          kv_bytes);
    CHECK(kv_k && kv_v && (uintptr_t)kv_v - (uintptr_t)kv_k == 8192,
          "kv layout K/V addresses");
    CHECK(s600_arena_alloc_kv_layer(a, 0, 16, 32, 2, &kv_k, &kv_v,
                                   &kv_bytes) == -1, "kv zero heads rejected");
    CHECK(s600_arena_alloc_kv_layer(a, (size_t)-1, 16, 32, 2, &kv_k, &kv_v,
                                   &kv_bytes) == -1, "kv overflow rejected");
    memset(kv_k, 0x5a, 8192);
    memset(kv_v, 0xa5, 8192);
    unsigned char *khead7 = (unsigned char *)kv_k + (7u * 16u * 32u * 2u);
    unsigned char *vhead3 = (unsigned char *)kv_v + (3u * 16u * 32u * 2u);
    CHECK(khead7[0] == 0x5a && vhead3[0] == 0xa5,
          "kv head addressing pattern");
    CHECK(s600_arena_reset(a) == 0, "kv arena reset");
    s600_arena_destroy(a);
    s600_arena_destroy(NULL);
}

/* ------------------------------------------------------------------ */
/* 3c) process-wide task budget under changing pointer sets            */
/* ------------------------------------------------------------------ */
static void test_task_budget(void)
{
    printf("\n== process-wide task budget (4 ctx x changing pointer sets) ==\n");
    enum { NC = 4, NS = 56, NSTEP = 12 };
    s600_ctx *ctx[NC];
    memset(ctx, 0, sizeof(ctx));
    int n = s600_open_multi(NC, ctx);
    CHECK(n == NC, "open_multi expected %d ctx, got %d", NC, n);
    if (n != NC) {
        for (int i = 0; i < n; ++i)
            s600_close(ctx[i]);
        return;
    }
    size_t total = (size_t)NC * NSTEP * NS * 4096u;
    s600_arena *arena = s600_arena_create(total, 0, S600_MEM_CAT_ACTIVATION);
    CHECK(arena != NULL, "task budget arena");
    void *B[NC], *O[NC];
    memset(B, 0, sizeof(B));
    memset(O, 0, sizeof(O));
    int setup_ok = arena != NULL;
    for (int c = 0; c < NC && setup_ok; ++c) {
        B[c] = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        O[c] = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        if (!B[c] || !O[c]) {
            setup_ok = 0;
            break;
        }
        fill_f32(B[c], 1024, 3.0f);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)B[c], 4096,
                               BPU_MEM_CLEAN);
    }
    CHECK(setup_ok, "task budget setup");
    int fail = 0;
    const int calls_total = NC * NSTEP * NS;
    if (setup_ok) {
        for (int step = 0; step < NSTEP; ++step) {
            for (int c = 0; c < NC; ++c) {
                for (int s = 0; s < NS; ++s) {
                    size_t idx = ((size_t)c * NSTEP + step) * NS + s;
                    void *A = NULL;
                    if (s600_arena_alloc(arena, 4096, 4096, &A, NULL) != 0) {
                        fail++;
                        break;
                    }
                    float v = 1.0f + (float)(idx % 7u) * 0.25f;
                    fill_f32(A, 1024, v);
                    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)A, 4096,
                                           BPU_MEM_CLEAN);
                    void *bufs[3] = { A, B[c], O[c] };
                    int rc = s600_run_ext_ex(ctx[c], &s600_kernel_vpu_mul,
                                             bufs, 3, 0x3, 0x4, NULL);
                    if (rc != 0 || !closef(((float *)O[c])[0], v * 3.0f)) {
                        if (fail < 5)
                            fprintf(stderr, "  budget run fail step=%d ctx=%d "
                                            "set=%d rc=%d out=%g exp=%g\n",
                                    step, c, s, rc, (double)((float *)O[c])[0],
                                    (double)(v * 3.0f));
                        fail++;
                    }
                }
            }
            if (fail)
                break;
        }
    }
    CHECK(fail == 0, "task budget stress failed %d/%d calls", fail,
          calls_total);
    uint64_t sum = 0, evictions = 0, rebinds = 0;
    for (int c = 0; c < NC; ++c) {
        s600_cache_stats_t st;
        CHECK(s600_get_cache_stats(ctx[c], &st) == 0, "budget stats c%d", c);
        sum += st.ntasks;
        evictions += st.task_evictions;
        rebinds += st.rebinds;
        CHECK(st.ntasks <= (uint64_t)S600_MAX_TASKS,
              "ctx%d ntasks %llu > per-ctx %d", c,
              (unsigned long long)st.ntasks, S600_MAX_TASKS);
    }
    CHECK(sum <= (uint64_t)S600_MAX_TASKS_GLOBAL,
          "global live tasks %llu > %d", (unsigned long long)sum,
          S600_MAX_TASKS_GLOBAL);
    CHECK(sum > 0, "no tasks allocated in budget stress");
    CHECK(evictions + rebinds > 0,
          "changing pointer sets did not recycle tasks (ev=%llu reb=%llu)",
          (unsigned long long)evictions, (unsigned long long)rebinds);
    printf("  calls=%d global_ntasks=%llu/%d evictions=%llu rebinds=%llu\n",
           calls_total, (unsigned long long)sum, S600_MAX_TASKS_GLOBAL,
           (unsigned long long)evictions, (unsigned long long)rebinds);
    for (int c = 0; c < NC; ++c) {
        s600_close(ctx[c]);
        if (B[c]) s600_mem_free(B[c]);
        if (O[c]) s600_mem_free(O[c]);
    }
    if (arena)
        s600_arena_destroy(arena);
}

/* ------------------------------------------------------------------ */
/* 4) prebuilt device graph                                            */
/* ------------------------------------------------------------------ */
static void test_graph(void)
{
    printf("\n== prebuilt device graph (launch/sync/reuse/pin/purge) ==\n");
    const size_t sz = 4096;
    s600_ctx *ctx = s600_open();
    s600_stream *st = ctx ? s600_stream_create(ctx) : NULL;
    CHECK(ctx && st, "graph ctx/stream");
    if (!ctx || !st) {
        if (st) s600_stream_destroy(st);
        if (ctx) s600_close(ctx);
        return;
    }
    void *a = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    void *b = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    void *x = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    void *y = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
    CHECK(a && b && x && y, "graph buffers");
    fill_f32(a, 1024, 2.0f);
    fill_f32(b, 1024, 3.0f);
    fill_f32(x, 1024, 0.0f);
    fill_f32(y, 1024, 0.0f);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, sz, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
    void *b0[3] = { a, b, x };
    void *b1[3] = { x, b, y };

    CHECK(s600_graph_create(NULL) == NULL, "graph create NULL ctx");
    s600_graph *g = s600_graph_create(ctx);
    CHECK(g != NULL, "graph create");
    if (g) {
        CHECK(s600_graph_finalize(g) == -1, "empty finalize should fail");
        CHECK(s600_graph_add_node(g, NULL, b0, 3, 0x3, 0x4) == -1,
              "NULL kernel node should fail");
        CHECK(s600_graph_add_node(g, &s600_kernel_vpu_mul, b0, 3, 0x3, 0x4)
              == 0, "graph add mul");
        CHECK(s600_graph_add_node(g, &s600_kernel_vpu_add, b1, 3, 0x0, 0x4)
              == 0, "graph add add");
        CHECK(s600_graph_node_count(g) == 2, "graph node count");
        CHECK(s600_graph_finalize(g) == 0, "graph finalize");
        CHECK(s600_graph_add_node(g, &s600_kernel_vpu_mul, b0, 3, 0x3, 0x4)
              == -1, "add node after finalize should fail");
        s600_cache_stats_t cs0, cs1;
        s600_get_cache_stats(ctx, &cs0);
        CHECK(s600_graph_launch(g, st) == 0, "graph launch 1");
        CHECK(s600_graph_sync(g) == 0, "graph sync 1");
        CHECK(closef(((float *)y)[0], 9.0f), "graph output=%g (expected 9)",
              (double)((float *)y)[0]);
        s600_get_cache_stats(ctx, &cs1);
        CHECK(cs1.rebinds == cs0.rebinds, "graph launch caused unexpected rebind");

        /* Second launch: new A=4, B=3; node1 cleans A/B. */
        fill_f32(a, 1024, 4.0f);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, sz, BPU_MEM_CLEAN);
        CHECK(s600_graph_launch(g, st) == 0, "graph launch 2");
        CHECK(s600_graph_sync(g) == 0, "graph sync 2");
        CHECK(closef(((float *)y)[0], 15.0f), "graph output2=%g (expected 15)",
              (double)((float *)y)[0]);

        /* Reusing the same pointer set inside one graph serializes safely. */
        s600_graph *g2 = s600_graph_create(ctx);
        CHECK(g2 != NULL, "graph2 create");
        if (g2) {
            fill_f32(a, 1024, 5.0f);
            fill_f32(b, 1024, 6.0f);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, sz, BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
            CHECK(s600_graph_add_node(g2, &s600_kernel_vpu_mul, b0, 3, 0x3,
                                      0x4) == 0, "graph2 node1");
            CHECK(s600_graph_add_node(g2, &s600_kernel_vpu_mul, b0, 3, 0x3,
                                      0x4) == 0, "graph2 node2");
            CHECK(s600_graph_finalize(g2) == 0, "graph2 finalize");
            CHECK(s600_graph_launch(g2, st) == 0, "graph2 launch");
            CHECK(s600_graph_sync(g2) == 0, "graph2 sync");
            CHECK(closef(((float *)x)[0], 30.0f),
                  "graph2 output=%g (expected 30)",
                  (double)((float *)x)[0]);
            s600_graph_destroy(g2);
        }
        s600_graph_destroy(g);
        g = NULL;
    }

    /* Graph pin + purge invalidation: purge clears EXT sessions; an existing
     * graph is invalidated and its destroy remains safe. */
    s600_graph *g3 = s600_graph_create(ctx);
    CHECK(g3 != NULL, "graph3 create");
    if (g3) {
        CHECK(s600_graph_add_node(g3, &s600_kernel_vpu_mul, b0, 3, 0x3, 0x4)
              == 0, "graph3 node");
        CHECK(s600_graph_finalize(g3) == 0, "graph3 finalize");
        CHECK(s600_purge_bindings(ctx) == 0, "purge with pinned graph");
        CHECK(s600_graph_launch(g3, st) == -1, "launch invalidated graph");
        CHECK(s600_graph_sync(g3) == -1, "sync invalidated graph");
        s600_graph_destroy(g3);
        fill_f32(a, 1024, 7.0f);
        fill_f32(b, 1024, 8.0f);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, sz, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
        CHECK(s600_run_ext_ex(ctx, &s600_kernel_vpu_mul, b0, 3, 0x3, 0x4,
                              NULL) == 0, "post-purge ext run");
        CHECK(closef(((float *)x)[0], 56.0f), "post-purge ext output=%g",
              (double)((float *)x)[0]);
    }

    /* Per-node buffer retarget (qknorm table / KV row pointer use case). */
    {
        void *a2 = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
        void *a3 = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
        CHECK(a2 && a3, "retarget buffers");
        if (a2 && a3) {
            fill_f32(a2, 1024, 10.0f);
            fill_f32(a3, 1024, 12.0f);
            fill_f32(b, 1024, 3.0f);
            fill_f32(x, 1024, 0.0f);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a2, sz, BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a3, sz, BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
            s600_graph *gr = s600_graph_create(ctx);
            CHECK(gr != NULL, "retarget graph create");
            if (gr) {
                void *rb[3] = { a2, b, x };
                CHECK(s600_graph_add_node_ex(gr, &s600_kernel_vpu_mul, rb, 3,
                                             0x3, 0x4, 1u) == 0,
                      "add retargetable node");
                CHECK(s600_graph_set_node_arg(gr, 0, 1, a3) == -1,
                      "arg 1 not retargetable should fail");
                CHECK(s600_graph_set_node_arg(gr, 0, 0, NULL) == -1,
                      "NULL arg should fail");
                CHECK(s600_graph_finalize(gr) == 0, "retarget graph finalize");
                CHECK(s600_graph_launch(gr, st) == 0, "retarget launch 1");
                CHECK(s600_graph_sync(gr) == 0, "retarget sync 1");
                CHECK(closef(((float *)x)[0], 30.0f), "retarget out1=%g",
                      (double)((float *)x)[0]);
                /* Retarget arg 0 from a2(10) to a3(12): x = 12*3 = 36. */
                CHECK(s600_graph_set_node_arg(gr, 0, 0, a3) == 0,
                      "set retarget arg");
                CHECK(s600_graph_launch(gr, st) == 0, "retarget launch 2");
                CHECK(s600_graph_sync(gr) == 0, "retarget sync 2");
                CHECK(closef(((float *)x)[0], 36.0f), "retarget out2=%g",
                      (double)((float *)x)[0]);
                /* Retarget while previous launch is still in flight. */
                CHECK(s600_graph_set_node_arg(gr, 0, 0, a2) == 0,
                      "set retarget arg inflight");
                CHECK(s600_graph_launch(gr, st) == 0,
                      "launch with inflight retarget");
                CHECK(s600_graph_set_node_arg(gr, 0, 0, a3) == 0,
                      "set retarget arg again");
                CHECK(s600_graph_launch(gr, st) == 0,
                      "second launch with inflight retarget");
                CHECK(s600_graph_sync(gr) == 0, "retarget inflight sync");
                CHECK(closef(((float *)x)[0], 36.0f),
                      "retarget inflight out=%g", (double)((float *)x)[0]);
                CHECK(s600_graph_set_node_scalar(gr, 0, 0, 3, 0) == -1,
                      "invalid scalar width");
                CHECK(s600_graph_set_node_scalar(
                          gr, 0, (uint32_t)s600_kernel_vpu_mul.blob_len, 4,
                          0) == -1, "out-of-range scalar offset");
                CHECK(s600_graph_set_node_scalar(gr, 0, 0, 4, 0) == 0,
                      "valid-offset scalar patch accepted");
                s600_graph_destroy(gr);
            }
        }
        if (a2) s600_mem_free(a2);
        if (a3) s600_mem_free(a3);
    }

    /* Capture scope: record two sync EXT calls and replay them as a graph. */
    {
        fill_f32(a, 1024, 2.0f);
        fill_f32(b, 1024, 3.0f);
        fill_f32(x, 1024, 0.0f);
        fill_f32(y, 1024, 0.0f);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, sz, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
        s600_graph *cg = s600_graph_create(ctx);
        CHECK(cg != NULL, "capture graph create");
        if (cg) {
            CHECK(s600_graph_capture_begin(ctx, cg) == 0,
                  "capture begin");
            CHECK(s600_graph_capture_begin(ctx, cg) == -1,
                  "nested capture should fail");
            CHECK(s600_run_ext_ex(ctx, &s600_kernel_vpu_mul, b0, 3, 0x3, 0x4,
                                  NULL) == 0, "captured mul");
            CHECK(s600_run_ext_ex(ctx, &s600_kernel_vpu_add, b1, 3, 0x0, 0x4,
                                  NULL) == 0, "captured add");
            CHECK(s600_graph_capture_end(ctx) == 0, "capture end");
            CHECK(s600_graph_node_count(cg) == 2, "captured node count");
            CHECK(s600_graph_finalize(cg) == 0, "captured finalize");
            CHECK(closef(((float *)y)[0], 9.0f), "capture run y=%g",
                  (double)((float *)y)[0]);
            fill_f32(a, 1024, 3.0f);
            fill_f32(b, 1024, 4.0f);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, sz, BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
            CHECK(s600_graph_launch(cg, st) == 0, "captured launch");
            CHECK(s600_graph_sync(cg) == 0, "captured sync");
            CHECK(closef(((float *)y)[0], 16.0f), "captured replay y=%g",
                  (double)((float *)y)[0]);
            s600_graph_destroy(cg);
        }
    }

    /* Graph copy node: DMA pack before a BPU node must be ordered. */
    {
        void *csrc = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
        CHECK(csrc != NULL, "graph copy src alloc");
        if (csrc) {
            fill_f32(csrc, 1024, 8.0f);
            fill_f32(a, 1024, 0.0f);
            fill_f32(b, 1024, 3.0f);
            fill_f32(x, 1024, 0.0f);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)csrc, sz, BPU_MEM_CLEAN);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, sz, BPU_MEM_CLEAN);
            s600_graph *gc = s600_graph_create(ctx);
            CHECK(gc != NULL, "copy graph create");
            if (gc) {
                CHECK(s600_graph_add_copy_node(NULL, a, csrc, sz) == -1,
                      "copy node invalid graph");
                CHECK(s600_graph_add_copy_node(gc, NULL, csrc, sz) == -1,
                      "copy node NULL dst");
                CHECK(s600_graph_add_copy_node(gc, a, csrc, sz) == 0,
                      "copy node add");
                CHECK(s600_graph_add_node(gc, &s600_kernel_vpu_mul, b0, 3,
                                          0x2, 0x4) == 0,
                      "copy graph mul add");
                CHECK(s600_graph_finalize(gc) == 0, "copy graph finalize");
                CHECK(s600_graph_launch(gc, st) == 0, "copy graph launch");
                CHECK(s600_graph_sync(gc) == 0, "copy graph sync");
                CHECK(closef(((float *)x)[0], 24.0f),
                      "copy graph output=%g (expected 24)",
                      (double)((float *)x)[0]);
                s600_graph_destroy(gc);
            }
        }
        if (csrc) s600_mem_free(csrc);
    }

    /* Graph launch host overhead benchmark: 32 nodes on distinct pointer sets,
     * compare one graph_launch() vs 32 s600_run_ext_async() calls. */
    enum { BN = 32 };
    void *ba[BN], *bb[BN], *bo[BN];
    void *bbufs[BN][3];
    int alloc_ok = 1;
    for (int i = 0; i < BN; ++i) {
        ba[i] = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
        bb[i] = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
        bo[i] = dev_alloc(sz, 0, S600_MEM_CAT_ACTIVATION);
        if (!ba[i] || !bb[i] || !bo[i]) {
            alloc_ok = 0;
            break;
        }
        fill_f32(ba[i], 1024, 2.0f);
        fill_f32(bb[i], 1024, 3.0f);
        fill_f32(bo[i], 1024, 0.0f);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ba[i], sz, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bb[i], sz, BPU_MEM_CLEAN);
        bbufs[i][0] = ba[i];
        bbufs[i][1] = bb[i];
        bbufs[i][2] = bo[i];
    }
    if (alloc_ok) {
        s600_graph *bg = s600_graph_create(ctx);
        CHECK(bg != NULL, "bench graph create");
        if (bg) {
            for (int i = 0; i < BN; ++i)
                CHECK(s600_graph_add_node(bg, &s600_kernel_vpu_mul,
                                          bbufs[i], 3, 0, 0x4) == 0,
                      "bench graph add %d", i);
            CHECK(s600_graph_finalize(bg) == 0, "bench graph finalize");
            /* Warm up one launch so first-run setup is excluded. */
            double t0 = now_ms();
            CHECK(s600_graph_launch(bg, st) == 0, "bench graph launch warmup");
            double t1 = now_ms();
            CHECK(s600_graph_sync(bg) == 0, "bench graph sync warmup");
            double t2 = now_ms();
            CHECK(s600_graph_launch(bg, st) == 0, "bench graph launch 1");
            double t3 = now_ms();
            CHECK(s600_graph_sync(bg) == 0, "bench graph sync 1");
            double t4 = now_ms();
            double graph_us = (t3 - t2) * 1000.0 / BN;
            CHECK(t3 - t1 < 10000.0, "graph launch unexpectedly slow");
            CHECK(s600_graph_launch_ex(bg, st, S600_GRAPH_LAUNCH_TRUST_IOVA)
                  == 0, "bench graph trust launch");
            double t5 = now_ms();
            CHECK(s600_graph_sync(bg) == 0, "bench graph trust sync");
            double t6 = now_ms();
            double graph_trust_us = (t5 - t4) * 1000.0 / BN;
            /* Async batch baseline on same distinct pointers. */
            double a0 = now_ms();
            for (int i = 0; i < BN; ++i)
                CHECK(s600_run_ext_async(st, &s600_kernel_vpu_mul,
                                         bbufs[i], 3, 0x3, 0) == 0,
                      "bench async enqueue %d", i);
            double a1 = now_ms();
            CHECK(s600_stream_sync(st) == 0, "bench async sync");
            double async_us = (a1 - a0) * 1000.0 / BN;
            printf("  host enqueue: graph_launch=%.2f us/node, "
                   "graph_launch(trust_iova)=%.2f us/node, "
                   "async_batch=%.2f us/node; "
                   "launch+sync: safe=%.2f ms trust=%.2f ms (warmup=%.2f ms)\n",
                   graph_us, graph_trust_us, async_us, t4 - t2, t6 - t4,
                   t2 - t0);
            CHECK(closef(((float *)bo[BN - 1])[0], 6.0f),
                  "bench graph output=%g", (double)((float *)bo[BN - 1])[0]);
            s600_graph_destroy(bg);
        }
    } else {
        CHECK(0, "bench graph buffer alloc failed");
    }
    for (int i = 0; i < BN; ++i) {
        if (ba[i]) s600_mem_free(ba[i]);
        if (bb[i]) s600_mem_free(bb[i]);
        if (bo[i]) s600_mem_free(bo[i]);
    }

    s600_stream_destroy(st);
    s600_close(ctx);
    void *frees[] = { a, b, x, y };
    for (size_t i = 0; i < sizeof(frees) / sizeof(frees[0]); ++i)
        if (frees[i])
            s600_mem_free(frees[i]);
}

int main(void)
{
    test_mem_manager();
    test_copy_engine();
    test_events();
    test_arena_helper();
    test_task_budget();
    test_graph();
    if (g_fails == 0) {
        printf("\nENGINE TEST PASS\n");
        return 0;
    }
    printf("\nENGINE TEST FAIL (failures=%d)\n", g_fails);
    return 1;
}
