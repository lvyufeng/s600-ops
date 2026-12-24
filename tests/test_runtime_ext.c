/* tests/test_runtime_ext.c
 *
 * Board-side tests for the s600 runtime session cache and zero-copy API:
 *   - s600_run_ext with caller-provided BPU buffers (baseline behavior)
 *   - EXT pointer binding cache (same kernel, alternating buffer sets)
 *   - EXT pointer rebinding (more pointer sets than S600_MAX_BINDINGS)
 *   - multi-session cache: 7 distinct kernel identities, 28 rounds (196 calls)
 *   - distinct-image multi-session correctness (5 VPU kernels, ext+copy paths)
 *   - multi-context interleaving with distinct images (process-wide image)
 *   - s600_run_ext_ex explicit CLEAN / INVALIDATE masks (incl. clean_mask=0)
 *   - multi-OUT buffer invalidation (two OUT descriptors)
 *   - s600_run / s600_bench compatibility and negative paths
 *
 * Uses the mul_1x1024 capture:
 *   /tmp/cap_before.bin /tmp/cap_img.bin /tmp/cap_spec.txt
 *
 * Build:  make bin/tests/test_runtime_ext
 * Run:    ./bin/tests/test_runtime_ext [blob img spec]
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <hb_bpu.h>
#include <hb_bpu_mem.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- spec parser (same grammar as tools/mk_run.cpp) ---- */

typedef struct {
    uint64_t img_size;
    s600_buf_desc_t *bufs;
    size_t nbufs, cap_bufs;
    s600_patch_t *patches;
    size_t npatches, cap_patches;
} spec_t;

static int push_buf(spec_t *s, s600_buf_desc_t b)
{
    if (s->nbufs == s->cap_bufs) {
        size_t nc = s->cap_bufs ? s->cap_bufs * 2 : 8;
        s600_buf_desc_t *p = realloc(s->bufs, nc * sizeof(*p));
        if (!p)
            return -1;
        s->bufs = p;
        s->cap_bufs = nc;
    }
    s->bufs[s->nbufs++] = b;
    return 0;
}

static int push_patch(spec_t *s, s600_patch_t p)
{
    if (s->npatches == s->cap_patches) {
        size_t nc = s->cap_patches ? s->cap_patches * 2 : 16;
        s600_patch_t *q = realloc(s->patches, nc * sizeof(*q));
        if (!q)
            return -1;
        s->patches = q;
        s->cap_patches = nc;
    }
    s->patches[s->npatches++] = p;
    return 0;
}

static int parse_spec(const char *path, spec_t *s)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open spec %s\n", path);
        return -1;
    }
    char kind[32], a1[32], a2[32];
    int ok = 0;
    while (fscanf(f, "%31s", kind) == 1) {
        if (!strcmp(kind, "img_size")) {
            unsigned long long v;
            if (fscanf(f, "%llu", &v) != 1)
                goto out;
            s->img_size = (uint64_t)v;
        } else if (!strcmp(kind, "n") || !strcmp(kind, "nbuf")) {
            char tmp[32];
            if (fscanf(f, "%31s", tmp) != 1)
                goto out;
        } else if (!strcmp(kind, "buf")) {
            unsigned idx;
            unsigned long long sz;
            int usg;
            s600_buf_desc_t b;
            if (fscanf(f, "%u %llu %d", &idx, &sz, &usg) != 3)
                goto out;
            b.idx = (uint32_t)idx;
            b.size = (uint64_t)sz;
            b.usage = usg;
            if (push_buf(s, b))
                goto out;
        } else if (!strcmp(kind, "core")) {
            unsigned off;
            s600_patch_t p = {0};
            if (fscanf(f, "%u", &off) != 1)
                goto out;
            p.kind = S600_PATCH_CORE;
            p.off = (uint32_t)off;
            if (push_patch(s, p))
                goto out;
        } else if (!strcmp(kind, "addr") || !strcmp(kind, "dev") ||
                   !strcmp(kind, "host")) {
            unsigned off;
            int buf;
            s600_patch_t p = {0};
            if (fscanf(f, "%u %d", &off, &buf) != 2)
                goto out;
            p.kind = !strcmp(kind, "addr") ? S600_PATCH_ADDR
                   : !strcmp(kind, "dev")  ? S600_PATCH_DEV
                                           : S600_PATCH_HOST;
            p.off = (uint32_t)off;
            p.buf = buf;
            if (push_patch(s, p))
                goto out;
        } else if (!strcmp(kind, "imgdev") || !strcmp(kind, "imghost") ||
                   !strcmp(kind, "imgaddr")) {
            unsigned off;
            unsigned long long d;
            s600_patch_t p = {0};
            if (fscanf(f, "%u %llu", &off, &d) != 2)
                goto out;
            p.kind = !strcmp(kind, "imgdev") ? S600_PATCH_IMGDEV
                   : !strcmp(kind, "imghost") ? S600_PATCH_IMGHOST
                                              : S600_PATCH_IMGADDR;
            p.off = (uint32_t)off;
            p.delta = (uint64_t)d;
            if (push_patch(s, p))
                goto out;
        } else {
            if (fscanf(f, "%31s", a1) != 1)
                break;
            if (fscanf(f, "%31s", a2) != 1)
                break;
        }
    }
    ok = 1;
out:
    fclose(f);
    return ok ? 0 : -1;
}

static uint8_t *read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) {
        fclose(f);
        return NULL;
    }
    uint8_t *buf = malloc(n ? (size_t)n : 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        return NULL;
    }
    *out_len = (size_t)n;
    return buf;
}

static double wall_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static float vpu_ref(int op, float x, float y)
{
    switch (op) {
    case 0: return x + y;
    case 1: return x - y;
    case 2: return x * y;
    case 3: return x > y ? x : y;
    default: return x < y ? x : y;
    }
}

/* Find the two IN buffers (in idx order) and first OUT buffer of a VPU kernel. */
static int vpu_buf_indices(const s600_kernel_t *k, int in_idx[2], int *out_idx)
{
    int nin = 0;
    *out_idx = -1;
    for (size_t i = 0; i < k->nbufs; ++i) {
        const s600_buf_desc_t *d = &k->bufs[i];
        if (d->usage == S600_USAGE_IN) {
            if (nin >= 2)
                return -1;
            in_idx[nin++] = (int)d->idx;
        } else if (d->usage == S600_USAGE_OUT && *out_idx < 0) {
            *out_idx = (int)d->idx;
        }
    }
    return (nin == 2 && *out_idx >= 0) ? 0 : -1;
}

static float local_fabs(float x)
{
    return x < 0.0f ? -x : x;
}

static void fill_inputs(float *a, size_t n0, float *b, size_t n1, int seed)
{
    for (size_t i = 0; i < n0; ++i)
        a[i] = ((float)(((i * 37 + (size_t)seed * 13) % 101)) - 50.0f) *
               (0.073f + 0.001f * (float)seed);
    for (size_t i = 0; i < n1; ++i)
        b[i] = ((float)(((i * 53 + (size_t)seed * 7) % 97)) - 48.0f) *
               (0.041f + 0.001f * (float)seed);
}

static float max_cpu_err(const void *got_buf, const float *a, size_t n0,
                         const float *b, size_t n1, size_t nout)
{
    const float *got = (const float *)got_buf;
    float maxerr = 0.0f;
    for (size_t i = 0; i < nout; ++i) {
        float ref = (i < n0 ? a[i] : 0.0f) * (i < n1 ? b[i] : 0.0f);
        float e = local_fabs(got[i] - ref);
        if (e > maxerr)
            maxerr = e;
    }
    return maxerr;
}

int main(int argc, char **argv)
{
    const char *blob_path = argc > 1 ? argv[1] : "/tmp/cap_before.bin";
    const char *img_path = argc > 2 ? argv[2] : "/tmp/cap_img.bin";
    const char *spec_path = argc > 3 ? argv[3] : "/tmp/cap_spec.txt";

    int failures = 0;
#define CHECK(cond, ...)                                  \
    do {                                                  \
        if (!(cond)) {                                    \
            fprintf(stderr, "FAIL: ");                    \
            fprintf(stderr, __VA_ARGS__);                 \
            fprintf(stderr, "\n");                        \
            ++failures;                                   \
        }                                                 \
    } while (0)

    size_t blob_len = 0, img_len = 0;
    uint8_t *blob = read_file(blob_path, &blob_len);
    uint8_t *img = read_file(img_path, &img_len);
    if (!blob || !img) {
        fprintf(stderr, "cannot read capture files\n");
        return 2;
    }
    spec_t spec;
    memset(&spec, 0, sizeof(spec));
    if (parse_spec(spec_path, &spec) != 0)
        return 2;

    uint32_t max_idx = 0;
    for (size_t i = 0; i < spec.nbufs; ++i) {
        if (spec.bufs[i].idx > max_idx)
            max_idx = spec.bufs[i].idx;
    }
    size_t nbuf = (size_t)max_idx + 1;
    int *usage = calloc(nbuf, sizeof(*usage));
    uint64_t *bsz = calloc(nbuf, sizeof(*bsz));
    if (!usage || !bsz) {
        fprintf(stderr, "oom\n");
        return 2;
    }
    for (size_t i = 0; i < spec.nbufs; ++i) {
        usage[spec.bufs[i].idx] = spec.bufs[i].usage;
        bsz[spec.bufs[i].idx] = spec.bufs[i].size;
    }
    size_t in_idx[8];
    size_t nin = 0;
    int out_idx = -1;
    for (size_t j = 0; j < nbuf; ++j) {
        if (usage[j] == S600_USAGE_IN && nin < 8)
            in_idx[nin++] = j;
        if (usage[j] == S600_USAGE_OUT && out_idx < 0)
            out_idx = (int)j;
    }
    if (nin != 2 || out_idx < 0) {
        fprintf(stderr, "test expects 2 inputs + 1 output, got nin=%zu "
                        "out_idx=%d\n", nin, out_idx);
        return 2;
    }

    size_t n0 = (size_t)bsz[in_idx[0]] / sizeof(float);
    size_t n1 = (size_t)bsz[in_idx[1]] / sizeof(float);
    size_t out_sz = (size_t)bsz[out_idx];
    size_t nout = out_sz / sizeof(float);

    float *a = calloc(n0, sizeof(float));
    float *b = calloc(n1, sizeof(float));
    float *out = calloc(nout, sizeof(float));
    float *out_copy = calloc(nout, sizeof(float));
    float *a2 = calloc(n0, sizeof(float));
    float *b2 = calloc(n1, sizeof(float));
    if (!a || !b || !out || !out_copy || !a2 || !b2) {
        fprintf(stderr, "oom\n");
        return 2;
    }
    fill_inputs(a, n0, b, n1, 1);
    fill_inputs(a2, n0, b2, n1, 2);

    /* Caller-owned BPU buffers: set A (main) and set B (for rebinding). */
    void *ext_bufs[64] = {0};
    void *ext_bufs_b[64] = {0};
    for (size_t j = 0; j < nbuf; ++j) {
        if (usage[j] == 0)
            continue;
        uint64_t sz = bsz[j] ? bsz[j] : 4096u;
        uint64_t adA = hb_bpu_mem_alloc(sz, BPU_CACHEABLE);
        uint64_t adB = hb_bpu_mem_alloc(sz, BPU_CACHEABLE);
        if (!adA || !adB) {
            fprintf(stderr, "hb_bpu_mem_alloc failed for buffer %zu\n", j);
            return 2;
        }
        ext_bufs[j] = (void *)(uintptr_t)adA;
        ext_bufs_b[j] = (void *)(uintptr_t)adB;
        memset(ext_bufs[j], 0, sz);
        memset(ext_bufs_b[j], 0, sz);
    }
    memcpy(ext_bufs[in_idx[0]], a, n0 * sizeof(float));
    memcpy(ext_bufs[in_idx[1]], b, n1 * sizeof(float));
    memcpy(ext_bufs_b[in_idx[0]], a2, n0 * sizeof(float));
    memcpy(ext_bufs_b[in_idx[1]], b2, n1 * sizeof(float));

    s600_kernel_t k;
    memset(&k, 0, sizeof(k));
    k.name = "mul_1x1024";
    k.blob = blob;
    k.blob_len = blob_len;
    k.image = img;
    k.image_len = img_len;
    k.bufs = spec.bufs;
    k.nbufs = spec.nbufs;
    k.patches = spec.patches;
    k.npatches = spec.npatches;

    const void *inputs[2] = { a, b };
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "s600_open returned NULL");
    if (!ctx)
        return 2;

    /* ============================================================ */
    /* 1. baseline ext / copy / bench / reset (existing coverage)    */
    /* ============================================================ */
    double t_ext1 = 0.0;
    double w0 = wall_ms();
    int rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext1);
    double w_ext1 = wall_ms() - w0;
    printf("[ext] 1st: rc=%d wall=%.1f ms process=%.1f us\n",
           rc, w_ext1, t_ext1);
    CHECK(rc == 0, "s600_run_ext (1st) failed rc=%d", rc);
    memcpy(out, ext_bufs[out_idx], out_sz);
    {
        float err = max_cpu_err(out, a, n0, b, n1, nout);
        printf("[ext] vs CPU a*b: max_abs_err=%g\n", (double)err);
        CHECK(err < 1e-4f, "ext CPU mismatch max_abs_err=%g", err);
    }

    double t_ext2 = 0.0;
    w0 = wall_ms();
    rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext2);
    double w_ext2 = wall_ms() - w0;
    printf("[ext] 2nd (cached): rc=%d wall=%.1f ms process=%.1f us\n",
           rc, w_ext2, t_ext2);
    CHECK(rc == 0, "s600_run_ext (2nd) failed rc=%d", rc);
    CHECK(memcmp(out, ext_bufs[out_idx], out_sz) == 0,
          "ext 2nd run output differs");
    CHECK(w_ext2 < 50.0, "cached ext call too slow: %.1f ms", w_ext2);

    /* mutate caller inputs in place: zero-copy result must follow */
    fill_inputs(a, n0, b, n1, 3);
    memcpy(ext_bufs[in_idx[0]], a, n0 * sizeof(float));
    memcpy(ext_bufs[in_idx[1]], b, n1 * sizeof(float));
    memset(ext_bufs[out_idx], 0x5a, out_sz);
    double t_ext3 = 0.0;
    rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext3);
    printf("[ext] 3rd (new inputs): rc=%d process=%.1f us\n", rc, t_ext3);
    CHECK(rc == 0, "s600_run_ext (3rd) failed rc=%d", rc);
    {
        float err = max_cpu_err(ext_bufs[out_idx], a, n0, b, n1, nout);
        printf("[ext] 3rd vs CPU a*b: max_abs_err=%g\n", (double)err);
        CHECK(err < 1e-4f, "ext 3rd CPU mismatch max_abs_err=%g", err);
    }
    memcpy(out, ext_bufs[out_idx], out_sz);

    /* copy API on same ctx: must match ext byte-for-byte */
    double t_copy = 0.0;
    rc = s600_run(ctx, &k, inputs, 2, out_copy, out_sz, &t_copy);
    printf("[run] copy API: rc=%d process=%.1f us\n", rc, t_copy);
    CHECK(rc == 0, "s600_run failed rc=%d", rc);
    CHECK(memcmp(out_copy, out, out_sz) == 0, "run vs run_ext differs");

    {
        double avg = 0.0;
        int iters = 500;
        rc = s600_bench(ctx, &k, inputs, 2, out_copy, out_sz, iters, &avg);
        printf("[bench] rc=%d iters=%d avg=%.1f us\n", rc, iters, avg);
        CHECK(rc == 0, "s600_bench failed rc=%d", rc);
        CHECK(avg > 0.0, "bench avg not positive");
        CHECK(memcmp(out_copy, out, out_sz) == 0,
              "bench output differs from ext");
    }

    s600_reset(ctx);
    rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext2);
    CHECK(rc == 0, "run_ext after reset failed rc=%d", rc);
    CHECK(memcmp(out, ext_bufs[out_idx], out_sz) == 0,
          "output after reset differs");

    /* ============================================================ */
    /* 2. EXT pointer binding cache (same kernel, alternating A/B)   */
    /* ============================================================ */
    {
        s600_cache_stats_t before, after;
        s600_get_cache_stats(ctx, &before);

        rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext1);
        CHECK(rc == 0, "binding A failed");
        CHECK(max_cpu_err(ext_bufs[out_idx], a, n0, b, n1, nout) < 1e-4f,
              "binding A result wrong");
        memcpy(out, ext_bufs[out_idx], out_sz);

        rc = s600_run_ext(ctx, &k, ext_bufs_b, nbuf, &t_ext2);
        CHECK(rc == 0, "binding B failed");
        CHECK(max_cpu_err(ext_bufs_b[out_idx], a2, n0, b2, n1, nout) < 1e-4f,
              "binding B result wrong (stale patches?)");
        memcpy(out_copy, ext_bufs_b[out_idx], out_sz);

        rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext3);
        CHECK(rc == 0, "binding A2 failed");
        CHECK(memcmp(out, ext_bufs[out_idx], out_sz) == 0,
              "binding back to A result differs");

        s600_get_cache_stats(ctx, &after);
        printf("[bind] A->B->A: hits+%llu misses+%llu builds+%llu "
               "binding_builds+%llu rebinds+%llu\n",
               (unsigned long long)(after.hits - before.hits),
               (unsigned long long)(after.misses - before.misses),
               (unsigned long long)(after.builds - before.builds),
               (unsigned long long)(after.binding_builds - before.binding_builds),
               (unsigned long long)(after.rebinds - before.rebinds));
        CHECK(after.hits - before.hits == 3,
              "expected 3 session hits, got %llu",
              (unsigned long long)(after.hits - before.hits));
        CHECK(after.misses == before.misses && after.builds == before.builds,
              "changing EXT pointers must not rebuild sessions "
              "(misses+%llu builds+%llu)",
              (unsigned long long)(after.misses - before.misses),
              (unsigned long long)(after.builds - before.builds));
        CHECK(after.binding_builds - before.binding_builds == 1,
              "expected 1 extra binding build, got %llu",
              (unsigned long long)(after.binding_builds - before.binding_builds));
        CHECK(after.rebinds == before.rebinds,
              "2 cached bindings should not need rebind (rebinds+%llu)",
              (unsigned long long)(after.rebinds - before.rebinds));
    }

    /* ---- binding-hit vs cached timing (100 iterations) ---- */
    {
        const int iters = 100;
        double t0, t1;
        t0 = wall_ms();
        for (int i = 0; i < iters; ++i) {
            rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, NULL);
            CHECK(rc == 0, "cached loop failed at %d", i);
        }
        t1 = wall_ms();
        double cached_us = (t1 - t0) * 1e3 / iters;
        t0 = wall_ms();
        for (int i = 0; i < iters; ++i) {
            void **bb = (i & 1) ? ext_bufs_b : ext_bufs;
            rc = s600_run_ext(ctx, &k, bb, nbuf, NULL);
            CHECK(rc == 0, "A/B binding loop failed at %d", i);
        }
        t1 = wall_ms();
        double bind_us = (t1 - t0) * 1e3 / iters;
        printf("[bind-time] same-ptr=%.2f us/call, A/B-cached-bindings=%.2f "
               "us/call\n", cached_us, bind_us);
        CHECK(bind_us < cached_us + 100.0,
              "cached A/B binding slower than expected: %.1f vs %.1f",
              bind_us, cached_us);
    }

    /* ============================================================ */
    /* 2b. rebind path: more pointer sets than binding slots         */
    /* ============================================================ */
    if (S600_MAX_BINDINGS > 14) {
        printf("[rebind] skipped (S600_MAX_BINDINGS=%d > 14; forced-rebind "
               "coverage is in test_runtime_capacity)\n",
               S600_MAX_BINDINGS);
    } else {
        int nbind = S600_MAX_BINDINGS;
        int nsets = nbind + 2;
        void *sets[16][4];
        CHECK(nbuf <= 4, "test assumes <=4 buffers");
        memset(sets, 0, sizeof(sets));
        for (int si = 0; si < nsets; ++si) {
            fill_inputs(a, n0, b, n1, 100 + si);
            for (size_t j = 0; j < nbuf; ++j) {
                if (usage[j] == 0)
                    continue;
                uint64_t sz = bsz[j] ? bsz[j] : 4096u;
                uint64_t ad = hb_bpu_mem_alloc(sz, BPU_CACHEABLE);
                if (!ad) {
                    fprintf(stderr, "rebind set alloc failed\n");
                    return 2;
                }
                sets[si][j] = (void *)(uintptr_t)ad;
                memset(sets[si][j], 0, sz);
            }
            memcpy(sets[si][in_idx[0]], a, n0 * sizeof(float));
            memcpy(sets[si][in_idx[1]], b, n1 * sizeof(float));
        }

        /* Validate all sets against CPU; first nbind warm the binding slots. */
        s600_reset(ctx);
        s600_cache_stats_t st0, st1, st2;
        s600_get_cache_stats(ctx, &st0);
        for (int si = 0; si < nsets; ++si) {
            fill_inputs(a, n0, b, n1, 100 + si);
            rc = s600_run_ext(ctx, &k, sets[si], nbuf, NULL);
            CHECK(rc == 0, "rebind set %d failed", si);
            float err = max_cpu_err(sets[si][out_idx], a, n0, b, n1, nout);
            CHECK(err < 1e-4f, "rebind set %d wrong (err=%g)", si, (double)err);
        }
        s600_get_cache_stats(ctx, &st1);
        printf("[rebind] %d sets with %d binding slots: builds+%llu "
               "binding_builds+%llu rebinds+%llu evictions+%llu\n",
               nsets, nbind,
               (unsigned long long)(st1.builds - st0.builds),
               (unsigned long long)(st1.binding_builds - st0.binding_builds),
               (unsigned long long)(st1.rebinds - st0.rebinds),
               (unsigned long long)(st1.evictions - st0.evictions));
        CHECK(st1.builds - st0.builds == 1,
              "rebind sets should share one session (builds+%llu)",
              (unsigned long long)(st1.builds - st0.builds));
        CHECK(st1.binding_builds - st0.binding_builds == (uint64_t)nbind,
              "expected %d binding builds, got %llu", nbind,
              (unsigned long long)(st1.binding_builds - st0.binding_builds));
        CHECK(st1.rebinds - st0.rebinds == 2,
              "expected 2 rebinds for %d sets, got %llu", nsets,
              (unsigned long long)(st1.rebinds - st0.rebinds));

        /* Cycle nsets > nbind: every call now evicts/rebinds, verify all. */
        const int iters = 100;
        s600_get_cache_stats(ctx, &st1);
        double t0 = wall_ms();
        for (int i = 0; i < iters; ++i) {
            int si = i % nsets;
            fill_inputs(a, n0, b, n1, 100 + si);
            rc = s600_run_ext(ctx, &k, sets[si], nbuf, NULL);
            CHECK(rc == 0, "rebind loop %d failed", i);
            float err = max_cpu_err(sets[si][out_idx], a, n0, b, n1, nout);
            CHECK(err < 1e-4f, "rebind loop %d set %d wrong (err=%g)",
                  i, si, (double)err);
        }
        double t1 = wall_ms();
        s600_get_cache_stats(ctx, &st2);
        double rebind_us = (t1 - t0) * 1e3 / iters;
        printf("[rebind-time] full-binding cycle (%d sets, %d slots): "
               "%.2f us/call; rebinds+%llu builds+%llu binding_builds+%llu\n",
               nsets, nbind, rebind_us,
               (unsigned long long)(st2.rebinds - st1.rebinds),
               (unsigned long long)(st2.builds - st1.builds),
               (unsigned long long)(st2.binding_builds - st1.binding_builds));
        CHECK(st2.rebinds - st1.rebinds == (uint64_t)iters,
              "expected %d rebinds, got %llu", iters,
              (unsigned long long)(st2.rebinds - st1.rebinds));
        CHECK(st2.builds == st1.builds && st2.binding_builds == st1.binding_builds,
              "rebind cycle must not allocate new sessions/bindings");
        CHECK(rebind_us < 5000.0, "rebind too slow: %.1f us/call", rebind_us);

        s600_reset(ctx); /* drop sessions referencing sets before freeing */
        for (int si = 0; si < nsets; ++si) {
            for (size_t j = 0; j < nbuf; ++j) {
                if (sets[si][j])
                    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)sets[si][j]);
            }
        }
    }

    /* ============================================================ */
    /* 3. multi-session cache: 7 kernels x 28 layers                */
    /* ============================================================ */
    /* Seven distinct kernel identities (separate bufs/patches arrays,
       same blob/image) to exercise the LRU session cache. */
    {
        enum { NK = 7 };
        s600_buf_desc_t kbufs[NK][8];
        s600_patch_t kpatches[NK][32];
        s600_kernel_t kern[NK];
        char names[NK][16];
        CHECK(spec.nbufs <= 8 && spec.npatches <= 32,
              "spec too big for test arrays");
        for (int t = 0; t < NK; ++t) {
            memcpy(kbufs[t], spec.bufs, spec.nbufs * sizeof(s600_buf_desc_t));
            memcpy(kpatches[t], spec.patches,
                   spec.npatches * sizeof(s600_patch_t));
            snprintf(names[t], sizeof(names[t]), "mul_k%d", t);
            memset(&kern[t], 0, sizeof(kern[t]));
            kern[t].name = names[t];
            kern[t].blob = blob;
            kern[t].blob_len = blob_len;
            kern[t].image = img;
            kern[t].image_len = img_len;
            kern[t].bufs = kbufs[t];
            kern[t].nbufs = spec.nbufs;
            kern[t].patches = kpatches[t];
            kern[t].npatches = spec.npatches;
        }

        s600_reset(ctx);
        /* ext_bufs still contains the phase-1 inputs (seed 3). */
        fill_inputs(a, n0, b, n1, 3);
        /* warm up all 7 (first use builds each session) */
        double w0w = wall_ms();
        for (int t = 0; t < NK; ++t) {
            rc = s600_run_ext(ctx, &kern[t], ext_bufs, nbuf, NULL);
            CHECK(rc == 0, "multi warmup %d failed", t);
            CHECK(max_cpu_err(ext_bufs[out_idx], a, n0, b, n1, nout) < 1e-4f,
                  "multi warmup %d wrong", t);
        }
        double warm_ms = wall_ms() - w0w;
        s600_cache_stats_t st0, st1, st2;
        s600_get_cache_stats(ctx, &st0);
        printf("[multi] warmup 7 kernels: %.2f ms, sessions=%u builds=%llu "
               "misses=%llu\n", warm_ms, st0.nsessions,
               (unsigned long long)st0.builds,
               (unsigned long long)st0.misses);
        CHECK(st0.nsessions == NK, "expected %d cached sessions, got %u",
              NK, st0.nsessions);

        /* 28 layers x 7 kernels = 196 calls, no reset => all cache hits */
        const int layers = 28;
        w0w = wall_ms();
        for (int l = 0; l < layers; ++l) {
            for (int t = 0; t < NK; ++t) {
                rc = s600_run_ext(ctx, &kern[t], ext_bufs, nbuf, NULL);
                CHECK(rc == 0, "multi cached %d/%d failed", l, t);
            }
            rc = (max_cpu_err(ext_bufs[out_idx], a, n0, b, n1, nout) < 1e-4f)
                 ? 0 : -1;
            CHECK(rc == 0, "multi cached layer %d wrong", l);
        }
        double after_ms = wall_ms() - w0w;
        s600_get_cache_stats(ctx, &st1);
        printf("[multi] 7x28 after (cached): %.2f ms (%.1f us/call); "
               "hits+%llu misses+%llu builds+%llu evictions+%llu\n",
               after_ms, after_ms * 1e3 / (layers * NK),
               (unsigned long long)(st1.hits - st0.hits),
               (unsigned long long)(st1.misses - st0.misses),
               (unsigned long long)(st1.builds - st0.builds),
               (unsigned long long)(st1.evictions - st0.evictions));
        CHECK(st1.hits - st0.hits == (uint64_t)(layers * NK),
              "expected %d hits, got %llu", layers * NK,
              (unsigned long long)(st1.hits - st0.hits));
        CHECK(st1.misses == st0.misses && st1.builds == st0.builds,
              "multi-kernel loop rebuilt sessions");

        /* before emulation: reset before every call (old single-session
           behavior: evict/rebuild image+task every call) */
        double w0b = wall_ms();
        for (int l = 0; l < layers; ++l) {
            for (int t = 0; t < NK; ++t) {
                s600_reset(ctx);
                rc = s600_run_ext(ctx, &kern[t], ext_bufs, nbuf, NULL);
                CHECK(rc == 0, "multi before %d/%d failed", l, t);
            }
        }
        double before_ms = wall_ms() - w0b;
        s600_get_cache_stats(ctx, &st2);
        printf("[multi] 7x28 before (reset each call): %.2f ms (%.1f us/call)\n",
               before_ms, before_ms * 1e3 / (layers * NK));
        printf("[multi] speedup=%.2fx; session rebuild ~%.1f us/call; "
               "hit-rate after warmup=100%% (%d/%d)\n",
               before_ms / (after_ms > 0.0 ? after_ms : 1e-9),
               (before_ms - after_ms) * 1e3 / (layers * NK), layers * NK,
               layers * NK);
        CHECK(after_ms < before_ms,
              "cached multi-kernel loop not faster than rebuild loop");
    }

    /* ============================================================ */
    /* 3b. distinct-image multi-session / multi-ctx correctness     */
    /* ============================================================ */
    {
        const s600_kernel_t *vk[5] = {
            &s600_kernel_vpu_add, &s600_kernel_vpu_sub,
            &s600_kernel_vpu_mul, &s600_kernel_vpu_max,
            &s600_kernel_vpu_min,
        };
        enum { VN = 1024, VK = 5 };
        float *va = malloc(VN * sizeof(float));
        float *vb = malloc(VN * sizeof(float));
        CHECK(va && vb, "alloc failed");
        for (int i = 0; i < VN; ++i) {
            va[i] = 2.0f + 0.01f * (float)(i % 37);
            vb[i] = 3.0f + 0.02f * (float)(i % 29);
        }
        void *vbuf[VK][3];
        int vin[VK][2], vout[VK];
        memset(vbuf, 0, sizeof(vbuf));
        for (int t = 0; t < VK; ++t) {
            CHECK(vpu_buf_indices(vk[t], vin[t], &vout[t]) == 0,
                  "vpu kernel %d buffer layout unexpected", t);
            for (int j = 0; j < 3; ++j) {
                uint64_t ad = hb_bpu_mem_alloc(4096, BPU_CACHEABLE);
                CHECK(ad != 0, "vpu buf alloc failed");
                vbuf[t][j] = (void *)(uintptr_t)ad;
                memset(vbuf[t][j], 0, 4096);
            }
        }
        s600_reset(ctx);
        double vt0 = wall_ms();
        for (int round = 0; round < 28; ++round) {
            for (int t = 0; t < VK; ++t) {
                memcpy(vbuf[t][vin[t][0]], va, VN * sizeof(float));
                memcpy(vbuf[t][vin[t][1]], vb, VN * sizeof(float));
                rc = s600_run_ext(ctx, vk[t], vbuf[t], 3, NULL);
                CHECK(rc == 0, "vpu multi %d/%d failed", round, t);
                const float *got = (const float *)vbuf[t][vout[t]];
                float maxerr = 0.0f;
                for (int i = 0; i < VN; ++i) {
                    float e = got[i] - vpu_ref(t, va[i], vb[i]);
                    if (e < 0)
                        e = -e;
                    if (e > maxerr)
                        maxerr = e;
                }
                CHECK(maxerr < 1e-4f, "vpu multi %d/%d wrong (err=%g)",
                      round, t, (double)maxerr);
            }
        }
        double vt_ms = wall_ms() - vt0;
        printf("[vpu-multi] %d distinct-image kernels x 28 rounds: %.2f ms, "
               "all outputs numerically verified\n", VK, vt_ms);

        /* Copy path too (s600_run builds its own buffers, same images). */
        for (int round = 0; round < 3; ++round) {
            for (int t = 0; t < VK; ++t) {
                float *vout_host = malloc(VN * sizeof(float));
                CHECK(vout_host != NULL, "alloc failed");
                const void *ins[2] = { va, vb };
                rc = s600_run(ctx, vk[t], ins, 2, vout_host,
                              VN * sizeof(float), NULL);
                CHECK(rc == 0, "vpu copy %d/%d failed", round, t);
                float maxerr = 0.0f;
                for (int i = 0; i < VN; ++i) {
                    float e = vout_host[i] - vpu_ref(t, va[i], vb[i]);
                    if (e < 0)
                        e = -e;
                    if (e > maxerr)
                        maxerr = e;
                }
                CHECK(maxerr < 1e-4f, "vpu copy %d/%d wrong (err=%g)",
                      round, t, (double)maxerr);
                free(vout_host);
            }
        }

        /* Two contexts in one process: the shared image is process-wide, so
           alternating kernels across contexts must still switch correctly. */
        s600_ctx *ctx2 = s600_open();
        CHECK(ctx2 != NULL, "second ctx open failed");
        for (int round = 0; round < 3; ++round) {
            int ca = (round & 1) ? 1 : 0;
            int cb = (round & 1) ? 0 : 2;
            int seq[4][2] = { {1, ca}, {2, cb}, {1, ca}, {2, cb} };
            for (int si = 0; si < 4; ++si) {
                s600_ctx *cc = (seq[si][0] == 1) ? ctx : ctx2;
                int t = seq[si][1];
                memcpy(vbuf[t][vin[t][0]], va, VN * sizeof(float));
                memcpy(vbuf[t][vin[t][1]], vb, VN * sizeof(float));
                rc = s600_run_ext(cc, vk[t], vbuf[t], 3, NULL);
                CHECK(rc == 0, "ctx-interleave %d/%d failed", round, si);
                const float *got = (const float *)vbuf[t][vout[t]];
                float maxerr = 0.0f;
                for (int i = 0; i < VN; ++i) {
                    float e = got[i] - vpu_ref(t, va[i], vb[i]);
                    if (e < 0)
                        e = -e;
                    if (e > maxerr)
                        maxerr = e;
                }
                CHECK(maxerr < 1e-4f,
                      "ctx-interleave %d/%d op %d wrong (err=%g)",
                      round, si, t, (double)maxerr);
            }
        }
        s600_close(ctx2);
        s600_reset(ctx); /* drop sessions before freeing vbuf */
        for (int t = 0; t < VK; ++t)
            for (int j = 0; j < 3; ++j)
                if (vbuf[t][j])
                    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vbuf[t][j]);
        free(va);
        free(vb);
    }

    /* ============================================================ */
    /* 4. explicit masks: clean_mask=0 and out-of-range bits        */
    /* ============================================================ */
    {
        fill_inputs(a, n0, b, n1, 4);
        memcpy(ext_bufs[in_idx[0]], a, n0 * sizeof(float));
        memcpy(ext_bufs[in_idx[1]], b, n1 * sizeof(float));
        /* Caller-managed CLEAN (simulating weight_prepare / scratch flush) */
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ext_bufs[in_idx[0]],
                               bsz[in_idx[0]], BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ext_bufs[in_idx[1]],
                               bsz[in_idx[1]], BPU_MEM_CLEAN);
        double t = 0.0;
        rc = s600_run_ext_ex(ctx, &k, ext_bufs, nbuf, 0ull,
                             (1ull << out_idx), &t);
        printf("[mask] clean_mask=0 (caller cleaned inputs): rc=%d "
               "process=%.1f us err=%g\n", rc, t,
               (double)max_cpu_err(ext_bufs[out_idx], a, n0, b, n1, nout));
        CHECK(rc == 0, "run_ext_ex clean_mask=0 failed rc=%d", rc);
        CHECK(max_cpu_err(ext_bufs[out_idx], a, n0, b, n1, nout) < 1e-4f,
              "clean_mask=0 result wrong");

        /* Out-of-range / absent mask bits must be ignored. */
        fill_inputs(a2, n0, b2, n1, 5);
        memcpy(ext_bufs[in_idx[0]], a2, n0 * sizeof(float));
        memcpy(ext_bufs[in_idx[1]], b2, n1 * sizeof(float));
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ext_bufs[in_idx[0]],
                               bsz[in_idx[0]], BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ext_bufs[in_idx[1]],
                               bsz[in_idx[1]], BPU_MEM_CLEAN);
        uint64_t extra_bits = (1ull << 50) | (1ull << 63);
        rc = s600_run_ext_ex(ctx, &k, ext_bufs, nbuf,
                             (1ull << in_idx[0]) | (1ull << in_idx[1]) |
                                 extra_bits,
                             (1ull << out_idx) | extra_bits, &t);
        printf("[mask] out-of-range bits ignored: rc=%d err=%g\n", rc,
               (double)max_cpu_err(ext_bufs[out_idx], a2, n0, b2, n1, nout));
        CHECK(rc == 0, "run_ext_ex with extra mask bits failed rc=%d", rc);
        CHECK(max_cpu_err(ext_bufs[out_idx], a2, n0, b2, n1, nout) < 1e-4f,
              "extra mask bits result wrong");
    }

    /* ============================================================ */
    /* 5. multi-OUT buffer invalidation                             */
    /* ============================================================ */
    {
        /* Kernel with 4 buffers: 0,1 IN; 2 OUT (unused); 3 OUT (written).
           Redirect all buf-2 patches to buf 3 so the BPU writes to idx 3. */
        s600_buf_desc_t mbufs[4] = {
            { 0, 4096, S600_USAGE_IN },
            { 1, 4096, S600_USAGE_IN },
            { 2, 4096, S600_USAGE_OUT },
            { 3, 4096, S600_USAGE_OUT },
        };
        s600_patch_t mpatches[32];
        CHECK(spec.npatches <= 32, "spec too many patches");
        memcpy(mpatches, spec.patches, spec.npatches * sizeof(s600_patch_t));
        for (size_t i = 0; i < spec.npatches; ++i) {
            if (mpatches[i].kind != S600_PATCH_CORE &&
                mpatches[i].kind != S600_PATCH_IMGDEV &&
                mpatches[i].kind != S600_PATCH_IMGHOST &&
                mpatches[i].kind != S600_PATCH_IMGADDR &&
                mpatches[i].buf == out_idx)
                mpatches[i].buf = 3;
        }
        s600_kernel_t km;
        memset(&km, 0, sizeof(km));
        km.name = "mul_multi_out";
        km.blob = blob;
        km.blob_len = blob_len;
        km.image = img;
        km.image_len = img_len;
        km.bufs = mbufs;
        km.nbufs = 4;
        km.patches = mpatches;
        km.npatches = spec.npatches;

        void *m_bufs[4] = {0};
        for (int j = 0; j < 4; ++j) {
            uint64_t ad = hb_bpu_mem_alloc(4096, BPU_CACHEABLE);
            if (!ad) {
                fprintf(stderr, "multi-out alloc failed\n");
                return 2;
            }
            m_bufs[j] = (void *)(uintptr_t)ad;
            memset(m_bufs[j], 0, 4096);
        }

        /* Inputs P1; default run_ext: CLEAN all, INVALIDATE all OUT (2 & 3).
           If only the first OUT (idx2) were invalidated, idx3 would show
           stale zeros from the memset cache lines. */
        fill_inputs(a, n0, b, n1, 6);
        memcpy(m_bufs[0], a, n0 * sizeof(float));
        memcpy(m_bufs[1], b, n1 * sizeof(float));
        rc = s600_run_ext(ctx, &km, m_bufs, 4, NULL);
        float err = max_cpu_err(m_bufs[3], a, n0, b, n1, nout);
        printf("[multi-out] default run_ext: rc=%d out3 vs CPU err=%g "
               "(idx2 first OUT, idx3 written+OUT)\n", rc, (double)err);
        CHECK(rc == 0, "multi-out run_ext failed rc=%d", rc);
        CHECK(err < 1e-4f, "multi-out idx3 stale/wrong (err=%g)", (double)err);

        /* Load idx3 into CPU cache (V1), then run with invalidate_mask=0:
           BPU writes V2 into idx3 memory, CPU cache keeps V1. */
        volatile float *vp = (volatile float *)m_bufs[3];
        float seen_before = 0.0f;
        for (size_t i = 0; i < nout; ++i)
            seen_before += vp[i];
        (void)seen_before;

        fill_inputs(a2, n0, b2, n1, 7);
        memcpy(m_bufs[0], a2, n0 * sizeof(float));
        memcpy(m_bufs[1], b2, n1 * sizeof(float));
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)m_bufs[0], 4096,
                               BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)m_bufs[1], 4096,
                               BPU_MEM_CLEAN);
        rc = s600_run_ext_ex(ctx, &km, m_bufs, 4, 0ull, 0ull, NULL);
        CHECK(rc == 0, "multi-out mask=0 failed rc=%d", rc);
        float stale_sum = 0.0f;
        for (size_t i = 0; i < nout; ++i)
            stale_sum += vp[i];
        (void)stale_sum;
        /* Inspect the first float directly via volatile read. */
        float first_after_noinv = vp[0];
        float expected_old = (a[0] * b[0]);
        float expected_new = (a2[0] * b2[0]);
        int stale_observable =
            local_fabs(first_after_noinv - expected_old) < 1e-4f &&
            local_fabs(first_after_noinv - expected_new) > 1e-4f;
        printf("[multi-out] invalidate_mask=0: out3[0]=%g (old=%g new=%g) "
               "stale_observable=%d\n",
               (double)first_after_noinv, (double)expected_old,
               (double)expected_new, stale_observable);

        /* Manual invalidate => must see V2 */
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)m_bufs[3], 4096,
                               BPU_MEM_INVALIDATE);
        err = max_cpu_err(m_bufs[3], a2, n0, b2, n1, nout);
        printf("[multi-out] after manual invalidate: out3 vs CPU err=%g\n",
               (double)err);
        CHECK(err < 1e-4f, "manual invalidate did not expose new output");

        /* mask with only the written buffer idx3 -> must see V2.
           Prepare stale state: run V1 with bit3 invalidated, read it. */
        fill_inputs(a, n0, b, n1, 6);
        memcpy(m_bufs[0], a, n0 * sizeof(float));
        memcpy(m_bufs[1], b, n1 * sizeof(float));
        rc = s600_run_ext_ex(ctx, &km, m_bufs, 4,
                             (1ull << 0) | (1ull << 1), (1ull << 3), NULL);
        CHECK(rc == 0, "multi-out mask bit3 failed rc=%d", rc);
        CHECK(max_cpu_err(m_bufs[3], a, n0, b, n1, nout) < 1e-4f,
              "multi-out mask bit3 result wrong");
        for (size_t i = 0; i < nout; ++i)
            stale_sum += vp[i];

        fill_inputs(a2, n0, b2, n1, 7);
        memcpy(m_bufs[0], a2, n0 * sizeof(float));
        memcpy(m_bufs[1], b2, n1 * sizeof(float));
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)m_bufs[0], 4096,
                               BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)m_bufs[1], 4096,
                               BPU_MEM_CLEAN);
        /* invalidate only bit2 (the unused OUT): idx3 stays stale */
        rc = s600_run_ext_ex(ctx, &km, m_bufs, 4, 0ull, (1ull << 2), NULL);
        CHECK(rc == 0, "multi-out mask bit2 failed rc=%d", rc);
        if (stale_observable) {
            float v = vp[0];
            CHECK(local_fabs(v - expected_old) < 1e-4f,
                  "mask bit2 unexpectedly invalidated idx3 (got %g)", (double)v);
        }
        /* Now invalidate bit3 only: must expose V2 */
        rc = s600_run_ext_ex(ctx, &km, m_bufs, 4, 0ull, (1ull << 3), NULL);
        CHECK(rc == 0, "multi-out mask bit3 second call failed rc=%d", rc);
        err = max_cpu_err(m_bufs[3], a2, n0, b2, n1, nout);
        printf("[multi-out] mask bit3 invalidate: out3 vs CPU err=%g\n",
               (double)err);
        CHECK(err < 1e-4f, "mask bit3 did not invalidate idx3");

        for (int j = 0; j < 4; ++j)
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)m_bufs[j]);
    }

    /* ============================================================ */
    /* 6. negative paths                                            */
    /* ============================================================ */
    {
        int nrc;
        void *bad_bufs[64];
        memcpy(bad_bufs, ext_bufs, sizeof(bad_bufs));
        bad_bufs[in_idx[1]] = NULL;
        nrc = s600_run_ext(ctx, &k, bad_bufs, nbuf, NULL);
        CHECK(nrc != 0, "NULL buffer should fail, rc=%d", nrc);
        nrc = s600_run_ext(ctx, &k, ext_bufs, nbuf - 1, NULL);
        CHECK(nrc != 0, "short bufs array should fail, rc=%d", nrc);
        nrc = s600_run_ext(NULL, &k, ext_bufs, nbuf, NULL);
        CHECK(nrc != 0, "NULL ctx should fail, rc=%d", nrc);
        nrc = s600_run_ext_ex(ctx, &k, ext_bufs, nbuf - 1, 0, 0, NULL);
        CHECK(nrc != 0, "run_ext_ex short bufs should fail, rc=%d", nrc);
        nrc = s600_get_cache_stats(ctx, NULL);
        CHECK(nrc != 0, "cache_stats NULL should fail, rc=%d", nrc);
    }

    s600_close(ctx);
    for (size_t j = 0; j < nbuf; ++j) {
        if (ext_bufs[j])
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ext_bufs[j]);
        if (ext_bufs_b[j])
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ext_bufs_b[j]);
    }
    free(a);
    free(b);
    free(a2);
    free(b2);
    free(out);
    free(out_copy);
    free(blob);
    free(img);
    free(usage);
    free(bsz);
    free(spec.bufs);
    free(spec.patches);

    if (failures) {
        printf("RESULT: FAIL (%d failure(s))\n", failures);
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
