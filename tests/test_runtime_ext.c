#include "s600ops.h"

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
        } else if (!strcmp(kind, "imgdev") || !strcmp(kind, "imghost")) {
            unsigned off;
            unsigned long long d;
            s600_patch_t p = {0};
            if (fscanf(f, "%u %llu", &off, &d) != 2)
                goto out;
            p.kind = !strcmp(kind, "imgdev") ? S600_PATCH_IMGDEV
                                             : S600_PATCH_IMGHOST;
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

static float local_fabs(float x)
{
    return x < 0.0f ? -x : x;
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
    if (!a || !b || !out || !out_copy) {
        fprintf(stderr, "oom\n");
        return 2;
    }
    for (size_t i = 0; i < n0; ++i)
        a[i] = ((float)((i * 37) % 101) - 50.0f) * 0.073f;
    for (size_t i = 0; i < n1; ++i)
        b[i] = ((float)((i * 53) % 97) - 48.0f) * 0.041f;

    /* Caller-owned BPU buffers for every present buffer index. */
    void *ext_bufs[64] = {0};
    for (size_t j = 0; j < nbuf; ++j) {
        if (usage[j] == 0)
            continue;
        uint64_t sz = bsz[j] ? bsz[j] : 4096u;
        uint64_t addr = hb_bpu_mem_alloc(sz, BPU_CACHEABLE);
        if (!addr) {
            fprintf(stderr, "hb_bpu_mem_alloc failed for buffer %zu\n", j);
            return 2;
        }
        ext_bufs[j] = (void *)(uintptr_t)addr;
        memset(ext_bufs[j], 0, sz);
    }
    memcpy(ext_bufs[in_idx[0]], a, n0 * sizeof(float));
    memcpy(ext_bufs[in_idx[1]], b, n1 * sizeof(float));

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

    /* ---- 1st ext call: core_open + session build ---- */
    double t_ext1 = 0.0;
    double w0 = wall_ms();
    int rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext1);
    double w_ext1 = wall_ms() - w0;
    printf("[ext] 1st: rc=%d wall=%.1f ms process=%.1f us\n",
           rc, w_ext1, t_ext1);
    CHECK(rc == 0, "s600_run_ext (1st) failed rc=%d", rc);
    memcpy(out, ext_bufs[out_idx], out_sz);

    /* compare against CPU and copy API */
    {
        float maxerr = 0.0f;
        for (size_t i = 0; i < nout; ++i) {
            float ref = (i < n0 ? a[i] : 0.0f) * (i < n1 ? b[i] : 0.0f);
            float e = local_fabs(out[i] - ref);
            if (e > maxerr)
                maxerr = e;
        }
        printf("[ext] vs CPU a*b: max_abs_err=%g\n", (double)maxerr);
        CHECK(maxerr < 1e-4f, "ext CPU mismatch max_abs_err=%g", maxerr);
    }

    /* ---- 2nd ext call with unchanged kernel/pointers: should reuse task ---- */
    double t_ext2 = 0.0;
    w0 = wall_ms();
    rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext2);
    double w_ext2 = wall_ms() - w0;
    printf("[ext] 2nd (cached): rc=%d wall=%.1f ms process=%.1f us\n",
           rc, w_ext2, t_ext2);
    CHECK(rc == 0, "s600_run_ext (2nd) failed rc=%d", rc);
    CHECK(memcmp(out, ext_bufs[out_idx], out_sz) == 0,
          "ext 2nd run output differs");
    printf("[ext] reuse: 2nd wall %.1f ms vs 1st %.1f ms (expect much smaller)\n",
           w_ext2, w_ext1);
    CHECK(w_ext2 < 50.0, "cached ext call too slow: %.1f ms", w_ext2);

    /* ---- mutate caller inputs in place: zero-copy result must follow ---- */
    for (size_t i = 0; i < n0; ++i)
        a[i] = ((float)((i * 17) % 89) - 44.0f) * 0.051f;
    for (size_t i = 0; i < n1; ++i)
        b[i] = ((float)((i * 29) % 83) - 41.0f) * 0.037f;
    memcpy(ext_bufs[in_idx[0]], a, n0 * sizeof(float));
    memcpy(ext_bufs[in_idx[1]], b, n1 * sizeof(float));
    memset(ext_bufs[out_idx], 0x5a, out_sz); /* poison output buffer */
    double t_ext3 = 0.0;
    w0 = wall_ms();
    rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext3);
    double w_ext3 = wall_ms() - w0;
    printf("[ext] 3rd (new inputs): rc=%d wall=%.1f ms process=%.1f us\n",
           rc, w_ext3, t_ext3);
    CHECK(rc == 0, "s600_run_ext (3rd) failed rc=%d", rc);
    {
        float maxerr = 0.0f;
        float *got = ext_bufs[out_idx];
        for (size_t i = 0; i < nout; ++i) {
            float ref = (i < n0 ? a[i] : 0.0f) * (i < n1 ? b[i] : 0.0f);
            float e = local_fabs(got[i] - ref);
            if (e > maxerr)
                maxerr = e;
        }
        printf("[ext] 3rd vs CPU a*b: max_abs_err=%g\n", (double)maxerr);
        CHECK(maxerr < 1e-4f, "ext 3rd CPU mismatch max_abs_err=%g", maxerr);
    }

    /* ---- copy API on the same ctx: compare byte-for-byte with ext ---- */
    double t_copy = 0.0;
    w0 = wall_ms();
    rc = s600_run(ctx, &k, inputs, 2, out_copy, out_sz, &t_copy);
    double w_copy = wall_ms() - w0;
    printf("[run] copy API: rc=%d wall=%.1f ms process=%.1f us\n",
           rc, w_copy, t_copy);
    CHECK(rc == 0, "s600_run failed rc=%d", rc);
    CHECK(memcmp(out_copy, ext_bufs[out_idx], out_sz) == 0,
          "run vs run_ext output differs");

    /* ---- bench reuses the cached task ---- */
    {
        double avg = 0.0;
        int iters = 500;
        rc = s600_bench(ctx, &k, inputs, 2, out_copy, out_sz, iters, &avg);
        printf("[bench] rc=%d iters=%d avg=%.1f us\n", rc, iters, avg);
        CHECK(rc == 0, "s600_bench failed rc=%d", rc);
        CHECK(avg > 0.0, "bench avg not positive");
        CHECK(memcmp(out_copy, ext_bufs[out_idx], out_sz) == 0,
              "bench output differs from ext");
    }

    /* ---- reset cache; next run must rebuild correctly (core kept) ---- */
    s600_reset(ctx);
    w0 = wall_ms();
    rc = s600_run_ext(ctx, &k, ext_bufs, nbuf, &t_ext2);
    double w_after_reset = wall_ms() - w0;
    printf("[ext] after reset: rc=%d wall=%.1f ms process=%.1f us\n",
           rc, w_after_reset, t_ext2);
    CHECK(rc == 0, "run_ext after reset failed rc=%d", rc);
    CHECK(memcmp(out_copy, ext_bufs[out_idx], out_sz) == 0,
          "output after reset differs");

    /* ---- negative paths ---- */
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
    }

    s600_close(ctx);
    for (size_t j = 0; j < nbuf; ++j) {
        if (ext_bufs[j])
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ext_bufs[j]);
    }
    free(a);
    free(b);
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
