/* examples/runtime_demo.c
 *
 * Minimal board-side demo of the s600 runtime:
 * loads a captured blob/image/spec from files (demo code only; the library
 * itself never reads files), builds an s600_kernel_t, runs it once and
 * benchmarks it.
 *
 * Build:  make bin/examples/runtime_demo
 * Run:    ./bin/examples/runtime_demo [blob img spec] [iters]
 *         (defaults: /tmp/cap_before.bin /tmp/cap_img.bin /tmp/cap_spec.txt 500)
 */
#define _POSIX_C_SOURCE 200809L

#include "s600ops.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv)
{
    const char *blob_path = "/tmp/cap_before.bin";
    const char *img_path = "/tmp/cap_img.bin";
    const char *spec_path = "/tmp/cap_spec.txt";
    int iters = 500;

    if (argc == 1) {
        /* defaults */
    } else if (argc == 4 || argc == 5) {
        blob_path = argv[1];
        img_path = argv[2];
        spec_path = argv[3];
        if (argc == 5)
            iters = atoi(argv[4]);
    } else {
        fprintf(stderr, "usage: %s [blob img spec] [iters]\n", argv[0]);
        return 2;
    }
    if (iters < 1)
        iters = 1;

    size_t blob_len = 0, img_len = 0;
    uint8_t *blob = read_file(blob_path, &blob_len);
    uint8_t *img = read_file(img_path, &img_len);
    if (!blob || !img) {
        fprintf(stderr, "cannot read blob/image (%s, %s)\n",
                blob_path, img_path);
        return 1;
    }
    spec_t spec;
    memset(&spec, 0, sizeof(spec));
    if (parse_spec(spec_path, &spec) != 0)
        return 1;

    uint32_t max_idx = 0;
    for (size_t i = 0; i < spec.nbufs; ++i) {
        if (spec.bufs[i].idx > max_idx)
            max_idx = spec.bufs[i].idx;
    }
    size_t nb = (size_t)max_idx + 1;
    int *usage = calloc(nb, sizeof(*usage));
    uint64_t *bsz = calloc(nb, sizeof(*bsz));
    for (size_t i = 0; i < spec.nbufs; ++i) {
        usage[spec.bufs[i].idx] = spec.bufs[i].usage;
        bsz[spec.bufs[i].idx] = spec.bufs[i].size;
    }

    /* One host buffer per IN buffer (idx ascending: same order the runtime
       consumes them). */
    void *in_bufs[64] = {0};
    size_t nin = 0;
    int out_idx = -1;
    for (size_t j = 0; j < nb; ++j) {
        if (usage[j] == S600_USAGE_IN && nin < 64) {
            size_t sz = (size_t)(bsz[j] ? bsz[j] : 4096u);
            float *p = calloc(1, sz);
            for (size_t i = 0; i < sz / sizeof(float); ++i) {
                p[i] = ((float)((i * 37 + nin * 11) % 101) - 50.0f) * 0.05f;
            }
            in_bufs[nin++] = p;
        } else if (usage[j] == S600_USAGE_OUT && out_idx < 0) {
            out_idx = (int)j;
        }
    }
    if (out_idx < 0) {
        fprintf(stderr, "spec has no OUT buffer\n");
        return 1;
    }
    size_t out_sz = (size_t)(bsz[out_idx] ? bsz[out_idx] : 4096u);
    void *out = calloc(1, out_sz);

    s600_kernel_t k;
    memset(&k, 0, sizeof(k));
    k.name = "demo";
    k.blob = blob;
    k.blob_len = blob_len;
    k.image = img;
    k.image_len = img_len;
    k.bufs = spec.bufs;
    k.nbufs = spec.nbufs;
    k.patches = spec.patches;
    k.npatches = spec.npatches;

    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }

    double t_us = 0.0;
    int rc = s600_run(ctx, &k, (const void *const *)in_bufs, nin,
                      out, out_sz, &t_us);
    printf("run  rc=%d  time=%.1f us  (inputs=%zu, out=%zu B)\n",
           rc, t_us, nin, out_sz);
    if (rc == 0) {
        float *f = out;
        size_t nf = out_sz / sizeof(float);
        printf("out[0..3] = %g %g %g %g\n", f[0], f[1], f[2], f[3]);
        if (nf >= 8)
            printf("out[4..7] = %g %g %g %g\n", f[4], f[5], f[6], f[7]);
    }

    double avg_us = 0.0;
    rc = s600_bench(ctx, &k, (const void *const *)in_bufs, nin,
                    out, out_sz, iters, &avg_us);
    printf("bench rc=%d  iters=%d  avg=%.1f us\n", rc, iters, avg_us);

    s600_close(ctx);
    for (size_t i = 0; i < nin; ++i)
        free(in_bufs[i]);
    free(out);
    free(blob);
    free(img);
    free(usage);
    free(bsz);
    free(spec.bufs);
    free(spec.patches);
    return rc == 0 ? 0 : 1;
}
