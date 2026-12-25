/* tests/test_runtime_hybrid.c
 *
 * Board test: a hybrid ACU+VPU super-task image emitted by
 * kernels/tae/emit/hybrid_emit.py (e.g. tae_mm64_si8 or
 * tae_mm64_si8_plus1) executed as ONE s600_graph node, with repeated launch
 * and per-launch output-buffer retarget.  Compares graph output against the
 * static s600_tae_mm64_si8 reference implementation.
 *
 * Usage: test_runtime_hybrid <emitted_dir> [iters]
 * Build: make bin/tests/test_runtime_hybrid
 */
#include "s600ops.h"
#include "s600tae.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char name[128];
    char dtype[16];
    int M, K, N;
    size_t image_len, blob_len;
    s600_buf_desc_t bufs[8];
    size_t nbufs;
    s600_patch_t patches[128];
    size_t npatches;
    s600_reloc_t relocs[64];
    size_t nrelocs;
} meta_t;

static int parse_meta(const char *path, meta_t *m)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[512];
    memset(m, 0, sizeof(*m));
    strcpy(m->dtype, "f32");
    while (fgets(line, sizeof(line), f)) {
        char k[64];
        if (sscanf(line, "%63s", k) != 1)
            continue;
        if (!strcmp(k, "name"))
            sscanf(line, "%*s %127s", m->name);
        else if (!strcmp(k, "dtype"))
            sscanf(line, "%*s %15s", m->dtype);
        else if (!strcmp(k, "M"))
            sscanf(line, "%*s %d", &m->M);
        else if (!strcmp(k, "K"))
            sscanf(line, "%*s %d", &m->K);
        else if (!strcmp(k, "N"))
            sscanf(line, "%*s %d", &m->N);
        else if (!strcmp(k, "image_len"))
            sscanf(line, "%*s %zu", &m->image_len);
        else if (!strcmp(k, "blob_len"))
            sscanf(line, "%*s %zu", &m->blob_len);
        else if (!strcmp(k, "buf")) {
            unsigned idx, usage;
            unsigned long long sz;
            if (sscanf(line, "%*s %u %llu %u", &idx, &sz, &usage) == 3 &&
                m->nbufs < 8) {
                s600_buf_desc_t *b = &m->bufs[m->nbufs++];
                b->idx = idx;
                b->size = sz;
                b->usage = (int)usage;
            }
        } else if (!strcmp(k, "patch")) {
            unsigned kind, off, buf;
            long long delta;
            if (sscanf(line, "%*s %u %u %u %lld", &kind, &off, &buf,
                       &delta) == 4 && m->npatches < 128) {
                s600_patch_t *p = &m->patches[m->npatches++];
                p->kind = kind;
                p->off = off;
                p->buf = (int)buf;
                p->delta = (uint64_t)delta;
            }
        } else if (!strcmp(k, "reloc")) {
            unsigned off, kind;
            if (sscanf(line, "%*s %u %u", &off, &kind) == 2 &&
                m->nrelocs < 64) {
                s600_reloc_t *r = &m->relocs[m->nrelocs++];
                r->off = off;
                r->kind = kind;
            }
        }
    }
    fclose(f);
    return 0;
}

static uint8_t *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = (uint8_t *)malloc((size_t)n);
    if (!p || fread(p, 1, (size_t)n, f) != (size_t)n) {
        free(p);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len = (size_t)n;
    return p;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <emitted_dir> [iters]\n", argv[0]);
        return 2;
    }
    int iters = argc > 2 ? atoi(argv[2]) : 2;
    if (iters < 1)
        iters = 1;
    char path[512];
    meta_t m;
    snprintf(path, sizeof(path), "%s/meta.txt", argv[1]);
    if (parse_meta(path, &m) != 0 || strcmp(m.dtype, "f32") != 0 ||
        m.nbufs != 3 || m.M != 64 || m.K != 64 || m.N != 64) {
        fprintf(stderr, "unsupported/missing meta in %s (need hybrid f32 "
                        "mm64 3 bufs)\n", argv[1]);
        return 2;
    }
    size_t ilen = 0, blen = 0;
    snprintf(path, sizeof(path), "%s/image.bin", argv[1]);
    uint8_t *image = read_file(path, &ilen);
    snprintf(path, sizeof(path), "%s/blob.bin", argv[1]);
    uint8_t *blob = read_file(path, &blen);
    if (!image || !blob || ilen != m.image_len || blen != m.blob_len) {
        fprintf(stderr, "image/blob read failed\n");
        return 2;
    }
    printf("== hybrid graph node: %s (image=%zu blob=%zu relocs=%zu, "
           "patches=%zu) ==\n", m.name, ilen, blen, m.nrelocs, m.npatches);

    s600_kernel_t kern;
    memset(&kern, 0, sizeof(kern));
    kern.name = m.name;
    kern.blob = blob;
    kern.blob_len = blen;
    kern.image = image;
    kern.image_len = ilen;
    kern.bufs = m.bufs;
    kern.nbufs = m.nbufs;
    kern.patches = m.patches;
    kern.npatches = m.npatches;
    kern.reloc = m.relocs; /* non-NULL even if nreloc==0 */
    kern.nreloc = m.nrelocs;

    int fails = 0;
    s600_ctx *ctx = s600_open();
    s600_stream *st = ctx ? s600_stream_create(ctx) : NULL;
    if (!ctx || !st) {
        fprintf(stderr, "ctx/stream open failed\n");
        return 2;
    }
    void *devs[3] = { NULL, NULL, NULL };
    void *c2 = NULL;
    for (int i = 0; i < 3 && !fails; ++i) {
        devs[i] = s600_mem_alloc(m.bufs[i].size, 0,
                                 S600_MEM_CAT_ACTIVATION);
        if (!devs[i])
            fails = 1;
    }
    c2 = s600_mem_alloc(m.bufs[2].size, 0, S600_MEM_CAT_ACTIVATION);
    if (!c2)
        fails = 1;
    if (fails) {
        fprintf(stderr, "alloc failed\n");
        return 2;
    }
    size_t M = (size_t)m.M, K = (size_t)m.K, N = (size_t)m.N;
    float *a = (float *)devs[1];
    float *b = (float *)devs[0];
    for (size_t i = 0; i < M * K; ++i)
        a[i] = (float)(((int)((i * 37 + 11) % 101) - 50)) * 0.01f;
    for (size_t i = 0; i < K * N; ++i)
        b[i] = (float)(((int)((i * 53 + 7) % 101) - 50)) * 0.01f;
    memset(devs[2], 0, m.bufs[2].size);
    memset(c2, 0, m.bufs[2].size);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[0], m.bufs[0].size,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[1], m.bufs[1].size,
                           BPU_MEM_CLEAN);

    s600_graph *g = s600_graph_create(ctx);
    if (!g || s600_graph_add_node_ex(g, &kern, devs, 3, 0x3, 0x4,
                                     (1u << 2)) != 0 ||
        s600_graph_finalize(g) != 0) {
        fprintf(stderr, "graph build failed\n");
        return 1;
    }
    if (s600_graph_node_count(g) != 1) {
        fprintf(stderr, "expected 1 graph node, got %zu\n",
                s600_graph_node_count(g));
        fails++;
    }

    float *out1 = (float *)malloc(M * N * sizeof(float));
    float *out2 = (float *)malloc(M * N * sizeof(float));
    float *ref = (float *)malloc(M * N * sizeof(float));
    if (!out1 || !out2 || !ref) {
        fprintf(stderr, "host alloc failed\n");
        return 1;
    }
    for (int it = 0; it < iters && !fails; ++it) {
        if (s600_graph_launch(g, st) != 0 || s600_graph_sync(g) != 0) {
            fprintf(stderr, "graph launch/sync failed at iter %d\n", it);
            fails++;
            break;
        }
        memcpy(out1, devs[2], M * N * sizeof(float));
        if (s600_graph_set_node_arg(g, 0, 2, c2) != 0 ||
            s600_graph_launch_ex(g, st, S600_GRAPH_LAUNCH_TRUST_IOVA) != 0 ||
            s600_graph_sync(g) != 0) {
            fprintf(stderr, "retargeted graph launch/sync failed at iter %d\n",
                    it);
            fails++;
            break;
        }
        memcpy(out2, c2, M * N * sizeof(float));
        int outdiff = 0;
        for (size_t i = 0; i < M * N; ++i)
            if (memcmp(&out1[i], &out2[i], sizeof(float)) != 0)
                outdiff++;
        if (outdiff) {
            fprintf(stderr, "retarget output mismatch: %d/%zu elements\n",
                    outdiff, M * N);
            fails++;
            break;
        }
        /* Retarget back to devs[2] for the next iteration. */
        if (s600_graph_set_node_arg(g, 0, 2, devs[2]) != 0) {
            fails++;
            break;
        }
    }
    if (!fails) {
        int rrc = s600_tae_mm64_si8(ctx, a, b, ref, NULL);
        if (rrc != 0) {
            fprintf(stderr, "static tae reference failed rc=%d\n", rrc);
            fails++;
        } else {
            size_t bitdiff = 0;
            double e = 0.0, s2 = 0.0;
            for (size_t i = 0; i < M * N; ++i) {
                if (memcmp(&out1[i], &ref[i], sizeof(float)) != 0)
                    bitdiff++;
                double d = (double)out1[i] - (double)ref[i];
                e += d * d;
                s2 += (double)ref[i] * (double)ref[i];
            }
            double rel = sqrt(e / (s2 + 1e-300));
            printf("  graph hybrid output vs static tae_mm64_si8: "
                   "relL2=%.3e bitdiff=%zu/%zu\n", rel, bitdiff, M * N);
            if (bitdiff != 0) {
                fprintf(stderr, "hybrid graph output differs from reference\n");
                fails++;
            }
        }
        printf("  repeated launches=%d, output retarget: OK\n", iters);
    }
    s600_graph_destroy(g);
    s600_stream_destroy(st);
    s600_close(ctx);
    s600_mem_free(devs[0]);
    s600_mem_free(devs[1]);
    s600_mem_free(devs[2]);
    s600_mem_free(c2);
    free(out1);
    free(out2);
    free(ref);
    free(image);
    free(blob);
    if (!fails) {
        printf("HYBRID GRAPH TEST PASS\n");
        return 0;
    }
    printf("HYBRID GRAPH TEST FAIL\n");
    return 1;
}
