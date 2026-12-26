/* tests/test_tae_real_layer.c
 *
 * Board probe for the real-weight single-task layer superlayer kernel
 * (build_super_model.py --case layer_real).  Buffers are filled from
 * <dir>/in_<buf>.bin (written by gen_real_layer.py); after the run the
 * output buffers listed in <dir>/outs.txt are dumped to <dir>/out_<buf>.bin
 * for Python comparison.  Prints the average task time.
 *
 * Build: gcc -O2 -Iinclude -o ~/test_tae_real_layer tests/test_tae_real_layer.c \
 *          libs600ops.a -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib \
 *          -lm -pthread
 * Run:   ~/bpu_lock.sh timeout -k 2 40 stdbuf -oL ~/test_tae_real_layer <dir> [iters]
 */
#include "s600ops.h"
#include "s600tae.h"
#include <hb_bpu_mem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_BUFS 32
#define MAX_PATCH 256
#define MAX_RELOC 64

typedef struct {
    char name[128];
    int M, K, N;
    size_t image_len, blob_len;
    s600_buf_desc_t bufs[MAX_BUFS];
    size_t nbufs;
    s600_patch_t patches[MAX_PATCH];
    size_t npatches;
    s600_reloc_t relocs[MAX_RELOC];
    size_t nrelocs;
} meta_t;

static int parse_meta(const char *path, meta_t *m)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[256];
    memset(m, 0, sizeof(*m));
    while (fgets(line, sizeof(line), f)) {
        char k[32];
        if (sscanf(line, "%31s", k) != 1)
            continue;
        if (!strcmp(k, "name"))
            sscanf(line, "%*s %127s", m->name);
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
                m->nbufs < MAX_BUFS) {
                s600_buf_desc_t *b = &m->bufs[m->nbufs++];
                b->idx = idx; b->size = sz; b->usage = (int)usage;
            }
        } else if (!strcmp(k, "patch")) {
            unsigned kind, off, bi;
            long long delta;
            if (sscanf(line, "%*s %u %u %u %lld", &kind, &off, &bi,
                       &delta) == 4 && m->npatches < MAX_PATCH) {
                s600_patch_t *p = &m->patches[m->npatches++];
                p->kind = kind; p->off = off; p->buf = (int)bi;
                p->delta = (uint64_t)delta;
            }
        } else if (!strcmp(k, "reloc")) {
            unsigned off, kind;
            if (sscanf(line, "%*s %u %u", &off, &kind) == 2 &&
                m->nrelocs < MAX_RELOC) {
                s600_reloc_t *r = &m->relocs[m->nrelocs++];
                r->off = off; r->kind = kind;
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
    uint8_t *p = (uint8_t *)malloc((size_t)n ? (size_t)n : 1);
    if (!p || (n > 0 && fread(p, 1, (size_t)n, f) != (size_t)n)) {
        free(p); fclose(f); return NULL;
    }
    fclose(f);
    *len = (size_t)n;
    return p;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <dir> [iters]\n", argv[0]);
        return 2;
    }
    int iters = argc > 2 ? atoi(argv[2]) : 1;
    if (iters < 1) iters = 1;
    char path[512];
    meta_t m;
    snprintf(path, sizeof(path), "%s/meta.txt", argv[1]);
    if (parse_meta(path, &m) != 0) {
        fprintf(stderr, "cannot parse %s\n", path);
        return 2;
    }
    size_t ilen, blen;
    snprintf(path, sizeof(path), "%s/image.bin", argv[1]);
    uint8_t *image = read_file(path, &ilen);
    snprintf(path, sizeof(path), "%s/blob.bin", argv[1]);
    uint8_t *blob = read_file(path, &blen);
    if (!image || !blob || ilen != m.image_len || blen != m.blob_len) {
        fprintf(stderr, "image/blob read failed or length mismatch\n");
        return 2;
    }
    printf("kernel %s img=%zu blob=%zu nbufs=%zu npatches=%zu nreloc=%zu\n",
           m.name, m.image_len, m.blob_len, m.nbufs, m.npatches, m.nrelocs);

    void *devs[MAX_BUFS];
    memset(devs, 0, sizeof(devs));
    for (size_t i = 0; i < m.nbufs; ++i) {
        unsigned idx = m.bufs[i].idx;
        if (idx >= MAX_BUFS) { fprintf(stderr, "bad buf idx\n"); return 2; }
        devs[idx] = (void *)(uintptr_t)hb_bpu_mem_alloc(m.bufs[i].size,
                                                        BPU_CACHEABLE);
        if (!devs[idx]) { fprintf(stderr, "alloc fail\n"); return 2; }
        memset(devs[idx], 0, m.bufs[i].size);
        snprintf(path, sizeof(path), "%s/in_%u.bin", argv[1], idx);
        size_t flen;
        uint8_t *data = read_file(path, &flen);
        if (data) {
            size_t n = flen < m.bufs[i].size ? flen : m.bufs[i].size;
            memcpy(devs[idx], data, n);
            if (flen > m.bufs[i].size)
                printf("  WARN buf %u file %zu > size %zu\n", idx, flen,
                       m.bufs[i].size);
            free(data);
        }
    }
    /* outputs */
    int outs[MAX_BUFS], nouts = 0;
    snprintf(path, sizeof(path), "%s/outs.txt", argv[1]);
    FILE *fo = fopen(path, "r");
    if (fo) {
        char line[128];
        while (fgets(line, sizeof(line), fo)) {
            char tag[16]; unsigned b;
            if (sscanf(line, "%15s %u", tag, &b) == 2 && !strcmp(tag, "out"))
                outs[nouts++] = (int)b;
        }
        fclose(fo);
    }

    uint64_t all = 0;
    for (size_t i = 0; i < m.nbufs; ++i)
        all |= 1ull << m.bufs[i].idx;
    s600_kernel_t kern;
    memset(&kern, 0, sizeof(kern));
    kern.name = m.name;
    kern.blob = blob; kern.blob_len = blen;
    kern.image = image; kern.image_len = ilen;
    kern.bufs = m.bufs; kern.nbufs = m.nbufs;
    kern.patches = m.patches; kern.npatches = m.npatches;
    kern.reloc = m.relocs; kern.nreloc = m.nrelocs;

    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "s600_open failed\n"); return 2; }
    int rc = 0;
    double total_us = 0.0;
    for (int it = 0; it < iters; ++it) {
        double t_us = 0.0;
        rc = s600_run_ext_ex(ctx, &kern, devs, m.nbufs, all, all, &t_us);
        total_us += t_us;
        if (rc != 0) {
            fprintf(stderr, "s600_run_ext_ex failed rc=%d at iter %d\n", rc, it);
            break;
        }
        /* refill inputs from files for the next iteration (in-place
         * overwritten outputs are not inputs by construction) */
        if (it + 1 < iters) {
            for (size_t i = 0; i < m.nbufs; ++i) {
                unsigned idx = m.bufs[i].idx;
                snprintf(path, sizeof(path), "%s/in_%u.bin", argv[1], idx);
                size_t flen;
                uint8_t *data = read_file(path, &flen);
                if (data) {
                    size_t n = flen < m.bufs[i].size ? flen : m.bufs[i].size;
                    memcpy(devs[idx], data, n);
                    free(data);
                }
            }
        }
    }
    printf("  rc=%d iters=%d avg=%.3fms\n", rc, iters,
           total_us / (1000.0 * iters));
    if (rc == 0) {
        for (int k = 0; k < nouts; ++k) {
            size_t sz = 1;
            for (size_t i = 0; i < m.nbufs; ++i)
                if ((int)m.bufs[i].idx == outs[k])
                    sz = m.bufs[i].size;
            snprintf(path, sizeof(path), "%s/out_%d.bin", argv[1], outs[k]);
            FILE *f = fopen(path, "wb");
            if (f) { fwrite(devs[outs[k]], 1, sz, f); fclose(f); }
        }
    }
    s600_close(ctx);
    for (size_t i = 0; i < m.nbufs; ++i)
        if (devs[m.bufs[i].idx])
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)devs[m.bufs[i].idx]);
    free(blob); free(image);
    return rc == 0 ? 0 : 1;
}
