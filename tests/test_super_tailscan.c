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


/* In-process C tail/prefix scan (no async copies, serialized by caller). */
#define PAD 4096
#define TAIL 16384
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);   /* flush every line (hang diagnostics) */
    if (argc < 2) { fprintf(stderr, "usage: %s <dir> [nbase]\n", argv[0]); return 2; }
    char path[512];
    snprintf(path, sizeof(path), "%s/meta.txt", argv[1]);
    meta_t m;
    if (parse_meta(path, &m)) { fprintf(stderr, "cannot parse %s\n", path); return 2; }
    size_t ilen, blen;
    snprintf(path, sizeof(path), "%s/image.bin", argv[1]);
    uint8_t *image = read_file(path, &ilen);
    snprintf(path, sizeof(path), "%s/blob.bin", argv[1]);
    uint8_t *blob = read_file(path, &blen);
    if (!image || !blob) { fprintf(stderr, "image/blob read failed\n"); return 2; }
    int nbase = argc > 2 ? atoi(argv[2]) : 3;
    int skip_scan = 0;
    if (nbase < 0) { nbase = -nbase; skip_scan = 1; }   /* -N: base only */

    void *raw[MAX_BUFS], *devs[MAX_BUFS];
    memset(raw, 0, sizeof(raw)); memset(devs, 0, sizeof(devs));
    for (size_t i = 0; i < m.nbufs; ++i) {
        unsigned idx = m.bufs[i].idx;
        raw[idx] = (void *)(uintptr_t)hb_bpu_mem_alloc(
            m.bufs[i].size + 2 * PAD + TAIL, BPU_CACHEABLE);
        if (!raw[idx]) { fprintf(stderr, "alloc fail\n"); return 2; }
        devs[idx] = (uint8_t *)raw[idx] + PAD;
    }
    uint64_t all = 0;
    for (size_t i = 0; i < m.nbufs; ++i) all |= 1ull << m.bufs[i].idx;
    s600_kernel_t kern;
    memset(&kern, 0, sizeof(kern));
    kern.name = m.name; kern.blob = blob; kern.blob_len = blen;
    kern.image = image; kern.image_len = ilen;
    kern.bufs = m.bufs; kern.nbufs = m.nbufs;
    kern.patches = m.patches; kern.npatches = m.npatches;
    kern.reloc = m.relocs; kern.nreloc = m.nrelocs;
    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "s600_open failed\n"); return 2; }

    uint8_t *snap[MAX_BUFS];
    for (size_t i = 0; i < m.nbufs; ++i) {
        unsigned idx = m.bufs[i].idx;
        snap[idx] = malloc(m.bufs[i].size);
    }
    /* mode: run(pert_idx, where 0=none/1=tail/2=prefix) */
    int dummy;
    (void)dummy;
    for (int rep = 0; rep < nbase; ++rep) {
        for (size_t i = 0; i < m.nbufs; ++i) {
            unsigned idx = m.bufs[i].idx;
            memset(raw[idx], 0, m.bufs[i].size + 2 * PAD + TAIL);
            snprintf(path, sizeof(path), "%s/in_%u.bin", argv[1], idx);
            size_t flen; uint8_t *data = read_file(path, &flen);
            if (data) {
                size_t n = flen < m.bufs[i].size ? flen : m.bufs[i].size;
                memcpy(devs[idx], data, n); free(data);
            }
        }
        double t_us = 0.0;
        int rc = s600_run_ext_ex(ctx, &kern, devs, m.nbufs, all, all, &t_us);
        char h[64]; unsigned long long acc = 1469598103934665603ULL;
        for (size_t i = 0; i < m.nbufs; ++i) {
            unsigned idx = m.bufs[i].idx;
            uint8_t *p = (uint8_t *)devs[idx];
            for (size_t j = 0; j < m.bufs[i].size; ++j) { acc ^= p[j]; acc *= 1099511628211ULL; }
        }
        printf("BASE rep%d rc=%d hash=%016llx", rep, rc, acc);
        if (rep > 0) {
            printf("  differ-from-rep0:");
            for (size_t i = 0; i < m.nbufs; ++i) {
                unsigned idx = m.bufs[i].idx;
                if (memcmp(devs[idx], snap[idx], m.bufs[i].size)) printf(" %u", idx);
            }
        }
        printf("\n");
        if (rep == 0) for (size_t i = 0; i < m.nbufs; ++i) {
            unsigned idx = m.bufs[i].idx;
            memcpy(snap[idx], devs[idx], m.bufs[i].size);
        }
    }
    if (skip_scan) { printf("scan skipped (-N base-only)\n"); goto done; }
    for (int where = 1; where <= 2; ++where) {
        for (size_t b = 0; b < m.nbufs; ++b) {
            unsigned tid = m.bufs[b].idx;
            /* skip huge weight buffers for speed? keep all but limit tail scan */
            for (size_t i = 0; i < m.nbufs; ++i) {
                unsigned idx = m.bufs[i].idx;
                memset(raw[idx], 0, m.bufs[i].size + 2 * PAD + TAIL);
                snprintf(path, sizeof(path), "%s/in_%u.bin", argv[1], idx);
                size_t flen; uint8_t *data = read_file(path, &flen);
                if (data) {
                    size_t n = flen < m.bufs[i].size ? flen : m.bufs[i].size;
                    memcpy(devs[idx], data, n); free(data);
                }
            }
            uint8_t *p = (uint8_t *)raw[tid];
            size_t sz = 0;
            for (size_t i = 0; i < m.nbufs; ++i) if (m.bufs[i].idx == tid) sz = m.bufs[i].size;
            if (where == 1) memset(p + PAD + sz, 0x11, 8192);
            else memset(p + PAD - 64, 0x11, 64);
            double t_us = 0.0;
            int rc = s600_run_ext_ex(ctx, &kern, devs, m.nbufs, all, all, &t_us);
            int first = -1, nch = 0;
            for (size_t i = 0; i < m.nbufs; ++i) {
                unsigned idx = m.bufs[i].idx;
                if (idx == tid && where == 2) continue;
                if (memcmp(devs[idx], snap[idx], m.bufs[i].size)) {
                    if (first < 0) first = (int)idx;
                    nch++;
                }
            }
            if (nch) {
                printf("%s buf %2u size=%zu rc=%d -> %d buffers changed (first idx %d):",
                       where == 1 ? "tail  " : "prefix", tid, sz, rc, nch, first);
                for (size_t i = 0; i < m.nbufs; ++i) {
                    unsigned idx = m.bufs[i].idx;
                    if (idx == tid && where == 2) continue;
                    if (memcmp(devs[idx], snap[idx], m.bufs[i].size)) printf(" %u", idx);
                }
                printf("\n");
            }
        }
    }
    printf("scan done\n"); fflush(stdout);
done:
    s600_close(ctx);
    return 0;
}
