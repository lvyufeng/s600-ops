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
#include "s600own.h"
#include "s600vpu.h"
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
    if (argc < 2) { fprintf(stderr, "usage: %s <dir> [iters]\n", argv[0]); return 2; }
    int iters = argc > 2 ? atoi(argv[2]) : 50;
    char path[512];
    meta_t m;
    snprintf(path, sizeof(path), "%s/meta.txt", argv[1]);
    if (parse_meta(path, &m) != 0) { fprintf(stderr, "cannot parse %s\n", path); return 2; }
    size_t ilen, blen;
    snprintf(path, sizeof(path), "%s/image.bin", argv[1]);
    uint8_t *image = read_file(path, &ilen);
    snprintf(path, sizeof(path), "%s/blob.bin", argv[1]);
    uint8_t *blob = read_file(path, &blen);
    if (!image || !blob || ilen != m.image_len || blen != m.blob_len) {
        fprintf(stderr, "image/blob read failed or length mismatch\n"); return 2;
    }
    void *devs[MAX_BUFS];
    memset(devs, 0, sizeof(devs));
    for (size_t i = 0; i < m.nbufs; ++i) {
        unsigned idx = m.bufs[i].idx;
        devs[idx] = (void *)(uintptr_t)hb_bpu_mem_alloc(m.bufs[i].size, BPU_CACHEABLE);
        memset(devs[idx], 0, m.bufs[i].size);
        snprintf(path, sizeof(path), "%s/in_%u.bin", argv[1], idx);
        size_t flen; uint8_t *data = read_file(path, &flen);
        if (data) {
            size_t n = flen < m.bufs[i].size ? flen : m.bufs[i].size;
            memcpy(devs[idx], data, n); free(data);
        }
    }
    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "s600_open failed\n"); return 2; }
    /* ---- baseline: two separate own qknorm+rope tasks (rows=16, rows=8) */
    uint8_t *img16 = (uint8_t *)aligned_alloc(64, S600_VPU_IMAGE_LEN);
    uint8_t *img8  = (uint8_t *)aligned_alloc(64, S600_VPU_IMAGE_LEN);
    s600_kernel_t k16, k8;
    if (s600_own_qknorm_make_rows(16, &k16, img16) != 0 ||
        s600_own_qknorm_make_rows(8, &k8, img8) != 0) {
        fprintf(stderr, "qknorm make_rows failed\n"); return 2;
    }
    void *o16 = (void *)(uintptr_t)hb_bpu_mem_alloc(4096, BPU_CACHEABLE);
    void *o8  = (void *)(uintptr_t)hb_bpu_mem_alloc(2048, BPU_CACHEABLE);
    const void *insq[2] = { devs[0], devs[1] };
    const void *insk[2] = { devs[3], devs[4] };
    double us_q = 0, us_k = 0, t_us = 0;
    for (int it = 0; it < 3 + iters; ++it) {
        double u1 = 0, u2 = 0;
        if (s600_run(ctx, &k16, insq, 2, o16, 4096, &u1) != 0) { fprintf(stderr, "own q run fail\n"); return 2; }
        if (s600_run(ctx, &k8, insk, 2, o8, 2048, &u2) != 0) { fprintf(stderr, "own k run fail\n"); return 2; }
        if (it >= 3) { us_q += u1; us_k += u2; }
    }
    us_q /= iters; us_k /= iters;
    printf("own qknorm rope separate: q(r16)=%.2f us  k(r8)=%.2f us  sum=%.2f us\n",
           us_q, us_k, us_q + us_k);
    /* ---- super task: both segments in one task */
    uint64_t all = 0;
    for (size_t i = 0; i < m.nbufs; ++i) all |= 1ull << m.bufs[i].idx;
    s600_kernel_t kern;
    memset(&kern, 0, sizeof(kern));
    kern.name = m.name; kern.blob = blob; kern.blob_len = blen;
    kern.image = image; kern.image_len = ilen;
    kern.bufs = m.bufs; kern.nbufs = m.nbufs;
    kern.patches = m.patches; kern.npatches = m.npatches;
    kern.reloc = m.relocs; kern.nreloc = m.nrelocs;
    double ms_sum = 0;
    for (int it = 0; it < 3 + iters; ++it) {
        double t = 0.0;
        if (s600_run_ext_ex(ctx, &kern, devs, m.nbufs, all, all, &t) != 0) {
            fprintf(stderr, "super run fail it=%d\n", it); return 2;
        }
        if (it >= 3) ms_sum += t;
    }
    double us_super = ms_sum / iters;          /* run_ext_ex reports us */
    printf("super fused  qknorm+rope(q,k): avg=%.2f us (%.3f ms)\n", us_super, us_super / 1000.0);
    printf("speedup vs 2 tasks: %.2fx  (saves %.1f us/层, %.2f ms/28层)\n",
           (us_q + us_k) / us_super, (us_q + us_k) - us_super,
           ((us_q + us_k) - us_super) * 28.0 / 1000.0);
    /* ---- correctness: super outputs vs own outputs (bitwise) */
    for (int side = 0; side < 2; ++side) {
        uint8_t *a = (uint8_t *)devs[side == 0 ? 2 : 5];
        uint8_t *b = (uint8_t *)(side == 0 ? o16 : o8);
        size_t n = side == 0 ? 4096 : 2048;
        int diff = 0, maxd = 0;
        for (size_t i = 0; i < n; i += 2) {
            uint16_t ha = (uint16_t)(a[i] | (a[i + 1] << 8));
            uint16_t hb = (uint16_t)(b[i] | (b[i + 1] << 8));
            if (ha != hb) {
                ++diff;
                int d = (int)ha - (int)hb; if (d < 0) d = -d; if (d > maxd) maxd = d;
            }
        }
        printf("%s %s: %d/%zu f16 differ (max bit diff %d)\n",
               diff == 0 ? "OK  " : "DIFF", side == 0 ? "qn" : "kn", diff, n / 2, maxd);
    }
    s600_close(ctx);
    return 0;
}
