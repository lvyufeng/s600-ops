#include "s600ops.h"
#include "s600own.h"
#include "s600vpu.h"
#include "s600tae.h"
#include <hb_bpu_mem.h>
#include <math.h>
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



/* ---- bmm_seg driver ----
 * Run a super-task containing extracted bmm i8 2-term segment(s) and compare
 * its C outputs bitwise with the standalone s600_tae_bmm_*_i8_2term_dev call.
 *
 * usage: test_bmm_seg <super_dir> [segs] [iters]
 *   segs : "qk:0,1,2" / "qk:0,1,2;pv:3,4,5"  (A,B,C buffer indices)
 *   default: qk:0,1,2 ; iters default 20
 */
static int g_dump = 0;
static int cmp_f32(const float *a, const float *b, size_t n, float *maxabs)
{
    int nd = 0; float ma = 0;
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], 4) != 0) { ++nd; float d = fabsf(a[i]-b[i]); if (d > ma) ma = d; }
    }
    if (maxabs) *maxabs = ma;
    return nd;
}
int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <dir> [segs] [iters]\n", argv[0]); return 2; }
    int iters = argc > 3 ? atoi(argv[3]) : 20;
    const char *segspec = argc > 2 ? argv[2] : "qk:0,1,2";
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
        fprintf(stderr, "image/blob read failed\n"); return 2;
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
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[idx], (uint64_t)m.bufs[i].size, BPU_MEM_CLEAN);
    }
    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "s600_open failed\n"); return 2; }
    uint64_t all = 0;
    for (size_t i = 0; i < m.nbufs; ++i) all |= 1ull << m.bufs[i].idx;
    s600_kernel_t kern;
    memset(&kern, 0, sizeof(kern));
    kern.name = m.name; kern.blob = blob; kern.blob_len = blen;
    kern.image = image; kern.image_len = ilen;
    kern.bufs = m.bufs; kern.nbufs = m.nbufs;
    kern.patches = m.patches; kern.npatches = m.npatches;
    kern.reloc = m.relocs; kern.nreloc = m.nrelocs;
    /* ---- reference: standalone kernels on copies of A/B ---- */
    enum { MAXSEG = 2 };
    unsigned segA[MAXSEG], segB[MAXSEG], segC[MAXSEG];
    int is_pv[MAXSEG], nseg = 0;
    {
        char buf[256]; snprintf(buf, sizeof(buf), "%s", segspec);
        for (char *tok = strtok(buf, ";"); tok && nseg < MAXSEG; tok = strtok(NULL, ";")) {
            if (sscanf(tok, "qk:%u,%u,%u", &segA[nseg], &segB[nseg], &segC[nseg]) == 3) is_pv[nseg] = 0;
            else if (sscanf(tok, "pv:%u,%u,%u", &segA[nseg], &segB[nseg], &segC[nseg]) == 3) is_pv[nseg] = 1;
            else { fprintf(stderr, "bad seg spec %s\n", tok); return 2; }
            ++nseg;
        }
    }
    void *refA[MAXSEG], *refB[MAXSEG], *refC[MAXSEG];
    for (int s = 0; s < nseg; ++s) {
        size_t sa = m.bufs[segA[s]].size, sb = m.bufs[segB[s]].size, sc = m.bufs[segC[s]].size;
        refA[s] = (void *)(uintptr_t)hb_bpu_mem_alloc(sa, BPU_CACHEABLE);
        refB[s] = (void *)(uintptr_t)hb_bpu_mem_alloc(sb, BPU_CACHEABLE);
        refC[s] = (void *)(uintptr_t)hb_bpu_mem_alloc(sc, BPU_CACHEABLE);
        memcpy(refA[s], devs[segA[s]], sa);
        memcpy(refB[s], devs[segB[s]], sb);
        memset(refC[s], 0, sc);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)refA[s], sa, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)refB[s], sb, BPU_MEM_CLEAN);
    }
    /* ---- run super task ---- */
    double t_super = 0, t0 = 0;
    for (int it = 0; it < 3 + iters; ++it) {
        double t = 0;
        int rc = s600_run_ext_ex(ctx, &kern, devs, m.nbufs, all, all, &t);
        if (rc != 0) { fprintf(stderr, "super run fail it=%d rc=%d\n", it, rc); return 2; }
        if (it >= 3) t_super += t;
    }
    t_super /= iters;
    /* ---- run standalone reference kernels ---- */
    for (int s = 0; s < nseg; ++s) {
        for (int it = 0; it < 3 + iters; ++it) {
            double t = 0;
            int rc;
            if (is_pv[s]) rc = s600_tae_bmm_pv_i8_2term_dev(ctx, 16, 1, (const int8_t *)refA[s], (const int8_t *)refB[s], (float *)refC[s]);
            else rc = s600_tae_bmm_qk_i8_2term_dev(ctx, 16, 1, (const int8_t *)refA[s], (const int8_t *)refB[s], (float *)refC[s]);
            if (rc != 0) { fprintf(stderr, "ref kernel fail seg=%d rc=%d\n", s, rc); return 2; }
            if (it >= 3) t0 += t;
        }
    }
    /* ---- compare ---- */
    int fail = 0;
    for (int s = 0; s < nseg; ++s) {
        size_t sc = m.bufs[segC[s]].size;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[segC[s]], (uint64_t)sc, BPU_MEM_INVALIDATE);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)refC[s], (uint64_t)sc, BPU_MEM_INVALIDATE);
        float ma = 0;
        int nd = cmp_f32((const float *)devs[segC[s]], (const float *)refC[s], sc / 4, &ma);
        double ss = 0, sr = 0;
        for (size_t i = 0; i < sc / 4; ++i) { double a = ((const float *)devs[segC[s]])[i], b = ((const float *)refC[s])[i]; ss += (a-b)*(a-b); sr += b*b; }
        printf("%s seg=%d C buf=%u (%zu B): %d/%zu f32 differ, maxabs=%.6g, relL2=%.3e  -> %s\n",
               is_pv[s] ? "PV" : "QK", s, segC[s], sc, nd, sc / 4, ma, sqrt(ss / (sr + 1e-30)), nd == 0 ? "BIT-EXACT" : "DIFF");
        if (nd != 0) fail = 1;
        if (g_dump) {
            snprintf(path, sizeof(path), "%s/out_super_%d.bin", argv[1], s);
            FILE *f = fopen(path, "wb"); if (f) { fwrite(devs[segC[s]], 1, sc, f); fclose(f); }
            snprintf(path, sizeof(path), "%s/out_ref_%d.bin", argv[1], s);
            f = fopen(path, "wb"); if (f) { fwrite(refC[s], 1, sc, f); fclose(f); }
        }
    }
    printf("timing: super task=%.2f us  (segments: %d)\n", t_super, nseg);
    s600_close(ctx);
    return fail ? 1 : 0;
}
