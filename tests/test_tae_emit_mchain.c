/* tests/test_tae_emit_mchain.c
 *
 * Board-side numerical probe for a kernel emitted by
 * kernels/tae/emit/acu_emit.py.  Reads image.bin/blob.bin/meta.txt from a
 * directory, builds an s600_kernel_t on the spot, runs it via
 * s600_run_ext_ex() and compares against a CPU int8 reference.
 *
 * The emitted Qwen i8 kernels compute C[m,n] = sum_k A[m,k] * B[k,n] with
 * int8 A (M x K), int8 B (K x N), float32 C (M x N).
 *
 * Build: gcc -O2 -Iinclude -o bin/tests/test_tae_emit_probe \
 *          tests/test_tae_emit_probe.c libs600ops.a -L/usr/hobot/lib -lbpu \
 *          -Wl,-rpath,/usr/hobot/lib -lm -pthread
 * Run:   ./bin/tests/test_tae_emit_probe <dir> [iters]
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
    size_t ro_off, acu_off, text_bytes;
    s600_buf_desc_t bufs[8];
    size_t nbufs;
    s600_patch_t patches[64];
    size_t npatches;
    s600_reloc_t relocs[64];
    size_t nrelocs;
} meta_t;

static int parse_meta(const char *path, meta_t *m)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[256];
    memset(m, 0, sizeof(*m));
    strcpy(m->dtype, "int8");
    while (fgets(line, sizeof(line), f)) {
        char k[32];
        if (sscanf(line, "%31s", k) != 1)
            continue;
        if (!strcmp(k, "name")) {
            sscanf(line, "%*s %127s", m->name);
        } else if (!strcmp(k, "dtype")) {
            sscanf(line, "%*s %15s", m->dtype);
        } else if (!strcmp(k, "M")) {
            sscanf(line, "%*s %d", &m->M);
        } else if (!strcmp(k, "K")) {
            sscanf(line, "%*s %d", &m->K);
        } else if (!strcmp(k, "N")) {
            sscanf(line, "%*s %d", &m->N);
        } else if (!strcmp(k, "image_len")) {
            sscanf(line, "%*s %zu", &m->image_len);
        } else if (!strcmp(k, "blob_len")) {
            sscanf(line, "%*s %zu", &m->blob_len);
        } else if (!strcmp(k, "ro_off")) {
            sscanf(line, "%*s %zu", &m->ro_off);
        } else if (!strcmp(k, "acu_off")) {
            sscanf(line, "%*s %zu", &m->acu_off);
        } else if (!strcmp(k, "text_bytes")) {
            sscanf(line, "%*s %zu", &m->text_bytes);
        } else if (!strcmp(k, "nbufs")) {
            size_t declared = 0;
            sscanf(line, "%*s %zu", &declared);
        } else if (!strcmp(k, "buf")) {
            unsigned idx, usage;
            unsigned long long sz;
            if (sscanf(line, "%*s %u %llu %u", &idx, &sz, &usage) == 3 &&
                m->nbufs < 8) {
                s600_buf_desc_t *b = &m->bufs[m->nbufs++];
                b->idx = idx;
                b->size = sz;
                b->usage = (int)usage;
            }
        } else if (!strcmp(k, "npatches")) {
            size_t declared = 0;
            sscanf(line, "%*s %zu", &declared);
        } else if (!strcmp(k, "patch")) {
            unsigned kind, off, buf;
            long long delta;
            if (sscanf(line, "%*s %u %u %u %lld", &kind, &off, &buf,
                       &delta) == 4) {
                s600_patch_t *p = &m->patches[m->npatches++];
                p->kind = kind;
                p->off = off;
                p->buf = (int)buf;
                p->delta = (uint64_t)delta;
            }
        } else if (!strcmp(k, "nrelocs")) {
            size_t declared = 0;
            sscanf(line, "%*s %zu", &declared);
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

static int8_t val(int i)
{
    return (int8_t)(((i * 37 + 11) % 17) - 8);
}


/* Multi-launch M composition probe.
 *
 * The emitted Qwen i8 kernel handles a 16-row M tile.  To cover M > 16 we
 * launch the same M=16 kernel ceil(M/16) times, each time with the A base
 * advanced by row0*K bytes and the C base advanced by row0*N*4 bytes,
 * inside one s600 ctx (one image/blob binding per launch is handled by the
 * runtime).  This verifies that the M=16 kernel is row-block agnostic and
 * gives a working (if multi-task) path for prefill M=64/128/256 until a
 * single-task big-M schedule is derived.
 */
int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <dir> <M_target> [iters]\n", argv[0]); return 2; }
    int iters = argc > 3 ? atoi(argv[3]) : 1;
    if (iters < 1) iters = 1;
    int M_target = atoi(argv[2]);
    char path[512];
    meta_t m;
    snprintf(path, sizeof(path), "%s/meta.txt", argv[1]);
    if (parse_meta(path, &m) != 0) { fprintf(stderr, "cannot parse %s\n", path); return 2; }
    if (m.M != 16) { fprintf(stderr, "need M=16 emitted kernel, got M=%d\n", m.M); return 2; }
    if (M_target % 16) { fprintf(stderr, "M_target must be multiple of 16\n"); return 2; }
    size_t ilen, blen;
    snprintf(path, sizeof(path), "%s/image.bin", argv[1]);
    uint8_t *image = read_file(path, &ilen);
    snprintf(path, sizeof(path), "%s/blob.bin", argv[1]);
    uint8_t *blob = read_file(path, &blen);
    if (!image || !blob) { fprintf(stderr, "read failed\n"); return 2; }
    size_t Mt = (size_t)M_target, K = (size_t)m.K, N = (size_t)m.N;
    printf("kernel %s M=16 K=%zu N=%zu -> M_target=%zu (%zu launches)\n",
           m.name, K, N, Mt, Mt / 16);
    void *bufs[3] = { NULL, NULL, NULL };
    size_t asize = Mt * K, bsize = K * N, csize = Mt * N * sizeof(float);
    bufs[0] = (void *)(uintptr_t)hb_bpu_mem_alloc(bsize, BPU_CACHEABLE);
    bufs[1] = (void *)(uintptr_t)hb_bpu_mem_alloc(asize, BPU_CACHEABLE);
    bufs[2] = (void *)(uintptr_t)hb_bpu_mem_alloc(csize, BPU_CACHEABLE);
    if (!bufs[0] || !bufs[1] || !bufs[2]) { fprintf(stderr, "alloc failed\n"); return 2; }
    int8_t *a = (int8_t *)bufs[1];
    int8_t *b = (int8_t *)bufs[0];
    float *c = (float *)bufs[2];
    for (size_t i = 0; i < asize; ++i) a[i] = val((int)i);
    for (size_t i = 0; i < bsize; ++i) b[i] = val((int)(i * 3 + 1));
    memset(c, 0, csize);
    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "s600_open failed\n"); return 2; }
    s600_kernel_t kern; memset(&kern, 0, sizeof(kern));
    kern.name = m.name; kern.blob = blob; kern.blob_len = blen;
    kern.image = image; kern.image_len = ilen;
    kern.bufs = m.bufs; kern.nbufs = m.nbufs;
    kern.patches = m.patches; kern.npatches = m.npatches;
    kern.reloc = m.relocs; kern.nreloc = m.nrelocs;
    int rc = 0; double total_us = 0.0;
    for (int it = 0; it < iters; ++it) {
        for (size_t row = 0; row < Mt; row += 16) {
            void *devs[3];
            devs[0] = bufs[0];
            devs[1] = (void *)(a + row * K);
            devs[2] = (void *)(c + row * N);
            double t_us = 0.0;
            rc = s600_run_ext_ex(ctx, &kern, devs, 3, 0x7ull, 1ull << 2, &t_us);
            total_us += t_us;
            if (rc != 0) { fprintf(stderr, "run failed rc=%d row=%zu\n", rc, row); break; }
        }
        if (rc != 0) break;
    }
    float *out = (float *)malloc(Mt * N * sizeof(float));
    memcpy(out, c, Mt * N * sizeof(float));
    double e = 0.0, s = 0.0, maxd = 0.0; size_t nbad = 0;
    for (size_t i = 0; i < Mt; ++i) for (size_t j = 0; j < N; ++j) {
        double ref = 0.0;
        for (size_t k = 0; k < K; ++k) ref += (double)a[i * K + k] * (double)b[k * N + j];
        double d = (double)out[i * N + j] - ref;
        if (fabs(d) > maxd) maxd = fabs(d);
        if (fabs(d) > 1e-3) ++nbad;
        e += d * d; s += ref * ref;
    }
    printf("  rc=%d iters=%d launches/iter=%zu total=%.3fms avg_per_iter=%.3fms relL2=%.3e maxabs=%.3e bad=%zu/%zu %s\n",
           rc, iters, Mt / 16, total_us / 1000.0, total_us / (1000.0 * iters),
           sqrt(e/(s+1e-300)), maxd, nbad, Mt*N,
           rc == 0 && nbad == 0 ? "PASS" : "FAIL");
    free(out);
    s600_close(ctx);
    for (int i = 0; i < 3; ++i) if (bufs[i]) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bufs[i]);
    free(blob); free(image);
    return (rc == 0 && nbad == 0) ? 0 : 1;
}
