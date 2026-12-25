/* tests/test_tae_emit_probe.c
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
    s600_reloc_t relocs[16];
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
                m->nrelocs < 16) {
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

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <dir> [iters]\n", argv[0]);
        return 2;
    }
    int iters = argc > 2 ? atoi(argv[2]) : 1;
    if (iters < 1)
        iters = 1;
    char path[512];
    meta_t m;
    snprintf(path, sizeof(path), "%s/meta.txt", argv[1]);
    if (parse_meta(path, &m) != 0) {
        fprintf(stderr, "cannot parse %s\n", path);
        return 2;
    }
    if (m.nbufs != 3) {
        fprintf(stderr, "expected 3 bufs, got %zu\n", m.nbufs);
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
    printf("kernel %s  M=%d K=%d N=%d img=%zu blob=%zu ro=%#zx acu=%#zx\n",
           m.name, m.M, m.K, m.N, m.image_len, m.blob_len, m.ro_off,
           m.acu_off);

    void *devs[3] = { NULL, NULL, NULL };
    for (int i = 0; i < 3; ++i) {
        devs[i] = (void *)(uintptr_t)hb_bpu_mem_alloc(m.bufs[i].size,
                                                      BPU_CACHEABLE);
        if (!devs[i]) {
            fprintf(stderr, "bpu alloc %d failed\n", i);
            return 2;
        }
    }
    size_t M = (size_t)m.M, K = (size_t)m.K, N = (size_t)m.N;
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 2;
    }
    int rc = 0;
    int bad = 1;
    if (!strcmp(m.dtype, "f32")) {
        /* hybrid mm32/64/128 f32-I/O kernel: compare emitted image against
           the existing static kernel (bit-exact) and CPU fixed-point sim. */
        float *a = (float *)devs[1];
        float *b = (float *)devs[0];
        for (size_t i = 0; i < M * K; ++i)
            a[i] = (float)(((int)((i * 37 + 11) % 101) - 50)) * 0.01f;
        for (size_t i = 0; i < K * N; ++i)
            b[i] = (float)(((int)((i * 53 + 7) % 101) - 50)) * 0.01f;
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
        kern.reloc = m.relocs;
        kern.nreloc = m.nrelocs;
        float *out = (float *)malloc(M * N * sizeof(float));
        float *ref = (float *)malloc(M * N * sizeof(float));
        double total_us = 0.0;
        for (int it = 0; it < iters; ++it) {
            double t_us = 0.0;
            rc = s600_run_ext_ex(ctx, &kern, devs, 3, 0x7ull, 1ull << 2,
                                 &t_us);
            total_us += t_us;
            if (rc != 0)
                break;
        }
        memcpy(out, devs[2], M * N * sizeof(float));
        if (rc == 0) {
            int rrc = -1;
            if (M == 32)
                rrc = s600_tae_mm32_si8(ctx, a, b, ref, NULL);
            else if (M == 64)
                rrc = s600_tae_mm64_si8(ctx, a, b, ref, NULL);
            else if (M == 128)
                rrc = s600_tae_mm128_si8(ctx, a, b, ref, NULL);
            if (rrc != 0) {
                fprintf(stderr, "reference kernel failed rc=%d\n", rrc);
                rc = -1;
            } else {
                double e = 0.0, s = 0.0, maxd = 0.0;
                size_t nbad = 0;
                for (size_t i = 0; i < M * N; ++i) {
                    double d = (double)out[i] - (double)ref[i];
                    if (fabs(d) > maxd)
                        maxd = fabs(d);
                    if (out[i] != ref[i])
                        ++nbad;
                    e += d * d;
                    s += (double)ref[i] * (double)ref[i];
                }
                double rel = sqrt(e / (s + 1e-300));
                printf("  rc=%d iters=%d avg=%.3fms relL2=%.3e maxabs=%.3e bitdiff=%zu/%zu %s\n",
                       rc, iters, total_us / (1000.0 * iters), rel, maxd,
                       nbad, M * N, (rc == 0 && nbad == 0) ? "PASS" : "FAIL");
                bad = (rc != 0 || nbad != 0);
            }
        }
        free(out);
        free(ref);
    } else {
        int8_t *a = (int8_t *)devs[1];
        int8_t *b = (int8_t *)devs[0];
        float *c = (float *)devs[2];
        for (size_t i = 0; i < M * K; ++i)
            a[i] = val((int)i);
        for (size_t i = 0; i < K * N; ++i)
            b[i] = val((int)(i * 3 + 1));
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
        kern.reloc = m.relocs;
        kern.nreloc = m.nrelocs;
        double total_us = 0.0;
        for (int it = 0; it < iters; ++it) {
            double t_us = 0.0;
            rc = s600_run_ext_ex(ctx, &kern, devs, 3, 0x7ull, 1ull << 2,
                                 &t_us);
            total_us += t_us;
            if (rc != 0) {
                fprintf(stderr, "s600_run_ext_ex failed rc=%d at iter %d\n",
                        rc, it);
                break;
            }
        }
        float *out = (float *)malloc(M * N * sizeof(float));
        memcpy(out, c, M * N * sizeof(float));
        size_t nbad = 0;
        double e = 0.0, s = 0.0, maxd = 0.0;
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double ref = 0.0;
                for (size_t k = 0; k < K; ++k)
                    ref += (double)a[i * K + k] * (double)b[k * N + j];
                double d = (double)out[i * N + j] - ref;
                if (fabs(d) > maxd)
                    maxd = fabs(d);
                if (fabs(d) > 1e-3)
                    ++nbad;
                e += d * d;
                s += ref * ref;
            }
        }
        double rel = sqrt(e / (s + 1e-300));
        printf("  rc=%d iters=%d avg=%.3fms relL2=%.3e maxabs=%.3e bad=%zu/%zu %s\n",
               rc, iters, total_us / (1000.0 * iters), rel, maxd, nbad, M * N,
               rc == 0 && nbad == 0 ? "PASS" : "FAIL");
        bad = !(rc == 0 && nbad == 0);
        free(out);
    }
    s600_close(ctx);
    for (int i = 0; i < 3; ++i)
        if (devs[i])
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)devs[i]);
    free(blob);
    free(image);
    return (rc == 0 && !bad) ? 0 : 1;
}
