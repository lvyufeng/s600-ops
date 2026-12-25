/* tests/test_tae_super.c
 *
 * Board-side numerical probe for self-emitted super-task kernels
 * (kernels/tae/emit/super_emit.py).  A super-task is ONE task (one image +
 * one blob) running several TAE/VPU segments back to back.
 *
 * The directory must contain:
 *   meta.txt   emitted packet metadata (name/M/K/N/bufs/patches/relocs)
 *   image.bin, blob.bin
 *   segs.txt   segment plan, one op per line (after `nseg S`):
 *                tae  <M> <K> <N> <a> <b> <c>   int8 mm C = A @ B (f32 out)
 *                vadd <N> <a> <b> <c>           own VPU f32 add C = A + B
 *                silu <N> <a> <b> <c>           own VPU f16 C = silu(A) * B
 *                rms  <N> <x> <w> <y>           own VPU f16 rmsnorm y = x*w/rms(x)
 *              (legacy `seg M K N a b c` is treated as `tae`)
 *              Without segs.txt: single tae segment with M,K,N, a=1,b=0,c=2.
 *
 * Input filling: TAE A/B buffers get int8 patterns; VPU f32/f16 inputs get
 * deterministic patterns unless produced by an earlier segment.  Every
 * segment is checked against an exact/float reference.
 *
 * Build: gcc -O2 -Iinclude -o ~/test_tae_super tests/test_tae_super.c \
 *          libs600ops.a -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib \
 *          -lm -pthread
 * Run:   ~/bpu_lock.sh timeout -k 2 20 stdbuf -oL ~/test_tae_super <dir> [iters]
 */
#include "s600ops.h"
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
#define MAX_SEGS 24

typedef struct {
    char name[128];
    char dtype[16];
    int M, K, N;
    size_t image_len, blob_len;
    size_t ro_off, acu_off, text_bytes;
    s600_buf_desc_t bufs[MAX_BUFS];
    size_t nbufs;
    s600_patch_t patches[MAX_PATCH];
    size_t npatches;
    s600_reloc_t relocs[MAX_RELOC];
    size_t nrelocs;
} meta_t;

enum { SEG_TAE = 0, SEG_VADD = 1, SEG_SILU = 2, SEG_RMS = 3, SEG_QUANT = 4 };

typedef struct {
    int kind;
    int M, K, N;
    int a, b, c;
    float scale;          /* quant fixed scale */
} seg_t;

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
        } else if (!strcmp(k, "buf")) {
            unsigned idx, usage;
            unsigned long long sz;
            if (sscanf(line, "%*s %u %llu %u", &idx, &sz, &usage) == 3 &&
                m->nbufs < MAX_BUFS) {
                s600_buf_desc_t *b = &m->bufs[m->nbufs++];
                b->idx = idx;
                b->size = sz;
                b->usage = (int)usage;
            }
        } else if (!strcmp(k, "patch")) {
            unsigned kind, off, buf;
            long long delta;
            if (sscanf(line, "%*s %u %u %u %lld", &kind, &off, &buf,
                       &delta) == 4 && m->npatches < MAX_PATCH) {
                s600_patch_t *p = &m->patches[m->npatches++];
                p->kind = kind;
                p->off = off;
                p->buf = (int)buf;
                p->delta = (uint64_t)delta;
            }
        } else if (!strcmp(k, "reloc")) {
            unsigned off, kind;
            if (sscanf(line, "%*s %u %u", &off, &kind) == 2 &&
                m->nrelocs < MAX_RELOC) {
                s600_reloc_t *r = &m->relocs[m->nrelocs++];
                r->off = off;
                r->kind = kind;
            }
        }
    }
    fclose(f);
    return 0;
}

static int parse_segs(const char *path, const meta_t *m, seg_t *segs, int *nseg)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        segs[0].kind = SEG_TAE;
        segs[0].M = m->M;
        segs[0].K = m->K;
        segs[0].N = m->N;
        segs[0].a = 1;
        segs[0].b = 0;
        segs[0].c = 2;
        *nseg = 1;
        return 0;
    }
    char line[256];
    *nseg = 0;
    while (fgets(line, sizeof(line), f)) {
        char tag[16];
        if (sscanf(line, "%15s", tag) != 1)
            continue;
        if (!strcmp(tag, "nseg")) {
            continue;
        }
        int a, b, c;
        if (!strcmp(tag, "tae") || !strcmp(tag, "seg")) {
            int M, K, N;
            if (sscanf(line, "%*s %d %d %d %d %d %d", &M, &K, &N, &a, &b,
                       &c) == 6 && *nseg < MAX_SEGS) {
                seg_t *s = &segs[(*nseg)++];
                s->kind = SEG_TAE;
                s->M = M;
                s->K = K;
                s->N = N;
                s->a = a;
                s->b = b;
                s->c = c;
            }
        } else if (!strcmp(tag, "quant")) {
            int N;
            float sc = 0.0f;
            if (sscanf(line, "%*s %d %d %d %d %f", &N, &a, &b, &c,
                       &sc) == 5 && *nseg < MAX_SEGS) {
                seg_t *s = &segs[(*nseg)++];
                s->kind = SEG_QUANT;
                s->M = 1;
                s->K = N;
                s->N = N;
                s->a = a;
                s->b = b;
                s->c = c;
                s->scale = sc;
            }
        } else if (!strcmp(tag, "vadd") || !strcmp(tag, "silu") ||
                   !strcmp(tag, "rms")) {
            int N;
            if (sscanf(line, "%*s %d %d %d %d", &N, &a, &b, &c) == 4 &&
                *nseg < MAX_SEGS) {
                seg_t *s = &segs[(*nseg)++];
                s->kind = !strcmp(tag, "vadd") ? SEG_VADD
                          : !strcmp(tag, "silu") ? SEG_SILU : SEG_RMS;
                s->M = 1;
                s->K = N;
                s->N = N;
                s->a = a;
                s->b = b;
                s->c = c;
            }
        }
    }
    fclose(f);
    if (*nseg == 0)
        return -1;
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

static int8_t val_a(int i) { return (int8_t)(((i * 37 + 11) % 17) - 8); }
static int8_t val_b(int i) { return (int8_t)(((i * 53 + 7) % 19) - 9); }

/* small f16 value table (all exact in f16) */
static const uint16_t F16V[16] = {
    0x3c00, 0xbc00, 0x3800, 0xb800, 0x3400, 0xb400, 0x3a00, 0xba00,
    0x3600, 0xb600, 0x3e00, 0xbe00, 0x3300, 0xb300, 0x3d00, 0xbd00,
};
static uint16_t f16val(int i, int off)
{
    return F16V[(unsigned)(i * 7 + off * 5 + 3) & 15u];
}
static double f16_to_f64(uint16_t h)
{
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    double v;
    if (e == 0)
        v = ((double)m / 1024.0) / 16384.0;
    else if (e == 31)
        v = 0.0;
    else {
        v = 1.0 + (double)m / 1024.0;
        if (e >= 15)
            v *= (double)(1u << (unsigned)(e - 15));
        else
            v /= (double)(1u << (unsigned)(15 - e));
    }
    return s ? -v : v;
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
    if (m.nbufs < 1 || m.nbufs > MAX_BUFS) {
        fprintf(stderr, "bad nbufs %zu\n", m.nbufs);
        return 2;
    }
    seg_t segs[MAX_SEGS];
    int nseg = 0;
    snprintf(path, sizeof(path), "%s/segs.txt", argv[1]);
    if (parse_segs(path, &m, segs, &nseg) != 0 || nseg <= 0) {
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
    printf("kernel %s img=%zu blob=%zu nbufs=%zu nseg=%d nreloc=%zu\n",
           m.name, m.image_len, m.blob_len, m.nbufs, nseg, m.nrelocs);

    void *devs[MAX_BUFS];
    memset(devs, 0, sizeof(devs));
    for (size_t i = 0; i < m.nbufs; ++i) {
        devs[m.bufs[i].idx] = (void *)(uintptr_t)hb_bpu_mem_alloc(
            m.bufs[i].size, BPU_CACHEABLE);
        if (!devs[m.bufs[i].idx]) {
            fprintf(stderr, "bpu alloc %zu (size %llu) failed\n", i,
                    (unsigned long long)m.bufs[i].size);
            return 2;
        }
        memset(devs[m.bufs[i].idx], 0, m.bufs[i].size);
    }
    /* produced set: outputs of every segment */
    unsigned long long produced = 0;
    for (int s = 0; s < nseg; ++s)
        produced |= 1ull << segs[s].c;
    /* fill TAE int8 inputs */
    unsigned long long filled = 0;
    for (int s = 0; s < nseg; ++s) {
        if (segs[s].kind != SEG_TAE)
            continue;
        uint8_t *a = (uint8_t *)devs[segs[s].a];
        uint8_t *b = (uint8_t *)devs[segs[s].b];
        size_t na = (size_t)segs[s].M * segs[s].K;
        size_t nb = (size_t)segs[s].K * segs[s].N;
        if (!((produced >> segs[s].a) & 1u) &&
            !((filled >> segs[s].a) & 1u)) {
            for (size_t i = 0; i < na; ++i)
                a[i] = (uint8_t)val_a((int)i);
            filled |= 1ull << segs[s].a;
        }
        if (!((produced >> segs[s].b) & 1u) &&
            !((filled >> segs[s].b) & 1u)) {
            for (size_t i = 0; i < nb; ++i)
                b[i] = (uint8_t)val_b((int)i);
            filled |= 1ull << segs[s].b;
        }
    }
    /* quant segment: B (scale) buffer = zeroed with word63 = 1/scale */
    for (int s = 0; s < nseg; ++s) {
        if (segs[s].kind != SEG_QUANT)
            continue;
        if (!((produced >> segs[s].a) & 1u) &&
            !((filled >> segs[s].a) & 1u)) {
            uint16_t *p = (uint16_t *)devs[segs[s].a];
            for (int i = 0; i < segs[s].N; ++i)
                p[i] = f16val(i, segs[s].a);
            filled |= 1ull << segs[s].a;
        }
        {
            float *p = (float *)devs[segs[s].b];
            size_t nb = 2048;
            memset(p, 0, nb);
            p[63] = 1.0f / segs[s].scale;
            filled |= 1ull << segs[s].b;
        }
    }
    /* fill VPU inputs not produced by an earlier segment */
    for (int s = 0; s < nseg; ++s) {
        if (segs[s].kind == SEG_TAE || segs[s].kind == SEG_QUANT)
            continue;
        int ins[2];
        ins[0] = segs[s].a;
        ins[1] = segs[s].b;
        for (int k = 0; k < 2; ++k) {
            int bi = ins[k];
            if ((filled >> bi) & 1u)
                continue;
            if ((produced >> bi) & 1u)
                continue;
            if (segs[s].kind == SEG_VADD) {
                float *p = (float *)devs[bi];
                for (int i = 0; i < segs[s].N; ++i)
                    p[i] = (float)(((i * 29 + 5 + bi * 7) % 101) - 50) * 0.01f;
            } else {
                uint16_t *p = (uint16_t *)devs[bi];
                for (int i = 0; i < segs[s].N; ++i)
                    p[i] = f16val(i, bi);
            }
            filled |= 1ull << bi;
        }
    }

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

    uint64_t clean = 0, inval = 0;
    for (size_t i = 0; i < m.nbufs; ++i)
        clean |= (1ull << m.bufs[i].idx);
    for (int s = 0; s < nseg; ++s)
        inval |= (1ull << segs[s].c);

    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 2;
    }
    int rc = 0;
    double total_us = 0.0;
    for (int it = 0; it < iters; ++it) {
        double t_us = 0.0;
        rc = s600_run_ext_ex(ctx, &kern, devs, m.nbufs, clean, inval, &t_us);
        total_us += t_us;
        if (rc != 0) {
            fprintf(stderr, "s600_run_ext_ex failed rc=%d at iter %d\n", rc,
                    it);
            break;
        }
    }
    printf("  rc=%d iters=%d avg=%.3fms\n", rc, iters,
           total_us / (1000.0 * iters));

    int bad_total = 0;
    for (int s = 0; s < nseg && rc == 0; ++s) {
        size_t M = (size_t)segs[s].M, K = (size_t)segs[s].K,
               N = (size_t)segs[s].N;
        float *out = (float *)devs[segs[s].c];
        size_t nbad = 0;
        double e = 0.0, ssum = 0.0, maxd = 0.0;
        const char *tag = "tae ";
        float *got = NULL;
        if (segs[s].kind == SEG_VADD) {
            tag = "vadd";
            const float *a = (const float *)devs[segs[s].a];
            const float *b = (const float *)devs[segs[s].b];
            got = (float *)malloc(N * sizeof(float));
            memcpy(got, out, N * sizeof(float));
            for (size_t i = 0; i < N; ++i) {
                double ref = (double)a[i] + (double)b[i];
                double d = (double)got[i] - ref;
                if (fabs(d) > maxd)
                    maxd = fabs(d);
                if (fabs(d) > 1e-5 + 1e-6 * fabs(ref))
                    ++nbad;
                e += d * d;
                ssum += ref * ref;
            }
        } else if (segs[s].kind == SEG_QUANT) {
            tag = "qnt ";
            const uint16_t *x = (const uint16_t *)devs[segs[s].a];
            const int8_t *g = (const int8_t *)out;
            float inv = 1.0f / segs[s].scale;
            got = (float *)malloc(N * sizeof(float));
            for (size_t i = 0; i < N; ++i) {
                float xf = (float)f16_to_f64(x[i]);
                float prod = xf * inv;
                double r = (double)nearbyintf(prod);
                if (r > 127.0)
                    r = 127.0;
                if (r < -127.0)
                    r = -127.0;
                double d = (double)g[i] - r;
                if (fabs(d) > maxd)
                    maxd = fabs(d);
                if (d != 0.0)
                    ++nbad;
                e += d * d;
                ssum += r * r;
                got[i] = (float)g[i];
            }
        } else if (segs[s].kind == SEG_SILU || segs[s].kind == SEG_RMS) {
            tag = segs[s].kind == SEG_SILU ? "silu" : "rms ";
            const uint16_t *a = (const uint16_t *)devs[segs[s].a];
            const uint16_t *b = (const uint16_t *)devs[segs[s].b];
            const uint16_t *g = (const uint16_t *)out;
            got = (float *)malloc(N * sizeof(float));
            double sxs = 0.0;
            if (segs[s].kind == SEG_RMS) {
                for (size_t i = 0; i < N; ++i) {
                    double x = f16_to_f64(a[i]);
                    sxs += x * x;
                }
                sxs = sxs / (double)N + 1e-6;
            }
            for (size_t i = 0; i < N; ++i) {
                double ref;
                if (segs[s].kind == SEG_SILU) {
                    double x = f16_to_f64(a[i]);
                    ref = (x / (1.0 + exp(-x))) * f16_to_f64(b[i]);
                } else {
                    ref = f16_to_f64(a[i]) * f16_to_f64(b[i]) / sqrt(sxs);
                }
                got[i] = (float)f16_to_f64(g[i]);
                double d = (double)got[i] - ref;
                if (fabs(d) > maxd)
                    maxd = fabs(d);
                if (fabs(d) > 0.02 * (1.0 + fabs(ref)))
                    ++nbad;
                e += d * d;
                ssum += ref * ref;
            }
        } else {
            const int8_t *a = (const int8_t *)devs[segs[s].a];
            const int8_t *b = (const int8_t *)devs[segs[s].b];
            got = (float *)malloc(M * N * sizeof(float));
            memcpy(got, out, M * N * sizeof(float));
            for (size_t i = 0; i < M; ++i) {
                for (size_t j = 0; j < N; ++j) {
                    double ref = 0.0;
                    for (size_t k = 0; k < K; ++k)
                        ref += (double)a[i * K + k] * (double)b[k * N + j];
                    double d = (double)got[i * N + j] - ref;
                    if (fabs(d) > maxd)
                        maxd = fabs(d);
                    if (fabs(d) > 1e-3)
                        ++nbad;
                    e += d * d;
                    ssum += ref * ref;
                }
            }
        }
        double rel = sqrt(e / (ssum + 1e-300));
        printf("  seg%d %s %zux%zux%zu a=buf%d b=buf%d c=buf%d: relL2=%.3e "
               "maxabs=%.3e bad=%zu/%zu %s\n",
               s, tag, M, K, N, segs[s].a, segs[s].b, segs[s].c, rel, maxd,
               nbad, M * N, (rc == 0 && nbad == 0) ? "PASS" : "FAIL");
        if (rc != 0 || nbad != 0)
            bad_total++;
        free(got);
    }
    s600_close(ctx);
    for (size_t i = 0; i < m.nbufs; ++i)
        if (devs[m.bufs[i].idx])
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)devs[m.bufs[i].idx]);
    free(blob);
    free(image);
    return (rc == 0 && bad_total == 0) ? 0 : 1;
}
