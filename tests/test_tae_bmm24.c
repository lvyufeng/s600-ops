/* tests/test_tae_bmm24.c
 *
 * Board numerical probe for the 24-slot GQA prefill bmm kernels emitted by
 * kernels/tae/emit/bmm_tiling.py, compared with the original 48-slot kernel
 * (both built from the same IRs, only B setup offsets / A-C slot order
 * changed).
 *
 *   raw int8 phase:
 *     A[48][M][K], B_kv[24][K][N] -> 48 logical (head,term) outputs.
 *     - 48-slot kernel: B48[s] = B_kv[bslot(s)], A48[s] = A[s] (slot=3h+t)
 *     - 24-slot kernel: A24[n] = A[ac_map(n)], B24[q] = B_kv[q]
 *     both must equal the exact integer reference (C is f32 integer sum),
 *     and after unpermuting C24 they must be bit-identical to C48.
 *
 * Build: gcc -O2 -Iinclude -o bin/tests/test_tae_bmm24 \
 *          tests/test_tae_bmm24.c libs600ops.a -L/usr/hobot/lib -lbpu \
 *          -Wl,-rpath,/usr/hobot/lib -lm -pthread
 * Run:   ./bin/tests/test_tae_bmm24 <base48dir> <gqa24dir> [iters]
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
    char kind[16];
    char mode[16];
    int M, K, N;
    size_t image_len, blob_len;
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
    while (fgets(line, sizeof(line), f)) {
        char k[32];
        if (sscanf(line, "%31s", k) != 1)
            continue;
        if (!strcmp(k, "name")) {
            sscanf(line, "%*s %127s", m->name);
        } else if (!strcmp(k, "kind")) {
            sscanf(line, "%*s %15s", m->kind);
        } else if (!strcmp(k, "mode")) {
            sscanf(line, "%*s %15s", m->mode);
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
        } else if (!strcmp(k, "patch")) {
            unsigned kind, off, buf;
            long long delta;
            if (sscanf(line, "%*s %u %u %u %lld", &kind, &off, &buf,
                       &delta) == 4 && m->npatches < 64) {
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

typedef struct {
    meta_t m;
    uint8_t *image, *blob;
    void *devs[3];
    s600_kernel_t kern;
} kern_t;

static int load_kern(const char *dir, kern_t *k)
{
    char path[512];
    snprintf(path, sizeof(path), "%s/meta.txt", dir);
    if (parse_meta(path, &k->m) != 0) {
        fprintf(stderr, "cannot parse %s\n", path);
        return -1;
    }
    size_t ilen, blen;
    snprintf(path, sizeof(path), "%s/image.bin", dir);
    k->image = read_file(path, &ilen);
    snprintf(path, sizeof(path), "%s/blob.bin", dir);
    k->blob = read_file(path, &blen);
    if (!k->image || !k->blob || ilen != k->m.image_len ||
        blen != k->m.blob_len) {
        fprintf(stderr, "%s: image/blob mismatch\n", dir);
        return -1;
    }
    for (int i = 0; i < 3; ++i) {
        k->devs[i] = (void *)(uintptr_t)hb_bpu_mem_alloc(k->m.bufs[i].size,
                                                         BPU_CACHEABLE);
        if (!k->devs[i]) {
            fprintf(stderr, "bpu alloc %d failed\n", i);
            return -1;
        }
    }
    memset(&k->kern, 0, sizeof(k->kern));
    k->kern.name = k->m.name;
    k->kern.blob = k->blob;
    k->kern.blob_len = k->m.blob_len;
    k->kern.image = k->image;
    k->kern.image_len = k->m.image_len;
    k->kern.bufs = k->m.bufs;
    k->kern.nbufs = k->m.nbufs;
    k->kern.patches = k->m.patches;
    k->kern.npatches = k->m.npatches;
    k->kern.reloc = k->m.relocs;
    k->kern.nreloc = k->m.nrelocs;
    return 0;
}

static int8_t patA(int h, int t, int m, int k)
{
    return (int8_t)(((h * 7 + t * 13 + m * 3 + k * 5) % 17) - 8);
}

static int8_t patB(int g, int t, int k, int n)
{
    return (int8_t)(((g * 11 + t * 5 + k * 7 + n * 3) % 19) - 9);
}

/* new A/C slot n -> (h,t); same formulas as bmm_tiling.py */
static void ac_map(const char *kind, int n, int *h, int *t)
{
    if (!strcmp(kind, "qk")) {
        int j = n / 4;
        int q = 2 * j + (n % 2);
        int L = (n / 2) % 2;
        int g = q / 3;
        int tt = q % 3;
        *h = 2 * g + L;
        *t = tt;
    } else {
        *h = n / 3;
        *t = n % 3;
    }
}

/* Fill slot s of a 48-slot A buffer with logical (h,t) at slot index s. */
static void fill_A(int8_t *a, int M, int K, int slot, int h, int t)
{
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            a[((size_t)slot * M + m) * K + k] = patA(h, t, m, k);
}

static void fill_B(int8_t *b, int K, int N, int slot, int g, int t)
{
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n)
            b[((size_t)slot * K + k) * N + n] = patB(g, t, k, n);
}

/* round-half-away-from-zero int8 quantizer (same as tae_bmm.c bmm_q_i8) */
static int8_t q_i8(float x)
{
    if (x != x)
        return 0;
    if (x >= 127.0f)
        return 127;
    if (x <= -128.0f)
        return -128;
    return (int8_t)(x >= 0.0f ? (int)(x + 0.5f) : (int)(x - 0.5f));
}

static float frnd(uint32_t *st)
{
    *st = *st * 1664525u + 1013904223u;
    return ((float)(int)(*st >> 8) / 8388608.0f - 1.0f);
}

/* quantize one A (M x K) f32 matrix -> 3 int8 term slots (hi, hi, lo) */
static void quant_A(const float *a, int M, int K, int8_t *out48,
                    int slot0, int stride_slots, float *sa)
{
    for (int m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float ax = fabsf(a[m * K + k]);
            if (ax > amax) amax = ax;
        }
        float sc = amax > 0.0f ? amax / 32512.0f : 1.0f;
        float inv = 1.0f / (256.0f * sc);
        float inv256 = inv * 256.0f;
        sa[m] = sc;
        int8_t *hi = out48 + ((size_t)(slot0 + 0 * stride_slots) * M + m) * K;
        int8_t *lo = out48 + ((size_t)(slot0 + 2 * stride_slots) * M + m) * K;
        for (int k = 0; k < K; ++k) {
            float x = a[m * K + k];
            int8_t qh = q_i8(x * inv);
            float r = x * inv256 - (float)qh * 256.0f;
            hi[k] = qh;
            lo[k] = q_i8(r);
        }
        /* term1 hi is identical to term0 hi; memcpy for speed */
        memcpy(out48 + ((size_t)(slot0 + 1 * stride_slots) * M + m) * K,
               hi, (size_t)K);
    }
}

/* quantize one B (K x N) f32 matrix -> 3 int8 term slots (hi, lo, hi) */
static void quant_B(const float *b, int K, int N, int8_t *out, int slot0,
                    int stride_slots, float *sb)
{
    float *sinv = (float *)malloc((size_t)N * sizeof(float));
    float *sinv256 = (float *)malloc((size_t)N * sizeof(float));
    for (int n = 0; n < N; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float ax = fabsf(b[(size_t)k * N + n]);
            if (ax > amax) amax = ax;
        }
        float sc = amax > 0.0f ? amax / 32512.0f : 1.0f;
        float inv = 1.0f / (256.0f * sc);
        sb[n] = sc;
        sinv[n] = inv;
        sinv256[n] = inv * 256.0f;
    }
    for (int k = 0; k < K; ++k) {
        int8_t *r0 = out + ((size_t)(slot0 + 0 * stride_slots) * K + k) * N;
        int8_t *r1 = out + ((size_t)(slot0 + 1 * stride_slots) * K + k) * N;
        int8_t *r2 = out + ((size_t)(slot0 + 2 * stride_slots) * K + k) * N;
        for (int n = 0; n < N; ++n) {
            float x = b[(size_t)k * N + n];
            int8_t qh = q_i8(x * sinv[n]);
            float r = x * sinv256[n] - (float)qh * 256.0f;
            r0[n] = qh;
            r1[n] = q_i8(r);
            r2[n] = qh;
        }
    }
    free(sinv);
    free(sinv256);
}

static int run_kern(s600_ctx *ctx, kern_t *k, int iters, double *avg_ms)
{
    double total = 0.0;
    int rc = 0;
    for (int it = 0; it < iters; ++it) {
        double t_us = 0.0;
        rc = s600_run_ext_ex(ctx, &k->kern, k->devs, 3, 0x7ull, 0x4ull,
                             &t_us);
        if (rc != 0)
            break;
        total += t_us;
    }
    *avg_ms = total / (1000.0 * iters);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <base48dir> <gqa24dir> [iters]\n", argv[0]);
        return 2;
    }
    int iters = argc > 3 ? atoi(argv[3]) : 1;
    if (iters < 1)
        iters = 1;
    kern_t kb, kg;
    memset(&kb, 0, sizeof(kb));
    memset(&kg, 0, sizeof(kg));
    if (load_kern(argv[1], &kb) != 0 || load_kern(argv[2], &kg) != 0)
        return 2;
    if (strcmp(kb.m.kind, kg.m.kind) || kb.m.M != kg.m.M ||
        kb.m.K != kg.m.K || kb.m.N != kg.m.N) {
        fprintf(stderr, "kind/shape mismatch between dirs\n");
        return 2;
    }
    int M = kb.m.M, K = kb.m.K, N = kb.m.N;
    printf("kind=%s M=%d K=%d N=%d  base: %s B=%zu A=%zu C=%zu  gqa24: %s B=%zu A=%zu C=%zu\n",
           kb.m.kind, M, K, N, kb.m.name, (size_t)kb.m.bufs[0].size,
           (size_t)kb.m.bufs[1].size, (size_t)kb.m.bufs[2].size,
           kg.m.name, (size_t)kg.m.bufs[0].size, (size_t)kg.m.bufs[1].size,
           (size_t)kg.m.bufs[2].size);

    int8_t *a48 = (int8_t *)kb.devs[1];
    int8_t *b48 = (int8_t *)kb.devs[0];
    int8_t *a24 = (int8_t *)kg.devs[1];
    int8_t *b24 = (int8_t *)kg.devs[0];
    /* base 48-slot: logical order, B duplicated for GQA head pairs */
    for (int s = 0; s < 48; ++s) {
        int h = s / 3, t = s % 3;
        fill_A(a48, M, K, s, h, t);
        fill_B(b48, K, N, s, h / 2, t);
    }
    /* gqa24: A permuted (QK) / identity (PV), B compact 24 slots */
    for (int n = 0; n < 48; ++n) {
        int h, t;
        ac_map(kb.m.kind, n, &h, &t);
        fill_A(a24, M, K, n, h, t);
    }
    for (int q = 0; q < 24; ++q) {
        int g = q / 3, t = q % 3;
        fill_B(b24, K, N, q, g, t);
    }
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 2;
    }
    double tb = 0, tg = 0;
    int rcb = run_kern(ctx, &kb, iters, &tb);
    int rcg = run_kern(ctx, &kg, iters, &tg);
    printf("  base48: rc=%d avg=%.3fms  gqa24: rc=%d avg=%.3fms\n",
           rcb, tb, rcg, tg);
    if (rcb != 0 || rcg != 0) {
        printf("RESULT: FAIL (run error)\n");
        return 1;
    }
    /* exact integer reference + cross-compare (unpermute C24) */
    const float *c48 = (const float *)kb.devs[2];
    const float *c24 = (const float *)kg.devs[2];
    double eb = 0, sb = 0, eg = 0, sg = 0, maxb = 0, maxg = 0, maxx = 0;
    size_t nbadb = 0, nbadg = 0, nbadx = 0;
    for (int s = 0; s < 48; ++s) {
        int h = s / 3, t = s % 3;
        int g = h / 2;
        int n = -1;
        for (int nn = 0; nn < 48; ++nn) {
            int hh, tt;
            ac_map(kb.m.kind, nn, &hh, &tt);
            if (hh == h && tt == t) {
                n = nn;
                break;
            }
        }
        for (int m = 0; m < M; ++m) {
            for (int nn = 0; nn < N; ++nn) {
                int32_t ref = 0;
                for (int k = 0; k < K; ++k)
                    ref += (int32_t)patA(h, t, m, k) * patB(g, t, k, nn);
                float rb = (float)ref;
                float vb = c48[((size_t)s * M + m) * N + nn];
                float vg = c24[((size_t)n * M + m) * N + nn];
                double db = (double)vb - rb, dg = (double)vg - rb;
                double dx = (double)vg - (double)vb;
                eb += db * db; sb += (double)rb * rb;
                eg += dg * dg; sg += (double)rb * rb;
                if (fabs(db) > maxb) maxb = fabs(db);
                if (fabs(dg) > maxg) maxg = fabs(dg);
                if (fabs(dx) > maxx) maxx = fabs(dx);
                if (vb != rb) ++nbadb;
                if (vg != rb) ++nbadg;
                if (vg != vb) ++nbadx;
            }
        }
    }
    double relb = sqrt(eb / (sb + 1e-300));
    double relg = sqrt(eg / (sg + 1e-300));
    printf("  base48 vs int-ref: relL2=%.3e maxabs=%.3e bad=%zu/%zu\n",
           relb, maxb, nbadb, (size_t)48 * M * N);
    printf("  gqa24  vs int-ref: relL2=%.3e maxabs=%.3e bad=%zu/%zu\n",
           relg, maxg, nbadg, (size_t)48 * M * N);
    printf("  gqa24  vs base48 : maxabs=%.3e bitdiff=%zu/%zu  (after unpermute)\n",
           maxx, nbadx, (size_t)48 * M * N);
    /* ---- f32 3-term end-to-end phase ---- */
    int nbadf = 0;
    double el2 = 0, sl2 = 0, maxf = 0, maxfg = 0, tbt = 0, tgt = 0;
    {
        float *af = (float *)malloc((size_t)16 * M * K * sizeof(float));
        float *bf = (float *)malloc((size_t)8 * K * N * sizeof(float));
        float *sa = (float *)malloc(16 * M * sizeof(float));
        float *sb = (float *)malloc(8 * N * sizeof(float));
        uint32_t st = 0x1234567u;
        for (size_t i = 0; i < (size_t)16 * M * K; ++i)
            af[i] = frnd(&st);
        for (size_t i = 0; i < (size_t)8 * K * N; ++i)
            bf[i] = frnd(&st);
        /* base48: slot s = 3h+t; B duplicated for GQA head pairs */
        for (int h = 0; h < 16; ++h) {
            quant_A(af + (size_t)h * M * K, M, K, a48, 3 * h, 1, sa + h * M);
            quant_B(bf + (size_t)(h / 2) * K * N, K, N, b48, 3 * h, 1,
                    sb + (h / 2) * N);
        }
        /* gqa24: A in ac_map order; B compact 24 slots (hi,lo,hi per g) */
        for (int n = 0; n < 48; ++n) {
            int h, t;
            ac_map(kb.m.kind, n, &h, &t);
            const float *rows = af + (size_t)h * M * K;
            for (int m = 0; m < M; ++m) {
                float sc = sa[h * M + m];
                float inv = 1.0f / (256.0f * sc);
                float inv256 = inv * 256.0f;
                int8_t *row = a24 + ((size_t)n * M + m) * K;
                for (int k = 0; k < K; ++k) {
                    float x = rows[(size_t)m * K + k];
                    int8_t qh = q_i8(x * inv);
                    row[k] = (t == 2)
                        ? q_i8(x * inv256 - (float)qh * 256.0f) : qh;
                }
            }
        }
        for (int g = 0; g < 8; ++g)
            quant_B(bf + (size_t)g * K * N, K, N, b24, 3 * g, 1, sb + g * N);
        /* warm-up then alternating 20-iter device time */
        double tw = 0;
        s600_run_ext_ex(ctx, &kb.kern, kb.devs, 3, 0x7ull, 0x4ull, &tw);
        s600_run_ext_ex(ctx, &kg.kern, kg.devs, 3, 0x7ull, 0x4ull, &tw);
        for (int it = 0; it < 20; ++it) {
            double t1 = 0, t2 = 0;
            s600_run_ext_ex(ctx, &kb.kern, kb.devs, 3, 0x7ull, 0x4ull, &t1);
            s600_run_ext_ex(ctx, &kg.kern, kg.devs, 3, 0x7ull, 0x4ull, &t2);
            tbt += t1;
            tgt += t2;
        }
        const float *c48f = (const float *)kb.devs[2];
        const float *c24f = (const float *)kg.devs[2];
        int inv[16][3];
        for (int k = 0; k < 48; ++k) {
            int hh, tt;
            ac_map(kb.m.kind, k, &hh, &tt);
            inv[hh][tt] = k;
        }
        for (int h = 0; h < 16; ++h) {
            int g = h / 2;
            int n0 = inv[h][0], n1 = inv[h][1], n2 = inv[h][2];
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    int s0 = 3 * h;
                    float ob0 = c48f[((size_t)(s0 + 0) * M + m) * N + n];
                    float ob1 = c48f[((size_t)(s0 + 1) * M + m) * N + n];
                    float ob2 = c48f[((size_t)(s0 + 2) * M + m) * N + n];
                    float og0 = c24f[((size_t)n0 * M + m) * N + n];
                    float og1 = c24f[((size_t)n1 * M + m) * N + n];
                    float og2 = c24f[((size_t)n2 * M + m) * N + n];
                    float fb = (65536.0f * ob0 + 256.0f * (ob1 + ob2)) *
                               (sa[h * M + m] * sb[g * N + n]);
                    float fg = (65536.0f * og0 + 256.0f * (og1 + og2)) *
                               (sa[h * M + m] * sb[g * N + n]);
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k)
                        ref += (double)af[((size_t)h * M + m) * K + k] *
                               (double)bf[((size_t)g * K + k) * N + n];
                    double d = (double)fg - ref;
                    el2 += d * d;
                    sl2 += ref * ref;
                    if (fabs(d) > maxf) maxf = fabs(d);
                    if (fabs((double)fg - (double)fb) > maxfg)
                        maxfg = fabs((double)fg - (double)fb);
                    if (fg != fb) ++nbadf;
                }
            }
        }
        printf("  f32 3-term: gqa24 vs base48 bitdiff=%zu/%zu  vs CPU-double relL2=%.3e maxabs=%.3e\n",
               (size_t)nbadf, (size_t)16 * M * N,
               sqrt(el2 / (sl2 + 1e-300)), maxf);
        printf("  20-iter device time (alternating): base48=%.3fms gqa24=%.3fms\n",
               tbt / 20000.0, tgt / 20000.0);
        free(af); free(bf); free(sa); free(sb);
    }
    /* upload bytes: base A+B vs gqa24 A+B (C is output) */
    size_t ub = (size_t)kb.m.bufs[0].size + kb.m.bufs[1].size;
    size_t ug = (size_t)kg.m.bufs[0].size + kg.m.bufs[1].size;
    printf("  upload bytes: base48 A+B=%zu  gqa24 A+B=%zu  (%.1f%%)\n",
           ub, ug, 100.0 * ((double)ug - (double)ub) / (double)ub);
    int ok = (nbadb == 0 && nbadg == 0 && nbadx == 0 && nbadf == 0);
    printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
