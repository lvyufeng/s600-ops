/* test_tae_attn_i8_2term.c -- full 2-term device-input attention chain on
 * the existing bmm24 kernels (QK/PV A/B/C device, host-built slot layouts)
 * to validate the 2-term slot/scale convention + precision end-to-end.
 */
#include "s600ops.h"
#include "s600tae.h"
#include "s600own_quant_mr2.h"
#include "../src/tae/tae_bmm24_internal.h"
#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static float frand(unsigned *s)
{
    *s = *s * 1664525u + 1013904223u;
    return ((float)((*s >> 8) & 0xffffff) / 16777216.0f) * 2.0f - 1.0f;
}
static float fgauss(unsigned *s)
{
    double u = (double)((frand(s) + 1.0f) * 0.5f);
    double v = (double)((frand(s) + 1.0f) * 0.5f);
    if (u < 1e-6) u = 1e-6;
    return (float)(sqrt(-2.0 * log(u)) * cos(6.2831853 * v));
}
static void q2(float x, float s, int8_t *hi, int8_t *lo)
{
    float v = x / s;
    float h = v / 256.0f;
    int hh = (int)lrintf(h);
    if (hh > 127) hh = 127;
    if (hh < -127) hh = -127;
    float r = v - 256.0f * (float)hh;
    int ll = (int)lrintf(r);
    if (ll > 127) ll = 127;
    if (ll < -127) ll = -127;
    *hi = (int8_t)hh;
    *lo = (int8_t)ll;
}

static uint16_t f2h(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = (x >> 13) & 0x3ffu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}

static const uint8_t QK_SLOT[16][3] = {
#define HROW(h) {0,0,0}
};
/* inverse of qk_map */
static uint8_t inv_qk[16][3];

static int load_maps(void)
{
    for (int n = 0; n < 48; ++n) {
        int h = s600__tae_bmm24_qk_map[n][0];
        int t = s600__tae_bmm24_qk_map[n][1];
        inv_qk[h][t] = (uint8_t)n;
    }
    return 0;
}

int main(void)
{
    (void)QK_SLOT;
    load_maps();
    const int M = 16, H = 16, G = 8, D = 128, L = 16;
    const int Lpad = 256, nchunks = 4, NK = 64;
    unsigned seed = 777;
    float *q = malloc(sizeof(float) * H * M * D);
    float *k = malloc(sizeof(float) * G * L * D);
    float *v = malloc(sizeof(float) * G * L * D);
    for (int i = 0; i < H * M * D; ++i) q[i] = fgauss(&seed) * 0.5f;
    for (int i = 0; i < G * L * D; ++i) {
        k[i] = fgauss(&seed) * 0.5f;
        v[i] = fgauss(&seed) * 0.5f + 0.5f;
    }
    float aq = 0, ak = 0, av = 0;
    for (int i = 0; i < H * M * D; ++i) if (fabsf(q[i]) > aq) aq = fabsf(q[i]);
    for (int i = 0; i < G * L * D; ++i) {
        if (fabsf(k[i]) > ak) ak = fabsf(k[i]);
        if (fabsf(v[i]) > av) av = fabsf(v[i]);
    }
    float sQ = aq / 32512.0f, sK = ak / 32512.0f, sV = av / 32512.0f;
    float attn_scale = 1.0f / sqrtf((float)D);
    /* quantized head-major hi/lo */
    int8_t *qh = malloc(H * M * D), *ql = malloc(H * M * D);
    int8_t *kh = malloc(G * L * D), *kl = malloc(G * L * D);
    int8_t *vh = malloc(G * L * D), *vl = malloc(G * L * D);
    (void)q2;
    /* device 2-term quant (mr2_hm) replaces host q2; inputs token-major f16 */
    uint16_t *xq = malloc(2 * (size_t)M * 2048), *xk = malloc(2 * (size_t)L * 1024);
    uint16_t *xv = malloc(2 * (size_t)L * 1024);
    for (int m = 0; m < M; ++m)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d)
                xq[(size_t)m * 2048 + h * 128 + d] = f2h(q[((size_t)h * M + m) * 128 + d]);
    for (int n = 0; n < L; ++n)
        for (int g = 0; g < G; ++g)
            for (int d = 0; d < D; ++d) {
                xk[(size_t)n * 1024 + g * 128 + d] = f2h(k[((size_t)g * L + n) * 128 + d]);
                xv[(size_t)n * 1024 + g * 128 + d] = f2h(v[((size_t)g * L + n) * 128 + d]);
            }
    void *xqd = (void *)(uintptr_t)hb_bpu_mem_alloc(2 * (size_t)M * 2048, BPU_CACHEABLE);
    void *xkd = (void *)(uintptr_t)hb_bpu_mem_alloc(2 * (size_t)L * 1024, BPU_CACHEABLE);
    void *xvd = (void *)(uintptr_t)hb_bpu_mem_alloc(2 * (size_t)L * 1024, BPU_CACHEABLE);
    memcpy(xqd, xq, 2 * (size_t)M * 2048); memcpy(xkd, xk, 2 * (size_t)L * 1024);
    memcpy(xvd, xv, 2 * (size_t)L * 1024);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)xqd, 2 * (size_t)M * 2048, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)xkd, 2 * (size_t)L * 1024, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)xvd, 2 * (size_t)L * 1024, BPU_MEM_CLEAN);
    s600_ctx *qctx = s600_open();
    void *qhd = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * M * D, BPU_CACHEABLE);
    void *qld = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * M * D, BPU_CACHEABLE);
    void *khd = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    void *kld = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    void *vhd = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    void *vld = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    double usq = 0, usk = 0, usv = 0;
    int qrc = s600_own_quant_f16_mr2_hm(qctx, M, 2048, sQ, xqd, qhd, qld, &usq);
    if (qrc == 0) qrc = s600_own_quant_f16_mr2_hm(qctx, L, 1024, sK, xkd, khd, kld, &usk);
    if (qrc == 0) qrc = s600_own_quant_f16_mr2_hm(qctx, L, 1024, sV, xvd, vhd, vld, &usv);
    if (qrc != 0) { printf("quant mr2_hm FAIL rc=%d\n", qrc); return 1; }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)qhd, (uint64_t)H * M * D, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)qld, (uint64_t)H * M * D, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)khd, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)kld, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)vhd, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)vld, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    memcpy(qh, qhd, (size_t)H * M * D); memcpy(ql, qld, (size_t)H * M * D);
    memcpy(kh, khd, (size_t)G * L * D); memcpy(kl, kld, (size_t)G * L * D);
    memcpy(vh, vhd, (size_t)G * L * D); memcpy(vl, vld, (size_t)G * L * D);
    printf("  quant mr2_hm: Q=%.1fus K=%.1fus V=%.1fus\n", usq, usk, usv);
    /* ---- build QK A [48][16][128] in qk_map slot order ---- */
    int8_t *a_qk = calloc((size_t)48 * 16 * 128, 1);
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < 3; ++t) {
            int slot = inv_qk[h][t];
            int8_t *dst = a_qk + ((size_t)slot * 16) * 128;
            const int8_t *src = (t == 0 || t == 1) ? qh : ql;
            memcpy(dst, src + (size_t)h * M * 128, 16 * 128);
        }
    }
    /* QK B [nchunks][24][128][64]: per chunk keys n0..n0+63; B[q][k][n]=K[key n0+n][g][k]
     * term map: q=3g+0 Khi, 3g+1 Klo, 3g+2 Khi */
    int8_t *b_qk = calloc((size_t)nchunks * 24 * 128 * 64, 1);
    for (int c = 0; c < nchunks; ++c) {
        for (int g = 0; g < G; ++g) {
            for (int t = 0; t < 3; ++t) {
                int qq = 3 * g + t;
                const int8_t *src = (t == 1) ? kl : kh;
                for (int kk = 0; kk < 128; ++kk) {
                    int8_t *row = b_qk +
                        ((((size_t)c * 24 + qq) * 128 + kk) * 64);
                    for (int n = 0; n < 64; ++n) {
                        int key = c * 64 + n;
                        row[n] = key < L ? src[((size_t)g * L + key) * 128 + kk] : 0;
                    }
                }
            }
        }
    }
    /* QK A/B/C device */
    int8_t *a_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)48 * 16 * 128, BPU_CACHEABLE);
    int8_t *b_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nchunks * 24 * 128 * 64, BPU_CACHEABLE);
    float *c_qk_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nchunks * 48 * 16 * 64 * 4, BPU_CACHEABLE);
    memcpy(a_qk_d, a_qk, (size_t)48 * 16 * 128);
    memcpy(b_qk_d, b_qk, (size_t)nchunks * 24 * 128 * 64);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_qk_d, 48 * 16 * 128, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b_qk_d, (uint64_t)nchunks * 24 * 128 * 64, BPU_MEM_CLEAN);
    s600_ctx *ctx = s600_open();
    int fail = 0;
    double t0 = 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    t0 = ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
    int rc = s600_tae_bmm_qk_i8_2term_bmm24_dev(ctx, M, Lpad, a_qk_d, b_qk_d, c_qk_d, nchunks);
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double qk_us = ts.tv_sec * 1e6 + ts.tv_nsec / 1e3 - t0;
    if (rc != 0) { printf("QK dev FAIL rc=%d\n", rc); return 1; }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_qk_d, (uint64_t)nchunks * 48 * 16 * 64 * 4, BPU_MEM_INVALIDATE);
    /* ---- host combine QK -> scores [16][M][L], softmax, probs 2-term row ---- */
    float *scores = calloc((size_t)H * M * Lpad, 4);
    for (int h = 0; h < H; ++h) {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < L; ++n) {
                int c = n / 64, nn = n % 64;
                const float *cq = c_qk_d + (size_t)c * 48 * 16 * 64;
                int s0 = inv_qk[h][0], s1 = inv_qk[h][1], s2 = inv_qk[h][2];
                double o0 = cq[(((size_t)s0 * 16 + m) * 64) + nn];
                double o1 = cq[(((size_t)s1 * 16 + m) * 64) + nn];
                double o2 = cq[(((size_t)s2 * 16 + m) * 64) + nn];
                double acc = 65536.0 * o0 + 256.0 * (o1 + o2);
                scores[((size_t)h * M + m) * Lpad + n] =
                    (float)(acc * (sQ * sK * attn_scale));
            }
        }
    }
    /* debug: QK scores vs f32 reference */
    {
        double rn = 0, rd = 0;
        for (int h = 0; h < H; ++h) {
            int g = h / 2;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < L; ++n) {
                    double vv = 0;
                    for (int dd = 0; dd < 128; ++dd)
                        vv += (double)q[((size_t)h * M + m) * 128 + dd] *
                              (double)k[((size_t)g * L + n) * 128 + dd];
                    vv *= attn_scale;
                    double got = scores[((size_t)h * M + m) * Lpad + n];
                    double df = got - vv;
                    rn += df * df; rd += vv * vv;
                }
        }
        printf("  QK score relL2=%.3e (sQ=%.5g sK=%.5g)\n",
               sqrt(rn / (rd + 1e-30)), sQ, sK);
    }
    /* softmax + 2-term per-row probs */
    int8_t *p_hi = calloc((size_t)H * M * Lpad, 1);
    int8_t *p_lo = calloc((size_t)H * M * Lpad, 1);
    float *p_scale = calloc((size_t)H * M, 4);
    int past = L - M;
    for (int h = 0; h < H; ++h) {
        for (int m = 0; m < M; ++m) {
            float *s = scores + ((size_t)h * M + m) * Lpad;
            float mx = -1e30f;
            for (int n = 0; n <= past + m && n < L; ++n)
                if (s[n] > mx) mx = s[n];
            double sum = 0;
            for (int n = 0; n <= past + m && n < L; ++n) {
                s[n] = expf(s[n] - mx);
                sum += s[n];
            }
            float pm = 0;
            for (int n = 0; n < L; ++n) {
                s[n] = (n <= past + m) ? (float)(s[n] / sum) : 0.0f;
                if (s[n] > pm) pm = s[n];
            }
            float ps = pm > 0 ? pm / 32512.0f : 1.0f;
            p_scale[h * M + m] = ps;
            size_t base = ((size_t)h * M + m) * Lpad;
            for (int n = 0; n < L; ++n) {
                float vv = s[n] / ps;
                int hh = (int)lrintf(vv / 256.0f);
                if (hh > 127) hh = 127;
                if (hh < -127) hh = -127;
                int ll = (int)lrintf(vv - 256.0f * (float)hh);
                if (ll > 127) ll = 127;
                if (ll < -127) ll = -127;
                p_hi[base + n] = (int8_t)hh;
                p_lo[base + n] = (int8_t)ll;
            }
        }
    }
    /* PV: A [nchunks][48][16][64]: slot=3h+t, t0/1=phi, t2=plo; row m */
    int8_t *a_pv = calloc((size_t)nchunks * 48 * 16 * 64, 1);
    for (int c = 0; c < nchunks; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < 3; ++t) {
                int slot = 3 * h + t;
                const int8_t *srcp = (t == 2) ? p_lo : p_hi;
                for (int m = 0; m < M; ++m) {
                    int8_t *dst = a_pv + ((((size_t)c * 48 + slot) * 16 + m) * 64);
                    const int8_t *row = srcp + ((size_t)h * M + m) * Lpad + c * 64;
                    memcpy(dst, row, 64);
                }
            }
        }
    }
    int8_t *b_pv = calloc((size_t)nchunks * 24 * 64 * 128, 1);
    for (int c = 0; c < nchunks; ++c) {
        for (int g = 0; g < G; ++g) {
            for (int t = 0; t < 3; ++t) {
                int qq = 3 * g + t;
                const int8_t *src = (t == 1) ? vl : vh;
                for (int kk = 0; kk < 64; ++kk) {
                    int key = c * 64 + kk;
                    int8_t *dst = b_pv + ((((size_t)c * 24 + qq) * 64 + kk) * 128);
                    if (key < L)
                        memcpy(dst, src + ((size_t)g * L + key) * 128, 128);
                }
            }
        }
    }
    int8_t *a_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nchunks * 48 * 16 * 64, BPU_CACHEABLE);
    int8_t *b_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nchunks * 24 * 64 * 128, BPU_CACHEABLE);
    float *c_pv_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nchunks * 48 * 16 * 128 * 4, BPU_CACHEABLE);
    memcpy(a_pv_d, a_pv, (size_t)nchunks * 48 * 16 * 64);
    memcpy(b_pv_d, b_pv, (size_t)nchunks * 24 * 64 * 128);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_pv_d, (uint64_t)nchunks * 48 * 16 * 64, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b_pv_d, (uint64_t)nchunks * 24 * 64 * 128, BPU_MEM_CLEAN);
    clock_gettime(CLOCK_MONOTONIC, &ts);
    t0 = ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
    rc = s600_tae_bmm_pv_i8_2term_bmm24_dev(ctx, M, L, a_pv_d, b_pv_d, c_pv_d, nchunks);
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double pv_us = ts.tv_sec * 1e6 + ts.tv_nsec / 1e3 - t0;
    if (rc != 0) { printf("PV dev FAIL rc=%d\n", rc); return 1; }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_pv_d, (uint64_t)nchunks * 48 * 16 * 128 * 4, BPU_MEM_INVALIDATE);
    /* combine PV -> out [H][M][128], relL2 vs reference */
    double reln = 0, reld = 0, maxd = 0;
    for (int h = 0; h < H; ++h) {
        for (int m = 0; m < M; ++m) {
            float ps = p_scale[h * M + m];
            for (int d = 0; d < 128; ++d) {
                double acc = 0;
                for (int c = 0; c < nchunks; ++c) {
                    const float *cp = c_pv_d + (size_t)c * 48 * 16 * 128;
                    double o0 = cp[(((size_t)(3 * h + 0) * 16 + m) * 128) + d];
                    double o1 = cp[(((size_t)(3 * h + 1) * 16 + m) * 128) + d];
                    double o2 = cp[(((size_t)(3 * h + 2) * 16 + m) * 128) + d];
                    acc += 65536.0 * o0 + 256.0 * (o1 + o2);
                }
                double got = acc * ps * sV;
                /* reference f32 attention */
                int g = h / 2;
                double ss = scores[((size_t)h * M + m) * Lpad];
                (void)ss;
                double *sc = malloc(sizeof(double) * L);
                double mx = -1e300;
                for (int n = 0; n < L; ++n) {
                    if (n > past + m) { sc[n] = -1e300; continue; }
                    double vv = 0;
                    for (int dd = 0; dd < 128; ++dd)
                        vv += (double)q[((size_t)h * M + m) * 128 + dd] *
                              (double)k[((size_t)g * L + n) * 128 + dd];
                    vv *= attn_scale;
                    sc[n] = vv;
                    if (vv > mx) mx = vv;
                }
                double sm = 0;
                for (int n = 0; n < L; ++n) { sc[n] = sc[n] <= -1e299 ? 0 : exp(sc[n] - mx); sm += sc[n]; }
                double ref = 0;
                for (int n = 0; n < L; ++n)
                    ref += sc[n] / sm * (double)v[((size_t)g * L + n) * 128 + d];
                double df = got - ref;
                if (fabs(df) > maxd) maxd = fabs(df);
                reln += df * df; reld += ref * ref;
                free(sc);
            }
        }
    }
    double rel = sqrt(reln / (reld + 1e-30));
    printf("2-term device attention L=16 M=16: qk=%.1fus pv=%.1fus "
           "relL2=%.3e maxabs=%.3e %s\n", qk_us, pv_us, rel, maxd,
           rel < 1e-3 ? "OK" : "FAIL");
    if (rel >= 1e-3) fail = 1;
    /* cleanup */
    s600_close(ctx);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)a_qk_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b_qk_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c_qk_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)a_pv_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b_pv_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c_pv_d);
    free(q); free(k); free(v); free(qh); free(ql); free(kh); free(kl);
    free(vh); free(vl); free(a_qk); free(b_qk); free(a_pv); free(b_pv);
    free(scores); free(p_hi); free(p_lo); free(p_scale);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
