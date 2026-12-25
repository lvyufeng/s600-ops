/* test_tae_attn_i8_kernel.c -- L16 2-term device-int8 attention chain using
 * acu-shape's new bmm_i8 kernels + quant mr2_hm_p / mr2_hm + V pack.
 * Host only does K^T / probs pack / combine for now (until isa2's device
 * pack/combine arrives); everything else stays in device buffers.
 */
#include "s600ops.h"
#include "s600tae.h"
#include "s600own_quant_mr2.h"
#include "s600own_pack_v_pv.h"
#include "../src/tae/tae_bmm_i8_internal.h"
#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_us(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
static float frnd(unsigned *s)
{
    *s = *s * 1664525u + 1013904223u;
    return ((float)((*s >> 8) & 0xffffff) / 16777216.0f) * 2.0f - 1.0f;
}
static float fgauss(unsigned *s)
{
    double u = (double)((frnd(s) + 1.0f) * 0.5f);
    double v = (double)((frnd(s) + 1.0f) * 0.5f);
    if (u < 1e-6) u = 1e-6;
    return (float)(sqrt(-2.0 * log(u)) * cos(6.2831853 * v));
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

int main(void)
{
    const int M = 16, H = 16, G = 8, D = 128, L = 16;
    const int Lpad = 256, nblk_qk = 1, nblk_scores = 4, nblk_pv = 1;
    unsigned seed = 1234;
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

    /* token-major f16 inputs (as VPU/TAE would produce; host-built here) */
    uint16_t *xq = malloc(2 * (size_t)M * 2048);
    uint16_t *xk = malloc(2 * (size_t)L * 1024), *xv = malloc(2 * (size_t)L * 1024);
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
    memcpy(xqd, xq, 2 * (size_t)M * 2048);
    memcpy(xkd, xk, 2 * (size_t)L * 1024);
    memcpy(xvd, xv, 2 * (size_t)L * 1024);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)xqd, 2 * (size_t)M * 2048, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)xkd, 2 * (size_t)L * 1024, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)xvd, 2 * (size_t)L * 1024, BPU_MEM_CLEAN);

    s600_ctx *ctx = s600_open();
    if (!ctx) { printf("open failed\n"); return 2; }
    /* Q A: single 2x buffer, hi at base / lo at +16*M*128, head order p */
    int8_t *a_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(2 * (uint64_t)16 * M * D, BPU_CACHEABLE);
    /* K/V head-major hi/lo */
    int8_t *khi_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    int8_t *klo_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    int8_t *vhi_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    int8_t *vlo_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)G * L * D, BPU_CACHEABLE);
    int8_t *khi = malloc((size_t)G * L * D), *klo = malloc((size_t)G * L * D);
    double usq = 0, usk = 0, usv = 0;
    int rc = s600_own_quant_f16_mr2_hm_p(ctx, M, 2048, sQ, xqd, a_qk_d,
                                         a_qk_d + 16 * M * D, &usq);
    if (rc == 0) rc = s600_own_quant_f16_mr2_hm(ctx, L, 1024, sK, xkd, khi_d, klo_d, &usk);
    if (rc == 0) rc = s600_own_quant_f16_mr2_hm(ctx, L, 1024, sV, xvd, vhi_d, vlo_d, &usv);
    if (rc != 0) { printf("quant FAIL rc=%d\n", rc); return 1; }
    /* K^T host pack (stand-in until isa2 transpose) -> B [nblk_qk][2][8][128][64] */
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)khi_d, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)klo_d, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    memcpy(khi, khi_d, (size_t)G * L * D);
    memcpy(klo, klo_d, (size_t)G * L * D);
    size_t bqk_bytes = (size_t)nblk_qk * 2 * 8 * 128 * 64;
    int8_t *bqk = calloc(bqk_bytes, 1);
    for (int blk = 0; blk < nblk_qk; ++blk)
        for (int t = 0; t < 2; ++t)
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < 128; ++d)
                    for (int n = 0; n < 64; ++n) {
                        int key = blk * 64 + n;
                        bqk[(((size_t)blk * 2 + t) * 8 + g) * 128 * 64 + (size_t)d * 64 + n] =
                            key < L ? (t == 0 ? khi : klo)[((size_t)g * L + key) * 128 + d] : 0;
                    }
    int8_t *b_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bqk_bytes, BPU_CACHEABLE);
    memcpy(b_qk_d, bqk, bqk_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b_qk_d, (uint64_t)bqk_bytes, BPU_MEM_CLEAN);
    /* C QK: full Lpad blocks, zeroed, run only nblk_qk real blocks */
    size_t cqk_bytes = (size_t)nblk_scores * 3 * 16 * M * 64 * 4;
    float *c_qk_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)cqk_bytes, BPU_CACHEABLE);
    memset(c_qk_d, 0, cqk_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_qk_d, (uint64_t)cqk_bytes, BPU_MEM_CLEAN);
    double t0 = now_us();
    rc = s600_tae_bmm_qk_i8_2term_dev(ctx, M, nblk_qk, a_qk_d, b_qk_d, c_qk_d);
    double qk_us = now_us() - t0;
    if (rc != 0) { printf("QK FAIL rc=%d\n", rc); return 1; }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_qk_d, (uint64_t)cqk_bytes, BPU_MEM_INVALIDATE);
    /* QK combine (host, qk2 cmap) */
    float *scores = calloc((size_t)H * M * Lpad, 4);
    for (int h = 0; h < H; ++h)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < Lpad; ++n) {
                int blk = n / 64, nn = n % 64;
                const float *cb = c_qk_d + (size_t)blk * 3 * 16 * M * 64;
                int s0 = s600__tae_bmm_i8_qk2_cmap[h][0];
                int s1 = s600__tae_bmm_i8_qk2_cmap[h][1];
                int s2 = s600__tae_bmm_i8_qk2_cmap[h][2];
                double o0 = cb[((size_t)s0 * M + m) * 64 + nn];
                double o1 = cb[((size_t)s1 * M + m) * 64 + nn];
                double o2 = cb[((size_t)s2 * M + m) * 64 + nn];
                scores[((size_t)h * M + m) * Lpad + n] =
                    (float)((65536.0 * o0 + 256.0 * (o1 + o2)) * (sQ * sK * attn_scale));
            }
    /* softmax 2-term per-row probs (host stand-in for isa2) */
    int8_t *p_hi = calloc((size_t)H * M * Lpad, 1);
    int8_t *p_lo = calloc((size_t)H * M * Lpad, 1);
    float *p_scale = calloc((size_t)H * M, 4);
    int past = L - M;
    for (int h = 0; h < H; ++h)
        for (int m = 0; m < M; ++m) {
            float *s = scores + ((size_t)h * M + m) * Lpad;
            float mx = -1e30f;
            for (int n = 0; n < L; ++n) if (n <= past + m && s[n] > mx) mx = s[n];
            double sum = 0;
            for (int n = 0; n < L; ++n) {
                s[n] = (n <= past + m) ? expf(s[n] - mx) : 0.0f;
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
    /* PV A pack (host stand-in for isa2): [nblk_pv][48][M][64] */
    size_t apv_bytes = (size_t)nblk_pv * 48 * M * 64;
    int8_t *apv = calloc(apv_bytes, 1);
    for (int blk = 0; blk < nblk_pv; ++blk)
        for (int h = 0; h < H; ++h)
            for (int t = 0; t < 3; ++t) {
                int slot = 3 * h + t;
                const int8_t *src = (t == 2) ? p_lo : p_hi;
                for (int m = 0; m < M; ++m) {
                    int8_t *dst = apv + (((size_t)blk * 48 + slot) * M + m) * 64;
                    const int8_t *row = src + ((size_t)h * M + m) * Lpad + blk * 64;
                    memcpy(dst, row, 64);
                }
            }
    int8_t *a_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)apv_bytes, BPU_CACHEABLE);
    memcpy(a_pv_d, apv, apv_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_pv_d, (uint64_t)apv_bytes, BPU_MEM_CLEAN);
    /* PV B: real quant V pack helper (device copy, no host) */
    size_t bpv_bytes = s600_own_pack_v_i8_blocks_bytes(L);
    int8_t *b_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bpv_bytes, BPU_CACHEABLE);
    double us_vpack = 0;
    rc = s600_own_pack_v_i8_blocks(ctx, L, vhi_d, vlo_d, b_pv_d, &us_vpack);
    if (rc != 0) { printf("V pack FAIL rc=%d\n", rc); return 1; }
    size_t cpv_bytes = (size_t)nblk_pv * 48 * M * 128 * 4;
    float *c_pv_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)cpv_bytes, BPU_CACHEABLE);
    t0 = now_us();
    rc = s600_tae_bmm_pv_i8_2term_dev(ctx, M, nblk_pv, a_pv_d, b_pv_d, c_pv_d);
    double pv_us = now_us() - t0;
    if (rc != 0) { printf("PV FAIL rc=%d\n", rc); return 1; }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_pv_d, (uint64_t)cpv_bytes, BPU_MEM_INVALIDATE);
    /* combine + reference */
    double reln = 0, reld = 0, maxd = 0;
    for (int h = 0; h < H; ++h)
        for (int m = 0; m < M; ++m) {
            float ps = p_scale[h * M + m];
            for (int d = 0; d < 128; ++d) {
                double acc = 0;
                for (int blk = 0; blk < nblk_pv; ++blk) {
                    const float *cp = c_pv_d + (size_t)blk * 48 * M * 128;
                    double o0 = cp[(((size_t)(3 * h + 0) * M + m) * 128) + d];
                    double o1 = cp[(((size_t)(3 * h + 1) * M + m) * 128) + d];
                    double o2 = cp[(((size_t)(3 * h + 2) * M + m) * 128) + d];
                    acc += 65536.0 * o0 + 256.0 * (o1 + o2);
                }
                double got = acc * ps * sV;
                int g = h / 2;
                double sc[64], mx = -1e300;
                for (int n = 0; n < L; ++n) {
                    if (n > past + m) { sc[n] = -1e300; continue; }
                    double vv = 0;
                    for (int dd = 0; dd < 128; ++dd)
                        vv += (double)q[((size_t)h * M + m) * 128 + dd] *
                              (double)k[((size_t)g * L + n) * 128 + dd];
                    vv *= attn_scale; sc[n] = vv;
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
            }
        }
    double rel = sqrt(reln / (reld + 1e-30));
    printf("2-term NEW kernel chain L=16 M=16:\n");
    printf("  quant Q=%.1fus K=%.1fus V=%.1fus | Vpack=%.1fus\n", usq, usk, usv, us_vpack);
    printf("  QK=%.1fus (nblk=%d) PV=%.1fus (nblk=%d) relL2=%.3e maxabs=%.3e %s\n",
           qk_us, nblk_qk, pv_us, nblk_pv, rel, maxd,
           (rel < 1e-3 && rel == rel) ? "OK" : "FAIL");
    printf("%s\n", rel < 1e-3 ? "PASS" : "FAIL");
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)a_qk_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)khi_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)klo_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vhi_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vlo_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b_qk_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c_qk_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)a_pv_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b_pv_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c_pv_d);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)xqd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)xkd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)xvd);
    s600_close(ctx);
    free(q); free(k); free(v); free(xq); free(xk); free(xv);
    free(khi); free(klo); free(bqk); free(scores); free(p_hi); free(p_lo);
    free(p_scale); free(apv);
    return rel < 1e-3 ? 0 : 1;
}
