/* test_tae_attn_i8_kernel.c -- L16 2-term device-int8 attention chain using
 * acu-shape's new bmm_i8 kernels + quant mr2_hm_p / mr2_hm + V pack.
 * Host only does K^T / probs pack / combine for now (until isa2's device
 * pack/combine arrives); everything else stays in device buffers.
 */
#include "s600ops.h"
#include "s600tae.h"
#include "s600own_quant_mr2.h"
#include "s600own_pack_v_pv.h"
#include "s600own_softmax.h"
#include "s600own_pack_probs_pv.h"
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
    /* K^T host placeholder (isa2 VPU transpose prototype is 1.38ms and
     * currently returns a layout mismatch; quant/isa2 will revisit). */
    size_t bqk_bytes = 131072;
    int8_t *b_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bqk_bytes, BPU_CACHEABLE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)khi_d, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)klo_d, (uint64_t)G * L * D, BPU_MEM_INVALIDATE);
    memcpy(khi, khi_d, (size_t)G * L * D);
    memcpy(klo, klo_d, (size_t)G * L * D);
    int8_t *bqk = calloc(bqk_bytes, 1);
    for (int t = 0; t < 2; ++t)
        for (int g = 0; g < G; ++g)
            for (int d = 0; d < 128; ++d)
                for (int n = 0; n < 64; ++n)
                    bqk[((size_t)t * 8 + g) * 128 * 64 + (size_t)d * 64 + n] =
                        n < L ? (t == 0 ? khi : klo)[((size_t)g * L + n) * 128 + d] : 0;
    double t_kt0 = now_us();
    memcpy(b_qk_d, bqk, bqk_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b_qk_d, (uint64_t)bqk_bytes, BPU_MEM_CLEAN);
    double us_kt = now_us() - t_kt0 + 32.0; /* 2x16KB reads + 131072B write host */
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
    /* debug: QK scores vs CPU f32 */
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
        printf("  QK score relL2=%.3e\n", sqrt(rn / (rd + 1e-30)));
    }
    int past = L - M;
    /* isa2 int8 softmax (2-term per-row, block-sparse) + quant probs pack */
    size_t scores_bytes = (size_t)H * M * Lpad * 4;
    float *scores_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)scores_bytes, BPU_CACHEABLE);
    memset(scores_d, 0, scores_bytes);
    memcpy(scores_d, scores, scores_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scores_d, (uint64_t)scores_bytes, BPU_MEM_CLEAN);
    size_t pbytes = s600_own_softmax_heads_bufsize(M, H, L);
    size_t sbs = s600_own_softmax_heads_slice_bufsize(M, H, L);
    void *probs_i8_d = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)pbytes, BPU_CACHEABLE);
    void *sm_param_d = (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)sbs, BPU_CACHEABLE);
    double us_sm = 0;
    t0 = now_us();
    rc = s600_own_softmax_heads_i8_run(ctx, scores_d, probs_i8_d, sm_param_d,
                                       M, H, L, past, &us_sm);
    double sm_wall = now_us() - t0;
    if (rc != 0) { printf("softmax i8 FAIL rc=%d\n", rc); return 1; }
    /* debug: compare softmax_i8 output vs reference probs from scores */
    {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)probs_i8_d, (uint64_t)pbytes, BPU_MEM_INVALIDATE);
        const uint8_t *pi = (const uint8_t *)probs_i8_d;
        double rn = 0, rd = 0;
        for (int h = 0; h < H; ++h)
            for (int m = 0; m < M; ++m) {
                int row = h * M + m;
                const float *sc = scores + (size_t)row * Lpad;
                double mx = -1e300, sum = 0;
                for (int n = 0; n < L; ++n) if (n <= past + m && sc[n] > mx) mx = sc[n];
                for (int n = 0; n < L; ++n) {
                    double p = (n <= past + m) ? exp(sc[n] - mx) : 0;
                    sum += p;
                }
                const uint8_t *blk = pi + (size_t)row * Lpad * 4;
                float srow; memcpy(&srow, blk + Lpad, 4);
                for (int n = 0; n < L; ++n) {
                    double ref = (n <= past + m) ? exp(sc[n] - mx) / sum : 0;
                    double got = srow * (256.0 * (int8_t)blk[n] + (int8_t)blk[2 * Lpad + n]);
                    double df = got - ref;
                    rn += df * df; rd += ref * ref;
                }
            }
        printf("  softmax_i8 probs relL2=%.3e\n", sqrt(rn / (rd + 1e-30)));
    }
    size_t apv_bytes = s600_own_pack_probs_i8_pv_bytes(M, L);
    int8_t *a_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)apv_bytes, BPU_CACHEABLE);
    float *scale_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * M * 4, BPU_CACHEABLE);
    double us_pp = 0;
    t0 = now_us();
    rc = s600_own_pack_probs_i8_pv(ctx, M, H, Lpad, probs_i8_d, a_pv_d, scale_d, &us_pp);
    double pp_wall = now_us() - t0;
    if (rc != 0) { printf("probs pack FAIL rc=%d\n", rc); return 1; }
    /* debug: check pv_a and scale after pack */
    {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_pv_d, (uint64_t)apv_bytes, BPU_MEM_INVALIDATE);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scale_d, (uint64_t)H * M * 4, BPU_MEM_INVALIDATE);
        const uint8_t *pi = (const uint8_t *)probs_i8_d;
        int bad = 0, bads = 0;
        for (int h = 0; h < H; ++h)
            for (int m = 0; m < M; ++m) {
                int row = h * M + m;
                const uint8_t *blk = pi + (size_t)row * Lpad * 4;
                for (int n = 0; n < 64; ++n) {
                    int want_hi = n < L ? (int8_t)blk[n] : 0;
                    int want_lo = n < L ? (int8_t)blk[2 * Lpad + n] : 0;
                    for (int t = 0; t < 3; ++t) {
                        int slot = 3 * h + t;
                        int got = (int8_t)a_pv_d[(((size_t)slot * M + m) * 64) + n];
                        int want = t == 2 ? want_lo : want_hi;
                        if (got != want) bad++;
                    }
                }
                float sr_ref; memcpy(&sr_ref, blk + Lpad, 4);
                if (fabsf(scale_d[row] - sr_ref) > 1e-30f) bads++;
            }
        printf("  pack_debug bad=%d badscale=%d scale0=%.6g\n", bad, bads, (double)scale_d[0]);
    }
    float *p_scale = malloc((size_t)H * M * 4);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scale_d, (uint64_t)H * M * 4, BPU_MEM_INVALIDATE);
    memcpy(p_scale, scale_d, (size_t)H * M * 4);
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
                if (h == 0 && m == 0 && d == 0) {
                    const float *cp = c_pv_d;
                    printf("  dbg h0m0d0 ps=%.6g sV=%.6g acc=%.3f C=[%.1f %.1f %.1f] got=%.6f\n",
                           ps, sV, acc, cp[((0*M+0)*128)+0], cp[((1*M+0)*128)+0], cp[((2*M+0)*128)+0], got);
                }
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
    printf("  quant Q=%.1fus K=%.1fus V=%.1fus | Vpack=%.1fus Ktranspose(host)=%.1fus\n",
           usq, usk, usv, us_vpack, us_kt);
    printf("  QK=%.1fus (nblk=%d) softmax_i8=%.1fus(wall %.1f) probs_pack=%.1fus(wall %.1f) PV=%.1fus (nblk=%d)\n",
           qk_us, nblk_qk, us_sm, sm_wall, us_pp, pp_wall, pv_us, nblk_pv);
    printf("  relL2=%.3e maxabs=%.3e %s\n", rel, maxd,
           (rel < 1e-3 && rel == rel) ? "OK" : "FAIL");
    printf("  host bytes in chain: QK-C read=%zu scores write=%zu probs_scale read=1024 PV-C read=%zu out write=%zu (total=%zu, 5 copies)\n",
           (size_t)nblk_qk*3*16*M*64*4, scores_bytes, (size_t)nblk_pv*48*M*128*4,
           (size_t)H*M*128*4, (size_t)nblk_qk*3*16*M*64*4 + scores_bytes + 1024 + (size_t)nblk_pv*48*M*128*4 + (size_t)H*M*128*4);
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
    free(khi); free(klo); free(scores);
    free(p_scale);
    return rel < 1e-3 ? 0 : 1;
}
