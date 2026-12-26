 
/* test_attn_kv_prequant.c -- microbenchmark: KV pre-quantization for decode
 * attention (attn-kv-prequant, worktree /tmp/s600ops_super).
 *
 * Baseline (FD current path, f16 KV cache):
 *   qk = s600_tae_bmm_f16_qk_tm_dev(ctx, L, Lpad, q_f16_dev, k_tm_dev, 8, scale, scores_dev)
 *   pv = s600_tae_bmm_f16_pv_tm_dev(ctx, L, Lpad, probs_dev, v_tm_dev, 8, out_f16_dev)
 *   -> every call re-quantizes K/V (O(L)) on host + H2D copies + per-block TAE tasks.
 *
 * New path: pre-quantize K/V ONCE at write time into the device B layouts of
 * bmm_tiling's device-i8 kernels (src/tae/tae_bmm_i8_internal.h):
 *   b_qk [nblk][2][8][128][64] int8  (hi,lo; head g; dim d; key n)
 *   b_pv [nblk][2][8][64][128] int8  (hi,lo; head g; key n; dim d)
 * Per decode step only O(1) work remains: quantize Q (16x128) -> a_qk
 * [2][16][1][128], run device QK/PV kernels, pack probs (16xL), combine.
 * Combine softmax/probs-pack here is done on host for the microbenchmark
 * (production: isa2 i8 softmax + pack_probs_i8_pv / VPU combine).
 *
 * Usage: ./test_attn_kv_prequant [L ...]   (default 24 256 389)
 */
#include "s600ops.h"
#include "s600tae.h"
#include "s600own_softmax.h"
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
static float h2f(uint16_t h)
{
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v;
    if (e == 0) v = ((float)m / 1024.0f) / 16384.0f;
    else if (e == 31) v = 0.0f;
    else v = (1.0f + (float)m / 1024.0f) * ldexpf(1.0f, e - 15);
    return s ? -v : v;
}
static float rnd_half_even(float x) { return nearbyintf(x); }
static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
/* 2-term MR quant: x ~= s*(256*hi + lo) */
static void q2(float x, float s, int *hi, int *lo)
{
    float y = x / s;
    int h = clampi((int)rnd_half_even(y / 256.0f), -127, 127);
    int l = clampi((int)rnd_half_even(y - 256.0f * (float)h), -127, 127);
    *hi = h; *lo = l;
}

#define ITERS 30


/* ---- 28-layer decode chain: baseline vs prequant (FD-shaped simulation) ---- */
static int run_chain(s600_ctx *ctx, int L)
{
    const int H = 16, G = 8, D = 128, M = 16, NL = 28;
    int nblk = (L + 63) / 64; if (nblk < 1) nblk = 1;
    int Lpad = 256; while (Lpad < L) Lpad <<= 1;
    const float scale = 1.0f / sqrtf((float)D);
    const size_t bblk = (size_t)2 * G * D * 64;      /* 131072 B / block */
    const size_t ablks = (size_t)48 * M * 64;        /* 49152 B / block */
    unsigned seed = 777u;
    uint16_t *qh = malloc((size_t)NL * 2 * H * D);
    uint16_t *kh = malloc((size_t)NL * 2 * L * G * D);
    uint16_t *vh = malloc((size_t)NL * 2 * L * G * D);
    void *qd[28], *kd[28], *vd[28];
    int8_t *bqk_d[28], *bpv_d[28];
    float *sq = malloc(sizeof(float) * NL), *sk = malloc(sizeof(float) * NL), *sv = malloc(sizeof(float) * NL);
    for (int lay = 0; lay < NL; ++lay) {
        uint16_t *q1 = qh + (size_t)lay * H * D;
        uint16_t *k1 = kh + (size_t)lay * L * G * D;
        uint16_t *v1 = vh + (size_t)lay * L * G * D;
        float aq = 0, ak = 0, av = 0;
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                float x = f2h(fgauss(&seed) * 0.5f) ? 0 : 0; (void)x;
                uint16_t hv = f2h(fgauss(&seed) * 0.5f);
                q1[h * D + d] = hv;
                float f = h2f(hv); if (fabsf(f) > aq) aq = fabsf(f);
            }
        for (int i = 0; i < L * G * D; ++i) {
            uint16_t kv1 = f2h(fgauss(&seed) * 0.5f);
            uint16_t vv1 = f2h(fgauss(&seed) * 0.5f + 0.5f);
            k1[i] = kv1; v1[i] = vv1;
            float f = h2f(kv1); if (fabsf(f) > ak) ak = fabsf(f);
            f = h2f(vv1); if (fabsf(f) > av) av = fabsf(f);
        }
        sq[lay] = aq / 32512.0f; sk[lay] = ak / 32512.0f; sv[lay] = av / 32512.0f;
        if (sq[lay] == 0) sq[lay] = 1; if (sk[lay] == 0) sk[lay] = 1; if (sv[lay] == 0) sv[lay] = 1;
        qd[lay] = (void *)(uintptr_t)hb_bpu_mem_alloc(2 * H * D, BPU_CACHEABLE);
        kd[lay] = (void *)(uintptr_t)hb_bpu_mem_alloc(2 * (size_t)L * G * D, BPU_CACHEABLE);
        vd[lay] = (void *)(uintptr_t)hb_bpu_mem_alloc(2 * (size_t)L * G * D, BPU_CACHEABLE);
        memcpy(qd[lay], q1, 2 * H * D);
        memcpy(kd[lay], k1, 2 * (size_t)L * G * D);
        memcpy(vd[lay], v1, 2 * (size_t)L * G * D);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)qd[lay], 2 * H * D, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)kd[lay], 2 * (size_t)L * G * D, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)vd[lay], 2 * (size_t)L * G * D, BPU_MEM_CLEAN);
        /* prequantize all L tokens on host (write-time), upload once */
        int8_t *bqk_h = calloc((size_t)nblk * bblk, 1);
        int8_t *bpv_h = calloc((size_t)nblk * bblk, 1);
        for (int n = 0; n < L; ++n) {
            int blk = n / 64, nn = n % 64;
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < D; ++d) {
                    int hi, lo;
                    q2(h2f(k1[((size_t)n * G + g) * D + d]), sk[lay], &hi, &lo);
                    bqk_h[((size_t)blk * 2 + 0) * G * D * 64 + ((size_t)g * D + d) * 64 + nn] = (int8_t)hi;
                    bqk_h[((size_t)blk * 2 + 1) * G * D * 64 + ((size_t)g * D + d) * 64 + nn] = (int8_t)lo;
                    q2(h2f(v1[((size_t)n * G + g) * D + d]), sv[lay], &hi, &lo);
                    bpv_h[((size_t)blk * 2 + 0) * G * 64 * D + ((size_t)g * 64 + nn) * D + d] = (int8_t)hi;
                    bpv_h[((size_t)blk * 2 + 1) * G * 64 * D + ((size_t)g * 64 + nn) * D + d] = (int8_t)lo;
                }
        }
        bqk_d[lay] = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * bblk, BPU_CACHEABLE);
        bpv_d[lay] = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * bblk, BPU_CACHEABLE);
        memcpy(bqk_d[lay], bqk_h, (size_t)nblk * bblk);
        memcpy(bpv_d[lay], bpv_h, (size_t)nblk * bblk);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bqk_d[lay], (uint64_t)nblk * bblk, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bpv_d[lay], (uint64_t)nblk * bblk, BPU_MEM_CLEAN);
        free(bqk_h); free(bpv_h);
    }
    float *scores_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * Lpad * 4, BPU_CACHEABLE);
    float *probs_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * Lpad * 4, BPU_CACHEABLE);
    uint16_t *out_d = (uint16_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * D * 2, BPU_CACHEABLE);
    memset(scores_d, 0, (size_t)H * Lpad * 4);
    float *probs_h = calloc((size_t)H * Lpad, 4);
    for (int h = 0; h < H; ++h) for (int n = 0; n < L; ++n) probs_h[(size_t)h * Lpad + n] = 1.0f / L;
    memcpy(probs_d, probs_h, sizeof(float) * H * Lpad);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scores_d, (uint64_t)H * Lpad * 4, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)probs_d, (uint64_t)H * Lpad * 4, BPU_MEM_CLEAN);
    /* baseline chain: 28 x (f16 QK + f16 PV) */
    for (int it = 0; it < 2; ++it)
        for (int lay = 0; lay < NL; ++lay) {
            s600_tae_bmm_f16_qk_tm_dev(ctx, L, Lpad, (const uint16_t *)qd[lay], (const uint16_t *)kd[lay], 8, scale, scores_d);
            s600_tae_bmm_f16_pv_tm_dev(ctx, L, Lpad, probs_d, (const uint16_t *)vd[lay], 8, out_d);
        }
    double t0 = now_us();
    for (int lay = 0; lay < NL; ++lay) {
        s600_tae_bmm_f16_qk_tm_dev(ctx, L, Lpad, (const uint16_t *)qd[lay], (const uint16_t *)kd[lay], 8, scale, scores_d);
        s600_tae_bmm_f16_pv_tm_dev(ctx, L, Lpad, probs_d, (const uint16_t *)vd[lay], 8, out_d);
    }
    double t_base = (now_us() - t0) / 1000.0;      /* ms per 28-layer step */
    /* new chain: per step, per layer: Q quant + QK dev + comb + probs pack + PV dev + comb */
    int8_t *a_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)2 * H * M * D, BPU_CACHEABLE);
    float *c_qk_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * 48 * M * 64 * 4, BPU_CACHEABLE);
    int8_t *a_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * ablks, BPU_CACHEABLE);
    float *c_pv_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * 48 * M * 128 * 4, BPU_CACHEABLE);
    int8_t *apv_h = calloc((size_t)nblk * ablks, 1);
    double t_q = 0, t_qk = 0, t_cq = 0, t_pp = 0, t_pv = 0, t_cp = 0;
    double t_chain = 0;
    for (int rep = 0; rep < 2; ++rep) {           /* rep 0 = warmup */
        double w0 = now_us();
        for (int lay = 0; lay < NL; ++lay) {
            double ta = now_us();
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)qd[lay], 2 * H * D, BPU_MEM_INVALIDATE);
            const uint16_t *q1 = (const uint16_t *)qd[lay];
            int8_t *aq = (int8_t *)calloc((size_t)2 * H * M * D, 1);
            for (int h = 0; h < H; ++h) {
                int slot = s600__tae_bmm_i8_qk_perm[h];
                for (int d = 0; d < D; ++d) {
                    int hi, lo; q2(h2f(q1[h * D + d]), sq[lay], &hi, &lo);
                    aq[((size_t)slot * M) * D + d] = (int8_t)hi;
                    aq[((size_t)(H + slot) * M) * D + d] = (int8_t)lo;
                }
            }
            memcpy(a_qk_d, aq, (size_t)2 * H * M * D);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_qk_d, (uint64_t)2 * H * M * D, BPU_MEM_CLEAN);
            free(aq);
            double tb = now_us(); t_q += tb - ta;
            for (int blk = 0; blk < nblk; ++blk)
                s600_tae_bmm_qk_i8_2term_dev(ctx, M, 1, a_qk_d, bqk_d[lay] + (size_t)blk * bblk,
                                             c_qk_d + (size_t)blk * 48 * M * 64);
            double tc = now_us(); t_qk += tc - tb;
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_qk_d, (uint64_t)nblk * 48 * M * 64 * 4, BPU_MEM_INVALIDATE);
            /* combine QK + probs quant/pack (host) */
            float pscale[H];
            for (int h = 0; h < H; ++h) {
                int s0 = s600__tae_bmm_i8_qk2_cmap[h][0], s1 = s600__tae_bmm_i8_qk2_cmap[h][1], s2 = s600__tae_bmm_i8_qk2_cmap[h][2];
                for (int n = 0; n < L; ++n) {
                    int blk = n / 64, nn = n % 64;
                    const float *cb = c_qk_d + (size_t)blk * 48 * M * 64;
                    double o0 = cb[(size_t)s0 * M * 64 + nn], o1 = cb[(size_t)s1 * M * 64 + nn], o2 = cb[(size_t)s2 * M * 64 + nn];
                    scores_d[(size_t)h * Lpad + n] = (float)((65536.0 * o0 + 256.0 * (o1 + o2)) * (sq[lay] * sk[lay] * scale));
                }
            }
            double td = now_us(); t_cq += td - tc;
            memset(apv_h, 0, (size_t)nblk * ablks);
            for (int h = 0; h < H; ++h) {
                float pmax = 0;
                for (int n = 0; n < L; ++n) { float p = probs_h[(size_t)h * Lpad + n]; if (p > pmax) pmax = p; }
                float srow = pmax > 0 ? pmax / 32512.0f : 1.0f;
                pscale[h] = srow;
                for (int n = 0; n < L; ++n) {
                    int hi, lo; q2(probs_h[(size_t)h * Lpad + n], srow, &hi, &lo);
                    int blk = n / 64, nn = n % 64;
                    apv_h[(size_t)blk * ablks + (size_t)(3 * h + 0) * M * 64 + nn] = (int8_t)hi;
                    apv_h[(size_t)blk * ablks + (size_t)(3 * h + 1) * M * 64 + nn] = (int8_t)hi;
                    apv_h[(size_t)blk * ablks + (size_t)(3 * h + 2) * M * 64 + nn] = (int8_t)lo;
                }
            }
            memcpy(a_pv_d, apv_h, (size_t)nblk * ablks);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_pv_d, (uint64_t)nblk * ablks, BPU_MEM_CLEAN);
            double te = now_us(); t_pp += te - td;
            for (int blk = 0; blk < nblk; ++blk)
                s600_tae_bmm_pv_i8_2term_dev(ctx, M, 1, a_pv_d + (size_t)blk * ablks,
                                             bpv_d[lay] + (size_t)blk * bblk,
                                             c_pv_d + (size_t)blk * 48 * M * 128);
            double tf = now_us(); t_pv += tf - te;
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_pv_d, (uint64_t)nblk * 48 * M * 128 * 4, BPU_MEM_INVALIDATE);
            volatile float sink = 0;
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    double acc = 0;
                    for (int blk = 0; blk < nblk; ++blk) {
                        const float *cp = c_pv_d + (size_t)blk * 48 * M * 128;
                        acc += 65536.0 * cp[(size_t)(3 * h + 0) * M * 128 + d] +
                               256.0 * (cp[(size_t)(3 * h + 1) * M * 128 + d] + cp[(size_t)(3 * h + 2) * M * 128 + d]);
                    }
                    sink += acc * pscale[h] * sv[lay];
                }
            (void)sink;
            t_cp += now_us() - tf;
        }
        double w1 = now_us();
        if (rep == 1) t_chain = (w1 - w0) / 1000.0;
        t_q = t_q; /* accumulated over both reps; divide below */
    }
    /* NOTE: host-loop times accumulated over 2 reps -> divide by 2 */
    t_q /= 2; t_qk /= 2; t_cq /= 2; t_pp /= 2; t_pv /= 2; t_cp /= 2;
    /* KV write for ONE new token across 28 layers (write-time cost per step),
     * including the cache clean of the touched block (pessimistic: full block) */
    int8_t *bqk_tmp = calloc((size_t)nblk * bblk, 1), *bpv_tmp = calloc((size_t)nblk * bblk, 1);
    double tw0 = now_us();
    for (int lay = 0; lay < NL; ++lay) {
        int n = L - 1, blk = n / 64, nn = n % 64;
        const uint16_t *k1 = kh + (size_t)lay * (size_t)L * G * D;
        const uint16_t *v1 = vh + (size_t)lay * (size_t)L * G * D;
        for (int g = 0; g < G; ++g)
            for (int d = 0; d < D; ++d) {
                int hi, lo;
                q2(h2f(k1[((size_t)n * G + g) * D + d]), sk[lay], &hi, &lo);
                bqk_d[lay][((size_t)blk * 2 + 0) * G * D * 64 + ((size_t)g * D + d) * 64 + nn] = (int8_t)hi;
                bqk_d[lay][((size_t)blk * 2 + 1) * G * D * 64 + ((size_t)g * D + d) * 64 + nn] = (int8_t)lo;
                q2(h2f(v1[((size_t)n * G + g) * D + d]), sv[lay], &hi, &lo);
                bpv_d[lay][((size_t)blk * 2 + 0) * G * 64 * D + ((size_t)g * 64 + nn) * D + d] = (int8_t)hi;
                bpv_d[lay][((size_t)blk * 2 + 1) * G * 64 * D + ((size_t)g * 64 + nn) * D + d] = (int8_t)lo;
            }
    }
    double tw1 = now_us();
    for (int lay = 0; lay < NL; ++lay) {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bqk_d[lay], (uint64_t)nblk * bblk, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bpv_d[lay], (uint64_t)nblk * bblk, BPU_MEM_CLEAN);
    }
    double tw2 = now_us();
    double t_kvwrite = (tw2 - tw0) / 1000.0, t_kvflush = (tw2 - tw1) / 1000.0;
    /* isolate kernel-switch cost: 28x QK alone, 28x PV alone, 28x alternating
     * (same buffers, a_qk/a_pv/ etc. already filled from the loop above) */
    {
        double s0 = now_us();
        for (int i = 0; i < NL; ++i)
            s600_tae_bmm_qk_i8_2term_dev(ctx, M, 1, a_qk_d, bqk_d[0], c_qk_d);
        double s1 = now_us();
        for (int i = 0; i < NL; ++i)
            s600_tae_bmm_pv_i8_2term_dev(ctx, M, 1, a_pv_d, bpv_d[0], c_pv_d);
        double s2 = now_us();
        for (int i = 0; i < NL; ++i) {
            s600_tae_bmm_qk_i8_2term_dev(ctx, M, 1, a_qk_d, bqk_d[0], c_qk_d);
            s600_tae_bmm_pv_i8_2term_dev(ctx, M, 1, a_pv_d, bpv_d[0], c_pv_d);
        }
        double s3 = now_us();
        printf("  kernel-switch probe (us/layer): QK-only %.0f, PV-only %.0f, alternating %.0f (sum-of-only %.0f)\n",
               (s1 - s0) / NL, (s2 - s1) / NL, (s3 - s2) / NL, (s1 - s0 + s2 - s1) / NL);
    }
    double t_host = (t_q + t_cq + t_pp + t_cp) / 1000.0, t_dev = (t_qk + t_pv) / 1000.0;
    printf("\n=== 28-layer decode chain (L=%d, nblk=%d, M=16 kernel, 1 valid row) ===\n", L, nblk);
    printf("  baseline chain   : %.2f ms/step  (%.0f us/layer)\n", t_base, t_base * 1000.0 / NL);
    printf("  new chain (dev)  : %.2f ms/step  (QK %.0f + PV %.0f us/layer)\n", t_dev, t_qk / NL, t_pv / NL);
    printf("  new chain host   : %.2f ms/step  (Q read+quant %.0f, combineQ %.0f, probs q+pack %.0f, combineP %.0f us/layer)\n",
           t_host, t_q / NL, t_cq / NL, t_pp / NL, t_cp / NL);
    printf("  new chain total  : %.2f ms/step  (save %.2f ms vs baseline)\n", t_dev + t_host, t_base - (t_dev + t_host));
    printf("  KV prequant write: %.3f ms/step for 1 new token x 28 layers (of which clean %.3f ms; host quant %.0f us/layer)\n",
           t_kvwrite, t_kvflush, (tw1 - tw0) / 1000.0 / NL * 1000.0 / 1.0 * NL / NL / 1000.0 * 1000.0);
    printf("  NET step saving  : %.2f ms (baseline - new - kvwrite)\n", t_base - (t_dev + t_host) - t_kvwrite);
    return 0;
}

int main(int argc, char **argv)
{
    int Ls[8], nL = 0;
    if (argc > 1 && strcmp(argv[1], "chain") != 0) { for (int i = 1; i < argc && nL < 8; ++i) Ls[nL++] = atoi(argv[i]); }
    else { Ls[nL++] = 8; Ls[nL++] = 16; Ls[nL++] = 24; Ls[nL++] = 32; Ls[nL++] = 64; Ls[nL++] = 128; Ls[nL++] = 256; }
    s600_ctx *ctx = s600_open();
    if (!ctx) { printf("s600_open failed\n"); return 2; }
    if (argc > 1 && strcmp(argv[1], "chain") == 0) {
        int rc = run_chain(ctx, argc > 2 ? atoi(argv[2]) : 24);
        s600_close(ctx);
        return rc;
    }
    for (int i = 0; i < 2; ++i) {
        const s600_tae_bmm_i8_shape_t *x = &s600__tae_bmm_i8_shapes[i];
        printf("libshape[%d] %dterm kind=%d M=%d A=%u B=%u C=%u | Ablk=%u Bblk=%u Cblk=%u\n",
               i, x->terms, x->kind, x->M, x->A_bytes, x->B_bytes, x->C_bytes,
               x->A_block_stride, x->B_block_stride, x->C_block_stride);
    }
    printf("=== attn kv-prequant microbenchmark (M=1 decode, H=16, G=8, D=128) ===\n");
    printf("%-5s | %-21s | %-21s | %-24s | %-24s\n", "L",
           "base QK(us)", "base PV(us)", "new QK dev(us)", "new PV dev(us)");
    for (int li = 0; li < nL; ++li) {
        const int L = Ls[li];
        const int H = 16, G = 8, D = 128, M = 16;  /* kernels are M=16; decode uses row 0 */
        const int nblk = (L + 63) / 64;
        int Lpad = 256; while (Lpad < L) Lpad <<= 1;
        unsigned seed = 1234u + (unsigned)L;
        float *qf = malloc(sizeof(float) * H * D);
        float *kf = malloc(sizeof(float) * G * L * D);
        float *vf = malloc(sizeof(float) * G * L * D);
        for (int i = 0; i < H * D; ++i) qf[i] = fgauss(&seed) * 0.5f;
        for (int i = 0; i < G * L * D; ++i) {
            kf[i] = fgauss(&seed) * 0.5f;
            vf[i] = fgauss(&seed) * 0.5f + 0.5f;
        }
        /* f16 device inputs (token-major) */
        uint16_t *qh = malloc(2 * H * D);
        uint16_t *kh = malloc(2 * (size_t)L * G * D);
        uint16_t *vh = malloc(2 * (size_t)L * G * D);
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) qh[h * D + d] = f2h(qf[h * D + d]);
        for (int n = 0; n < L; ++n)
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < D; ++d) {
                    kh[((size_t)n * G + g) * D + d] = f2h(kf[((size_t)g * L + n) * D + d]);
                    vh[((size_t)n * G + g) * D + d] = f2h(vf[((size_t)g * L + n) * D + d]);
                }
        const size_t kvbytes = 2 * (size_t)L * G * D;
        void *q_d = (void *)(uintptr_t)hb_bpu_mem_alloc(2 * H * D, BPU_CACHEABLE);
        void *k_d = (void *)(uintptr_t)hb_bpu_mem_alloc(kvbytes, BPU_CACHEABLE);
        void *v_d = (void *)(uintptr_t)hb_bpu_mem_alloc(kvbytes, BPU_CACHEABLE);
        memcpy(q_d, qh, 2 * H * D);
        memcpy(k_d, kh, kvbytes);
        memcpy(v_d, vh, kvbytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)q_d, 2 * H * D, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)k_d, kvbytes, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)v_d, kvbytes, BPU_MEM_CLEAN);
        const float scale = 1.0f / sqrtf((float)D);
        float *scores_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * Lpad * 4, BPU_CACHEABLE);
        float *probs_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * Lpad * 4, BPU_CACHEABLE);
        uint16_t *out_d = (uint16_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)H * D * 2, BPU_CACHEABLE);
        memset(scores_d, 0, (size_t)H * Lpad * 4);
        memset(probs_d, 0, (size_t)H * Lpad * 4);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scores_d, (uint64_t)H * Lpad * 4, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)probs_d, (uint64_t)H * Lpad * 4, BPU_MEM_CLEAN);

        /* ---------- baseline: current f16 tm_dev path ---------- */
        double bqk = 0, bpv = 0;
        for (int it = 0; it < 3 + ITERS; ++it) {
            double t0 = now_us();
            if (s600_tae_bmm_f16_qk_tm_dev(ctx, L, Lpad, (const uint16_t *)q_d, (const uint16_t *)k_d, 8, scale, scores_d) != 0) {
                printf("base QK failed\n"); return 1;
            }
            double t1 = now_us();
            if (it >= 3) bqk += t1 - t0;
        }
        /* host probs from baseline scores (row softmax over n<L) */
        float *scores_b = malloc(sizeof(float) * H * Lpad);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scores_d, (uint64_t)H * Lpad * 4, BPU_MEM_INVALIDATE);
        memcpy(scores_b, scores_d, sizeof(float) * H * Lpad);
        float *probs_h = calloc((size_t)H * Lpad, 4);
        for (int h = 0; h < H; ++h) {
            const float *s = scores_b + (size_t)h * Lpad;
            float mx = -1e30f;
            for (int n = 0; n < L; ++n) if (s[n] > mx) mx = s[n];
            double sum = 0;
            for (int n = 0; n < L; ++n) { float e = expf(s[n] - mx); probs_h[(size_t)h * Lpad + n] = e; sum += e; }
            for (int n = 0; n < L; ++n) probs_h[(size_t)h * Lpad + n] = (float)(probs_h[(size_t)h * Lpad + n] / sum);
        }
        memcpy(probs_d, probs_h, sizeof(float) * H * Lpad);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)probs_d, (uint64_t)H * Lpad * 4, BPU_MEM_CLEAN);
        for (int it = 0; it < 3 + ITERS; ++it) {
            double t0 = now_us();
            if (s600_tae_bmm_f16_pv_tm_dev(ctx, L, Lpad, probs_d, (const uint16_t *)v_d, 8, out_d) != 0) {
                printf("base PV failed\n"); return 1;
            }
            double t1 = now_us();
            if (it >= 3) bpv += t1 - t0;
        }
        bqk /= ITERS; bpv /= ITERS;
        uint16_t *out_b = malloc(2 * H * D);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)out_d, (uint64_t)H * D * 2, BPU_MEM_INVALIDATE);
        memcpy(out_b, out_d, 2 * H * D);

        /* ---------- new path: pre-quantized KV ---------- */
        /* fixed per-tensor scales from f16-rounded data (contract: amax/32512) */
        float aq = 0, ak = 0, av = 0;
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) { float x = h2f(qh[h * D + d]); if (fabsf(x) > aq) aq = fabsf(x); }
        for (size_t i = 0; i < kvbytes / 2; ++i) {
            float xk = h2f(kh[i]), xv = h2f(vh[i]);
            if (fabsf(xk) > ak) ak = fabsf(xk);
            if (fabsf(xv) > av) av = fabsf(xv);
        }
        float sQ = aq / 32512.0f, sK = ak / 32512.0f, sV = av / 32512.0f;
        if (sQ == 0) sQ = 1; if (sK == 0) sK = 1; if (sV == 0) sV = 1;
        const size_t bblk = (size_t)2 * G * D * 64;          /* bytes per block, per B array */
        int8_t *bqk_h = calloc((size_t)nblk * bblk, 1);
        int8_t *bpv_h = calloc((size_t)nblk * bblk, 1);
        /* --- KV pre-quantization at write time: per new token, O(1) --- */
        double tw0 = now_us();
        for (int n = 0; n < L; ++n) {
            int blk = n / 64, nn = n % 64;
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < D; ++d) {
                    int hi, lo;
                    q2(h2f(kh[((size_t)n * G + g) * D + d]), sK, &hi, &lo);
                    bqk_h[((size_t)blk * 2 + 0) * G * D * 64 + ((size_t)g * D + d) * 64 + nn] = (int8_t)hi;
                    bqk_h[((size_t)blk * 2 + 1) * G * D * 64 + ((size_t)g * D + d) * 64 + nn] = (int8_t)lo;
                    q2(h2f(vh[((size_t)n * G + g) * D + d]), sV, &hi, &lo);
                    bpv_h[((size_t)blk * 2 + 0) * G * 64 * D + ((size_t)g * 64 + nn) * D + d] = (int8_t)hi;
                    bpv_h[((size_t)blk * 2 + 1) * G * 64 * D + ((size_t)g * 64 + nn) * D + d] = (int8_t)lo;
                }
        }
        double t_kvwrite = (now_us() - tw0);          /* host time for L tokens */
        int8_t *b_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * bblk, BPU_CACHEABLE);
        int8_t *b_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * bblk, BPU_CACHEABLE);
        memcpy(b_qk_d, bqk_h, (size_t)nblk * bblk);
        memcpy(b_pv_d, bpv_h, (size_t)nblk * bblk);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b_qk_d, (uint64_t)nblk * bblk, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b_pv_d, (uint64_t)nblk * bblk, BPU_MEM_CLEAN);

        /* --- per step: quantize Q [16,1,128] -> a_qk [2][16][1][128] (head order p) --- */
        const uint8_t *qperm = s600__tae_bmm_i8_qk_perm;
        int8_t *aq_h = calloc((size_t)2 * H * M * D, 1);
        int8_t *a_qk_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)2 * H * M * D, BPU_CACHEABLE);
        double tq0 = now_us();
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)q_d, 2 * H * D, BPU_MEM_INVALIDATE);
        memcpy(qh, q_d, 2 * H * D);
        for (int h = 0; h < H; ++h) {
            int slot = qperm[h];
            for (int d = 0; d < D; ++d) {
                int hi, lo;
                q2(h2f(qh[h * D + d]), sQ, &hi, &lo);
                aq_h[((size_t)slot * M) * D + d] = (int8_t)hi;
                aq_h[((size_t)(H + slot) * M) * D + d] = (int8_t)lo;
            }
        }
        memcpy(a_qk_d, aq_h, (size_t)2 * H * M * D);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_qk_d, (uint64_t)2 * H * M * D, BPU_MEM_CLEAN);
        double t_q = now_us() - tq0;
        float *c_qk_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * 48 * M * 64 * 4, BPU_CACHEABLE);
        memset(c_qk_d, 0, (size_t)nblk * 48 * M * 64 * 4);
        double nqk = 0;
        for (int it = 0; it < 3 + ITERS; ++it) {
            double t0 = now_us();
            /* NOTE: board lib's nblk>1 wrapper mis-flushes A/C for this
             * kernel; call nblk=1 per block (same kernels, explicit loop). */
            for (int blk = 0; blk < nblk; ++blk)
                if (s600_tae_bmm_qk_i8_2term_dev(ctx, M, 1, a_qk_d,
                        b_qk_d + (size_t)blk * 131072, c_qk_d + (size_t)blk * 48 * M * 64) != 0) {
                    printf("new QK failed blk=%d\n", blk); return 1;
                }
            double t1 = now_us();
            if (it >= 3) nqk += t1 - t0;
        }
        nqk /= ITERS;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_qk_d, (uint64_t)nblk * 48 * M * 64 * 4, BPU_MEM_INVALIDATE);
        /* combine QK (host) */
        float *scores_n = calloc((size_t)H * Lpad, 4);
        double tc0 = now_us();
        for (int h = 0; h < H; ++h) {
            int s0 = s600__tae_bmm_i8_qk2_cmap[h][0];
            int s1 = s600__tae_bmm_i8_qk2_cmap[h][1];
            int s2 = s600__tae_bmm_i8_qk2_cmap[h][2];
            for (int n = 0; n < L; ++n) {
                int blk = n / 64, nn = n % 64;
                const float *cb = c_qk_d + (size_t)blk * 48 * M * 64;
                double o0 = cb[(size_t)s0 * M * 64 + nn];
                double o1 = cb[(size_t)s1 * M * 64 + nn];
                double o2 = cb[(size_t)s2 * M * 64 + nn];
                scores_n[(size_t)h * Lpad + n] =
                    (float)((65536.0 * o0 + 256.0 * (o1 + o2)) * (sQ * sK * scale));
            }
        }
        double t_combq = now_us() - tc0;

        /* --- probs 2-term + a_pv pack (from baseline probs; O(16*L)) --- */
        const size_t ablks = (size_t)48 * M * 64;        /* per block */
        int8_t *apv = calloc((size_t)nblk * ablks, 1);
        float pscale[H];
        double tp0 = now_us();
        for (int h = 0; h < H; ++h) {
            float pmax = 0;
            for (int n = 0; n < L; ++n) { float p = probs_h[(size_t)h * Lpad + n]; if (p > pmax) pmax = p; }
            float srow = pmax > 0 ? pmax / 32512.0f : 1.0f;
            pscale[h] = srow;
            for (int n = 0; n < L; ++n) {
                int hi, lo;
                q2(probs_h[(size_t)h * Lpad + n], srow, &hi, &lo);
                int blk = n / 64, nn = n % 64;
                apv[(size_t)blk * ablks + (size_t)(3 * h + 0) * M * 64 + nn] = (int8_t)hi;
                apv[(size_t)blk * ablks + (size_t)(3 * h + 1) * M * 64 + nn] = (int8_t)hi;
                apv[(size_t)blk * ablks + (size_t)(3 * h + 2) * M * 64 + nn] = (int8_t)lo;
            }
        }
        double t_pp = now_us() - tp0;
        int8_t *a_pv_d = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * ablks, BPU_CACHEABLE);
        memcpy(a_pv_d, apv, (size_t)nblk * ablks);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_pv_d, (uint64_t)nblk * ablks, BPU_MEM_CLEAN);
        float *c_pv_d = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)nblk * 48 * M * 128 * 4, BPU_CACHEABLE);
        memset(c_pv_d, 0, (size_t)nblk * 48 * M * 128 * 4);
        double npv = 0;
        for (int it = 0; it < 3 + ITERS; ++it) {
            double t0 = now_us();
            for (int blk = 0; blk < nblk; ++blk)
                if (s600_tae_bmm_pv_i8_2term_dev(ctx, M, 1, a_pv_d + (size_t)blk * ablks,
                        b_pv_d + (size_t)blk * 131072, c_pv_d + (size_t)blk * 48 * M * 128) != 0) {
                    printf("new PV failed blk=%d\n", blk); return 1;
                }
            double t1 = now_us();
            if (it >= 3) npv += t1 - t0;
        }
        npv /= ITERS;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c_pv_d, (uint64_t)nblk * 48 * M * 128 * 4, BPU_MEM_INVALIDATE);
        float *out_n = calloc((size_t)H * D, 4);
        double tcp0 = now_us();
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int blk = 0; blk < nblk; ++blk) {
                    const float *cp = c_pv_d + (size_t)blk * 48 * M * 128;
                    acc += 65536.0 * cp[(size_t)(3 * h + 0) * M * 128 + d] +
                           256.0 * (cp[(size_t)(3 * h + 1) * M * 128 + d] +
                                    cp[(size_t)(3 * h + 2) * M * 128 + d]);
                }
                out_n[(size_t)h * D + d] = (float)(acc * pscale[h] * sV);
            }
        double t_combp = now_us() - tcp0;

        /* ---------- accuracy: new vs baseline vs f32 reference ---------- */
        double qn = 0, qd = 0, qmax = 0, qn_b = 0;
        for (int h = 0; h < H; ++h) {
            int g = h / 2;
            for (int n = 0; n < L; ++n) {
                double ref = 0;
                for (int d = 0; d < D; ++d)
                    ref += (double)h2f(qh[h * D + d]) * (double)h2f(kh[((size_t)n * G + g) * D + d]);
                ref *= scale;
                double got = scores_n[(size_t)h * Lpad + n];
                double bas = scores_b[(size_t)h * Lpad + n];
                qn += (got - ref) * (got - ref); qn_b += (bas - ref) * (bas - ref); qd += ref * ref;
                if (fabs(got - ref) > qmax) qmax = fabs(got - ref);
            }
        }
        double pn = 0, pd = 0, pmax = 0, pnb = 0;
        for (int h = 0; h < H; ++h) {
            int g = h / 2;
            for (int d = 0; d < D; ++d) {
                double ref = 0;
                for (int n = 0; n < L; ++n) ref += (double)probs_h[(size_t)h * Lpad + n] * h2f(vh[((size_t)n * G + g) * D + d]);
                double got = out_n[(size_t)h * D + d];
                double bas = h2f(out_b[h * D + d]);
                pn += (got - ref) * (got - ref); pnb += (bas - ref) * (bas - ref); pd += ref * ref;
                if (fabs(got - ref) > pmax) pmax = fabs(got - ref);
            }
        }
        printf("L=%-4d | base QK %8.1f  base PV %8.1f  | new QK %8.1f  new PV %8.1f\n",
               L, bqk, bpv, nqk, npv);
        printf("  QK relL2: base=%.2e new=%.2e | PV relL2: base=%.2e new=%.2e\n",
               sqrt(qn_b / (qd + 1e-30)), sqrt(qn / (qd + 1e-30)),
               sqrt(pnb / (pd + 1e-30)), sqrt(pn / (pd + 1e-30)));
        double new_tot = nqk + npv + t_q + t_pp + t_combq + t_combp;
        printf("  prequant write=%.1fus for L=%d (%.2fus/token; per-step 28L = %.0fus) | host/layer: Qread+q=%.1f probs_q+pack=%.1f combQ=%.1f combP=%.1f\n",
               t_kvwrite, L, t_kvwrite / L, t_kvwrite / L * 28.0, t_q, t_pp, t_combq, t_combp);
        printf("  LAYER: base(QK+PV)=%.1fus | new dev=%.1fus + host=%.1fus => new total=%.1fus | save=%.1fus/layer (%.1fms/step28, net %.1fms after kvwrite)\n",
               bqk + bpv, nqk + npv, new_tot - nqk - npv, new_tot,
               (bqk + bpv) - new_tot,
               ((bqk + bpv) - new_tot) * 28.0 / 1000.0,
               ((bqk + bpv) - new_tot) * 28.0 / 1000.0 - (t_kvwrite / L) * 28.0 / 1000.0);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)q_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)k_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)v_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)scores_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)probs_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)out_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b_qk_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b_pv_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)a_qk_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c_qk_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)a_pv_d);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c_pv_d);
        free(qf); free(kf); free(vf); free(qh); free(kh); free(vh);
        free(scores_b); free(probs_h); free(out_b); free(bqk_h); free(bpv_h);
        free(aq_h); free(scores_n); free(apv); free(out_n);
    }
    s600_close(ctx);
    printf("DONE\n");
    return 0;
}
