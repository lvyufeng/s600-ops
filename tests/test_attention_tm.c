/*
 * tests/test_attention_tm.c -- end-to-end token-major prefill/decode
 * attention chain:
 *
 *   prefill (T=16):
 *     TAE s600_tae_bmm_qk_gqa_tm_pad  (q/k device f16, scores device f32)
 *       -> s600_own_softmax_run       (device scores -> device probs, 16 heads)
 *       -> TAE s600_tae_bmm_pv_gqa_tm_pad (device probs, v device f16, out
 *                                           device f32 token-major)
 *
 *   decode (T=1):
 *     TAE s600_tae_bmm_f16_qk_tm (host scores [16,L])
 *       -> own softmax per head (host padded [1,2048] -> [1,2048])
 *       -> TAE s600_tae_bmm_f16_pv_f32_tm (host probs -> host out [16,128])
 *
 * Compares against a CPU f64 reference and records per-stage time and
 * host-visible byte traffic.
 */
#include "s600ops.h"
#include "s600tae.h"
#include "s600own_softmax.h"
#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
static uint32_t g_seed = 0x13579bdfu;
static double urand(void)
{
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 17;
    g_seed ^= g_seed << 5;
    return ((double)(g_seed & 0xFFFFFFu) / 16777216.0) * 2.0 - 1.0;
}
static uint16_t f32_to_f16(float f)
{
    uint32_t u, sign, man, m, rem;
    int e;
    memcpy(&u, &f, 4);
    sign = (u >> 16) & 0x8000u;
    e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    man = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    m = man >> 13;
    rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) {
            m = 0;
            e++;
            if (e >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}
static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            exp = 127 - 14;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3FFu;
            u = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    {
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
}

static int prefill_case(s600_ctx *ctx, int M, int L)
{
    const int H = 16, G = 8, D = 128;
    int Lpad = s600_own_softmax_lpad(M, L);
    int past = L - M;
    size_t qn = (size_t)M * H * D, kn = (size_t)L * G * D;
    uint16_t *q16 = malloc(qn * 2), *k16 = malloc(kn * 2), *v16 = malloc(kn * 2);
    float *qf = malloc(qn * 4), *kf = malloc(kn * 4), *vf = malloc(kn * 4);
    double *ref = calloc((size_t)M * H * D, sizeof(double));
    float *out = calloc((size_t)M * H * D, 4);
    float *scores_h = NULL;
    void *qdev = (void *)(uintptr_t)hb_bpu_mem_alloc(qn * 2, BPU_CACHEABLE);
    void *kdev = (void *)(uintptr_t)hb_bpu_mem_alloc(kn * 2, BPU_CACHEABLE);
    void *vdev = (void *)(uintptr_t)hb_bpu_mem_alloc(kn * 2, BPU_CACHEABLE);
    size_t sb = (size_t)H * (size_t)M * (size_t)Lpad * 4;
    void *sdev = (void *)(uintptr_t)hb_bpu_mem_alloc(sb, BPU_CACHEABLE);
    void *pdev = (void *)(uintptr_t)hb_bpu_mem_alloc(sb, BPU_CACHEABLE);
    void *odev = (void *)(uintptr_t)hb_bpu_mem_alloc((size_t)M * H * D * 4,
                                                    BPU_CACHEABLE);
    size_t sbs = s600_own_softmax_heads_slice_bufsize(M, 16, L);
    void *param = malloc(sbs);
    double us_qk, us_sm = 0.0, us_pv, us_sm_total;
    int fails = 0, rc;
    const float scale = 0.08838834764831845f;

    for (size_t i = 0; i < qn; ++i) {
        q16[i] = f32_to_f16((float)(urand() * 1.5));
        qf[i] = f16_to_f32(q16[i]);
    }
    for (size_t i = 0; i < kn; ++i) {
        k16[i] = f32_to_f16((float)(urand() * 1.5));
        v16[i] = f32_to_f16((float)(urand() * 1.5));
        kf[i] = f16_to_f32(k16[i]);
        vf[i] = f16_to_f32(v16[i]);
    }
    if (!qdev || !kdev || !vdev || !sdev || !pdev || !odev || !param) {
        printf("FAIL alloc M=%d L=%d\n", M, L);
        return 1;
    }
    memcpy(qdev, q16, qn * 2);
    memcpy(kdev, k16, kn * 2);
    memcpy(vdev, v16, kn * 2);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)qdev, qn * 2, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)kdev, kn * 2, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)vdev, kn * 2, BPU_MEM_CLEAN);
    memset(sdev, 0, sb);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sdev, sb, BPU_MEM_CLEAN);
    memset(pdev, 0, sb);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)pdev, sb, BPU_MEM_CLEAN);

    /* one warmup of the whole chain (timing below is hot) */
    if (s600_tae_bmm_qk_gqa_tm_pad(ctx, M, L, Lpad, qdev, kdev, 1, 1, scale,
                                   (float *)sdev, 0) == 0) {
        s600_own_softmax_heads_run(ctx, sdev, pdev, param, M, H, L, past,
                                   NULL);
        s600_tae_bmm_pv_gqa_tm_pad(ctx, M, L, Lpad, (const float *)pdev, 0,
                                   vdev, 1, (float *)odev, NULL, 1);
    }
    /* ---------------- QK (device scores [16,M,Lpad]) ---------------- */
    double t0 = now_us();
    rc = s600_tae_bmm_qk_gqa_tm_pad(ctx, M, L, Lpad, qdev, kdev, 1, 1, scale,
                                    (float *)sdev, 0);
    us_qk = now_us() - t0;
    if (rc != 0) {
        printf("FAIL QK_pad M=%d L=%d rc=%d\n", M, L, rc);
        fails = 1;
    }
    /* ---------------- own softmax per head (device→device) ----------- */
    if (!fails) {
        double t1 = now_us();
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sdev, sb,
                               BPU_MEM_INVALIDATE);
        rc = s600_own_softmax_heads_run(ctx, sdev, pdev, param, M, H, L,
                                        past, &us_sm);
        if (rc != 0) fails = 1;
        us_sm_total = now_us() - t1;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)pdev, sb, BPU_MEM_CLEAN);
    } else {
        us_sm_total = 0.0;
    }
    /* ---------------- PV (device probs -> device out [M,16,128]) ----- */
    if (!fails) {
        double t2 = now_us();
        rc = s600_tae_bmm_pv_gqa_tm_pad(ctx, M, L, Lpad,
                                        (const float *)pdev, 0, vdev, 1,
                                        (float *)odev, NULL, 1);
        us_pv = now_us() - t2;
        if (rc != 0) {
            printf("FAIL PV_pad M=%d L=%d rc=%d\n", M, L, rc);
            fails = 1;
        } else {
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)odev,
                                   (size_t)M * H * D * 4, BPU_MEM_INVALIDATE);
            memcpy(out, odev, (size_t)M * H * D * 4);
        }
    } else {
        us_pv = 0.0;
    }

    /* ---------------- CPU f64 reference ------------------------------ */
    if (!fails) {
        double *scores = malloc((size_t)L * sizeof(double));
        for (int m = 0; m < M; ++m)
            for (int h = 0; h < H; ++h) {
                int g = h / 2;
                int allowed = past + m;
                double mx = -1e300, sum = 0.0;
                for (int n = 0; n < L; ++n) {
                    double s = 0.0;
                    for (int d = 0; d < D; ++d)
                        s += (double)qf[((size_t)m * H + h) * D + d] *
                             (double)kf[((size_t)n * G + g) * D + d];
                    s *= (double)scale;
                    scores[n] = s;
                    if (n <= allowed && s > mx) mx = s;
                }
                for (int n = 0; n < L; ++n) {
                    if (n <= allowed) {
                        scores[n] = exp(scores[n] - mx);
                        sum += scores[n];
                    } else
                        scores[n] = 0.0;
                }
                for (int d = 0; d < D; ++d) {
                    double o = 0.0;
                    for (int n = 0; n < L; ++n)
                        if (scores[n] > 0.0)
                            o += scores[n] *
                                 (double)vf[((size_t)n * G + g) * D + d];
                    ref[((size_t)m * H + h) * D + d] = o / sum;
                }
            }
        free(scores);
        {
            double num = 0.0, den = 0.0, mx = 0.0;
            for (size_t i = 0; i < (size_t)M * H * D; ++i) {
                double d = (double)out[i] - ref[i];
                if (fabs(d) > mx) mx = fabs(d);
                num += d * d;
                den += ref[i] * ref[i];
            }
            {
                double rel = sqrt(num / (den > 0 ? den : 1.0));
                printf("OK? prefill chain M=%d L=%3d Lpad=%4d relL2=%.3e "
                       "maxabs=%.3e QK=%.1fus SMwall=%.1fus task=%.1f PV=%.1fus "
                       "host_read=%.0fKB host_write=%.1fKB | %s\n",
                       M, L, Lpad, rel, mx, us_qk, us_sm_total, us_sm, us_pv,
                       (double)(qn + kn + kn) * 2 / 1024.0,
                       (double)sbs / 1024.0,
                       rel < 3e-2 ? "OK" : "FAIL");
                if (!(rel < 3e-2)) fails = 1;
            }
        }
    }
    free(q16); free(k16); free(v16); free(qf); free(kf); free(vf);
    free(ref); free(out); free(param); (void)scores_h;
    if (qdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)qdev);
    if (kdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)kdev);
    if (vdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vdev);
    if (sdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)sdev);
    if (pdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)pdev);
    if (odev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)odev);
    return fails;
}

static int decode_case(s600_ctx *ctx, int L)
{
    const int H = 16, G = 8, D = 128;
    int Lpad = s600_own_softmax_heads_lpad(1, H, L);
    size_t qn = (size_t)H * D, kn = (size_t)L * G * D;
    uint16_t *q16 = malloc(qn * 2), *k16 = malloc(kn * 2), *v16 = malloc(kn * 2);
    float *qf = malloc(qn * 4), *kf = malloc(kn * 4), *vf = malloc(kn * 4);
    float *scores = malloc((size_t)H * L * 4);
    float *probs = malloc((size_t)H * L * 4);
    float *out = malloc((size_t)H * D * 4);
    float *ps = calloc((size_t)Lpad, 4), *pp = calloc((size_t)Lpad, 4);
    double *ref = calloc((size_t)H * D, sizeof(double));
    void *kdev = (void *)(uintptr_t)hb_bpu_mem_alloc(kn * 2, BPU_CACHEABLE);
    void *vdev = (void *)(uintptr_t)hb_bpu_mem_alloc(kn * 2, BPU_CACHEABLE);
    size_t sbs = s600_own_softmax_heads_slice_bufsize(1, 16, L);
    void *param = malloc(sbs);
    double us_qk, us_sm = 0.0, us_pv;
    int fails = 0, rc;
    const float scale = 0.08838834764831845f;
    for (size_t i = 0; i < qn; ++i) {
        q16[i] = f32_to_f16((float)(urand() * 1.5));
        qf[i] = f16_to_f32(q16[i]);
    }
    for (size_t i = 0; i < kn; ++i) {
        k16[i] = f32_to_f16((float)(urand() * 1.5));
        v16[i] = f32_to_f16((float)(urand() * 1.5));
        kf[i] = f16_to_f32(k16[i]);
        vf[i] = f16_to_f32(v16[i]);
    }
    if (!kdev || !vdev || !param) return 1;
    memcpy(kdev, k16, kn * 2);
    memcpy(vdev, v16, kn * 2);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)kdev, kn * 2, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)vdev, kn * 2, BPU_MEM_CLEAN);
    /* warmup QK/PV once (softmax warmup is done by its own kernel cache) */
    memset(probs, 0, (size_t)H * L * 4);
    s600_tae_bmm_f16_qk_tm(ctx, L, q16, kdev, G, scale, scores);
    s600_tae_bmm_f16_pv_f32_tm(ctx, L, probs, vdev, G, out);
    double t0 = now_us();
    rc = s600_tae_bmm_f16_qk_tm(ctx, L, q16, kdev, G, scale, scores);
    us_qk = now_us() - t0;
    if (rc != 0) { printf("FAIL decode QK L=%d rc=%d\n", L, rc); fails = 1; }
    if (!fails) {
        double t1 = now_us();
        float *sall = calloc((size_t)H * Lpad, 4);
        float *pall = calloc((size_t)H * Lpad, 4);
        for (int h = 0; h < H; ++h)
            memcpy(sall + (size_t)h * Lpad, scores + (size_t)h * L,
                   (size_t)L * 4);
        rc = s600_own_softmax_heads_run(ctx, sall, pall, param, 1, H, L,
                                        L - 1, &us_sm);
        if (rc == 0) {
            for (int h = 0; h < H; ++h)
                memcpy(probs + (size_t)h * L, pall + (size_t)h * Lpad,
                       (size_t)L * 4);
        } else fails = 1;
        free(sall); free(pall);
        us_sm = now_us() - t1;
    }
    if (!fails) {
        double t2 = now_us();
        rc = s600_tae_bmm_f16_pv_f32_tm(ctx, L, probs, vdev, G, out);
        us_pv = now_us() - t2;
        if (rc != 0) { printf("FAIL decode PV L=%d rc=%d\n", L, rc); fails = 1; }
    } else us_pv = 0.0;
    if (!fails) {
        for (int h = 0; h < H; ++h) {
            int g = h / 2;
            double *s = malloc((size_t)L * sizeof(double));
            double mx = -1e300, sum = 0.0;
            for (int n = 0; n < L; ++n) {
                double v = 0.0;
                for (int d = 0; d < D; ++d)
                    v += (double)qf[h * D + d] *
                         (double)kf[((size_t)n * G + g) * D + d];
                s[n] = v * (double)scale;
                if (s[n] > mx) mx = s[n];
            }
            for (int n = 0; n < L; ++n) {
                s[n] = exp(s[n] - mx);
                sum += s[n];
            }
            for (int d = 0; d < D; ++d) {
                double o = 0.0;
                for (int n = 0; n < L; ++n)
                    o += s[n] / sum * (double)vf[((size_t)n * G + g) * D + d];
                ref[h * D + d] = o;
            }
            free(s);
        }
        {
            double num = 0.0, den = 0.0, mx = 0.0;
            for (int i = 0; i < H * D; ++i) {
                double d = (double)out[i] - ref[i];
                if (fabs(d) > mx) mx = fabs(d);
                num += d * d; den += ref[i] * ref[i];
            }
            {
                double rel = sqrt(num / (den > 0 ? den : 1.0));
                printf("OK? decode chain T=1 L=%4d Lpad=%4d relL2=%.3e "
                       "maxabs=%.3e QK=%.1fus SMwall=%.1fus task=%.1f PV=%.1fus "
                       "host_read=%.0fKB host_write=%.1fKB | %s\n",
                       L, Lpad, rel, mx, us_qk, us_sm, us_sm, us_pv,
                       (double)(qn + kn + kn) * 2 / 1024.0,
                       (double)(H * L * 4 + H * Lpad * 4 * 2) / 1024.0,
                       rel < 3e-2 ? "OK" : "FAIL");
                if (!(rel < 3e-2)) fails = 1;
            }
        }
    }
    free(q16); free(k16); free(v16); free(qf); free(kf); free(vf);
    free(scores); free(probs); free(out); free(ps); free(pp); free(ref);
    free(param);
    if (kdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)kdev);
    if (vdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vdev);
    return fails;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    int fails = 0;
    if (!ctx) return 1;
    fails += prefill_case(ctx, 16, 16);
    fails += prefill_case(ctx, 16, 128);
    fails += prefill_case(ctx, 16, 256);
    fails += prefill_case(ctx, 16, 512);
    fails += decode_case(ctx, 16);
    fails += decode_case(ctx, 256);
    fails += decode_case(ctx, 2048);
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    s600_close(ctx);
    return fails ? 1 : 0;
}
