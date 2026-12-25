/* tests/test_tae_bmm_long.c -- long-context TAE bmm + prepared/async plan.
 *
 * Exercises the chunked decode QK^T (M=1,K=128,N=kv_len) and PV
 * (M=1,K=kv_len,N=128) paths that reuse the captured prefill kernels, plus
 * the prepared/async plan API.  Both the generic 16-head packing and the
 * GQA-paired 2-heads-per-slot packing are checked against a CPU double
 * reference.  No new kernels are used.
 *
 * Build: make bin/tests/test_tae_bmm_long
 */
#include "s600ops.h"
#include "s600tae.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static uint64_t g_seed = 0x9e3779b97f4a7c15ull;
static double urand(void)
{
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return (double)(g_seed >> 11) / (double)(1ull << 53);
}

static double rel_l2(const float *a, const float *b, size_t n)
{
    double e = 0.0, s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        e += d * d;
        s += (double)b[i] * (double)b[i];
    }
    return sqrt(e / (s + 1e-300));
}

static float h2f(uint16_t h)
{
    _Float16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
}

static uint16_t f2h(float x)
{
    _Float16 v = (_Float16)x;
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

static int test_qk(s600_ctx *ctx, int L, int gqa, float *out)
{
    size_t an = 16u * 128u, bn = 16u * 128u * (size_t)L;
    float *a = (float *)malloc(an * sizeof(float));
    float *b = (float *)malloc(bn * sizeof(float));
    float *ref = (float *)malloc(16u * (size_t)L * sizeof(float));
    float *c = (float *)malloc(16u * (size_t)L * sizeof(float));
    if (!a || !b || !ref || !c) {
        free(a); free(b); free(ref); free(c);
        return -1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
    for (size_t i = 0; i < bn; ++i)
        b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
    if (gqa) {
        size_t blk = 128u * (size_t)L;
        for (int g = 0; g < 8; ++g)
            memcpy(b + (size_t)(2 * g + 1) * blk,
                   b + (size_t)(2 * g) * blk, blk * sizeof(float));
    }
    for (int h = 0; h < 16; ++h)
        for (int n = 0; n < L; ++n) {
            double s = 0.0;
            for (int k = 0; k < 128; ++k)
                s += (double)a[h * 128 + k] *
                     (double)b[((size_t)h * 128 + k) * (size_t)L + n];
            ref[(size_t)h * (size_t)L + n] = (float)s;
        }
    /* warmup + correctness */
    int rc = 0;
    for (int it = 0; it < 2; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, 128, L, a, b, c);
    double t0 = now_ms();
    int iters = L <= 128 ? 20 : 5;
    for (int it = 0; it < iters; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, 128, L, a, b, c);
    double ms = (now_ms() - t0) / iters;
    double rel = rel_l2(c, ref, 16u * (size_t)L);
    printf("  QK L=%4d %s relL2=%.3e wall=%.3f ms rc=%d\n", L,
           gqa ? "gqa " : "gen ", rel, ms, rc);
    if (out)
        memcpy(out, c, 16u * (size_t)L * sizeof(float));
    free(a); free(b); free(ref); free(c);
    return (rc == 0 && rel < 5e-4) ? 0 : 1;
}

static int test_pv(s600_ctx *ctx, int L, int gqa, float *out)
{
    size_t an = 16u * (size_t)L, bn = 16u * (size_t)L * 128u;
    float *a = (float *)malloc(an * sizeof(float));
    float *b = (float *)malloc(bn * sizeof(float));
    float *ref = (float *)malloc(16u * 128u * sizeof(float));
    float *c = (float *)malloc(16u * 128u * sizeof(float));
    if (!a || !b || !ref || !c) {
        free(a); free(b); free(ref); free(c);
        return -1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = (float)(urand() * 0.1);
    for (size_t i = 0; i < bn; ++i)
        b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
    if (gqa) {
        size_t blk = (size_t)L * 128u;
        for (int g = 0; g < 8; ++g)
            memcpy(b + (size_t)(2 * g + 1) * blk,
                   b + (size_t)(2 * g) * blk, blk * sizeof(float));
    }
    for (int h = 0; h < 16; ++h)
        for (int d = 0; d < 128; ++d) {
            double s = 0.0;
            for (int k = 0; k < L; ++k)
                s += (double)a[(size_t)h * (size_t)L + k] *
                     (double)b[((size_t)h * (size_t)L + k) * 128 + d];
            ref[h * 128 + d] = (float)s;
        }
    int rc = 0;
    for (int it = 0; it < 2; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, L, 128, a, b, c);
    double t0 = now_ms();
    int iters = L <= 128 ? 20 : 5;
    for (int it = 0; it < iters; ++it)
        rc |= s600_tae_bmm_f32(ctx, 16, 1, L, 128, a, b, c);
    double ms = (now_ms() - t0) / iters;
    double rel = rel_l2(c, ref, 16u * 128u);
    printf("  PV L=%4d %s relL2=%.3e wall=%.3f ms rc=%d\n", L,
           gqa ? "gqa " : "gen ", rel, ms, rc);
    if (out)
        memcpy(out, c, 16u * 128u * sizeof(float));
    free(a); free(b); free(ref); free(c);
    return (rc == 0 && rel < 5e-4) ? 0 : 1;
}

/* Flag-0 (non-cacheable BPU device memory) operands, as used by torchfl:
 * L=19 must take the generic single-launch path (pair scan on flag-0 memory
 * costs more than GQA can save when both paths are 1 launch); L=128 keeps
 * the GQA 128-key single-launch path.  Also checks plan submit/finish on the
 * same flag-0 buffers. */
static void *alloc_f0(size_t bytes)
{
    bpu_addr_t a = hb_bpu_mem_alloc((uint64_t)bytes, 0);
    return (void *)(uintptr_t)a;
}

static int test_flag0_gqa(s600_ctx *ctx, s600_stream *stream)
{
    struct { int K, N; const char *name; } cases[] = {
        { 128, 19, "qk19" }, { 19, 128, "pv19" },
        { 128, 128, "qk128" }, { 128, 128, "pv128" },
    };
    int ci, rc = 0;
    for (ci = 0; ci < 4; ++ci) {
        int K = cases[ci].K, N = cases[ci].N, M = 1;
        size_t an = 16u * K, bn = 16u * (size_t)K * N, cn = 16u * N;
        float *a = calloc(an, 4), *b = calloc(bn, 4);
        float *ref = calloc(cn, 4), *got = calloc(cn, 4), *pl = calloc(cn, 4);
        void *ad = alloc_f0(an * 4), *bd = alloc_f0(bn * 4), *cd = alloc_f0(cn * 4);
        for (size_t i = 0; i < an; ++i)
            a[i] = (float)((urand() * 2 - 1) * 0.5);
        for (size_t i = 0; i < bn; ++i)
            b[i] = (float)((urand() * 2 - 1) * 0.3);
        size_t blk = (size_t)K * N;
        for (int g = 0; g < 8; ++g)
            memcpy(b + (size_t)(2 * g + 1) * blk, b + (size_t)(2 * g) * blk,
                   blk * 4);
        memcpy(ad, a, an * 4);
        memcpy(bd, b, bn * 4);
        rc |= s600_tae_bmm_f32(ctx, 16, M, K, N, a, b, ref);
        int rc1 = s600_tae_bmm_f32(ctx, 16, M, K, N, ad, bd, cd);
        memcpy(got, cd, cn * 4);
        double r1 = rel_l2(got, ref, cn);
        s600_tae_bmm_plan_t *p = NULL;
        rc |= s600_tae_bmm_plan_create(16, M, K, N, &p);
        if (p) {
            for (int it = 0; it < 3; ++it) {
                rc |= s600_tae_bmm_plan_submit(p, ctx, stream, ad, bd);
                rc |= s600_tae_bmm_plan_finish(p, pl);
            }
            double r2 = rel_l2(pl, ref, cn);
            int iters = (K == 128 && N == 19) || (K == 19 && N == 128) ? 100 : 20;
            double t0 = now_ms();
            for (int it = 0; it < iters; ++it)
                rc |= s600_tae_bmm_f32(ctx, 16, M, K, N, ad, bd, cd);
            double tdir = (now_ms() - t0) / iters;
            t0 = now_ms();
            for (int it = 0; it < iters; ++it) {
                rc |= s600_tae_bmm_plan_submit(p, ctx, stream, ad, bd);
                rc |= s600_tae_bmm_plan_finish(p, pl);
            }
            double tplan = (now_ms() - t0) / iters;
            printf("  flag0 %-5s direct=%.3f ms plan=%.3f ms rel=%.3e/%.3e\n",
                   cases[ci].name, tdir, tplan, r1, r2);
            if (r1 > 1e-4 || r2 > 1e-4)
                rc = 1;
            s600_tae_bmm_plan_destroy(p);
        }
        if (rc1 != 0)
            rc = 1;
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ad);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bd);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)cd);
        free(a); free(b); free(ref); free(got); free(pl);
    }
    return rc;
}

/* f16 + head-major KV cache path (torchfl layout): 16-head cache
 * [16][max_seq][128] f16; nkv=8 addresses the even heads with
 * head_stride = 2*max_seq*128, nkv=16 with max_seq*128.  QK/PV run on
 * flag-0 buffers and are checked against a CPU double reference. */
static int test_f16_headmajor(s600_ctx *ctx, s600_stream *stream)
{
    int max_seq = 256;
    size_t stride16 = (size_t)max_seq * 128;
    size_t kvn = 16u * stride16;
    uint16_t *kh = (uint16_t *)malloc(kvn * 2);
    uint16_t *vh = (uint16_t *)malloc(kvn * 2);
    uint16_t *qh = (uint16_t *)malloc(16u * 128u * 2);
    if (!kh || !vh || !qh) {
        free(kh); free(vh); free(qh);
        return -1;
    }
    for (size_t i = 0; i < 16u * 128u; ++i)
        qh[i] = f2h((float)((urand() * 2 - 1) * 0.8));
    for (int h = 0; h < 16; h += 2) {
        for (size_t i = 0; i < stride16; ++i) {
            uint16_t a = f2h((float)((urand() * 2 - 1) * 1.5));
            uint16_t b = f2h((float)((urand() * 2 - 1) * 1.5));
            kh[(size_t)h * stride16 + i] = a;
            kh[(size_t)(h + 1) * stride16 + i] = a;
            vh[(size_t)h * stride16 + i] = b;
            vh[(size_t)(h + 1) * stride16 + i] = b;
        }
    }
    void *qd = alloc_f0(16u * 128u * 2);
    void *kd = alloc_f0(kvn * 2), *vd = alloc_f0(kvn * 2);
    memcpy(qd, qh, 16u * 128u * 2);
    memcpy(kd, kh, kvn * 2);
    memcpy(vd, vh, kvn * 2);
    int Ls[] = { 19, 128, 129, 256 };
    int rc = 0;
    s600_tae_bmm_f16_plan_t *plan = NULL, *plan_sync = NULL;
    rc |= s600_tae_bmm_f16_plan_create(ctx, stream, &plan);
    rc |= s600_tae_bmm_f16_plan_create(ctx, NULL, &plan_sync);
    for (int nkvi = 0; nkvi < 2; ++nkvi) {
        int nkv = nkvi ? 16 : 8;
        size_t stride = nkv == 8 ? 2 * stride16 : stride16;
        for (int li = 0; li < 4; ++li) {
            int L = Ls[li];
            size_t sn = 16u * (size_t)L;
            float *scores = (float *)malloc(sn * 4);
            float *sref = (float *)malloc(sn * 4);
            float *probs = (float *)malloc(sn * 4);
            float *pref = (float *)malloc(sn * 4);
            float *acc = (float *)malloc(16u * 128u * 4);
            float *gout = (float *)malloc(16u * 128u * 4);
            uint16_t *out16 = (uint16_t *)malloc(16u * 128u * 2);
            float *scores_a = (float *)malloc(sn * 4);
            uint16_t *out16_a = (uint16_t *)malloc(16u * 128u * 2);
            void *sd = alloc_f0(sn * 4), *pd = alloc_f0(sn * 4);
            void *od = alloc_f0(16u * 128u * 2);
            float scale = 0.08838834764831845f;
            for (int h = 0; h < 16; ++h) {
                int khd = nkv == 8 ? 2 * (h / 2) : h;
                const uint16_t *kb = kh + (size_t)khd * stride16;
                for (int n = 0; n < L; ++n) {
                    double s = 0.0;
                    for (int d = 0; d < 128; ++d)
                        s += (double)h2f(qh[h * 128 + d]) *
                             (double)h2f(kb[(size_t)n * 128 + d]);
                    sref[(size_t)h * (size_t)L + n] = (float)(s * scale);
                }
                double mx = -1e30, sum = 0.0;
                for (int n = 0; n < L; ++n) {
                    double v = sref[(size_t)h * (size_t)L + n];
                    if (v > mx)
                        mx = v;
                }
                for (int n = 0; n < L; ++n) {
                    double e = exp(sref[(size_t)h * (size_t)L + n] - mx);
                    pref[(size_t)h * (size_t)L + n] = (float)e;
                    sum += e;
                }
                for (int n = 0; n < L; ++n)
                    pref[(size_t)h * (size_t)L + n] =
                        (float)(pref[(size_t)h * (size_t)L + n] / sum);
            }
            rc |= s600_tae_bmm_f16_qk(ctx, L, qd, kd, nkv, stride, scale, sd);
            memcpy(scores, sd, sn * 4);
            double rqk = rel_l2(scores, sref, sn);
            memcpy(probs, pref, sn * 4);
            memcpy(pd, probs, sn * 4);
            rc |= s600_tae_bmm_f16_pv(ctx, L, pd, vd, nkv, stride, od);
            memcpy(out16, od, 16u * 128u * 2);
            for (int i = 0; i < 16 * 128; ++i)
                gout[i] = h2f(out16[i]);
            for (int h = 0; h < 16; ++h) {
                int vhd = nkv == 8 ? 2 * (h / 2) : h;
                const uint16_t *vb = vh + (size_t)vhd * stride16;
                for (int d = 0; d < 128; ++d) {
                    double a = 0.0;
                    for (int n = 0; n < L; ++n)
                        a += (double)pref[(size_t)h * (size_t)L + n] *
                             h2f(vb[(size_t)n * 128 + d]);
                    acc[h * 128 + d] = (float)a;
                }
            }
            double rpv = rel_l2(gout, acc, 16u * 128u);
            /* Async plan must be bit-identical to the synchronous calls. */
            rc |= s600_tae_bmm_f16_qk_submit(plan, L, qd, kd, nkv, stride,
                                             scale);
            rc |= s600_tae_bmm_f16_qk_finish(plan, scores_a);
            int qk_same = memcmp(scores_a, scores, sn * 4) == 0;
            rc |= s600_tae_bmm_f16_pv_submit(plan, L, pd, vd, nkv, stride);
            rc |= s600_tae_bmm_f16_pv_finish(plan, out16_a);
            int pv_same = memcmp(out16_a, out16, 16u * 128u * 2) == 0;
            int sync_same = 1;
            if (L == 19) {
                rc |= s600_tae_bmm_f16_qk_submit(plan_sync, L, qd, kd, nkv,
                                                 stride, scale);
                rc |= s600_tae_bmm_f16_qk_finish(plan_sync, scores_a);
                sync_same &= memcmp(scores_a, scores, sn * 4) == 0;
                rc |= s600_tae_bmm_f16_pv_submit(plan_sync, L, pd, vd, nkv,
                                                 stride);
                rc |= s600_tae_bmm_f16_pv_finish(plan_sync, out16_a);
                sync_same &= memcmp(out16_a, out16, 16u * 128u * 2) == 0;
            }
            printf("  f16 async nkv=%2d L=%3d bit_same=%d/%d sync_plan=%d\n",
                   nkv, L, qk_same, pv_same, sync_same);
            if (!qk_same || !pv_same || !sync_same)
                rc = 1;
            /* Regression: at L=19 the f16 path must be bit-identical to the
             * old f32 path (after folding scale into A quantization) for QK
             * and for both PV outputs. */
            if (L == 19) {
                size_t qkn = 16u * 128u * (size_t)L;
                float *qf = (float *)malloc(16u * 128u * 4);
                float *kfT = (float *)malloc(qkn * 4);
                float *vf = (float *)malloc(16u * (size_t)L * 128u * 4);
                float *old_sc = (float *)malloc(sn * 4);
                float *old_pv = (float *)malloc(16u * 128u * 4);
                float *new_pv32 = (float *)malloc(16u * 128u * 4);
                void *p32d = alloc_f0(16u * 128u * 4);
                for (int h = 0; h < 16; ++h) {
                    for (int k = 0; k < 128; ++k)
                        qf[h * 128 + k] = h2f(qh[h * 128 + k]) * scale;
                    for (int k = 0; k < 128; ++k)
                        for (int n = 0; n < L; ++n)
                            kfT[((size_t)h * 128 + k) * (size_t)L + n] =
                                h2f(kh[(size_t)h * stride16 +
                                       (size_t)n * 128 + k]);
                    for (int n = 0; n < L; ++n)
                        for (int d = 0; d < 128; ++d)
                            vf[((size_t)h * (size_t)L + n) * 128 + d] =
                                h2f(vh[(size_t)h * stride16 +
                                       (size_t)n * 128 + d]);
                }
                s600_tae_bmm_f32(ctx, 16, 1, 128, L, qf, kfT, old_sc);
                s600_tae_bmm_f32(ctx, 16, 1, L, 128, probs, vf, old_pv);
                rc |= s600_tae_bmm_f16_pv_f32(ctx, L, pd, vd, nkv, stride,
                                              (float *)p32d);
                memcpy(new_pv32, p32d, 16u * 128u * 4);
                double mqk = 0, mpv32 = 0, mpv16 = 0;
                for (size_t i = 0; i < sn; ++i) {
                    double d = fabs((double)scores[i] - old_sc[i]);
                    if (d > mqk)
                        mqk = d;
                }
                for (int i = 0; i < 16 * 128; ++i) {
                    double d32 = fabs((double)new_pv32[i] - old_pv[i]);
                    double d16 = fabs((double)gout[i] -
                                      (double)h2f(f2h(old_pv[i])));
                    if (d32 > mpv32)
                        mpv32 = d32;
                    if (d16 > mpv16)
                        mpv16 = d16;
                }
                printf("  f16-vs-f32 L19 nkv=%2d QK max=%.3e "
                       "PV32 max=%.3e PV16 max=%.3e\n",
                       nkv, mqk, mpv32, mpv16);
                if (mqk != 0.0 || mpv32 != 0.0 || mpv16 != 0.0)
                    rc = 1;
                hb_bpu_mem_free((bpu_addr_t)(uintptr_t)p32d);
                free(qf); free(kfT); free(vf); free(old_sc);
                free(old_pv); free(new_pv32);
            }
            int iters = L <= 64 ? 20 : 10;
            for (int w = 0; w < 2; ++w) {
                s600_tae_bmm_f16_qk(ctx, L, qd, kd, nkv, stride, scale, sd);
                s600_tae_bmm_f16_pv(ctx, L, pd, vd, nkv, stride, od);
            }
            double t0 = now_ms();
            for (int it = 0; it < iters; ++it)
                s600_tae_bmm_f16_qk(ctx, L, qd, kd, nkv, stride, scale, sd);
            double tq = (now_ms() - t0) / iters;
            t0 = now_ms();
            for (int it = 0; it < iters; ++it)
                s600_tae_bmm_f16_pv(ctx, L, pd, vd, nkv, stride, od);
            double tp = (now_ms() - t0) / iters;
            printf("  f16 nkv=%2d L=%3d qk=%.3f pv=%.3f ms "
                   "relQK=%.2e relPV(f16)=%.2e\n",
                   nkv, L, tq, tp, rqk, rpv);
            if (rqk > 1e-4 || rpv > 5e-4)
                rc = 1;
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)sd);
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)pd);
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)od);
            free(scores); free(sref); free(probs); free(pref);
            free(acc); free(gout); free(out16);
            free(scores_a); free(out16_a);
        }
    }
    s600_tae_bmm_f16_plan_destroy(plan);
    s600_tae_bmm_f16_plan_destroy(plan_sync);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)qd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)kd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vd);
    free(kh); free(vh); free(qh);
    return rc;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    s600_stream *stream = NULL;
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    stream = s600_stream_create(ctx);
    if (!stream) {
        fprintf(stderr, "s600_stream_create failed\n");
        s600_close(ctx);
        return 1;
    }
    int rc = 0;
    const int lens[] = { 18, 19, 64, 128, 129, 256 };
    printf("== long-context TAE bmm (existing kernels only) ==\n");
    for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); ++i) {
        rc |= test_qk(ctx, lens[i], 0, NULL);
        rc |= test_qk(ctx, lens[i], 1, NULL);
        rc |= test_pv(ctx, lens[i], 0, NULL);
        rc |= test_pv(ctx, lens[i], 1, NULL);
    }
    printf("== prepared/async plan API ==\n");
    struct { int M, K, N, gqa; const char *name; } cases[] = {
        { 1, 128, 17, 1, "exact_qk17" },
        { 1, 17, 128, 1, "exact_pv17" },
        { 1, 128, 19, 1, "gqa_qk19" },
        { 1, 19, 128, 1, "gqa_pv19" },
        { 1, 128, 128, 1, "gqa_qk128" },
        { 1, 128, 128, 1, "gqa_pv128" },
        { 1, 128, 19, 0, "gen_qk19" },
        { 1, 19, 128, 0, "gen_pv19" },
        { 1, 128, 129, 1, "gqa_qk129" },
        { 1, 129, 128, 1, "gqa_pv129" },
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        int M = cases[ci].M, K = cases[ci].K, N = cases[ci].N;
        size_t an = (size_t)16 * M * K, bn = (size_t)16 * K * N;
        size_t cn = (size_t)16 * M * N;
        float *a = (float *)malloc(an * sizeof(float));
        float *b = (float *)malloc(bn * sizeof(float));
        float *c1 = (float *)malloc(cn * sizeof(float));
        float *c2 = (float *)malloc(cn * sizeof(float));
        if (!a || !b || !c1 || !c2) {
            free(a); free(b); free(c1); free(c2);
            rc = 1;
            break;
        }
        for (size_t i = 0; i < an; ++i)
            a[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
        for (size_t i = 0; i < bn; ++i)
            b[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
        if (cases[ci].gqa) {
            size_t blk = (size_t)K * (size_t)N;
            for (int g = 0; g < 8; ++g)
                memcpy(b + (size_t)(2 * g + 1) * blk,
                       b + (size_t)(2 * g) * blk, blk * sizeof(float));
        }
        s600_tae_bmm_plan_t *p = NULL;
        int prc = s600_tae_bmm_plan_create(16, M, K, N, &p);
        if (prc != 0) {
            printf("  %-12s plan_create rc=%d\n", cases[ci].name, prc);
            rc = 1;
            free(a); free(b); free(c1); free(c2);
            continue;
        }
        for (int it = 0; it < 2; ++it) {
            rc |= s600_tae_bmm_plan_submit(p, ctx, stream, a, b);
            rc |= s600_tae_bmm_plan_finish(p, c1);
        }
        double t0 = now_ms();
        int iters = 10;
        for (int it = 0; it < iters; ++it) {
            rc |= s600_tae_bmm_plan_submit(p, ctx, stream, a, b);
            rc |= s600_tae_bmm_plan_finish(p, c1);
        }
        double tplan = (now_ms() - t0) / iters;
        t0 = now_ms();
        for (int it = 0; it < iters; ++it)
            rc |= s600_tae_bmm_f32(ctx, 16, M, K, N, a, b, c2);
        double tbase = (now_ms() - t0) / iters;
        double rel = rel_l2(c1, c2, cn);
        printf("  %-12s plan=%.3f ms base=%.3f ms rel=%.3e\n",
               cases[ci].name, tplan, tbase, rel);
        if (rel > 1e-5)
            rc = 1;
        s600_tae_bmm_plan_destroy(p);
        free(a); free(b); free(c1); free(c2);
    }
    printf("== flag-0 (torchfl-style) operands ==\n");
    rc |= test_flag0_gqa(ctx, stream);
    printf("== f16 head-major KV (torchfl layout) ==\n");
    rc |= test_f16_headmajor(ctx, stream);
    s600_stream_destroy(stream);
    s600_close(ctx);
    printf("%s\n", rc ? "FAIL" : "PASS");
    return rc ? 1 : 0;
}
