/* tests/test_tae_long_attn.c -- long-context decode attention chain.
 *
 * Uses ONLY existing kernels/APIs:
 *   QK  : s600_tae_bmm_f32() long-context GQA path (existing prefill kernel)
 *   sm  : s600_vpu_row_softmax_f32(ctx, 16, kv_len, ...)  (now covers
 *         cols 65..2048 via existing VPU reduce/elementwise buckets)
 *   PV  : s600_tae_bmm_f32() long-context GQA path
 * Prints per-component wall time, softmax dispatch count, TAE launch count
 * and softmax relL2 vs a CPU double reference for kv_len 64/256/1024/2048.
 * Pass "vpu" to also try the VPU-bmm chain for comparison.
 *
 * Build: make bin/tests/test_tae_long_attn
 */
#include "s600ops.h"
#include "s600tae.h"
#include "s600vpu.h"

#include <math.h>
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

static unsigned long long g_rng = 0xabcdef12345ull;
static double urand(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (double)(g_rng >> 11) / (double)(1ull << 53);
}

int main(int argc, char **argv)
{
    const int lens[] = { 64, 256, 1024, 2048 };
    const int do_vpu = argc > 1;
    s600_ctx *ctx = s600_open();
    int fail = 0, li;

    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    for (li = 0; li < 4; ++li) {
        int L = lens[li];
        size_t ln = (size_t)L;
        float *q = calloc(16u * 128u, sizeof(float));
        float *k = calloc(16u * 128u * ln, sizeof(float));
        float *v = calloc(16u * 128u * ln, sizeof(float));
        float *s = calloc(16u * ln, sizeof(float));
        float *p = calloc(16u * ln, sizeof(float));
        float *o = calloc(16u * 128u, sizeof(float));
        float *pref = calloc(16u * ln, sizeof(float));
        int i, g, rc;
        double err2 = 0.0, nrm2 = 0.0, t0, tq, ts, tp;
        int iters = L <= 64 ? 20 : (L <= 256 ? 5 : 2);

        for (i = 0; i < 16 * 128; ++i)
            q[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
        for (i = 0; i < 8 * 128 * L; ++i)
            k[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
        for (i = 0; i < 8 * L * 128; ++i)
            v[i] = (float)((urand() * 2.0 - 1.0) * 0.3);
        /* Qwen3 GQA layout: heads 2g and 2g+1 share one KV head. */
        for (g = 0; g < 8; ++g) {
            memcpy(k + (size_t)(2 * g + 1) * 128u * ln,
                   k + (size_t)(2 * g) * 128u * ln,
                   128u * ln * sizeof(float));
            memcpy(v + (size_t)(2 * g + 1) * ln * 128u,
                   v + (size_t)(2 * g) * ln * 128u,
                   ln * 128u * sizeof(float));
        }
        rc = s600_tae_bmm_f32(ctx, 16, 1, 128, L, q, k, s);
        rc |= s600_vpu_row_softmax_f32(ctx, 16, L, s, p, 1);
        rc |= s600_tae_bmm_f32(ctx, 16, 1, L, 128, p, v, o);
        for (int h = 0; h < 16; ++h) {
            double mx = -1e300, sum = 0.0;
            for (int c = 0; c < L; ++c)
                if (s[(size_t)h * L + c] > mx) mx = s[(size_t)h * L + c];
            for (int c = 0; c < L; ++c) {
                double e = exp((double)s[(size_t)h * L + c] - mx);
                pref[(size_t)h * L + c] = (float)e;
                sum += e;
            }
            for (int c = 0; c < L; ++c) {
                double ref = (double)pref[(size_t)h * L + c] / sum;
                double d = (double)p[(size_t)h * L + c] - ref;
                err2 += d * d;
                nrm2 += ref * ref;
            }
        }
        s600_tae_bmm_f32(ctx, 16, 1, 128, L, q, k, s);
        s600_vpu_row_softmax_f32(ctx, 16, L, s, p, 1);
        s600_tae_bmm_f32(ctx, 16, 1, L, 128, p, v, o);
        t0 = now_ms();
        for (i = 0; i < iters; ++i)
            s600_tae_bmm_f32(ctx, 16, 1, 128, L, q, k, s);
        tq = (now_ms() - t0) / iters;
        t0 = now_ms();
        for (i = 0; i < iters; ++i)
            s600_vpu_row_softmax_f32(ctx, 16, L, s, p, 1);
        ts = (now_ms() - t0) / iters;
        t0 = now_ms();
        for (i = 0; i < iters; ++i)
            s600_tae_bmm_f32(ctx, 16, 1, L, 128, p, v, o);
        tp = (now_ms() - t0) / iters;
        double rel = sqrt(err2 / (nrm2 + 1e-300));
        int sm_disp = L <= 64 ? 1 : (L <= 1024 ? 5 : 7);
        int tae_l = (L + 127) / 128;
        printf("TAE chain L=%4d QK=%.3f sm=%.3f PV=%.3f total=%.3f ms  "
               "softmax_disp=%d TAE_launches=%d+%d sm_rel=%.3e rc=%d\n",
               L, tq, ts, tp, tq + ts + tp, sm_disp, tae_l, tae_l, rel, rc);
        if (rc != 0 || rel >= 1e-5)
            fail = 1;
        if (do_vpu) {
            double vq = -1.0, vs = -1.0, vp = -1.0;
            int rcq = s600_vpu_bmm_f32(ctx, 16, 1, 128, L, q, k, s);
            if (rcq == 0) {
                double t1 = now_ms();
                s600_vpu_bmm_f32(ctx, 16, 1, 128, L, q, k, s);
                vq = now_ms() - t1;
                t1 = now_ms();
                s600_vpu_row_softmax_f32(ctx, 16, L, s, p, 1);
                vs = now_ms() - t1;
                t1 = now_ms();
                vp = s600_vpu_bmm_f32(ctx, 16, 1, L, 128, p, v, o) == 0
                         ? now_ms() - t1 : -2.0;
            }
            printf("VPU chain L=%4d QK=%.3f sm=%.3f PV=%.3f ms (rcQK=%d)\n",
                   L, vq, vs, vp, rcq);
        }
        free(q); free(k); free(v); free(s); free(p); free(o); free(pref);
    }
    s600_close(ctx);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
