/* test_tae_bmm_gqa.c -- prefill GQA 8-head compact KV vs expanded B=16. */
#include "s600ops.h"
#include "s600tae.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float frand(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    return ((float)((*s >> 8) & 0xffff) / 32768.0f) - 1.0f;
}

static int run_case(s600_ctx *ctx, int M, int N, int K, int pv)
{
    size_t qn = (size_t)16 * M * (pv ? K : 128);
    size_t cn = (size_t)16 * M * (pv ? 128 : N);
    size_t bn16 = (size_t)16 * (pv ? (size_t)K * 128 : (size_t)128 * N);
    size_t bn8 = bn16 / 2;
    float *a = malloc(qn * sizeof(float));
    float *b16 = malloc(bn16 * sizeof(float));
    float *b8 = malloc(bn8 * sizeof(float));
    float *c16 = malloc(cn * sizeof(float));
    float *c8 = malloc(cn * sizeof(float));
    if (!a || !b16 || !b8 || !c16 || !c8)
        return 1;
    unsigned seed = 12345u + (unsigned)(M * 131 + N * 17 + K * 7 + pv);
    for (size_t i = 0; i < qn; ++i)
        a[i] = frand(&seed);
    for (size_t i = 0; i < bn8; ++i)
        b8[i] = frand(&seed);
    size_t hs = bn8 / 8; /* one head */
    for (int g = 0; g < 8; ++g) {
        memcpy(b16 + (size_t)(2 * g) * hs, b8 + (size_t)g * hs,
               hs * sizeof(float));
        memcpy(b16 + (size_t)(2 * g + 1) * hs, b8 + (size_t)g * hs,
               hs * sizeof(float));
    }
    int rc1, rc2;
    if (pv) {
        rc1 = s600_tae_bmm_f32(ctx, 16, M, K, 128, a, b16, c16);
        rc2 = s600_tae_bmm_f32_gqa(ctx, 8, M, K, 128, a, b8, c8);
    } else {
        rc1 = s600_tae_bmm_f32(ctx, 16, M, 128, N, a, b16, c16);
        rc2 = s600_tae_bmm_f32_gqa(ctx, 8, M, 128, N, a, b8, c8);
    }
    int fail = 0;
    double e = 0, s = 0, maxd = 0;
    if (rc1 != 0 || rc2 != 0) {
        printf("  %s M=%d N=%d K=%d rc16=%d rc8=%d FAIL\n",
               pv ? "PV" : "QK", M, N, K, rc1, rc2);
        fail = 1;
    } else {
        for (size_t i = 0; i < cn; ++i) {
            double d = (double)c16[i] - (double)c8[i];
            e += d * d;
            s += (double)c16[i] * c16[i];
            if (fabs(d) > maxd)
                maxd = fabs(d);
        }
        double rel = sqrt(e / (s + 1e-30));
        printf("  %s M=%2d N=%3d K=%3d relL2=%.3e maxabs=%.3e %s\n",
               pv ? "PV" : "QK", M, N, K, rel, maxd,
               maxd <= 1e-4 ? "OK" : "FAIL");
        if (maxd > 1e-4)
            fail = 1;
    }
    free(a); free(b16); free(b8); free(c16); free(c8);
    return fail;
}

static int run_multi(s600_ctx **ctxs, int ncores, int M, int N, int K, int pv)
{
    size_t qn = (size_t)16 * M * (pv ? K : 128);
    size_t cn = (size_t)16 * M * (pv ? 128 : N);
    size_t bn16 = (size_t)16 * (pv ? (size_t)K * 128 : (size_t)128 * N);
    size_t bn8 = bn16 / 2;
    float *a = malloc(qn * sizeof(float));
    float *b16 = malloc(bn16 * sizeof(float));
    float *b8 = malloc(bn8 * sizeof(float));
    float *c16 = malloc(cn * sizeof(float));
    float *c8 = malloc(cn * sizeof(float));
    if (!a || !b16 || !b8 || !c16 || !c8)
        return 1;
    unsigned seed = 777u + (unsigned)(M * 31 + N * 13 + ncores);
    for (size_t i = 0; i < qn; ++i)
        a[i] = frand(&seed);
    for (size_t i = 0; i < bn8; ++i)
        b8[i] = frand(&seed);
    size_t hs = bn8 / 8;
    for (int g = 0; g < 8; ++g) {
        memcpy(b16 + (size_t)(2 * g) * hs, b8 + (size_t)g * hs,
               hs * sizeof(float));
        memcpy(b16 + (size_t)(2 * g + 1) * hs, b8 + (size_t)g * hs,
               hs * sizeof(float));
    }
    int rc1, rc2;
    if (pv) {
        rc1 = s600_tae_bmm_f32_multi(ctxs, ncores, 16, M, K, 128, a, b16, c16);
        rc2 = s600_tae_bmm_f32_multi_gqa(ctxs, ncores, 8, M, K, 128, a, b8, c8);
    } else {
        rc1 = s600_tae_bmm_f32_multi(ctxs, ncores, 16, M, 128, N, a, b16, c16);
        rc2 = s600_tae_bmm_f32_multi_gqa(ctxs, ncores, 8, M, 128, N, a, b8, c8);
    }
    int fail = 0;
    double e = 0, s = 0, maxd = 0;
    if (rc1 != 0 || rc2 != 0) {
        printf("  multi n=%d %s M=%d N=%d K=%d rc16=%d rc8=%d FAIL\n",
               ncores, pv ? "PV" : "QK", M, N, K, rc1, rc2);
        fail = 1;
    } else {
        for (size_t i = 0; i < cn; ++i) {
            double d = (double)c16[i] - (double)c8[i];
            e += d * d;
            s += (double)c16[i] * c16[i];
            if (fabs(d) > maxd)
                maxd = fabs(d);
        }
        double rel = sqrt(e / (s + 1e-30));
        printf("  multi n=%d %s M=%2d N=%3d K=%3d relL2=%.3e maxabs=%.3e %s\n",
               ncores, pv ? "PV" : "QK", M, N, K, rel, maxd,
               maxd <= 1e-4 ? "OK" : "FAIL");
        if (maxd > 1e-4)
            fail = 1;
    }
    free(a); free(b16); free(b8); free(c16); free(c8);
    return fail;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "open failed\n"); return 2; }
    int fail = 0;
    printf("== bmm prefill GQA (8 compact KV vs 16 expanded) ==\n");
    fail |= run_case(ctx, 2, 64, 128, 0);
    fail |= run_case(ctx, 16, 128, 128, 0);
    fail |= run_case(ctx, 33, 200, 128, 0);
    fail |= run_case(ctx, 2, 128, 64, 1);
    fail |= run_case(ctx, 16, 128, 128, 1);
    fail |= run_case(ctx, 33, 128, 200, 1);
    s600_ctx *mctx[4];
    uint32_t ncores = 0;
    if (s600_open_multi(2, mctx) == 0) {
        ncores = 2;
        fail |= run_multi(mctx, (int)ncores, 2, 64, 128, 0);
        fail |= run_multi(mctx, (int)ncores, 33, 200, 128, 0);
        fail |= run_multi(mctx, (int)ncores, 2, 64, 128, 1);
        fail |= run_multi(mctx, (int)ncores, 33, 128, 200, 1);
    } else {
        printf("  multi-core context unavailable, skipped\n");
    }
    s600_close(ctx);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
