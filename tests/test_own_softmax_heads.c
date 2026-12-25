/* test_own_softmax_heads.c -- head-batched softmax [H,T,Lpad], H=16. */
#include "s600ops.h"
#include "s600own_softmax.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static float *xalign(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64) != 0) return NULL;
    return (float *)p;
}
static uint32_t g_seed = 0x2468ace1u;
static float frand(void)
{
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 17;
    g_seed ^= g_seed << 5;
    return ((float)(g_seed & 0xFFFFFFu) / 16777216.0f) * 4.0f - 2.0f;
}

static int run_heads_case(s600_ctx *ctx, int T, int H, int kv, int past)
{
    int Lpad = s600_own_softmax_heads_lpad(T, H, kv);
    size_t full = s600_own_softmax_heads_bufsize(T, H, kv);
    size_t sbs = s600_own_softmax_heads_slice_bufsize(T, H, kv);
    int slices = s600_own_softmax_heads_slices(T, H, kv);
    float *scores = xalign(full), *probs = xalign(full);
    uint8_t *param = xalign(sbs);
    int fails = 0, R = T * H;
    double *ref = malloc((size_t)R * Lpad * sizeof(double));
    double ts[10], med, num = 0, den = 0, mx = 0;
    (void)H;
    if (!scores || !probs || !param || !ref) return 1;
    memset(probs, 0, full);
    memset(param, 0, sbs);
    for (int i = 0; i < R * Lpad; ++i) scores[i] = frand();
    for (int r = 0; r < R; ++r) {
        int token = (T == 1) ? 0 : (r % T);
        int allowed = past + token;
        double ms = -1e300, sum = 0.0;
        if (allowed > kv - 1) allowed = kv - 1;
        if (allowed < 0) allowed = -1;
        for (int c = 0; c <= allowed; ++c)
            if (scores[r * Lpad + c] > ms) ms = scores[r * Lpad + c];
        for (int c = 0; c < Lpad; ++c)
            ref[r * Lpad + c] = (c <= allowed)
                                    ? exp((double)scores[r * Lpad + c] - ms)
                                    : 0.0;
        for (int c = 0; c < Lpad; ++c) sum += ref[r * Lpad + c];
        for (int c = 0; c < Lpad; ++c) ref[r * Lpad + c] /= sum;
    }
    for (int it = 0; it < 3; ++it)
        if (s600_own_softmax_heads_run(ctx, scores, probs, param, T, H, kv,
                                       past, NULL) != 0) {
            printf("FAIL heads_run T=%d H=%d kv=%d\n", T, H, kv);
            return 1;
        }
    for (int it = 0; it < 10; ++it)
        if (s600_own_softmax_heads_run(ctx, scores, probs, param, T, H, kv,
                                       past, &ts[it]) != 0) {
            printf("FAIL heads_run T=%d H=%d kv=%d\n", T, H, kv);
            return 1;
        }
    qsort(ts, 10, sizeof(double), cmp_d);
    med = 0.5 * (ts[4] + ts[5]);
    for (int i = 0; i < R * Lpad; ++i) {
        double d = (double)probs[i] - ref[i];
        if (fabs(d) > mx) mx = fabs(d);
        num += d * d;
        den += ref[i] * ref[i];
    }
    {
        double rel = sqrt(num / (den > 0 ? den : 1.0));
        if (!(rel < 1e-4)) fails = 1;
        printf("%s heads softmax T=%2d H=%2d kv=%4d past=%4d Lpad=%4d "
               "slices=%2d relL2=%.3e maxabs=%.3e task_us=%.1f\n",
               fails ? "FAIL" : "OK  ", T, H, kv, past, Lpad, slices, rel, mx,
               med);
    }
    free(scores); free(probs); free(param); free(ref);
    return fails;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    int fails = 0;
    if (!ctx) return 1;
    fails += run_heads_case(ctx, 16, 16, 16, 0);
    fails += run_heads_case(ctx, 16, 16, 128, 112);
    fails += run_heads_case(ctx, 16, 16, 256, 240);
    fails += run_heads_case(ctx, 16, 16, 256, 0);
    fails += run_heads_case(ctx, 16, 16, 512, 496);
    fails += run_heads_case(ctx, 16, 16, 1024, 1008);
    fails += run_heads_case(ctx, 16, 16, 2048, 2032);
    fails += run_heads_case(ctx, 1, 16, 16, 15);
    fails += run_heads_case(ctx, 1, 16, 256, 255);
    fails += run_heads_case(ctx, 1, 16, 512, 511);
    fails += run_heads_case(ctx, 1, 16, 1024, 1023);
    fails += run_heads_case(ctx, 1, 16, 2048, 2047);
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    s600_close(ctx);
    return fails ? 1 : 0;
}
