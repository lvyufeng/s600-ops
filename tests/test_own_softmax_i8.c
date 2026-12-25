 /* test_own_softmax_i8.c -- 2-term per-row int8 softmax (Lpad=256). */
#include "s600own_softmax.h"
#include "s600ops.h"
#include "s600vpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef MAX
#define MAX(a,b) ((a)>(b)?(a):(b))
#endif

static void *xalign(size_t sz)
{
    void *p = aligned_alloc(64, (sz + 63u) & ~(size_t)63u);
    if (!p) exit(1);
    memset(p, 0, sz);
    return p;
}
static uint32_t g_state = 0x1234567u;
static float frand(void)
{
    g_state ^= g_state << 13;
    g_state ^= g_state >> 17;
    g_state ^= g_state << 5;
    return ((float)(g_state & 0xFFFFFFu) / 16777216.0f) * 6.0f - 3.0f;
}
static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static int run_i8_case(s600_ctx *ctx, int T, int H, int kv, int past)
{
    int Lpad = s600_own_softmax_heads_lpad(T, H, kv);
    size_t full = s600_own_softmax_heads_bufsize(T, H, kv);
    size_t sbs = s600_own_softmax_heads_slice_bufsize(T, H, kv);
    float *scores = xalign(full);
    uint8_t *i8 = xalign(full);
    uint8_t *param = xalign(sbs);
    int R = T * H, fails = 0, bad = 0;
    double ts[10], med, num = 0.0, den = 0.0, maxabs = 0.0, maxscale = 0.0;
    if (!scores || !i8 || !param) return 1;
    for (int i = 0; i < R * Lpad; ++i) scores[i] = frand();
    for (int r = 0; r < R; ++r) {
        int token = (T == 1) ? 0 : (r % T);
        int allowed = past + token;
        double ms = -1e300, sum = 0.0, rmax = 0.0;
        if (allowed > kv - 1) allowed = kv - 1;
        if (allowed < 0) allowed = -1;
        for (int c = 0; c <= allowed; ++c)
            if (scores[r * Lpad + c] > ms) ms = scores[r * Lpad + c];
        for (int c = 0; c <= allowed; ++c)
            sum += exp((double)scores[r * Lpad + c] - ms);
        for (int c = 0; c <= allowed; ++c) {
            double p = exp((double)scores[r * Lpad + c] - ms) / sum;
            if (p > rmax) rmax = p;
        }
        maxscale = MAX(maxscale, 0.0);
        (void)rmax;
    }
    for (int it = 0; it < 3; ++it)
        if (s600_own_softmax_heads_i8_run(ctx, scores, i8, param, T, H, kv,
                                          past, NULL) != 0) {
            printf("FAIL i8 run T=%d H=%d kv=%d\n", T, H, kv);
            return 1;
        }
    for (int it = 0; it < 10; ++it)
        if (s600_own_softmax_heads_i8_run(ctx, scores, i8, param, T, H, kv,
                                          past, &ts[it]) != 0) {
            printf("FAIL i8 run T=%d H=%d kv=%d\n", T, H, kv);
            return 1;
        }
    qsort(ts, 10, sizeof(double), cmp_d);
    med = 0.5 * (ts[4] + ts[5]);
    for (int r = 0; r < R; ++r) {
        int token = (T == 1) ? 0 : (r % T);
        int allowed = past + token;
        double ms = -1e300, sum = 0.0, rmax = 0.0;
        double *ref;
        float scale;
        uint8_t *blk = i8 + (size_t)r * Lpad * 4;
        if (allowed > kv - 1) allowed = kv - 1;
        if (allowed < 0) allowed = -1;
        for (int c = 0; c <= allowed; ++c)
            if (scores[r * Lpad + c] > ms) ms = scores[r * Lpad + c];
        for (int c = 0; c <= allowed; ++c)
            sum += exp((double)scores[r * Lpad + c] - ms);
        ref = malloc((size_t)Lpad * sizeof(double));
        for (int c = 0; c < Lpad; ++c) {
            ref[c] = (c <= allowed)
                         ? exp((double)scores[r * Lpad + c] - ms) / sum
                         : 0.0;
            if (ref[c] > rmax) rmax = ref[c];
        }
        memcpy(&scale, blk + 256, 4);
        {
            double sref = rmax / 32512.0;
            double d = fabs((double)scale - sref);
            if (d > maxscale) maxscale = d;
            if (!(sref == 0.0) && !(fabs((double)scale - sref) <= 1e-5 * sref + 1e-12)) {
                if (bad < 4) printf("  scale mismatch r=%d got=%.6e want=%.6e\n", r, (double)scale, sref);
                ++bad;
            }
        }
        for (int c = 0; c < Lpad; ++c) {
            int hi = (int)(int8_t)blk[c];
            int lo = (int)(int8_t)blk[512 + c];
            double prec = (double)scale * (256.0 * hi + (double)lo);
            double d = prec - ref[c];
            if (fabs(d) > maxabs) maxabs = fabs(d);
            num += d * d;
            den += ref[c] * ref[c];
            if (c > allowed && (hi != 0 || lo != 0)) {
                if (bad < 8) printf("  pad nonzero r=%d c=%d hi=%d lo=%d\n", r, c, hi, lo);
                ++bad;
            }
        }
        free(ref);
    }
    {
        double rel = sqrt(num / (den > 0 ? den : 1.0));
        if (!(rel < 2e-3) || bad) fails = 1;
        printf("%s i8 softmax T=%2d H=%2d kv=%4d Lpad=%4d relL2=%.3e "
               "maxabs=%.3e scale_err=%.3e bad=%d task_us=%.1f\n",
               fails ? "FAIL" : "OK  ", T, H, kv, Lpad, rel, maxabs, maxscale,
               bad, med);
    }
    free(scores); free(i8); free(param);
    return fails;
}
int main(void)
{
    s600_ctx *ctx = s600_open();
    int fails = 0;
    if (!ctx) return 1;
    fails += run_i8_case(ctx, 16, 16, 16, 0);
    fails += run_i8_case(ctx, 16, 16, 128, 112);
    fails += run_i8_case(ctx, 16, 16, 256, 240);
    fails += run_i8_case(ctx, 16, 16, 256, 0);
    fails += run_i8_case(ctx, 1, 16, 16, 15);
    fails += run_i8_case(ctx, 1, 16, 256, 255);
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    s600_close(ctx);
    return fails ? 1 : 0;
}
