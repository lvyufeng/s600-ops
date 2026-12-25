/*
 * tests/test_own_softmax.c -- board test for own causal-masked f32 softmax.
 *
 * scores/probs are dense [T, Lpad] (Lpad = next_pow2(max(256,kv_len)) for
 * T=16, 2048 for T=1); mask is c <= past + r.  Compares against a CPU f64
 * reference and prints relL2 / maxabs and median task_us.
 */
#include "s600own_softmax.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *xalign(size_t sz)
{
    void *p = aligned_alloc(64, (sz + 63u) & ~(size_t)63u);
    if (!p) exit(1);
    memset(p, 0, sz);
    return p;
}
static uint32_t g_state = 0x9e3779b9u;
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
static int run_case(s600_ctx *ctx, int T, int kv_len, int past, int verbose)
{
    int Lpad = s600_own_softmax_lpad(T, kv_len);
    size_t bs = s600_own_softmax_bufsize(T, kv_len);
    size_t sbs = s600_own_softmax_slice_bufsize(T, kv_len);
    float *scores = xalign(bs), *probs = xalign(bs);
    uint8_t *param = xalign(sbs);
    double *ref = xalign((size_t)T * Lpad * sizeof(double));
    int fails = 0;
    int nvalid, r, c;
    double num = 0.0, den = 0.0, maxabs = 0.0;
    double ts[20], med;
    if (!Lpad || !bs) {
        printf("FAIL geom T=%d kv_len=%d\n", T, kv_len);
        return 1;
    }
    if (past < 0 || past > kv_len - T) {
        printf("FAIL bad past T=%d kv_len=%d past=%d\n", T, kv_len, past);
        return 1;
    }
    nvalid = T * Lpad;
    for (int i = 0; i < nvalid; ++i) scores[i] = frand();
    /* poison padded columns so an unmasked tail shows up */
    for (r = 0; r < T; ++r)
        for (c = kv_len; c < Lpad; ++c)
            scores[r * Lpad + c] = 100.0f + (float)c;
    /* CPU reference f64 */
    for (r = 0; r < T; ++r) {
        int allowed = past + r;
        double mx = -1e300, sum = 0.0;
        if (allowed > kv_len - 1) allowed = kv_len - 1;
        for (c = 0; c <= allowed; ++c) {
            double v = scores[r * Lpad + c];
            if (v > mx) mx = v;
        }
        for (c = 0; c <= allowed; ++c)
            sum += exp((double)scores[r * Lpad + c] - mx);
        for (c = 0; c < Lpad; ++c) {
            if (c <= allowed)
                ref[r * Lpad + c] = exp((double)scores[r * Lpad + c] - mx) / sum;
            else
                ref[r * Lpad + c] = 0.0;
        }
    }
    /* run + warmup */
    for (int it = 0; it < 5; ++it)
        if (s600_own_softmax_run(ctx, scores, probs, param, T, kv_len, past,
                                 NULL) != 0) {
            printf("FAIL run T=%d kv_len=%d\n", T, kv_len);
            return 1;
        }
    for (int it = 0; it < 20; ++it) {
        if (s600_own_softmax_run(ctx, scores, probs, param, T, kv_len, past,
                                 &ts[it]) != 0) {
            printf("FAIL run T=%d kv_len=%d\n", T, kv_len);
            return 1;
        }
    }
    qsort(ts, 20, sizeof(double), cmp_d);
    med = 0.5 * (ts[9] + ts[10]);
    for (r = 0; r < T; ++r) {
        for (c = 0; c < Lpad; ++c) {
            double d = (double)probs[r * Lpad + c] - ref[r * Lpad + c];
            double ad = fabs(d);
            if (ad > maxabs) maxabs = ad;
            num += d * d;
            den += ref[r * Lpad + c] * ref[r * Lpad + c];
        }
    }
    {
        double rel = sqrt(num / (den > 0 ? den : 1.0));
        if (rel > 5e-3 || !(rel == rel)) { fails = 1; for (r = 0; r < T; ++r) { double rn=0, rd=0, rm=0; for (c=0;c<Lpad;++c){double d=(double)probs[r*Lpad+c]-ref[r*Lpad+c]; rn+=d*d; rd+=ref[r*Lpad+c]*ref[r*Lpad+c]; if (fabs(d)>rm) rm=fabs(d);} printf("  row %2d rel=%.2e max=%.2e sum=%.2e\n", r, sqrt(rn/(rd>0?rd:1)), rm, (double)probs[r*Lpad+0]); } }
        if (verbose || 1)
            printf("%s softmax T=%2d kv_len=%4d past=%4d Lpad=%4d "
                   "relL2=%.3e maxabs=%.3e task_us=%.2f\n",
                   fails ? "FAIL" : "OK  ", T, kv_len, past, Lpad, rel, maxabs,
                   med);
    }
    (void)fails;
    free(scores); free(probs); free(param); free(ref);
    return fails;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    int fails = 0;
    static const int t16_kv[] = {16, 128, 256, 384, 512, 1024, 2048};
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    for (unsigned i = 0; i < sizeof(t16_kv) / sizeof(t16_kv[0]); ++i) {
        int kv = t16_kv[i];
        fails += run_case(ctx, 16, kv, kv - 16, 1);
    }
    /* max-seq-wide mask (past=0, kv_len=256, only first 16 columns valid
     * for row 0..15) */
    fails += run_case(ctx, 16, 256, 0, 1);
    /* decode cases */
    {
        static const int t1_kv[] = {16, 256, 2048};
        for (unsigned i = 0; i < sizeof(t1_kv) / sizeof(t1_kv[0]); ++i) {
            int kv = t1_kv[i];
            fails += run_case(ctx, 1, kv, kv - 1, 1);
        }
    }
    /* high-level API smoke test (internal ctx/param) */
    {
        int T = 16, kv = 256, past = 240;
        int Lpad = s600_own_softmax_lpad(T, kv);
        size_t bs = s600_own_softmax_bufsize(T, kv);
        float *scores = xalign(bs), *probs = xalign(bs);
        double sum = 0.0;
        for (int i = 0; i < T * Lpad; ++i) scores[i] = frand();
        if (s600_own_softmax_f32(scores, probs, T, kv, past) != 0) {
            printf("FAIL high-level softmax_f32\n");
            ++fails;
        } else {
            for (int i = 0; i < T * Lpad; ++i) sum += probs[i];
            if (!(sum > T - 1e-3 && sum < T + 1e-3)) {
                printf("FAIL high-level sum=%.4f\n", sum);
                ++fails;
            } else {
                printf("OK   high-level softmax_f32 T=16 kv_len=256 sum=%.6f\n", sum);
            }
        }
        free(scores); free(probs);
    }
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    s600_close(ctx);
    return fails ? 1 : 0;
}
