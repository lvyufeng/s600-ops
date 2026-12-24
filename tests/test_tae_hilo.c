/* tests/test_tae_hilo.c -- board-side test for the 3-term hi/lo f32 matmul.
 *
 * s600_tae_mm64_f32() splits A and B on the host into int8 hi/lo parts and
 * runs the TAE si8 kernel three times (hi*hi, hi*lo, lo*hi).  Expected
 * relative L2 error against the fp64 reference is ~3e-5 (fp16 output
 * rounding is ~2e-4).
 *
 * Build:  make bin/tests/test_tae_hilo
 * Run:    ./bin/tests/test_tae_hilo
 */
#include "s600ops.h"
#include "s600tae.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 64
#define NN (N * N)

static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static double urand(void)
{
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return (double)(g_state >> 11) / (double)(1ull << 53);
}

static double my_sqrt(double x)
{
    double r = x > 1.0 ? x : 1.0;
    int i;
    if (x <= 0.0)
        return 0.0;
    for (i = 0; i < 80; ++i)
        r = 0.5 * (r + x / r);
    return r;
}

int main(void)
{
    static float a[NN], b[NN], c[NN];
    static double ref[NN], out64[NN];
    s600_ctx *ctx;
    double t_us = 0.0;
    int rc, i, j, k;

    /* inputs in [-3, 3], like the research hi/lo verification */
    for (i = 0; i < NN; ++i) {
        a[i] = (float)((urand() * 2.0 - 1.0) * 3.0);
        b[i] = (float)((urand() * 2.0 - 1.0) * 3.0);
    }
    for (i = 0; i < N; ++i)
        for (j = 0; j < N; ++j) {
            double acc = 0;
            for (k = 0; k < N; ++k)
                acc += (double)a[i * N + k] * (double)b[k * N + j];
            ref[i * N + j] = acc;
        }

    ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    rc = s600_tae_mm64_f32(ctx, a, b, c, &t_us);
    if (rc != 0) {
        fprintf(stderr, "s600_tae_mm64_f32 failed rc=%d\n", rc);
        s600_close(ctx);
        return 1;
    }
    for (i = 0; i < NN; ++i)
        out64[i] = (double)c[i];

    double num = 0, den = 0, maxabs = 0;
    for (i = 0; i < NN; ++i) {
        double d = out64[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        if ((d < 0 ? -d : d) > maxabs)
            maxabs = (d < 0 ? -d : d);
    }
    double rel = my_sqrt(num / (den + 1e-300));
    printf("tae_mm64_f32 (3-term hi/lo): total device time %.1f us\n", t_us);
    printf("  vs fp64 reference: relL2 %.3e  maxabs %.3e\n", rel, maxabs);
    printf("  C[0,0] = %.7f  ref %.7f\n", out64[0], ref[0]);
    s600_close(ctx);

    if (!(rel < 1e-3)) {
        fprintf(stderr, "FAIL: relL2 %.3e >= 1e-3\n", rel);
        printf("FAIL\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
