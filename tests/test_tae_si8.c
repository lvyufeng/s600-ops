/* tests/test_tae_si8.c -- board-side test for the 64x64x64 TAE si8 kernel.
 *
 * Feed random f32 inputs in U(-0.5, 0.5) (so that a 0.01 step yields
 * ~1.4e-2 relative error against fp64), run the generated kernel through
 * s600_run, and compare against:
 *   - the int8 fixed-point simulation (expect ~1e-5 or better)
 *   - the fp64 reference          (expect ~1.4e-2, matching the research note)
 *
 * Build:  make bin/tests/test_tae_si8
 * Run:    ./bin/tests/test_tae_si8
 */
#include "s600ops.h"
#include "s600tae.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 64
#define NN (N * N)

static uint64_t g_state = 0x123456789abcdef0ull;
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

static double my_abs(double x)
{
    return x < 0 ? -x : x;
}

static double rel_l2(const double *a, const double *b, int n)
{
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return my_sqrt(num / (den + 1e-300));
}

static int quant(float x, double s)
{
    double q = (double)x / s;
    long v = (long)(q >= 0 ? q + 0.5 : q - 0.5);
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int)v;
}

int main(void)
{
    static float a[NN], b[NN], c[NN];
    static double qa[NN], qb[NN], ref64[NN], sim[NN], out64[NN];
    const double s = 0.01;
    s600_ctx *ctx;
    double t_us = 0.0;
    int rc;

    for (int i = 0; i < NN; ++i) {
        a[i] = (float)(urand() - 0.5);
        b[i] = (float)(urand() - 0.5);
    }

    /* fixed-point simulation and fp64 reference, row-major C = A @ B */
    for (int i = 0; i < NN; ++i) {
        qa[i] = quant(a[i], s);
        qb[i] = quant(b[i], s);
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc64 = 0, accq = 0;
            for (int k = 0; k < N; ++k) {
                acc64 += (double)a[i * N + k] * (double)b[k * N + j];
                accq += qa[i * N + k] * qb[k * N + j];
            }
            ref64[i * N + j] = acc64;
            sim[i * N + j] = accq * (s * s);
        }
    }

    ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    rc = s600_tae_mm64_si8(ctx, a, b, c, &t_us);
    if (rc != 0) {
        fprintf(stderr, "s600_tae_mm64_si8 failed rc=%d\n", rc);
        s600_close(ctx);
        return 1;
    }
    for (int i = 0; i < NN; ++i)
        out64[i] = (double)c[i];

    double r_sim = rel_l2(out64, sim, NN);
    double r_64 = rel_l2(out64, ref64, NN);
    double max_sim = 0;
    for (int i = 0; i < NN; ++i) {
        double d = my_abs(out64[i] - sim[i]);
        if (d > max_sim) max_sim = d;
    }
    double avg_us = 0.0;
    const void *ins[2] = { b, a };
    if (s600_bench(ctx, &s600_kernel_tae_mm64_si8, ins, 2, c, sizeof(c),
                   20, &avg_us) != 0)
        fprintf(stderr, "s600_bench failed\n");

    printf("tae_mm64_si8: first run %.1f us, bench(20) %.1f us\n", t_us, avg_us);
    printf("  vs int8 fixed-point sim: relL2 %.3e  maxabs %.3e\n", r_sim, max_sim);
    printf("  vs fp64 reference      : relL2 %.3e\n", r_64);
    printf("  C[0,0] = %.6f  sim %.6f  fp64 %.6f\n", out64[0], sim[0], ref64[0]);

    s600_close(ctx);

    int ok = 1;
    if (!(r_sim < 1e-4)) {
        fprintf(stderr, "FAIL: kernel does not match int8 fixed-point sim (%.3e)\n", r_sim);
        ok = 0;
    }
    if (!(r_64 > 5e-3 && r_64 < 3e-2)) {
        fprintf(stderr, "FAIL: fp64 relL2 %.3e outside expected ~1.4e-2 band\n", r_64);
        ok = 0;
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
