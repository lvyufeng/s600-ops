/* tests/test_tae_shapes.c -- board-side test for the 32^3 and 128^3 TAE si8
 * templates generated from kernels/tae/ir/mm32_8.ir and mm128_8.ir.
 *
 * Same methodology as test_tae_si8: random U(-0.5, 0.5) f32 inputs, compare
 * against the int8 fixed-point simulation (expect ~1e-5) and fp64 (expect
 * ~1.4e-2 from the 0.01 input quantization).
 */
#include "s600ops.h"
#include "s600tae.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t g_state = 0x2545f4914f6cdd1dull;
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

static int quant(float x, double s)
{
    double q = (double)x / s;
    long v = (long)(q >= 0 ? q + 0.5 : q - 0.5);
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int)v;
}

static int run_shape(s600_ctx *ctx, int n, const s600_kernel_t *k,
                     int (*wrapper)(s600_ctx *, const float *, const float *,
                                    float *, double *))
{
    size_t nn = (size_t)n * n;
    float *a = malloc(nn * sizeof(float));
    float *b = malloc(nn * sizeof(float));
    float *c = malloc(nn * sizeof(float));
    double *qa = malloc(nn * sizeof(double));
    double *qb = malloc(nn * sizeof(double));
    double *ref = malloc(nn * sizeof(double));
    double *sim = malloc(nn * sizeof(double));
    double num_s = 0, den = 0, num_64 = 0, t_us = 0;
    int i, j, kk, rc, ok = 1;

    if (!a || !b || !c || !qa || !qb || !ref || !sim) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    for (i = 0; i < (int)nn; ++i) {
        a[i] = (float)(urand() - 0.5);
        b[i] = (float)(urand() - 0.5);
        qa[i] = quant(a[i], 0.01);
        qb[i] = quant(b[i], 0.01);
    }
    for (i = 0; i < n; ++i)
        for (j = 0; j < n; ++j) {
            double acc = 0, accq = 0;
            for (kk = 0; kk < n; ++kk) {
                acc += (double)a[i * n + kk] * (double)b[kk * n + j];
                accq += qa[i * n + kk] * qb[kk * n + j];
            }
            ref[i * n + j] = acc;
            sim[i * n + j] = accq * 1e-4;
        }
    rc = wrapper(ctx, a, b, c, &t_us);
    if (rc != 0) {
        fprintf(stderr, "%s: wrapper failed rc=%d\n", k->name, rc);
        ok = 0;
    } else {
        for (i = 0; i < (int)nn; ++i) {
            double d;
            den += ref[i] * ref[i];
            d = (double)c[i] - sim[i];
            num_s += d * d;
            d = (double)c[i] - ref[i];
            num_64 += d * d;
        }
        double r_sim = my_sqrt(num_s / (den + 1e-300));
        double r_64 = my_sqrt(num_64 / (den + 1e-300));
        printf("%-18s n=%-5d %7.1f us  vs sim %.3e  vs fp64 %.3e\n",
               k->name, n, t_us, r_sim, r_64);
        if (!(r_sim < 1e-4)) {
            fprintf(stderr, "FAIL: %s sim relL2 %.3e\n", k->name, r_sim);
            ok = 0;
        }
        if (!(r_64 > 5e-3 && r_64 < 3e-2)) {
            fprintf(stderr, "FAIL: %s fp64 relL2 %.3e out of band\n",
                    k->name, r_64);
            ok = 0;
        }
    }
    free(a); free(b); free(c); free(qa); free(qb); free(ref); free(sim);
    return ok ? 0 : 1;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    int fail = 0;
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    fail += run_shape(ctx, 32, &s600_kernel_tae_mm32_si8, s600_tae_mm32_si8);
    fail += run_shape(ctx, 64, &s600_kernel_tae_mm64_si8, s600_tae_mm64_si8);
    fail += run_shape(ctx, 128, &s600_kernel_tae_mm128_si8, s600_tae_mm128_si8);
    s600_close(ctx);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
