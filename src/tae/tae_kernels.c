/* Public convenience wrappers for the TAE/ACU static kernels. */
#include "s600tae.h"

#include <stdlib.h>
#include <string.h>

static int tae_si8_run(s600_ctx *ctx, const s600_kernel_t *k,
                       const float *a, const float *b, float *c,
                       size_t nbytes, double *time_us)
{
    /* kernel computes inputs[1] @ inputs[0] */
    const void *ins[2];
    if (!ctx || !a || !b || !c)
        return -1;
    ins[0] = b;
    ins[1] = a;
    return s600_run(ctx, k, ins, 2, c, nbytes, time_us);
}

int s600_tae_mm32_si8(s600_ctx *ctx, const float *a, const float *b,
                      float *c, double *time_us)
{
    return tae_si8_run(ctx, &s600_kernel_tae_mm32_si8, a, b, c,
                       S600_TAE_MM32_BYTES, time_us);
}

int s600_tae_mm64_si8(s600_ctx *ctx, const float *a, const float *b,
                      float *c, double *time_us)
{
    return tae_si8_run(ctx, &s600_kernel_tae_mm64_si8, a, b, c,
                       S600_TAE_MM64_BYTES, time_us);
}

int s600_tae_mm128_si8(s600_ctx *ctx, const float *a, const float *b,
                       float *c, double *time_us)
{
    return tae_si8_run(ctx, &s600_kernel_tae_mm128_si8, a, b, c,
                       S600_TAE_MM128_BYTES, time_us);
}

/* ---- 3-term hi/lo f32 matmul ---------------------------------------- */
static void ta_maxabs(const float *x, int n, float *m)
{
    float v = 0.0f;
    int i;
    for (i = 0; i < n; ++i) {
        float a = x[i] < 0 ? -x[i] : x[i];
        if (a > v)
            v = a;
    }
    *m = v;
}

/* split x[i] ~= s * (256*qhi[i] + qlo[i]), q in [-128,127] */
static void ta_hilo_split(const float *x, int n, float *hi, float *lo,
                          float *s_out)
{
    float m;
    double s;
    int i;
    ta_maxabs(x, n, &m);
    s = (m > 0.0f) ? (double)m / 32512.0 : 1.0;
    for (i = 0; i < n; ++i) {
        double q = (double)x[i] / (256.0 * s);
        long qh = (long)(q >= 0 ? q + 0.5 : q - 0.5);
        double r;
        long ql;
        if (qh > 127) qh = 127;
        if (qh < -128) qh = -128;
        r = ((double)x[i] - (double)qh * 256.0 * s) / s;
        ql = (long)(r >= 0 ? r + 0.5 : r - 0.5);
        if (ql > 127) ql = 127;
        if (ql < -128) ql = -128;
        /* Device kernel re-quantizes f32 with scale 0.01, so feed q*0.01. */
        hi[i] = (float)((double)qh * 0.01);
        lo[i] = (float)((double)ql * 0.01);
    }
    *s_out = (float)s;
}

int s600_tae_mm64_f32(s600_ctx *ctx, const float *a, const float *b,
                      float *c, double *time_us)
{
    const int n = S600_TAE_MM64_N;
    float *buf = NULL;
    float *hiA, *loA, *hiB, *loB, *o1, *o2, *o3;
    float sA, sB;
    double scale, total = 0.0;
    int i, rc = -1;

    if (!ctx || !a || !b || !c)
        return -1;
    buf = (float *)malloc((size_t)7 * n * sizeof(float));
    if (!buf)
        return -1;
    hiA = buf;
    loA = hiA + n;
    hiB = loA + n;
    loB = hiB + n;
    o1 = loB + n;
    o2 = o1 + n;
    o3 = o2 + n;

    ta_hilo_split(a, n, hiA, loA, &sA);
    ta_hilo_split(b, n, hiB, loB, &sB);

    {
        double t;
        if (s600_tae_mm64_si8(ctx, hiA, hiB, o1, &t) != 0)
            goto out;
        total += t;
        if (s600_tae_mm64_si8(ctx, hiA, loB, o2, &t) != 0)
            goto out;
        total += t;
        if (s600_tae_mm64_si8(ctx, loA, hiB, o3, &t) != 0)
            goto out;
        total += t;
    }
    /* device output = (qX @ qY) * 1e-4; C = sA*sB*1e4*256*(256*o1+o2+o3) */
    scale = (double)sA * (double)sB * 1e4 * 256.0;
    for (i = 0; i < n; ++i)
        c[i] = (float)(scale * (256.0 * (double)o1[i] + (double)o2[i] + (double)o3[i]));
    if (time_us)
        *time_us = total;
    rc = 0;
out:
    free(buf);
    return rc;
}
