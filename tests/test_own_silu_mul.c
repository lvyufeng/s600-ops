/* test_own_silu_mul.c -- board test for the self-reversed fused silu_mul
 * VPU kernel (s600_own_silu_mul_make_n).
 *
 * out[i] = silu(gate[i]) * up[i] = gate[i]/(1+exp(-gate[i])) * up[i]
 * Checks every emitted bucket against a double-precision reference and
 * reports the on-device task time.
 */
#include "s600own.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN
#define MAX_ERR 0.03

static int g_fail;
static uint32_t g_state = 0x1234567u;

static void *xalign(size_t sz)
{
    void *p = aligned_alloc(64, (sz + 63u) & ~(size_t)63u);
    if (!p) { fprintf(stderr, "alloc %zu failed\n", sz); exit(1); }
    memset(p, 0, sz);
    return p;
}

static double urand(void)
{
    g_state ^= g_state << 13;
    g_state ^= g_state >> 17;
    g_state ^= g_state << 5;
    return ((double)(g_state & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}

static uint16_t f32_to_f16(float f)
{
    uint32_t u;
    uint32_t sign, man;
    int e;
    memcpy(&u, &f, 4);
    sign = (u >> 16) & 0x8000u;
    e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    man = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | (man >> 13));
}

static double f16_to_f64(uint16_t h)
{
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    double v;
    if (e == 0) v = ((double)m / 1024.0) / 16384.0;
    else if (e == 31) v = 0.0;
    else {
        v = 1.0 + (double)m / 1024.0;
        if (e >= 15) v *= (double)(1u << (unsigned)(e - 15));
        else v /= (double)(1u << (unsigned)(15 - e));
    }
    return s ? -v : v;
}

static double dexp(double x)
{
    const double ln2 = 0.69314718055994530942;
    int k = (int)(x / ln2 + (x >= 0.0 ? 0.5 : -0.5));
    double r = x - (double)k * ln2;
    double term = 1.0, sum = 1.0;
    int i;
    for (i = 1; i <= 40; ++i) { term *= r / (double)i; sum += term; }
    while (k > 0) { sum *= 2.0; --k; }
    while (k < 0) { sum *= 0.5; ++k; }
    return sum;
}

static int run_case(s600_ctx *ctx, int n, uint8_t *img)
{
    s600_kernel_t k;
    size_t bs = s600_own_silu_mul_bufsize(n);
    uint8_t *gate, *up, *out;
    const void *ins[2];
    int rc, i, nin = 0;
    double maxerr = 0.0, us = 0.0;

    if (bs == 0 || s600_own_silu_mul_make_n(n, &k, img) != 0) {
        printf("FAIL n=%d: make failed\n", n);
        return 1;
    }
    gate = xalign(bs);
    up = xalign(bs);
    out = xalign(bs);
    for (i = 0; i < (int)(bs / 2); ++i) {
        uint16_t hg = f32_to_f16((float)(urand() * 4.0));
        uint16_t hu = f32_to_f16((float)(urand() * 4.0));
        gate[i * 2] = (uint8_t)(hg & 0xFF);
        gate[i * 2 + 1] = (uint8_t)(hg >> 8);
        up[i * 2] = (uint8_t)(hu & 0xFF);
        up[i * 2 + 1] = (uint8_t)(hu >> 8);
    }
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = gate;
    ins[1] = up;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) {
        printf("FAIL n=%d: s600_run rc=%d\n", n, rc);
        free(gate); free(up); free(out);
        return 1;
    }
    for (i = 0; i < n; ++i) {
        uint16_t hg = (uint16_t)(gate[i * 2] | (gate[i * 2 + 1] << 8));
        uint16_t hu = (uint16_t)(up[i * 2] | (up[i * 2 + 1] << 8));
        uint16_t ho = (uint16_t)(out[i * 2] | (out[i * 2 + 1] << 8));
        double xg = f16_to_f64(hg), xu = f16_to_f64(hu), xo = f16_to_f64(ho);
        double ref = xg / (1.0 + dexp(-xg)) * xu;
        double d = xo - ref;
        if (d < 0.0) d = -d;
        if (d > maxerr) maxerr = d;
    }
    printf("%s n=%5d buf=%6zu task_us=%7.2f maxerr=%.5f\n",
           maxerr <= MAX_ERR ? "OK  " : "FAIL", n, bs, us, maxerr);
    if (maxerr > MAX_ERR) ++g_fail;
    free(gate); free(up); free(out);
    return maxerr > MAX_ERR;
}

int main(int argc, char **argv)
{
    static const int ns[] = { 512, 1024, 2048, 3072, 4096, 8192, 49152 };
    s600_ctx *ctx;
    uint8_t *img;
    size_t i;
    ctx = s600_open();
    img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc > 1) {
        run_case(ctx, atoi(argv[1]), img);
    } else {
        for (i = 0; i < sizeof(ns) / sizeof(ns[0]); ++i) run_case(ctx, ns[i], img);
    }
    s600_close(ctx);
    free(img);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
