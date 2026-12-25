/* test_own_rope.c -- board test for the self-reversed fused RoPE VPU kernel
 * (s600_own_rope_*).  y = x*cos + rotate_half(x)*sin, head_dim 128, f32
 * math; reference is f64 over the exact f32 cos/sin tables.
 */
#include "s600own.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN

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

static double f16_ulp(double v)
{
    double a = v < 0.0 ? -v : v;
    int e;
    if (a < 6.103515625e-05) return 5.960464477539063e-08;
    e = 0;
    while (a >= 2.0) { a *= 0.5; ++e; }
    while (a < 1.0) { a *= 2.0; --e; }
    if (e >= 10) return (double)(1u << (unsigned)(e - 10));
    return 1.0 / (double)(1u << (unsigned)(10 - e));
}

/* build the cs buffer: per 4-row block [cos_e, cos_o, sin_e, sin_o] as f32 */
static void fill_cs(uint8_t *cs, int rows, const float *cos128, const float *sin128)
{
    int blk, j, c;
    for (blk = 0; blk < rows / 4; ++blk) {
        float *p = (float *)(cs + blk * 1024);
        for (j = 0; j < 64; ++j) {
            p[0 * 64 + j] = cos128[2 * j];
            p[1 * 64 + j] = cos128[2 * j + 1];
            p[2 * 64 + j] = sin128[2 * j];
            p[3 * 64 + j] = sin128[2 * j + 1];
        }
    }
    (void)c;
}

static int run_case(s600_ctx *ctx, int rows, uint8_t *img)
{
    s600_kernel_t k;
    size_t bs = s600_own_rope_bufsize(rows);
    uint8_t *xb, *cs, *out;
    const void *ins[2];
    float cos128[128], sin128[128];
    int rc, i, r, nin = 0, j;
    double maxulp = 0.0, maxerr = 0.0, us = 0.0;

    if (bs == 0 || s600_own_rope_make_rows(rows, &k, img) != 0) {
        printf("FAIL rope rows=%d: make failed\n", rows);
        return 1;
    }
    xb = xalign(bs);
    cs = xalign(bs);
    out = xalign(bs);
    for (j = 0; j < 128; ++j) {
        double th = (j % 64) * 0.017 * 2.0;
        cos128[j] = (float)__builtin_cos(th);
        sin128[j] = (float)__builtin_sin(th);
    }
    fill_cs(cs, rows, cos128, sin128);
    for (i = 0; i < (int)(bs / 2); ++i) {
        uint16_t hx = f32_to_f16((float)urand() * 2.0);
        xb[i * 2] = (uint8_t)(hx & 0xFF);
        xb[i * 2 + 1] = (uint8_t)(hx >> 8);
        out[i * 2] = out[i * 2 + 1] = 0;
    }
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = xb;
    ins[1] = cs;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) {
        printf("FAIL rope rows=%d: s600_run rc=%d\n", rows, rc);
        free(xb); free(cs); free(out);
        return 1;
    }
    for (r = 0; r < rows; ++r) {
        for (i = 0; i < 128; ++i) {
            int idx = r * 128 + i;
            uint16_t hx = (uint16_t)(xb[idx * 2] | (xb[idx * 2 + 1] << 8));
            uint16_t ho = (uint16_t)(out[idx * 2] | (out[idx * 2 + 1] << 8));
            uint16_t hr = (uint16_t)(xb[(r * 128 + ((i + 64) & 127)) * 2] |
                                     (xb[(r * 128 + ((i + 64) & 127)) * 2 + 1] << 8));
            double xv = f16_to_f64(hx);
            double xr = f16_to_f64(hr);
            double rot = (i < 64) ? -xr : xr;
            double ref = xv * (double)cos128[i] + rot * (double)sin128[i];
            double got = f16_to_f64(ho);
            double e = got - ref;
            double u;
            if (e < 0.0) e = -e;
            if (e > maxerr) maxerr = e;
            u = e / f16_ulp(ref);
            if (u > maxulp) maxulp = u;
        }
    }
    printf("%s rope rows=%2d buf=%5zu task_us=%7.2f maxerr=%.6f maxulp=%.2f\n",
           maxulp <= 1.0 ? "OK  " : "FAIL", rows, bs, us, maxerr, maxulp);
    if (maxulp > 1.0) ++g_fail;
    free(xb); free(cs); free(out);
    return maxulp > 1.0;
}

int main(int argc, char **argv)
{
    static const int cases[] = { 4, 8, 16 };
    s600_ctx *ctx;
    uint8_t *img;
    size_t i;
    (void)argc; (void)argv;
    ctx = s600_open();
    img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        run_case(ctx, cases[i], img);
    s600_close(ctx);
    free(img);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
