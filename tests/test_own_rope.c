/*
 * test_own_rope.c -- board test for the fused RoPE VPU kernels
 *   s600_own_rope_*      f16 elementwise ops (ATen f16 eager semantics)
 *   s600_own_rope_f32_*  f32 math, one f16 rounding
 * head_dim 128.  f64 reference over the exact tables, and a bit-exact
 * f16-op simulation for the default variant.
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
    uint32_t u, sign, man, m, rem;
    int e;
    memcpy(&u, &f, 4);
    sign = (u >> 16) & 0x8000u;
    e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    man = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    m = man >> 13;
    rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) { m = 0; e++; if (e >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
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

static uint16_t rd16(const uint8_t *p, int i) { return (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8)); }
static void wr16(uint8_t *p, int i, uint16_t v) { p[2 * i] = (uint8_t)(v & 0xFF); p[2 * i + 1] = (uint8_t)(v >> 8); }

static void fill_cs_f16(uint8_t *cs, int rows, const uint16_t *cos128, const uint16_t *sin128)
{
    int blk, i;
    for (blk = 0; blk < rows / 4; ++blk) {
        uint8_t *p = cs + blk * 1024;
        for (i = 0; i < 128; ++i) wr16(p, i, cos128[i]);
        for (i = 0; i < 128; ++i) wr16(p + 256, i, sin128[i]);
        memset(p + 512, 0, 512);
    }
}

static void fill_cs_f32(uint8_t *cs, int rows, const float *cos128, const float *sin128)
{
    int blk, j;
    for (blk = 0; blk < rows / 4; ++blk) {
        float *p = (float *)(cs + blk * 1024);
        for (j = 0; j < 64; ++j) {
            p[0 * 64 + j] = cos128[2 * j];
            p[1 * 64 + j] = cos128[2 * j + 1];
            p[2 * 64 + j] = sin128[2 * j];
            p[3 * 64 + j] = sin128[2 * j + 1];
        }
    }
}

static int run_case(s600_ctx *ctx, int rows, int f32var, uint8_t *img)
{
    s600_kernel_t k;
    size_t bs;
    uint8_t *xb, *cs, *out;
    const void *ins[2];
    float cosf[128], sinf[128];
    uint16_t cosh[128], sinh[128];
    int rc, i, r, nin = 0, j, bitbad = 0;
    double maxulp = 0.0, maxerr = 0.0, us = 0.0;
    const char *tag = f32var ? "f32" : "f16";

    if (f32var) {
        bs = s600_own_rope_f32_bufsize(rows);
        if (bs == 0 || s600_own_rope_f32_make_rows(rows, &k, img) != 0) { printf("FAIL make\n"); return 1; }
    } else {
        bs = s600_own_rope_bufsize(rows);
        if (bs == 0 || s600_own_rope_make_rows(rows, &k, img) != 0) { printf("FAIL make\n"); return 1; }
    }
    xb = xalign(bs);
    cs = xalign(bs);
    out = xalign(bs);
    for (j = 0; j < 128; ++j) {
        double th = (j % 64) * 0.017 * 2.0;
        cosf[j] = (float)__builtin_cos(th);
        sinf[j] = (float)__builtin_sin(th);
        cosh[j] = f32_to_f16(cosf[j]);
        sinh[j] = f32_to_f16(sinf[j]);
    }
    if (f32var) fill_cs_f32(cs, rows, cosf, sinf);
    else fill_cs_f16(cs, rows, cosh, sinh);
    for (i = 0; i < (int)(bs / 2); ++i)
        wr16(xb, i, f32_to_f16((float)urand() * 2.0));
    memset(out, 0, bs);
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = xb;
    ins[1] = cs;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) {
        printf("FAIL rope %s rows=%d: s600_run rc=%d\n", tag, rows, rc);
        free(xb); free(cs); free(out);
        return 1;
    }
    for (r = 0; r < rows; ++r) {
        for (i = 0; i < 128; ++i) {
            int idx = r * 128 + i;
            int ridx = r * 128 + ((i + 64) & 127);
            uint16_t hx = rd16(xb, idx);
            uint16_t ho = rd16(out, idx);
            double xv = f16_to_f64(hx);
            double rot = (i < 64) ? -f16_to_f64(rd16(xb, ridx)) : f16_to_f64(rd16(xb, ridx));
            double ref, got, e, u;
            if (f32var) {
                ref = xv * (double)cosf[i] + rot * (double)sinf[i];
            } else {
                double c = f16_to_f64(cosh[i]), s = f16_to_f64(sinh[i]);
                uint16_t p1 = f32_to_f16((float)(xv * c));
                uint16_t p2 = f32_to_f16((float)(rot * s));
                uint16_t py = f32_to_f16((float)(f16_to_f64(p1) + f16_to_f64(p2)));
                if (ho != py) ++bitbad;
                ref = f16_to_f64(py);
            }
            got = f16_to_f64(ho);
            e = got - ref;
            if (e < 0.0) e = -e;
            if (e > maxerr) maxerr = e;
            u = e / f16_ulp(ref);
            if (u > maxulp) maxulp = u;
        }
    }
    if (f32var) {
        printf("%s rope_%-3s rows=%2d task_us=%7.2f maxerr=%.6f maxulp=%.2f\n",
               maxulp <= 1.0 ? "OK  " : "FAIL", tag, rows, us, maxerr, maxulp);
        if (maxulp > 1.0) ++g_fail;
    } else {
        printf("%s rope_%-3s rows=%2d task_us=%7.2f bit_mismatch=%d maxulp=%.2f\n",
               bitbad == 0 ? "OK  " : "FAIL", tag, rows, us, bitbad, maxulp);
        if (bitbad != 0) ++g_fail;
    }
    free(xb); free(cs); free(out);
    return 0;
}

int main(void)
{
    static const int cases[] = { 4, 8, 16 };
    s600_ctx *ctx;
    uint8_t *img;
    size_t i;
    ctx = s600_open();
    img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        run_case(ctx, cases[i], 0, img);
        run_case(ctx, cases[i], 1, img);
    }
    s600_close(ctx);
    free(img);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
