/* test_own_rmsnorm.c -- board test for the self-reversed fused rmsnorm_f16
 * VPU kernel (s600_own_rmsnorm_*).
 *
 * y = x * w / sqrt(mean(x^2) + eps), eps = 2^-14 (kernel's f16 epsilon).
 * Checks every emitted bucket (single-row d=128/256/512/1024 and batched
 * D=128 rows=4/8/16) against a double-precision reference and reports the
 * on-device task time.
 */
#include "s600own.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN
#define EPS 6.103515625e-05
#define MAX_ERR 0.02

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

static int run_case(s600_ctx *ctx, int d, int rows, uint8_t *img)
{
    s600_kernel_t k;
    size_t bs = s600_own_rmsnorm_rows_bufsize(d, rows);
    uint8_t *xb, *wb, *out;
    const void *ins[2];
    int rc, i, r, nin = 0;
    double maxerr = 0.0, us = 0.0;

    if (bs == 0 || s600_own_rmsnorm_make_rows(d, rows, &k, img) != 0) {
        printf("FAIL d=%d rows=%d: make failed\n", d, rows);
        return 1;
    }
    xb = xalign(bs);
    wb = xalign(bs);
    out = xalign(bs);
    for (i = 0; i < (int)(bs / 2); ++i) {
        uint16_t hx = f32_to_f16((float)urand() * 2.0);
        uint16_t hw = f32_to_f16((float)(0.5 + 0.5 * urand()));
        xb[i * 2] = (uint8_t)(hx & 0xFF);
        xb[i * 2 + 1] = (uint8_t)(hx >> 8);
        wb[i * 2] = (uint8_t)(hw & 0xFF);
        wb[i * 2 + 1] = (uint8_t)(hw >> 8);
        out[i * 2] = out[i * 2 + 1] = 0;
    }
    for (i = 0; i < (int)k.nbufs; ++i)
        if (k.bufs[i].usage == S600_USAGE_IN) ++nin;
    ins[0] = xb;
    ins[1] = wb;
    rc = s600_run(ctx, &k, ins, (size_t)nin, out, bs, &us);
    s600_reset(ctx);
    if (rc != 0) {
        printf("FAIL d=%d rows=%d: s600_run rc=%d\n", d, rows, rc);
        free(xb); free(wb); free(out);
        return 1;
    }
    for (r = 0; r < rows; ++r) {
        double ss = 0.0, rstd;
        for (i = 0; i < d; ++i) {
            uint16_t hx = (uint16_t)(xb[(r * d + i) * 2] | (xb[(r * d + i) * 2 + 1] << 8));
            double v = f16_to_f64(hx);
            ss += v * v;
        }
        rstd = 1.0 / __builtin_sqrt(ss / (double)d + EPS);
        for (i = 0; i < d; ++i) {
            int j = r * d + i;
            uint16_t hx = (uint16_t)(xb[j * 2] | (xb[j * 2 + 1] << 8));
            uint16_t hw = (uint16_t)(wb[j * 2] | (wb[j * 2 + 1] << 8));
            uint16_t ho = (uint16_t)(out[j * 2] | (out[j * 2 + 1] << 8));
            double ref = f16_to_f64(hx) * rstd * f16_to_f64(hw);
            double got = f16_to_f64(ho);
            double e = got - ref;
            if (e < 0.0) e = -e;
            if (e > maxerr) maxerr = e;
        }
    }
    printf("%s d=%4d rows=%2d buf=%5zu task_us=%7.2f maxerr=%.5f\n",
           maxerr <= MAX_ERR ? "OK  " : "FAIL", d, rows, bs, us, maxerr);
    if (maxerr > MAX_ERR) ++g_fail;
    free(xb); free(wb); free(out);
    return maxerr > MAX_ERR;
}

int main(int argc, char **argv)
{
    static const int cases[][2] = {
        {128, 1}, {256, 1}, {512, 1}, {1024, 1},
        {128, 4}, {128, 8}, {128, 16},
    };
    s600_ctx *ctx;
    uint8_t *img;
    size_t i;
    ctx = s600_open();
    img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc > 2) {
        run_case(ctx, atoi(argv[1]), atoi(argv[2]), img);
    } else {
        for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
            run_case(ctx, cases[i][0], cases[i][1], img);
    }
    s600_close(ctx);
    free(img);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
