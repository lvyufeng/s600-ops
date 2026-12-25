
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "s600ops.h"
#include "s600vpu.h"
#include "s600own_quant_mr2.h"
#include "s600own_quant_mr.h"

static uint32_t g_state = 0x1234567u;
static float urand(void)
{
    g_state = g_state * 1664525u + 1013904223u;
    return (float)((g_state >> 8) & 0xFFFFFF) / 16777216.0f;
}
static uint16_t f32_to_f16(float x)
{
    union { float f; uint32_t u; } v; v.f = x; uint32_t u = v.u;
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = (u >> 13) & 0x3FFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint16_t)exp << 10) | man);
}
static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, u;
    if (exp == 0) u = sign | (man << 13);
    else if (exp == 31) u = sign | 0x7F800000u | (man << 13);
    else u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    union { uint32_t u; float f; } v; v.u = u; return v.f;
}
static int rn_even(double x)
{
    double r = rint(x);
    int q = (int)r;
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

static int check(int K, int M, int hm)
{
    size_t xb = s600_own_quant_mr2_in_bytes(M, K);
    size_t ob = (size_t)M * (size_t)K;
    int H = K / 128;
    uint8_t *xh = (uint8_t *)calloc(1, xb);
    float *xf = (float *)malloc((size_t)M * K * sizeof(float));
    int8_t *rh = (int8_t *)malloc(ob), *rl = (int8_t *)malloc(ob);
    int8_t *gh = (int8_t *)malloc(ob), *gl = (int8_t *)malloc(ob);
    if (!xh || !xf || !rh || !rl || !gh || !gl) return 1;
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < K; ++i) {
            float v;
            if (r % 4 == 0) v = ((float)urand() - 0.5f) * 4.0f;
            else if (r % 4 == 1) v = 0.0f;
            else if (r % 4 == 2) v = ((float)urand() - 0.5f) * 2000.0f;
            else v = ((float)urand() - 0.5f) * 2e-3f;
            uint16_t h = f32_to_f16(v);
            memcpy(xh + ((size_t)r * K + i) * 2, &h, 2);
            xf[(size_t)r * K + i] = f16_to_f32(h);
        }
    double amax = 0.0;
    for (size_t i = 0; i < (size_t)M * K; ++i) {
        double a = fabs((double)xf[i]);
        if (a > amax) amax = a;
    }
    float s = (float)(amax / 32512.0);
    if (!(s > 0.0f)) s = 1.0f;
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < K; ++i) {
            double y = (double)xf[(size_t)r * K + i] / (double)s;
            int hi = rn_even(y / 256.0);
            int lo = rn_even(y - 256.0 * (double)hi);
            rh[(size_t)r * K + i] = (int8_t)hi;
            rl[(size_t)r * K + i] = (int8_t)lo;
        }
    s600_ctx *ctx = s600_open();
    if (!ctx) { printf("no ctx\n"); return 1; }
    uint8_t *xdev = s600_mem_alloc(xb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *hdev = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *ldev = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *buf = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    memcpy(xdev, xh, xb);
    double us = 0.0;
    int rc = hm ? s600_own_quant_f16_mr2_hm(ctx, M, K, s, xdev, hdev, ldev, &us)
                : s600_own_quant_f16_mr2(ctx, M, K, s, xdev, hdev, ldev, &us);
    if (rc != 0) { printf("FAIL MR2 M=%d K=%d hm=%d rc=%d\n", M, K, hm, rc); return 1; }
    s600_stream *st = s600_stream_create(ctx);
    s600_copy_seg_t seg = { buf, hdev, ob };
    s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st);
    memcpy(gh, buf, ob);
    seg.src = ldev;
    s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st);
    memcpy(gl, buf, ob);
    s600_stream_destroy(st);
    /* compare hi/lo in the requested layout */
    long bad_h = 0, bad_l = 0, pos_h = 0, pos_l = 0; int maxdh = 0, maxdl = 0;
    double se = 0.0, sx = 0.0, mx = 0.0;
    for (int r = 0; r < M; ++r)
        for (int h = 0; h < H; ++h)
            for (int j = 0; j < 128; ++j) {
                size_t di = hm ? ((size_t)h * M + r) * 128 + j
                               : ((size_t)r * K + h * 128 + j);
                size_t si = (size_t)r * K + h * 128 + j;
                int dh = (int)gh[di] - (int)rh[si];
                int dl = (int)gl[di] - (int)rl[si];
                if (dh) { bad_h++; if (abs(dh) > maxdh) maxdh = abs(dh); }
                else if (dl) { bad_l++; if (abs(dl) > maxdl) maxdl = abs(dl); }
                /* when hi differs by one (tie), lo may shift by ~256 and
                 * still reconstruct the same x; count those separately. */
                if (dh && dl) pos_l++;
                double xhat = (double)s * (256.0 * gh[di] + gl[di]);
                double e = xhat - xf[si];
                se += e * e; sx += (double)xf[si] * (double)xf[si];
                if (fabs(e) > mx) mx = fabs(e);
            }
    double rel = sx > 0 ? sqrt(se / sx) : 0.0;
    int ok = (maxdh <= 1 && maxdl <= 1 && rel < 5e-4);
    printf("%s MR2%s M=%d K=%d s=%.6g task_us=%7.2f relL2=%.3g maxabs=%.3g hi_diff=%ld(maxd=%d) leq_hi_lo_diff=%ld(maxd=%d) hi_shift=%ld\n",
           ok ? "OK  " : "FAIL", hm ? "_hm" : "", M, K, s, us, rel, mx,
           bad_h, maxdh, bad_l, maxdl, pos_l);
    s600_mem_free(xdev); s600_mem_free(hdev); s600_mem_free(ldev); s600_mem_free(buf);
    s600_close(ctx);
    free(xh); free(xf); free(rh); free(rl); free(gh); free(gl);
    return ok ? 0 : 1;
}

static int permed(int h, int H)
{
    if (H < 4) return h;
    if ((h & 3) == 1) return h + 1;
    if ((h & 3) == 2) return h - 1;
    return h;
}

static int check_p(int K, int M)
{
    size_t xb = s600_own_quant_mr2_in_bytes(M, K);
    size_t ob = (size_t)M * (size_t)K;
    int H = K / 128;
    uint8_t *xh = (uint8_t *)calloc(1, xb);
    int8_t *h1 = (int8_t *)malloc(ob), *l1 = (int8_t *)malloc(ob);
    int8_t *h2 = (int8_t *)malloc(ob), *l2 = (int8_t *)malloc(ob);
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < K; ++i) {
            float v = ((float)urand() - 0.5f) * 4.0f;
            uint16_t h = f32_to_f16(v);
            memcpy(xh + ((size_t)r * K + i) * 2, &h, 2);
        }
    s600_ctx *ctx = s600_open();
    uint8_t *xdev = s600_mem_alloc(xb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *d1 = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *d2 = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *d3 = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *d4 = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *buf = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    memcpy(xdev, xh, xb);
    float s = 0.031f;
    double u1 = 0.0, u2 = 0.0;
    int rc = s600_own_quant_f16_mr2_hm(ctx, M, K, s, xdev, d1, d3, &u1);
    if (rc == 0) rc = s600_own_quant_f16_mr2_hm_p(ctx, M, K, s, xdev, d2, d4, &u2);
    if (rc != 0) { printf("FAIL MR2p M=%d K=%d rc=%d\n", M, K, rc); return 1; }
    s600_stream *st = s600_stream_create(ctx);
    s600_copy_seg_t seg;
    seg.bytes = ob;
    seg.dst = buf; seg.src = d1; s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st); memcpy(h1, buf, ob);
    seg.src = d3; s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st); memcpy(l1, buf, ob);
    seg.src = d2; s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st); memcpy(h2, buf, ob);
    seg.src = d4; s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st); memcpy(l2, buf, ob);
    s600_stream_destroy(st);
    long bad = 0;
    for (int h = 0; h < H; ++h) {
        int oh = permed(h, H);
        for (int r = 0; r < M; ++r)
            for (int j = 0; j < 128; ++j) {
                size_t si = ((size_t)h * M + r) * 128 + j;
                size_t di = ((size_t)oh * M + r) * 128 + j;
                if (h1[si] != h2[di] || l1[si] != l2[di]) bad++;
            }
    }
    printf("%s MR2p M=%d K=%d task_us_hm=%7.2f task_us_p=%7.2f bad=%ld\n",
           bad == 0 ? "OK  " : "FAIL", M, K, u1, u2, bad);
    s600_mem_free(xdev); s600_mem_free(d1); s600_mem_free(d2);
    s600_mem_free(d3); s600_mem_free(d4); s600_mem_free(buf);
    s600_close(ctx); free(xh); free(h1); free(l1); free(h2); free(l2);
    return bad == 0 ? 0 : 1;
}

int main(void)
{
    int ok = 1;
    static const int ks[] = { 256, 1024, 2048 };
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); ++i) {
        ok &= (check(ks[i], 16, 0) == 0);
        ok &= (check(ks[i], 16, 1) == 0);
    }
    ok &= (check_p(2048, 16) == 0);
    ok &= (check_p(1024, 16) == 0);
    ok &= (check_p(256, 16) == 0);
    /* helpers: supported K, unsupported K, in_bytes consistency */
    {
        static const int hk[] = { 256, 1024, 2048 };
        for (size_t i = 0; i < sizeof(hk)/sizeof(hk[0]); ++i) {
            int K = hk[i];
            if (!s600_own_quant_mr2_supported(K)) ok = 0;
            if (!s600_own_quant_mr2_hm_supported(K)) ok = 0;
            if (s600_own_quant_mr2_in_bytes(16, K) == 0) ok = 0;
            if (s600_own_quant_mr2_in_bytes(16, K) !=
                s600_own_quant_mr2_hm_in_bytes(16, K)) ok = 0;
        }
        if (s600_own_quant_mr2_supported(128) != 0) ok = 0;
        if (s600_own_quant_mr2_supported(512) != 0) ok = 0;
        if (s600_own_quant_mr2_in_bytes(15, 1024) != 0) ok = 0;
        printf("helpers %s (K=256/1024/2048 supported, 128/512 rejected)\n",
               ok ? "OK" : "FAIL");
    }
    printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}
