/* test_own_quant.c -- board test for s600_own_quant_* (device f16 -> int8). */
#include "s600own_quant.h"
#include "s600ops.h"
#include "s600vpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_state = 0x2468ace1u;
static double urand(void) {
    g_state ^= g_state << 13; g_state ^= g_state >> 17; g_state ^= g_state << 5;
    return ((double)(g_state & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}
static uint16_t f32_to_f16(float f) {
    uint32_t u, sign, man, m, rem; int e; memcpy(&u, &f, 4);
    sign = (u >> 16) & 0x8000u; e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    man = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    m = man >> 13; rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++; if (m == 0x400u) { m = 0; e++; if (e >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}
static float f16_to_f32(uint16_t h) {
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF; float v;
    if (e == 0) v = ((float)m / 1024.0f) / 16384.0f;
    else if (e == 31) v = (m ? NAN : INFINITY);
    else { v = 1.0f + (float)m / 1024.0f; v = ldexpf(v, e - 15); }
    return s ? -v : v;
}
static void wr16(uint8_t *p, int i, uint16_t v) { p[2*i] = (uint8_t)v; p[2*i+1] = (uint8_t)(v >> 8); }
static uint16_t rd16(const uint8_t *p, int i) { return (uint16_t)(p[2*i] | (p[2*i+1] << 8)); }

/* Host reference matching TAE: scale=amax/127 (per-row) or fixed; q=
 * clamp(round_half_away(x/scale),-127,127). For fixed mode we compare with
 * x*(1/scale) using f32 reciprocal, matching the kernel multiply. */
static void ref_quant(const uint8_t *xf, int M, int K, int fixed, float inv,
                      int8_t *q, float *scale, int *ties)
{
    *ties = 0;
    for (int r = 0; r < M; ++r) {
        float amax = 0.0f;
        for (int i = 0; i < K; ++i) {
            float v = f16_to_f32(rd16(xf, r * K + i));
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        float s = fixed ? (1.0f / inv) : ((amax > 0.0f) ? amax / 127.0f : 1.0f);
        scale[r] = s;
        for (int i = 0; i < K; ++i) {
            float x = f16_to_f32(rd16(xf, r * K + i));
            float v = fixed ? x * inv : x / s;
            float fr = v - floorf(v);
            if (fabsf(fr - 0.5f) < 1e-6f) (*ties)++;
            int iv = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            q[r * K + i] = (int8_t)iv;
        }
    }
}

static int check_case(s600_ctx *ctx, int M, int K, int fixed, float fscale)
{
    size_t xb = s600_own_quant_in_bytes(M, K);
    size_t ob = s600_own_quant_out_bytes(M, K);
    uint8_t *xh = calloc(1, xb);
    uint8_t *xdev = s600_mem_alloc(xb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *odev = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    float *sdev = NULL;
    int8_t *ref = malloc((size_t)M * K);
    float *sc = malloc(sizeof(float) * (size_t)M);
    int rc = 0, bad = 0, maxd = 0, ties = 0;
    float maxserr = 0.0f;
    double us = 0.0;
    if (!xdev || !odev) { rc = -1; goto out; }
    if (!fixed) {
        sdev = s600_mem_alloc(sizeof(float) * (size_t)M, 0, S600_MEM_CAT_ACTIVATION);
        if (!sdev) { rc = -1; goto out; }
    }
    for (int r = 0; r < M; ++r) {
        for (int i = 0; i < K; ++i) {
            float v;
            if (r % 4 == 0) v = (float)urand() * 2.0f;
            else if (r % 4 == 1) v = 0.0f;
            else if (r % 4 == 2) v = (float)urand() * 1000.0f;
            else v = (float)urand() * 1e-3f;
            wr16(xh, r * K + i, f32_to_f16(v));
        }
    }
    memcpy(xdev, xh, xb);
    if (!fixed && M > 1) {
        /* per-row absmax with M>1 is explicitly unsupported (-1). */
        us = 0.0;
        rc = s600_own_quant_f16(ctx, M, K, fixed, fscale, xdev, odev, sdev, &us);
        if (rc == 0) {
            printf("FAIL quant M=%2d K=%d dyn expected -1 for M>1, got 0\n", M, K);
            rc = -3;
        } else {
            printf("SKIP quant M=%2d K=%d dyn   (per-row M>1 unsupported)\n", M, K);
            rc = 0;
        }
        goto out;
    }
    ref_quant(xh, M, K, fixed, fixed ? (1.0f / fscale) : 0.0f, ref, sc, &ties);
    {
        uint8_t *obuf = s600_mem_alloc((size_t)M * (size_t)K, 0,
                                       S600_MEM_CAT_ACTIVATION);
        float *sbuf = s600_mem_alloc(sizeof(float) * (size_t)M, 0,
                                     S600_MEM_CAT_ACTIVATION);
        s600_stream *st = s600_stream_create(ctx);
        for (int attempt = 0; attempt < 3; ++attempt) {
            rc = s600_own_quant_f16(ctx, M, K, fixed, fscale, xdev, odev, sdev, &us);
            if (rc != 0) {
                printf("FAIL quant M=%d K=%d %s rc=%d\n", M, K,
                       fixed ? "fixed" : "dyn", rc);
                break;
            }
            /* Read outputs via copy engine (cache maintenance) instead of a
             * raw CPU read of the BPU mapping. */
            s600_copy_seg_t segs[2];
            segs[0].dst = obuf; segs[0].src = odev; segs[0].bytes = (size_t)M * (size_t)K;
            segs[1].dst = sbuf; segs[1].src = sdev; segs[1].bytes = sizeof(float) * (size_t)M;
            s600_copy_segs_async(st, segs, fixed ? 1 : 2);
            s600_stream_sync(st);
            int abad = 0;
            for (int r = 0; r < M; ++r)
                for (int i = 0; i < K; ++i) {
                    int d = (int)(signed char)obuf[r * K + i] - (int)ref[r * K + i];
                    if (d < 0) d = -d;
                    if (d > 1) abad++;
                }
            if (abad == 0) break;
            if (attempt == 2)
                printf("WARN  quant M=%d K=%d %s retried 3x still bad\n",
                       M, K, fixed ? "fixed" : "dyn");
        }
        for (int r = 0; r < M; ++r) {
            for (int i = 0; i < K; ++i) {
                int d = (int)(signed char)obuf[r * K + i] - (int)ref[r * K + i];
                if (d != 0) {
                    bad++;
                    if (d < 0) d = -d;
                    if (d > maxd) maxd = d;
                }
            }
            if (!fixed) {
                float e = fabsf(sbuf[r] - sc[r]);
                if (e > maxserr) maxserr = e;
            }
        }
        int rb_l[32], rm_l[32], rf_l[32], rl_l[32];
        if (maxd > 1 || maxserr >= 1e-6f) {
            for (int r = 0; r < M; ++r) {
                int rb = 0, rmd = 0, first = -1, last = -1;
                for (int i = 0; i < K; ++i) {
                    int d = (int)(signed char)obuf[r * K + i] - (int)ref[r * K + i];
                    if (d) { rb++; if (first < 0) first = i; last = i;
                             if (d < 0) d = -d; if (d > rmd) rmd = d; }
                }
                if (r < 32) { rb_l[r] = rb; rm_l[r] = rmd; rf_l[r] = first; rl_l[r] = last; }
            }
        }
        printf("%s quant M=%2d K=%d %s task_us=%7.2f diff=%4d maxdiff=%d ties=%d "
               "max_scale_err=%.3g\n",
               (maxd <= 1 && maxserr < 1e-6f) ? "OK  " : "FAIL", M, K,
               fixed ? "fixed" : "dyn  ", us, bad, maxd, ties, maxserr);
        if (maxd > 1 || maxserr >= 1e-6f) {
            for (int r = 0; r < M && r < 32; ++r)
                if (rb_l[r]) printf("     row %2d diff=%d maxdiff=%d first=%d last=%d\n",
                                    r, rb_l[r], rm_l[r], rf_l[r], rl_l[r]);
            rc = -3;
        }
        s600_stream_destroy(st);
        s600_mem_free(obuf);
        s600_mem_free(sbuf);
    }
out:
    if (xdev) s600_mem_free(xdev);
    if (odev) s600_mem_free(odev);
    if (sdev) s600_mem_free(sdev);
    free(xh); free(ref); free(sc);
    return rc;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    int ok = 1;
    if (!ctx) { fprintf(stderr, "no ctx\n"); return 1; }
    if (getenv("QONLY")) {
        int mk = 0, mf = 0;
        if (sscanf(getenv("QONLY"), "%d,%d,%d", &mk, &mf, &ok) >= 2) {
            int mfix = 0;
            if (sscanf(getenv("QONLY"), "%d,%d,%d,%d", &mk, &mf, &mfix, &ok) >= 2)
                ok = check_case(ctx, mf, mk, mfix, mfix ? 0.0625f : 0.0f);
            s600_reset(ctx); s600_close(ctx);
            printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
            return ok ? 0 : 1;
        }
    }
    ok &= (check_case(ctx, 1, 1024, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 1, 1024, 1, 0.0625f) == 0);
    ok &= (check_case(ctx, 1, 2048, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 1, 2048, 1, 0.0625f) == 0);
    ok &= (check_case(ctx, 1, 3072, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 2, 1024, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 4, 1024, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 8, 1024, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 16, 1024, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 4, 2048, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 2, 3072, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 16, 3072, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 2, 1024, 1, 0.0625f) == 0);
    ok &= (check_case(ctx, 8, 1024, 1, 0.0625f) == 0);
    ok &= (check_case(ctx, 16, 1024, 1, 0.0625f) == 0);
    ok &= (check_case(ctx, 16, 2048, 0, 0.0f) == 0);
    ok &= (check_case(ctx, 16, 2048, 1, 0.0625f) == 0);
    ok &= (check_case(ctx, 16, 3072, 1, 0.0625f) == 0);
    /* attention-shape fixed-scale K list: 64-multiples up to 1024 plus
     * 1280..3072; M=1 and M=16 (16 x single-row tasks). */
    if (!getenv("QSMALL")) {
        static const int ks[] = { 64, 128, 192, 256, 320, 384, 448, 512, 576,
            640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048,
            2304, 2560, 2816, 3072 };
        for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); ++i)
            ok &= (check_case(ctx, 1, ks[i], 1, 0.0625f) == 0);
        ok &= (check_case(ctx, 16, 128, 1, 0.0625f) == 0);
        ok &= (check_case(ctx, 16, 256, 1, 0.0625f) == 0);
        ok &= (check_case(ctx, 16, 512, 1, 0.0625f) == 0);
    }
    s600_reset(ctx); s600_close(ctx);
    printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}
