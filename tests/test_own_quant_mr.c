
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "s600ops.h"
#include "s600vpu.h"
#include "s600own_quant_mr.h"

static uint32_t g_state = 123456789u;
static float urand(void)
{
    g_state = g_state * 1664525u + 1013904223u;
    return (float)((g_state >> 8) & 0xFFFFFF) / 16777216.0f;
}
static uint16_t f32_to_f16(float x)
{
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t u = v.u;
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
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) { u = sign | (man << 13); }
    else if (exp == 31) { u = sign | 0x7F800000u | (man << 13); }
    else { u = sign | ((exp + 127 - 15) << 23) | (man << 13); }
    union { uint32_t u; float f; } v; v.u = u; return v.f;
}
static int round_away(float x)
{
    double d = (double)x;
    int q = (int)(d < 0 ? d - 0.5 : d + 0.5);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

static int check(int K, float fscale, int M)
{
    size_t xb = s600_own_quant_mr_in_bytes(M, K);
    size_t ob = (size_t)M * (size_t)K;
    uint8_t *xh = (uint8_t *)calloc(1, xb);
    int8_t *ref = (int8_t *)malloc(ob), *got = (int8_t *)malloc(ob);
    if (!xh || !ref || !got) { fprintf(stderr, "oom\n"); return 1; }
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < K; ++i) {
            float v;
            if (r % 4 == 0) v = (float)urand() * 2.0f;
            else if (r % 4 == 1) v = 0.0f;
            else if (r % 4 == 2) v = (float)urand() * 1000.0f;
            else v = (float)urand() * 1e-3f;
            uint16_t h = f32_to_f16(v);
            memcpy(xh + ((size_t)r * K + i) * 2, &h, 2);
            float f = f16_to_f32(h);
            ref[(size_t)r * K + i] = (int8_t)round_away(f / fscale);
        }
    s600_ctx *ctx = s600_open();
    if (!ctx) { printf("no ctx\n"); return 1; }
    uint8_t *xdev = s600_mem_alloc(xb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *odev = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *obuf = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    if (!xdev || !odev || !obuf) { printf("alloc fail\n"); return 1; }
    memcpy(xdev, xh, xb);
    double us = 0.0;
    int rc = s600_own_quant_f16_mr(ctx, M, K, fscale, xdev, odev, &us);
    if (rc != 0) {
        printf("FAIL MR K=%d rc=%d\n", K, rc);
        return 1;
    }
    s600_stream *st = s600_stream_create(ctx);
    s600_copy_seg_t seg = { obuf, odev, ob };
    s600_copy_segs_async(st, &seg, 1);
    s600_stream_sync(st);
    s600_stream_destroy(st);
    memcpy(got, obuf, ob);
    int bad = 0, maxd = 0;
    for (size_t i = 0; i < ob; ++i) {
        int d = (int)got[i] - (int)ref[i];
        if (d) { bad++; if (d < 0) d = -d; if (d > maxd) maxd = d; }
    }
    printf("%s MR M=%d K=%d task_us=%7.2f diff=%4d maxdiff=%d\n",
           (maxd <= 1) ? "OK  " : "FAIL", M, K, us, bad, maxd);
    if (maxd > 1) {
        for (int r = 0; r < M; ++r) {
            int rb = 0, first = -1, last = -1;
            for (int i = 0; i < K; ++i) {
                int d = (int)got[(size_t)r * K + i] - (int)ref[(size_t)r * K + i];
                if (d) { rb++; if (first < 0) first = i; last = i; }
            }
            if (rb) {
                printf("     row %2d diff=%d first=%d last=%d got[0..7]=", r, rb, first, last);
                for (int i = 0; i < 8; ++i) printf(" %d", (int)got[(size_t)r * K + i]);
                printf(" ref=");
                for (int i = 0; i < 8; ++i) printf(" %d", (int)ref[(size_t)r * K + i]);
                printf("\n");
            }
        }
    }
    s600_mem_free(xdev); s600_mem_free(odev); s600_mem_free(obuf);
    s600_close(ctx);
    free(xh); free(ref); free(got);
    return maxd <= 1 ? 0 : 1;
}


static int check_hm(int K, float fscale, int M)
{
    size_t xb = s600_own_quant_mr_in_bytes(M, K);
    size_t ob = (size_t)M * (size_t)K;
    int H = K / 128;
    uint8_t *xh = (uint8_t *)calloc(1, xb);
    int8_t *ref = (int8_t *)malloc(ob), *got = (int8_t *)malloc(ob);
    if (!xh || !ref || !got) return 1;
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < K; ++i) {
            float v = ((r + i) & 1) ? ((float)urand() - 0.5f) * 2.0f
                                    : ((float)urand() - 0.5f) * 4.0f;
            uint16_t h = f32_to_f16(v);
            memcpy(xh + ((size_t)r * K + i) * 2, &h, 2);
            ref[(size_t)r * K + i] = (int8_t)round_away(f16_to_f32(h) / fscale);
        }
    s600_ctx *ctx = s600_open();
    uint8_t *xdev = s600_mem_alloc(xb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *odev = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *obuf = s600_mem_alloc(ob, 0, S600_MEM_CAT_ACTIVATION);
    memcpy(xdev, xh, xb);
    double us = 0.0;
    int rc = s600_own_quant_f16_mr_hm(ctx, M, K, fscale, xdev, odev, &us);
    if (rc != 0) { printf("FAIL HM M=%d K=%d rc=%d\n", M, K, rc); return 1; }
    s600_stream *st = s600_stream_create(ctx);
    s600_copy_seg_t seg = { obuf, odev, ob };
    s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st);
    s600_stream_destroy(st);
    memcpy(got, obuf, ob);
    int bad = 0, maxd = 0;
    for (int h = 0; h < H; ++h)
        for (int r = 0; r < M; ++r)
            for (int j = 0; j < 128; ++j) {
                int d = (int)got[((size_t)h * M + r) * 128 + j]
                      - (int)ref[(size_t)r * K + h * 128 + j];
                if (d) { bad++; if (d < 0) d = -d; if (d > maxd) maxd = d; }
            }
    printf("%s HM M=%d K=%d task_us=%7.2f diff=%4d maxdiff=%d\n",
           (maxd <= 1) ? "OK  " : "FAIL", M, K, us, bad, maxd);
    s600_mem_free(xdev); s600_mem_free(odev); s600_mem_free(obuf);
    s600_close(ctx); free(xh); free(ref); free(got);
    return maxd <= 1 ? 0 : 1;
}

int main(void)
{
    int ok = 1;
    static const int ks[] = { 128, 256, 512, 1024, 2048 };
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); ++i)
        ok &= (check(ks[i], 0.0625f, 16) == 0);
    /* probs-like M=256: R=128 variant for K=256/512 (2 tasks) and R=16
     * groups for K=1024; check multi-group path too. */
    ok &= (check(256, 0.0625f, 256) == 0);
    ok &= (check(512, 0.0625f, 256) == 0);
    ok &= (check(1024, 0.0625f, 256) == 0);
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); ++i)
        ok &= (check_hm(ks[i], 0.0625f, 16) == 0);
    ok &= (check_hm(512, 0.0625f, 256) == 0);
    /* hm vs dense byte-identity: hm[h][r][j] == dense[r][h*128+j], and the
     * dense path is already verified above; also check helper functions. */
    {
        static const int hks[] = { 128, 256, 512, 1024, 2048 };
        for (size_t i = 0; i < sizeof(hks)/sizeof(hks[0]); ++i)
            if (!s600_own_quant_mr_hm_supported(hks[i]) ||
                s600_own_quant_mr_hm_in_bytes(16, hks[i]) !=
                s600_own_quant_mr_in_bytes(16, hks[i])) ok = 0;
        if (s600_own_quant_mr_hm_supported(96) != 0) ok = 0;
    }
    printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}
