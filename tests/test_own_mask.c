/* tests/test_own_mask.c -- board test for s600_own_causal_mask_f32.
 *
 * Builds the [T, kv_len] f32 causal mask on device (own 16x16 triangle VPU
 * kernel + runtime device copy engine) and compares every word against the
 * existing Python formula:
 *     mask[r][c] = (c <= past + r) ? 0.0f : -inf (0xFF800000)
 */
#include "s600own_mask.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static int check_case(uint32_t *dev_mask, int T, int kv_len, int past,
                      int iters, double *us_out)
{
    const size_t n = (size_t)T * (size_t)kv_len;
    double t0, t1;
    int r, c, bad = 0;
    /* poison so a missing zero-fill/row-copy shows up */
    for (size_t i = 0; i < n; ++i) dev_mask[i] = 0xDEADBEEFu;
    t0 = now_us();
    for (int it = 0; it < iters; ++it) {
        if (s600_own_causal_mask_f32(dev_mask, T, kv_len, past) != 0) {
            printf("FAIL mask call T=%d kv_len=%d past=%d rc!=0\n", T, kv_len,
                   past);
            return 1;
        }
    }
    t1 = now_us();
    if (us_out) *us_out = (t1 - t0) / (double)iters;
    for (r = 0; r < T; ++r) {
        for (c = 0; c < kv_len; ++c) {
            uint32_t want = (c <= past + r) ? 0x00000000u : 0xFF800000u;
            uint32_t got = dev_mask[(size_t)r * kv_len + c];
            if (got != want) {
                if (bad < 4)
                    printf("  mismatch r=%d c=%d got=%08x want=%08x\n", r, c,
                           got, want);
                ++bad;
            }
        }
    }
    printf("%s mask T=%2d kv_len=%4d past=%4d bits_mismatch=%d build_us=%.2f\n",
           bad ? "FAIL" : "OK  ", T, kv_len, past, bad, us_out ? *us_out : 0.0);
    return bad != 0;
}

int main(void)
{
    static const struct { int T, kv_len, past; } cases[] = {
        {16, 16, 0},   {16, 32, 0},   {16, 32, 16},  {16, 48, 0},
        {16, 48, 32},  {16, 64, 0},   {16, 64, 16},  {16, 64, 48},
        {16, 128, 0},  {16, 128, 16}, {16, 128, 112},
        {16, 256, 0},  {16, 256, 16}, {16, 256, 128}, {16, 256, 240},
        {16, 512, 0},  {16, 512, 16}, {16, 512, 496},
        {16, 1024, 0}, {16, 1024, 16}, {16, 1024, 1008},
        {16, 2048, 0}, {16, 2048, 16}, {16, 2048, 2032},
        {8, 8, 0},     {8, 16, 0},     {8, 16, 8},
        {1, 1, 0},     {1, 4, 0},      {1, 4, 3},
    };
    const size_t cap = 16u * 2048u * 4u;
    uint32_t *mask;
    int fails = 0;
    size_t i;

    if (!s600_own_causal_mask_available()) {
        printf("FAIL: causal mask builder not available\n");
        return 1;
    }
    if (s600_own_mask_tri_bufsize() != 1024u) {
        printf("FAIL: tri bufsize=%zu expected 1024\n",
               s600_own_mask_tri_bufsize());
        return 1;
    }
    if (s600_own_causal_mask_bufsize(16, 256) != 16u * 256u * 4u ||
        s600_own_causal_mask_bufsize(17, 256) != 0 ||
        s600_own_causal_mask_bufsize(16, 8) != 0) {
        printf("FAIL: bufsize/validation checks\n");
        return 1;
    }
    mask = (uint32_t *)s600_mem_alloc(cap, S600_MEM_FLAG_NON_CACHEABLE,
                                      S600_MEM_CAT_USER);
    if (!mask) {
        printf("FAIL: s600_mem_alloc %zu bytes\n", cap);
        return 1;
    }
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        int iters = (cases[i].kv_len >= 1024) ? 5 : 20;
        if (check_case(mask, cases[i].T, cases[i].kv_len, cases[i].past,
                       iters, NULL))
            ++fails;
    }
    /* correctness with timing on the two representative sizes */
    {
        double us = 0.0;
        if (check_case(mask, 16, 256, 128, 20, &us)) ++fails;
        if (check_case(mask, 16, 256, 240, 20, &us)) ++fails;
        if (check_case(mask, 16, 16, 0, 20, &us)) ++fails;
        if (check_case(mask, 16, 2048, 2032, 5, &us)) ++fails;
    }
    s600_mem_free(mask);
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
