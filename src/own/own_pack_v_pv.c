/* own_pack_v_pv.c -- PV B-block pack helper (copy-only, one copy job). */
#include "s600own_pack_v_pv.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PV_HEADS 8
#define PV_D 128
#define PV_KEYB 64
#define PV_BLK_BYTES (PV_HEADS * PV_KEYB * PV_D)   /* per term, per block */

size_t s600_own_quant_pack_v_pv_bytes(int L)
{
    int nblk;
    if (L <= 0) return 0;
    nblk = (L + PV_KEYB - 1) / PV_KEYB;
    return (size_t)nblk * 2u * (size_t)PV_BLK_BYTES;
}

size_t s600_own_pack_v_i8_blocks_bytes(int L)
{
    return s600_own_quant_pack_v_pv_bytes(L);
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

int s600_own_pack_v_i8_blocks(s600_ctx *ctx, int L,
                              const void *v_hi_dev, const void *v_lo_dev,
                              void *out_dev, double *us)
{
    int nblk, blk, t, h, n = 0;
    size_t nsegs, total;
    uint8_t *zero = NULL;
    s600_copy_seg_t *segs = NULL;
    s600_stream *st = NULL;
    int rc = 0;
    double t0;

    if (us) *us = 0.0;
    if (!ctx || !v_hi_dev || !v_lo_dev || !out_dev || L <= 0) return -1;
    nblk = (L + PV_KEYB - 1) / PV_KEYB;
    total = (size_t)nblk * 2u * (size_t)PV_BLK_BYTES;
    nsegs = (size_t)nblk * 16u + 16u;
    segs = (s600_copy_seg_t *)calloc(nsegs, sizeof(*segs));
    if (!segs) return -1;
    if ((L % PV_KEYB) != 0) {
        zero = (uint8_t *)s600_mem_alloc((size_t)PV_KEYB * PV_D, 0u,
                                         S600_MEM_CAT_ACTIVATION);
        if (!zero) { free(segs); return -1; }
        memset(zero, 0, (size_t)PV_KEYB * PV_D);
    }
    st = s600_stream_create(ctx);
    if (!st) { free(segs); if (zero) s600_mem_free(zero); return -1; }
    for (blk = 0; blk < nblk; ++blk) {
        int k0 = blk * PV_KEYB;
        int rows = L - k0;
        if (rows > PV_KEYB) rows = PV_KEYB;
        for (t = 0; t < 2; ++t) {
            const uint8_t *src = (const uint8_t *)(t == 0 ? v_hi_dev : v_lo_dev);
            for (h = 0; h < PV_HEADS; ++h) {
                size_t off = ((size_t)blk * 2u + (size_t)t) *
                             (size_t)PV_BLK_BYTES + (size_t)h *
                             (size_t)(PV_KEYB * PV_D);
                segs[n].dst = (uint8_t *)out_dev + off;
                segs[n].src = src + ((size_t)h * (size_t)L + (size_t)k0) * PV_D;
                segs[n].bytes = (size_t)rows * PV_D;
                ++n;
                if (rows < PV_KEYB) {
                    segs[n].dst = (uint8_t *)out_dev + off + (size_t)rows * PV_D;
                    segs[n].src = zero;
                    segs[n].bytes = (size_t)(PV_KEYB - rows) * PV_D;
                    ++n;
                }
            }
        }
    }
    t0 = now_us();
    s600_copy_segs_async(st, segs, (size_t)n);
    if (s600_stream_sync(st) != 0) rc = -1;
    if (us) *us = now_us() - t0;
    s600_stream_destroy(st);
    free(segs);
    if (zero) s600_mem_free(zero);
    (void)total;
    return rc;
}

int s600_own_quant_pack_v_pv(s600_ctx *ctx, int L,
                             const void *v_hi_dev, const void *v_lo_dev,
                             void *out_dev, double *us)
{
    return s600_own_pack_v_i8_blocks(ctx, L, v_hi_dev, v_lo_dev, out_dev, us);
}