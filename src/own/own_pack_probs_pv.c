/* own_pack_probs_pv.c -- pack isa2 2-term probs into PV A slots (copy-only). */
#include "s600own_pack_probs_pv.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static int nblk_for(int L)
{
    return L > 0 ? (L + 63) / 64 : 0;
}

size_t s600_own_pack_probs_i8_pv_l_bytes(int T, int L)
{
    if (T <= 0) return 0;
    return (size_t)nblk_for(L) * 48u * (size_t)T * 64u;
}

size_t s600_own_pack_probs_i8_pv_bytes(int T, int L)
{
    return s600_own_pack_probs_i8_pv_l_bytes(T, L > 64 ? 64 : L);
}

static int pack_core(s600_ctx *ctx, int T, int H, int Lpad, int L,
                     const void *probs, void *pv_a, void *scale_out,
                     double *us)
{
    int nblk, b, h, m, r, q;
    size_t block_bytes, total, nsegs, n = 0;
    uint8_t *zero = NULL;
    s600_copy_seg_t *segs = NULL;
    s600_stream *st = NULL;
    int rc = 0;
    double t0;

    if (us) *us = 0.0;
    if (!ctx || !probs || !pv_a || !scale_out || T <= 0 || H <= 0 || Lpad <= 0)
        return -1;
    nblk = nblk_for(L);
    if (nblk <= 0) return -1;
    block_bytes = 48u * (size_t)T * 64u;
    total = (size_t)nblk * block_bytes;
    nsegs = (size_t)nblk * (size_t)H * (size_t)T * 6u + (size_t)H * (size_t)T + 4u;
    segs = (s600_copy_seg_t *)calloc(nsegs, sizeof(*segs));
    if (!segs) return -1;
    zero = (uint8_t *)s600_mem_alloc(64u, 0u, S600_MEM_CAT_ACTIVATION);
    if (!zero) { free(segs); return -1; }
    memset(zero, 0, 64u);
    st = s600_stream_create(ctx);
    if (!st) { free(segs); s600_mem_free(zero); return -1; }

    for (b = 0; b < nblk; ++b) {
        int n0 = b * 64;
        int valid = Lpad - n0;
        size_t bbase = (size_t)b * block_bytes;
        if (valid > 64) valid = 64;
        if (valid < 0) valid = 0;
        for (h = 0; h < H; ++h) {
            for (m = 0; m < T; ++m) {
                r = h * T + m;
                {
                    const uint8_t *row = (const uint8_t *)probs +
                                         (size_t)r * 4u * (size_t)Lpad;
                    int t;
                    for (t = 0; t < 3; ++t) {
                        const uint8_t *src = row + (t == 2 ? 2 * Lpad : 0) + n0;
                        size_t dst = bbase + ((size_t)(3 * h + t) * (size_t)T +
                                              (size_t)m) * 64u;
                        if (valid > 0) {
                            segs[n].dst = (uint8_t *)pv_a + dst;
                            segs[n].src = src;
                            segs[n].bytes = (size_t)valid;
                            ++n;
                        }
                        if (valid < 64) {
                            segs[n].dst = (uint8_t *)pv_a + dst + (size_t)valid;
                            segs[n].src = zero;
                            segs[n].bytes = (size_t)(64 - valid);
                            ++n;
                        }
                    }
                }
            }
        }
    }
    for (r = 0; r < H * T; ++r) {
        const uint8_t *row = (const uint8_t *)probs +
                             (size_t)r * 4u * (size_t)Lpad;
        segs[n].dst = (uint8_t *)scale_out + (size_t)r * 4u;
        segs[n].src = row + (size_t)Lpad;
        segs[n].bytes = 4u;
        ++n;
    }
    t0 = now_us();
    s600_copy_segs_async(st, segs, n);
    if (s600_stream_sync(st) != 0) rc = -1;
    if (us) *us = now_us() - t0;
    s600_stream_destroy(st);
    free(segs);
    s600_mem_free(zero);
    (void)total;
    return rc;
}

int s600_own_pack_probs_i8_pv(s600_ctx *ctx, int T, int H, int Lpad,
                              const void *probs_i8_dev, void *pv_a_dev,
                              void *scale_out_dev, double *us)
{
    int L = Lpad >= 64 ? 64 : Lpad;
    return pack_core(ctx, T, H, Lpad, L, probs_i8_dev, pv_a_dev,
                     scale_out_dev, us);
}

int s600_own_pack_probs_i8_pv_l(s600_ctx *ctx, int T, int H, int Lpad, int L,
                                const void *probs_i8_dev, void *pv_a_dev,
                                void *scale_out_dev, double *us)
{
    return pack_core(ctx, T, H, Lpad, L, probs_i8_dev, pv_a_dev,
                     scale_out_dev, us);
}