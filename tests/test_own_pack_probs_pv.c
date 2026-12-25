#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "s600ops.h"
#include "s600vpu.h"
#include "s600own_pack_probs_pv.h"

static int check(int T, int H, int Lpad, int L, int use_l)
{
    int nblk = (L + 63) / 64;
    size_t rowb = (size_t)Lpad * 4u;
    size_t nb = (size_t)H * (size_t)T * rowb;
    size_t outb = (size_t)nblk * 48u * (size_t)T * 64u;
    size_t scb = (size_t)H * (size_t)T * 4u;
    uint8_t *src = (uint8_t *)calloc(1, nb);
    int8_t *got = (int8_t *)malloc(outb);
    float *sgot = (float *)malloc(scb);
    float *sref = (float *)malloc(scb);
    for (int h = 0; h < H; ++h)
        for (int m = 0; m < T; ++m) {
            int r = h * T + m;
            uint8_t *row = src + (size_t)r * rowb;
            for (int n = 0; n < Lpad; ++n) {
                if (n < L) {
                    row[n] = (uint8_t)((h * 31 + m * 7 + n * 3) & 0xFF);
                    row[2 * Lpad + n] = (uint8_t)((h * 17 + m * 13 + n * 5 + 1) & 0xFF);
                } else {
                    row[n] = 0;
                    row[2 * Lpad + n] = 0;
                }
            }
            float s = 0.01f * (float)(r + 1);
            sref[r] = s;
            for (int j = 0; j < Lpad / 4; ++j)
                memcpy(row + Lpad + 4 * j, &s, 4);
            memset(row + 3 * Lpad, 0xAA, (size_t)Lpad);   /* unused must be ignored */
        }
    s600_ctx *ctx = s600_open();
    uint8_t *dsrc = s600_mem_alloc(nb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *dout = s600_mem_alloc(outb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *dsc = s600_mem_alloc(scb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *rd = s600_mem_alloc(outb > scb ? outb : scb, 0, S600_MEM_CAT_ACTIVATION);
    memcpy(dsrc, src, nb);
    double us = 0.0;
    int rc = use_l ? s600_own_pack_probs_i8_pv_l(ctx, T, H, Lpad, L, dsrc, dout, dsc, &us)
                   : s600_own_pack_probs_i8_pv(ctx, T, H, Lpad, dsrc, dout, dsc, &us);
    if (rc != 0) { printf("FAIL PROBS T=%d L=%d rc=%d\n", T, L, rc); return 1; }
    s600_stream *st = s600_stream_create(ctx);
    s600_copy_seg_t seg = { rd, dout, outb };
    s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st);
    memcpy(got, rd, outb);
    seg.src = dsc; seg.bytes = scb;
    s600_copy_segs_async(st, &seg, 1); s600_stream_sync(st);
    memcpy(sgot, rd, scb);
    s600_stream_destroy(st);
    long bad = 0, bads = 0, badz = 0;
    for (int b = 0; b < nblk; ++b)
        for (int h = 0; h < H; ++h)
            for (int t = 0; t < 3; ++t)
                for (int m = 0; m < T; ++m)
                    for (int k = 0; k < 64; ++k) {
                        int col = b * 64 + k;
                        size_t oi = ((size_t)b * 48u + (size_t)(3 * h + t)) *
                                    ((size_t)T * 64u) + (size_t)m * 64u + (size_t)k;
                        int exp = 0;
                        if (col < L) {
                            int r = h * T + m;
                            int8_t v = (t == 2)
                                ? (int8_t)src[(size_t)r * rowb + 2 * Lpad + col]
                                : (int8_t)src[(size_t)r * rowb + col];
                            exp = (int)v;
                        } else if (got[oi] != 0) badz++;
                        if ((int)got[oi] != exp) bad++;
                    }
    for (int r = 0; r < H * T; ++r) {
        if (memcmp(&sgot[r], &sref[r], 4) != 0) bads++;
    }
    printf("%s PROBS%s T=%d H=%d Lpad=%d L=%d nblk=%d out=%zu task_us=%7.2f bad=%ld bad_scale=%ld pad_nonzero=%ld\n",
           (bad == 0 && bads == 0 && badz == 0) ? "OK  " : "FAIL",
           use_l ? "_l" : "", T, H, Lpad, L, nblk, outb, us, bad, bads, badz);
    s600_mem_free(dsrc); s600_mem_free(dout); s600_mem_free(dsc); s600_mem_free(rd);
    s600_close(ctx);
    free(src); free(got); free(sgot); free(sref);
    return (bad == 0 && bads == 0 && badz == 0) ? 0 : 1;
}

int main(void)
{
    int ok = 1;
    ok &= (check(16, 16, 256, 16, 0) == 0);   /* L16: nblk=1 via _pv */
    ok &= (check(16, 16, 256, 16, 1) == 0);   /* L16 via _l */
    ok &= (check(16, 16, 256, 70, 1) == 0);   /* L70: nblk=2, second block partial */
    ok &= (check(16, 16, 256, 256, 1) == 0);  /* L256: nblk=4 */
    printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}
