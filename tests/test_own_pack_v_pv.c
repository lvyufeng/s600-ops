#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "s600ops.h"
#include "s600vpu.h"
#include "s600own_pack_v_pv.h"

static int check(int L)
{
    int nblk = (L + 63) / 64;
    size_t inb = (size_t)8 * (size_t)L * 128u;
    size_t outb = s600_own_pack_v_i8_blocks_bytes(L);
    if (outb != (size_t)nblk * 2u * 8u * 64u * 128u) {
        printf("FAIL PV L=%d size=%zu\n", L, outb);
        return 1;
    }
    uint8_t *vh = (uint8_t *)malloc(inb), *vl = (uint8_t *)malloc(inb);
    int8_t *got = (int8_t *)malloc(outb);
    for (size_t i = 0; i < inb; ++i) {
        vh[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
        vl[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);
    }
    s600_ctx *ctx = s600_open();
    uint8_t *dhi = s600_mem_alloc(inb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *dlo = s600_mem_alloc(inb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *dout = s600_mem_alloc(outb, 0, S600_MEM_CAT_ACTIVATION);
    uint8_t *rd = s600_mem_alloc(outb, 0, S600_MEM_CAT_ACTIVATION);
    memcpy(dhi, vh, inb);
    memcpy(dlo, vl, inb);
    double us = 0.0, us2 = 0.0;
    int rc = s600_own_pack_v_i8_blocks(ctx, L, dhi, dlo, dout, &us);
    if (rc == 0)
        rc = s600_own_pack_v_i8_blocks(ctx, L, dhi, dlo, dout, &us2);
    if (rc != 0) { printf("FAIL PV L=%d rc=%d\n", L, rc); return 1; }
    s600_stream *st = s600_stream_create(ctx);
    s600_copy_seg_t seg = { rd, dout, outb };
    s600_copy_segs_async(st, &seg, 1);
    s600_stream_sync(st);
    s600_stream_destroy(st);
    memcpy(got, rd, outb);
    long bad = 0, badz = 0;
    for (int b = 0; b < nblk; ++b)
        for (int t = 0; t < 2; ++t)
            for (int g = 0; g < 8; ++g)
                for (int k = 0; k < 64; ++k) {
                    int key = b * 64 + k;
                    for (int d = 0; d < 128; ++d) {
                        size_t oi = ((size_t)b * 2 + t) * (8u * 64 * 128)
                                  + (size_t)g * (64 * 128)
                                  + (size_t)k * 128 + d;
                        int exp = 0;
                        if (key < L) {
                            const uint8_t *src = (t == 0) ? vh : vl;
                            exp = (int)(int8_t)src[((size_t)g * L + key) * 128 + d];
                        } else if (got[oi] != 0) {
                            badz++;
                        }
                        if ((int)got[oi] != exp) bad++;
                    }
                }
    printf("%s PV L=%d nblk=%d out_bytes=%zu task_us=%7.2f warm_us=%7.2f bad=%ld tail_nonzero=%ld\n",
           (bad == 0 && badz == 0) ? "OK  " : "FAIL", L, nblk, outb, us, us2, bad, badz);
    s600_mem_free(dhi); s600_mem_free(dlo); s600_mem_free(dout); s600_mem_free(rd);
    s600_close(ctx);
    free(vh); free(vl); free(got);
    return (bad == 0 && badz == 0) ? 0 : 1;
}

int main(void)
{
    int ok = 1;
    static const int ls[] = { 16, 64, 70, 128, 256 };
    for (size_t i = 0; i < sizeof(ls) / sizeof(ls[0]); ++i)
        ok &= (check(ls[i]) == 0);
    printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}
