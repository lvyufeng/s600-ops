/* tests/test_own_qknorm_cs_big.c -- board test for prefill-chunk compact
 * shared-cs qknorm (rows=256 q / rows=128 k) vs the existing
 * s600_own_qknorm_big expanded-table kernel.
 *
 * B layout (pass-padded, because the packed ACU loads a 16 KiB B slice per
 * 16 KiB pass):
 *   q rows=256, heads=16: 64 KiB buffer, 4 passes; pass p at p*16 KiB holds
 *     tokens 4p..4p+3, each token 1 KiB [cos|sin|wq|wk] at local offset
 *     (t%4)*1024.
 *   k rows=128, heads=8 : 32 KiB buffer, 2 passes; pass p at p*16 KiB holds
 *     tokens 8p..8p+7 at local offset (t%8)*1024.
 */
#include "s600own.h"
#include "s600own_qknorm_big.h"
#include "s600own_qknorm_compact.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN
static uint32_t g_state = 0x1234567u;
static void *xalign(size_t sz)
{
    void *p = aligned_alloc(64, (sz + 63u) & ~(size_t)63u);
    if (!p) exit(1);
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
        if (m == 0x400u) {
            m = 0;
            e++;
            if (e >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}
static void wr16(uint8_t *p, int i, uint16_t v)
{
    p[2 * i] = (uint8_t)(v & 0xFF);
    p[2 * i + 1] = (uint8_t)(v >> 8);
}
static uint16_t rd16(const uint8_t *p, int i)
{
    return (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8));
}
static void put_block(uint8_t *blk, const uint16_t w[128],
                      const uint16_t cosv[128], const uint16_t sinv[128])
{
    for (int i = 0; i < 128; ++i) {
        wr16(blk, i, w[i]);
        wr16(blk + 256, i, cosv[i]);
        wr16(blk + 512, i, sinv[i]);
    }
}
static void put_cs_block(uint8_t *blk, const uint16_t wq[128],
                         const uint16_t wk[128], const uint16_t cosv[128],
                         const uint16_t sinv[128])
{
    for (int i = 0; i < 128; ++i) {
        wr16(blk, i, cosv[i]);
        wr16(blk + 256, i, sinv[i]);
        wr16(blk + 512, i, wq[i]);
        wr16(blk + 768, i, wk[i]);
    }
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    uint8_t *img_old = xalign(IMG_LEN), *img_new = xalign(IMG_LEN);
    static const int cfg[2][2] = {{128, 8}, {256, 16}};
    int fails = 0;
    if (!ctx || !img_old || !img_new) {
        fprintf(stderr, "init failed\n");
        return 1;
    }
    if (s600_own_qknorm_compact_bufsize(128) != 32768u ||
        s600_own_qknorm_compact_bufsize(256) != 65536u) {
        printf("FAIL big bufsize\n");
        ++fails;
    }
    for (int ci = 0; ci < 2; ++ci) {
        int rows = cfg[ci][0], heads = cfg[ci][1];
        int tokens = 16;
        int blocks_per_token = heads / 4;
        int tokens_per_pass = 16 / blocks_per_token; /* 8 for k, 4 for q */
        size_t bs = s600_own_qknorm_big_bufsize(rows);
        uint8_t *xb = xalign(bs), *bold = xalign(bs), *bnew = xalign(bs);
        uint8_t *oold = xalign(bs), *onew = xalign(bs);
        s600_kernel_t kold, knew;
        uint16_t wq[128], wk[128];
        uint16_t cosv[16][128], sinv[16][128];
        const void *ins[2];
        double us_old = 0.0, us_new = 0.0, us;
        double t_old[40], t_new[40];
        int bad = 0, nin = 0;
        for (int i = 0; i < 128; ++i) {
            wq[i] = f32_to_f16((float)(0.5 + 0.5 * urand()));
            wk[i] = f32_to_f16((float)(0.5 + 0.5 * urand()));
        }
        for (int t = 0; t < tokens; ++t)
            for (int i = 0; i < 128; ++i) {
                double th = ((t * 128 + i) % 64) * 0.017 * 2.0;
                cosv[t][i] = f32_to_f16((float)__builtin_cos(th));
                sinv[t][i] = f32_to_f16((float)__builtin_sin(th));
            }
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < 128; ++i)
                wr16(xb, r * 128 + i, f32_to_f16((float)urand() * 2.0));
        memset(bold, 0, bs);
        memset(bnew, 0, bs);
        for (int t = 0; t < tokens; ++t) {
            const uint16_t *w = (heads == 16) ? wq : wk;
            for (int b = 0; b < blocks_per_token; ++b) {
                int rowblk = t * blocks_per_token + b;
                put_block(bold + (size_t)rowblk * 1024, w, cosv[t], sinv[t]);
            }
            int pass = t / tokens_per_pass;
            int local = t % tokens_per_pass;
            uint8_t *blk = bnew + (size_t)pass * 16384 + (size_t)local * 1024;
            put_cs_block(blk, wq, wk, cosv[t], sinv[t]);
        }
        if (s600_own_qknorm_big_make_rows(rows, &kold, img_old) != 0 ||
            s600_own_qknorm_cs_make_rows(rows, heads, &knew, img_new) != 0) {
            printf("FAIL make rows=%d heads=%d\n", rows, heads);
            ++fails;
            continue;
        }
        nin = 0;
        for (int i = 0; i < (int)kold.nbufs; ++i)
            if (kold.bufs[i].usage == S600_USAGE_IN) ++nin;
        /* warm both kernels first, then alternate measurements so board
         * clock/thermal drift affects both equally */
        ins[0] = xb;
        ins[1] = bold;
        for (int it = 0; it < 5; ++it)
            s600_run(ctx, &kold, ins, (size_t)nin, oold, bs, &us);
        ins[1] = bnew;
        for (int it = 0; it < 5; ++it)
            s600_run(ctx, &knew, ins, (size_t)nin, onew, bs, &us);
        for (int it = 0; it < 40; ++it) {
            ins[1] = bold;
            s600_run(ctx, &kold, ins, (size_t)nin, oold, bs, &t_old[it]);
            ins[1] = bnew;
            s600_run(ctx, &knew, ins, (size_t)nin, onew, bs, &t_new[it]);
        }
        /* median of 40 samples */
        for (int i = 0; i < 40; ++i)
            for (int j = i + 1; j < 40; ++j) {
                if (t_old[j] < t_old[i]) { us = t_old[i]; t_old[i] = t_old[j]; t_old[j] = us; }
                if (t_new[j] < t_new[i]) { us = t_new[i]; t_new[i] = t_new[j]; t_new[j] = us; }
            }
        us_old = (t_old[19] + t_old[20]) * 0.5;
        us_new = (t_new[19] + t_new[20]) * 0.5;
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < 128; ++i)
                if (rd16(oold, r * 128 + i) != rd16(onew, r * 128 + i)) ++bad;
        printf("%s qknorm_cs_big rows=%3d heads=%2d buf=%zu old_us=%.2f "
               "new_us=%.2f bit_mismatch=%d\n",
               bad ? "FAIL" : "OK  ", rows, heads, bs, us_old, us_new, bad);
        if (bad) ++fails;
        free(xb); free(bold); free(bnew); free(oold); free(onew);
    }
    s600_close(ctx);
    free(img_old);
    free(img_new);
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
