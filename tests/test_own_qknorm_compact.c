/* tests/test_own_qknorm_compact.c -- board test for compact-table qknorm.
 *
 * Compares the compact kernel (one 1024 B [w|cos|sin|pad] block per token)
 * bit-for-bit against the existing expanded-table s600_own_qknorm_* kernel
 * for (rows=8, heads=8) and (rows=16, heads=16).
 */
#include "s600own.h"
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

int main(void)
{
    s600_ctx *ctx = s600_open();
    uint8_t *img_old = xalign(IMG_LEN), *img_new = xalign(IMG_LEN);
    static const int cfg[2][2] = {{8, 8}, {16, 16}};
    int fails = 0;
    if (!ctx || !img_old || !img_new) {
        fprintf(stderr, "init failed\n");
        return 1;
    }
    if (s600_own_qknorm_compact_bufsize(8) != 2048u ||
        s600_own_qknorm_compact_bufsize(16) != 4096u ||
        s600_own_qknorm_compact_bufsize(64) != 0) {
        printf("FAIL compact bufsize\n");
        ++fails;
    }
    for (int ci = 0; ci < 2; ++ci) {
        int rows = cfg[ci][0], heads = cfg[ci][1];
        size_t bs = s600_own_qknorm_bufsize(rows);
        uint8_t *xb = xalign(bs), *bexp = xalign(bs), *bcmp = xalign(bs);
        uint8_t *oold = xalign(bs), *onew = xalign(bs);
        s600_kernel_t kold, knew;
        uint16_t w[128], cosh[128], sinh[128];
        const void *ins[2];
        double us_old = 0.0, us_new = 0.0;
        int bad = 0, nin = 0;
        for (int i = 0; i < 128; ++i) {
            w[i] = f32_to_f16((float)(0.5 + 0.5 * urand()));
            double th = (i % 64) * 0.017 * 2.0;
            cosh[i] = f32_to_f16((float)__builtin_cos(th));
            sinh[i] = f32_to_f16((float)__builtin_sin(th));
        }
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < 128; ++i)
                wr16(xb, r * 128 + i, f32_to_f16((float)urand() * 2.0));
        memset(bexp, 0, bs);
        for (int b = 0; b < rows / 4; ++b) {
            uint8_t *blk = bexp + b * 1024;
            for (int i = 0; i < 128; ++i) {
                wr16(blk, i, w[i]);
                wr16(blk + 256, i, cosh[i]);
                wr16(blk + 512, i, sinh[i]);
            }
        }
        memset(bcmp, 0, bs);
        for (int i = 0; i < 128; ++i) {
            wr16(bcmp, i, w[i]);
            wr16(bcmp + 256, i, cosh[i]);
            wr16(bcmp + 512, i, sinh[i]);
        }
        if (s600_own_qknorm_make_rows(rows, &kold, img_old) != 0 ||
            s600_own_qknorm_compact_make_rows(rows, heads, &knew, img_new) != 0) {
            printf("FAIL make rows=%d heads=%d\n", rows, heads);
            ++fails;
            continue;
        }
        if (s600_own_qknorm_compact_make_rows(rows, heads == 8 ? 16 : 8,
                                              &knew, img_new) == 0) {
            printf("FAIL compact accepted wrong heads rows=%d\n", rows);
            ++fails;
        }
        /* remake valid compact kernel (previous call overwrote local img) */
        if (s600_own_qknorm_compact_make_rows(rows, heads, &knew, img_new) != 0) {
            printf("FAIL remake compact rows=%d\n", rows);
            ++fails;
            continue;
        }
        nin = 0;
        for (int i = 0; i < (int)kold.nbufs; ++i)
            if (kold.bufs[i].usage == S600_USAGE_IN) ++nin;
        ins[0] = xb;
        ins[1] = bexp;
        memset(oold, 0, bs);
        for (int it = 0; it < 5; ++it)
            s600_run(ctx, &kold, ins, (size_t)nin, oold, bs, &us_old);
        for (int it = 0; it < 20; ++it)
            if (s600_run(ctx, &kold, ins, (size_t)nin, oold, bs, &us_old) != 0) {
                printf("FAIL run old rows=%d\n", rows);
                ++fails;
                break;
            }
        s600_reset(ctx);
        ins[1] = bcmp;
        memset(onew, 0, bs);
        for (int it = 0; it < 5; ++it)
            s600_run(ctx, &knew, ins, (size_t)nin, onew, bs, &us_new);
        for (int it = 0; it < 20; ++it)
            if (s600_run(ctx, &knew, ins, (size_t)nin, onew, bs, &us_new) != 0) {
                printf("FAIL run compact rows=%d\n", rows);
                ++fails;
                break;
            }
        s600_reset(ctx);
        {
            /* restore the last measured per-task times (the loop above leaves
             * the final s600_run's own task_us, which is what we report). */
        }
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < 128; ++i)
                if (rd16(oold, r * 128 + i) != rd16(onew, r * 128 + i)) ++bad;
        printf("%s qknorm_compact rows=%2d heads=%2d buf=%zu old_us=%.2f "
               "new_us=%.2f bit_mismatch=%d\n",
               bad ? "FAIL" : "OK  ", rows, heads, bs, us_old, us_new, bad);
        if (bad) ++fails;
        free(xb); free(bexp); free(bcmp); free(oold); free(onew);
    }
    s600_close(ctx);
    free(img_old);
    free(img_new);
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
