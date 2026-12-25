/* s600own_qknorm_big.h -- fused f32 rmsnorm + f16 rope (q_norm/k_norm,
 * head_dim 128) for large row counts on packed VPU buckets.
 *
 * Semantics (identical to s600_own_qknorm_* in s600own.h):
 *   rstd = 1/sqrt(mean(x^2) + 1e-6)             (f32 math)
 *   y1   = f16(x * rstd * w)                    (one f16 rounding)
 *   out  = f16(f16(y1*cos) + f16(rotate_half(y1)*sin))   (f16 rope ops)
 *
 * Layout (rows in {32, 64, 128, 256}; every buffer is rows*256 bytes):
 *   buf0 = x   (f16, rows x 128)
 *   buf1 = table: rows/4 blocks of 1024 B, each block for 4 consecutive rows:
 *          [ w(128 f16 = 256 B) | cos(128 f16 = 256 B) |
 *            sin(128 f16 = 256 B) | pad(256 B) ]
 *          w is the same in every block; cos/sin are ONE 128-f16 vector per
 *          4-row block, shared by the block's 4 rows (same convention as
 *          s600_own_qknorm_*; blocks are in row order, i.e. block b covers
 *          rows 4b..4b+3).  For prefill this matches 4 heads of one token
 *          sharing the same rotary position; the caller builds blocks in
 *          token-major row order.
 *   buf2 = out (f16, rows x 128; must not alias inputs)
 * Call: ins[0]=buf0, ins[1]=buf1, out=buf2, size s600_own_qknorm_big_bufsize(rows).
 *
 * Backing packed binary.mul buckets (all buffers rows*256 B):
 *   rows=32  -> bucket 2048  ( 8 KB,  8 chunks, 1 pass)
 *   rows=64  -> bucket 4096  (16 KB, 16 chunks, 1 pass)
 *   rows=128 -> bucket 8192  (32 KB, 32 chunks, 2 passes of 16 chunks)
 *   rows=256 -> bucket 16384 (64 KB, 64 chunks, 4 passes of 16 chunks)
 * The ACU processes >16 KB buckets in 16 KB passes (64 rows per pass);
 * each call handles 4 rows and is self-contained (no cross-call L1 scratch
 * handoff); the 16 KB template is appended to the captured image (image
 * extension).  For prefill 16 tokens: q (16 heads x 16 tokens = 256 rows)
 * is ONE task (rows=256), k (128 rows) is one rows=128 task.
 */
#ifndef S600OWN_QKNORM_BIG_H
#define S600OWN_QKNORM_BIG_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t s600_own_qknorm_big_bufsize(int rows);
int    s600_own_qknorm_big_make_rows(int rows, s600_kernel_t *out, uint8_t *img);

static inline void s600_own_qknorm_big_fill_table(
        uint8_t *buf1, int rows, const uint16_t w[128],
        const uint16_t *cos, const uint16_t *sin)
{
    /* cos/sin: (rows/4) * 128 f16, one vector per 4-row block */
    int r;
    for (r = 0; r < rows / 4; ++r) {
        uint8_t *blk = buf1 + (size_t)r * 1024;
        memcpy(blk, w, 256);
        memcpy(blk + 256, cos + (size_t)r * 128, 256);
        memcpy(blk + 512, sin + (size_t)r * 128, 256);
        memset(blk + 768, 0, 256);
    }
}

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_QKNORM_BIG_H */
