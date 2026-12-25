/* s600own_multiadd.h -- multi-row f16 residual add and fused add+RMSNorm
 * for S600 (own VPU kernels, new files only; companion to s600own.h).
 *
 * All kernels are ordinary s600_kernel_t templates: call the make helper
 * with a writable image buffer of S600_VPU_IMAGE_LEN bytes, then s600_run().
 * Buffers must be 256-byte aligned; out must not alias an input.
 */
#ifndef S600OWN_MULTIADD_H
#define S600OWN_MULTIADD_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- multi-row f16 residual add (D = 1024) ----------------------------- *
 * h[r][i] = f16(x[r][i] + residual[r][i])  (bit-exact f16 add)
 * rows in {1, 2, 4, 8, 16, 32}; one s600_run covers `rows` independent
 * rows (one VPU task).  Every buffer is rows * 2048 bytes (D=1024 f16):
 *   buf0 = x        (f16, in)
 *   buf1 = residual (f16, in)
 *   buf2 = h        (f16, out; must not alias x/residual)
 * Buffer bytes = s600_own_add_rows_bufsize(rows) = rows * 2048.
 * Call convention is identical to s600_own_add_*: inputs[] in idx order
 * (x then residual), output buffer passed to s600_run().
 *
 * Backing shapes:
 *   rows=1  bin512 (2 KB/buf)      rows=2  bin1024 (4 KB/buf)
 *   rows=4  packed bucket 2048 (8 KB/buf)
 *   rows=8  packed bucket 4096 (16 KB/buf)
 *   rows=16 packed bucket 8192 (32 KB/buf)
 *   rows=32 packed bucket 16384 (64 KB/buf)
 * Prefill 16 tokens (D=1024) is 1 task/layer at rows=16 (or 2 tasks at
 * rows=8), instead of 16 tasks/layer with s600_own_add_*.
 */
size_t s600_own_add_rows_bufsize(int rows);
int    s600_own_add_rows_make(int rows, s600_kernel_t *out, uint8_t *img);
int    s600_own_add_rows(int rows, s600_kernel_t *out, uint8_t *img);

/* ---- fused add + RMSNorm (rows=1/2, D = 1024, f32 math, eps=1e-6) ------ *
 * One s600_run = one VPU task that produces BOTH outputs in one output
 * buffer (rows=1: bin1024, 4 ACU calls; rows=2: packed bucket 2048, 8):
 *   h[i] = f16(x[i] + residual[i])                 (bit-exact f16 add)
 *   rstd = 1 / sqrt(mean(h^2) + 1e-6)              (f32 accumulation)
 *   y[i] = f16( h[i] * rstd * w[i] )               (f32, one f16 rounding)
 * Buffer bytes = s600_own_add_rmsnorm_rows_bufsize(rows) = rows * 4096.
 * Layout (per row r = 0..rows-1, w is shared by all rows):
 *   buf0: [ x_row0 (2048 B) | residual_row0 (2048 B) |
 *           x_row1 (2048 B) | residual_row1 (2048 B) ]   (rows=2)
 *   buf1: w (2048 B) repeated 2*rows times (4096 B for rows=1, 8192 B
 *         for rows=2; the B stream base advances 1024 B per call)
 *   buf2: [ h_row0 (2048 B) | y_row0 (2048 B) |
 *           h_row1 (2048 B) | y_row1 (2048 B) ]           (rows=2)
 * Use the fill helpers below to build buf0/buf1 without mistakes.
 * Call convention: ins[0]=buf0, ins[1]=buf1, out=buf2, buffer size
 * s600_own_add_rmsnorm_rows_bufsize(rows).
 *
 * Impl note: unlike the earlier cross-call-scratch attempt, every ACU call
 * recomputes its full row from absolute L1 addresses (x/r stay resident in
 * the A region; rows=2 shifts by 0x1000 B for row1), so there is NO cross-
 * call L1 scratch handoff at all.  Call k stores its own 1 KB chunk:
 *   k=0 h_row0_lo, 1 h_row0_hi, 2 y_row0_lo, 3 y_row0_hi,
 *   k=4 h_row1_lo, 5 h_row1_hi, 6 y_row1_lo, 7 y_row1_hi.
 */
size_t s600_own_add_rmsnorm_rows_bufsize(int rows);
int    s600_own_add_rmsnorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img);

static inline void s600_own_add_rmsnorm_fill_in(
        uint8_t *buf0, int rows, const uint16_t *x, const uint16_t *residual)
{
    int r;
    for (r = 0; r < rows; ++r) {
        memcpy(buf0 + (size_t)r * 4096, x + (size_t)r * 1024, 2048);
        memcpy(buf0 + (size_t)r * 4096 + 2048, residual + (size_t)r * 1024, 2048);
    }
}

static inline void s600_own_add_rmsnorm_fill_w(
        uint8_t *buf1, int rows, const uint16_t w[1024])
{
    int i;
    for (i = 0; i < 2 * rows; ++i)
        memcpy(buf1 + (size_t)i * 2048, w, 2048);
}

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_MULTIADD_H */
