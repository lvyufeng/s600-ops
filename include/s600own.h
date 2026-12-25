/* s600own.h -- self-reversed fused VPU kernels for S600 (own toolchain,
 * no hbdk / box64 / x86 cross compilation).
 *
 * All kernels are ordinary s600_kernel_t templates: call the make() helper
 * with a writable image buffer of S600_VPU_IMAGE_LEN bytes (declared in
 * s600vpu.h), then s600_run() it like any other VPU kernel.  The returned
 * descriptor points into static tables (blob/patches/reloc) and at `img`
 * for the image, so `img` must stay alive while the kernel is cached/run.
 *
 * Buffers are contiguous fp16, aligned to 256 bytes; the output must not
 * alias an input.  Each buffer must be at least s600_own_*_bufsize(n) bytes
 * (the bucket rounds n up; trailing elements are processed and written).
 */
#ifndef S600OWN_H
#define S600OWN_H

#include <stddef.h>
#include <stdint.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- silu_mul_f16 ------------------------------------------------------ *
 * out[i] = silu(gate[i]) * up[i] = gate[i] / (1 + exp(-gate[i])) * up[i]
 * Buffers, in order:
 *   buf0 = gate (f16, in)   buf1 = up (f16, in)   buf2 = out (f16, out)
 * Supported n: any 1..49152; n is rounded up to the next class
 * {512,1024,2048,4096,49152}.
 * One VPU task (one call for n<=49152; Qwen3 n=3072 and 16*3072=49152 are
 * single tasks).  Internally f16x2: 0-gate, exp, +1, rec, *gate, *up.
 */
size_t s600_own_silu_mul_bufsize(int n);
int    s600_own_silu_mul_make_n(int n, s600_kernel_t *out, uint8_t *img);
int    s600_own_silu_mul_make(s600_kernel_t *out, uint8_t *img); /* n=3072 */


/* ---- rmsnorm_f16 ------------------------------------------------------- *
 * row[r][i] = x[r][i] * w[r][i] / sqrt(mean(x[r]^2) + eps)
 * Buffers, in order:  buf0 = x (in)  buf1 = w (in)  buf2 = out (out).
 *
 * Default API: f32 accumulation (sum of squares, mean, +eps, sqrt, rec and
 * the weight multiply all in f32; one f16 rounding on output), eps = 1e-6.
 * This matches torch's `x/sqrt(mean(x^2)+1e-6)*w` to <=1 ulp f16.
 *
 * rows=1 buckets: d in {128, 256, 512, 1024}; buffer bytes =
 *   s600_own_rmsnorm_bufsize(d)  (1024 for d<=512, 2048 for d=1024).
 *   For d<512 the call copies the whole bucket buffer through, so out[0..d)
 *   is the result and out[d..bufsize/2) merely echoes x (buffers must still
 *   be bufsize bytes; padding on the x/w side is not modified).
 * Batched D=128 buckets (one s600_run covers `rows` independent rows, row
 * stride = 128 f16 = 256 B): rows in {4, 8, 16}; buffer bytes =
 *   s600_own_rmsnorm_rows_bufsize(128, rows)  (1024 / 2048 / 4096).
 *   Every row of the buffer is processed and written.
 * One VPU task per call (1, 2 or 4 ACU chunks; ~0.17 ms).
 *
 * Legacy f16-accumulation variant (eps = 2^-14 ~6.1e-5, all f16x2 math):
 * same functions with `_f16_` in the name (s600_own_rmsnorm_f16_*).
 */
size_t s600_own_rmsnorm_bufsize(int d);
size_t s600_own_rmsnorm_rows_bufsize(int d, int rows);
int    s600_own_rmsnorm_make_n(int d, s600_kernel_t *out, uint8_t *img);
int    s600_own_rmsnorm_make_rows(int d, int rows, s600_kernel_t *out, uint8_t *img);
int    s600_own_rmsnorm_make(s600_kernel_t *out, uint8_t *img); /* d=1024, 1 row */

size_t s600_own_rmsnorm_f16_bufsize(int d);
size_t s600_own_rmsnorm_f16_rows_bufsize(int d, int rows);
int    s600_own_rmsnorm_f16_make_n(int d, s600_kernel_t *out, uint8_t *img);
int    s600_own_rmsnorm_f16_make_rows(int d, int rows, s600_kernel_t *out, uint8_t *img);
int    s600_own_rmsnorm_f16_make(s600_kernel_t *out, uint8_t *img);


/* ---- rope_f16 ---------------------------------------------------------- *
 * RoPE over rows of 128 f16 (head_dim=128):  y = x*cos + rotate_half(x)*sin,
 * rotate_half(x) = concat(-x[64:128], x[0:64]).
 * Buffers, in order:  buf0 = x (f16, in)   buf1 = cs (tables, in)
 *                     buf2 = out (f16, out)
 * rows in {4, 8, 16}: one s600_run covers `rows` rows (one VPU task,
 * 1/2/4 ACU calls); buffer bytes = s600_own_rope_bufsize(rows) =
 * rows*256 (1024 / 2048 / 4096); every row of the buffer is processed.
 *
 * Default API = f16 elementwise ops (matches ATen f16 eager bit-for-bit:
 *   y = f16(f16(x*cos) + f16(rotate_half(x)*sin))):
 *   buf1 is f16: per 4-row block (1024 B): [ cos[0..127] f16 (256 B) |
 *   sin[0..127] f16 (256 B) | 512 B pad ].  cos/sin are the pre-expanded
 *   128-entry per-head-dim tables (repeat the 64 freqs to 128 if needed);
 *   all 4 rows of a block share the table, so the host copies the 1024 B
 *   block rows/4 times (q rows=16 -> 4 copies, k rows=8 -> 2 copies).
 *   Each row is one head of one token; call once per token.
 *
 * F32 variant `s600_own_rope_f32_*`: all-f32 math, one f16 rounding on
 *   output; buf1 is f32 per 4-row block: [ cos_even[64] | cos_odd[64] |
 *   sin_even[64] | sin_odd[64] ] (cos_even[j]=cos[2j], ...).
 */
size_t s600_own_rope_bufsize(int rows);
int    s600_own_rope_make_rows(int rows, s600_kernel_t *out, uint8_t *img);

size_t s600_own_rope_f32_bufsize(int rows);
int    s600_own_rope_f32_make_rows(int rows, s600_kernel_t *out, uint8_t *img);


/* ---- add_f16 (hidden D=1024) ------------------------------------------- *
 * Residual add: h = x + residual (f16 add, bit-identical to an f16 add).
 * One s600_run = one VPU task (shape bin512, 2 ACU calls, ~0.17 ms).
 * Buffers, in order: buf0 = x (1024 f16, 2048 B), buf1 = residual (1024 f16,
 * 2048 B), buf2 (out) = h (1024 f16, 2048 B); all size
 * s600_own_add_bufsize() = 2048 bytes.  Typical use: add -> h, then
 * s600_own_rmsnorm_make (f32, eps=1e-6) on h with w -> y (2 tasks total).
 * (The fused add+rmsnorm variant is NOT provided: cross-call L1 scratch
 * handoff inside a 4-call task proved unreliable on this hardware.)
 */
size_t s600_own_add_bufsize(void);
int    s600_own_add_make(s600_kernel_t *out, uint8_t *img);


/* ---- qknorm_rope_f16 (q_norm / k_norm + rope fused, head_dim 128) ------- *
 * Fused RMSNorm (f32 math, eps=1e-6, one f16 rounding) followed by the
 * f16-op rope (bit-identical to s600_own_rope_* default):
 *   y1 = f16( x * rstd * w ),  rstd = 1/sqrt(mean(x^2)+1e-6)
 *   y  = f16( f16(y1*cos) + f16(rotate_half(y1)*sin) )
 * rows in {4, 8, 16}; one s600_run covers `rows` rows (4 rows per ACU call);
 * all buffers are s600_own_qknorm_bufsize(rows) = rows*256 bytes.
 *   buf0 = x (f16, rows x 128)
 *   buf1 = per 4-row 1024 B block: [ w(128 f16, 256B) | cos(128 f16, 256B)
 *                                    | sin(128 f16, 256B) | 256 B pad ]
 *          (w is shared: host copies it rows/4 times; cos/sin are the
 *           pre-expanded 128-entry tables, per 4-row block)
 *   buf2 = out (f16, rows x 128)
 */
size_t s600_own_qknorm_bufsize(int rows);
int    s600_own_qknorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img);

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_H */
