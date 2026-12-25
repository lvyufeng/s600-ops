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
 * row[r][i] = x[r][i] * w[r][i] / sqrt(mean(x[r]^2) + eps),  eps = 2^-14
 * (f16's smallest normal, ~6.1e-5; a later f32-accumulating variant will use
 * the usual 1e-6).  All f16x2 on the VPU.
 * Buffers, in order:  buf0 = x (in)  buf1 = w (in)  buf2 = out (out).
 * rows=1 buckets: d in {128, 256, 512, 1024}; buffer bytes =
 *   s600_own_rmsnorm_bufsize(d)  (1024 for d<=512, 2048 for d=1024).
 *   For d<512 the call copies the whole bucket buffer through, so out[0..d)
 *   is the result and out[d..bufsize/2) merely echoes x (padding is untouched
 *   on the x/w side; buffers must still be bufsize bytes).
 * Batched D=128 buckets (one s600_run covers `rows` independent rows, row
 * stride = 128 f16 = 256 B): rows in {4, 8, 16}; buffer bytes =
 *   s600_own_rmsnorm_rows_bufsize(128, rows)  (1024 / 2048 / 4096).
 *   Every row of the buffer is processed and written (padding rows of an
 *   8-row call through the 16-row bucket included).
 * One VPU task per call (1, 2 or 4 ACU chunks; ~0.18 ms).
 */
size_t s600_own_rmsnorm_bufsize(int d);
size_t s600_own_rmsnorm_rows_bufsize(int d, int rows);
int    s600_own_rmsnorm_make_n(int d, s600_kernel_t *out, uint8_t *img);
int    s600_own_rmsnorm_make_rows(int d, int rows, s600_kernel_t *out, uint8_t *img);
int    s600_own_rmsnorm_make(s600_kernel_t *out, uint8_t *img); /* d=1024, 1 row */

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_H */
