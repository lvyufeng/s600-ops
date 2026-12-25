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

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_H */
