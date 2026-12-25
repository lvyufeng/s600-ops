/* s600own_mask.h -- device causal-mask helpers for S600.
 *
 * `s600_own_causal_mask_f32` builds the standard prefill additive mask
 * `[T, kv_len]` (f32 row-major, compact):
 *
 *     mask[r][c] =  0.0f   if c <= past + r
 *                 = -inf    otherwise
 *
 * which is bit-identical to the matrix the Python prefill path currently
 * builds with torch.full(-inf) + torch.where(...).  The buffer is filled by
 * the runtime device copy engine (zero-fill + T short triangle-row copies);
 * the host only passes addresses/offsets.  The constant 16x16 triangle is
 * generated on device once by an own VPU kernel (`s600_own_mask_tri_make`).
 *
 * Supported T: 1..16 (the model prefill chunk is 16; T<16 uses the top-left
 * T x T triangle).  kv_len is arbitrary (>= T).  past is the chunk's first
 * position (0 <= past <= kv_len - T).  The caller then adds mask[qs:qe] to
 * the f32 attention scores (or uses it in its own masked softmax path).
 */
#ifndef S600OWN_MASK_H
#define S600OWN_MASK_H

#include <stddef.h>
#include <stdint.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Minimal kernel-level API for the 16x16 f32 triangle (one 1 KiB buffer). */
size_t s600_own_mask_tri_bufsize(void);
int    s600_own_mask_tri_make(s600_kernel_t *out, uint8_t *img);

/* Required mask buffer size in bytes: T * kv_len * 4, or 0 if unsupported. */
size_t s600_own_causal_mask_bufsize(int T, int kv_len);

/* 1 when the mask builder (own tri kernel + runtime copy engine) is available. */
int s600_own_causal_mask_available(void);

/* Build the mask in device memory.  Synchronous: returns only after the
 * copies have completed (the mask is ready for a later device op or a
 * stream-ordered read).  Returns 0 on success, -1 on bad args/init failure. */
int s600_own_causal_mask_f32(void *mask_dev, int T, int kv_len, int past);

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_MASK_H */
