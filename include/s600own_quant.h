/* s600own_quant.h -- device f16 -> dense int8 activation quantization (own VPU).
 *
 * Input : x    = device f16 [M, K] row-major contiguous (K in {1024,2048,3072}).
 * Output: a_i8 = device dense int8 [M, K], row stride exactly K bytes,
 *          64 B aligned (TAE w8 A contract).
 *         a_scale = optional f32 [M] (per-row symmetric scale = max|row|/127;
 *         zero row -> scale=1.0).  In per-row mode only.
 *
 * Modes:
 *   fixed=1: q = clamp(round_half_even(x * inv_scale), -127, 127) with
 *            inv_scale = 1/fixed_scale.  No per-row reduction; a_scale is
 *            not written.  (TAE weight_prepare_f16_scaled_ascale path.)
 *   fixed=0: per-row absmax on device: scale = amax/127 (amax==0 -> 1.0),
 *            q = clamp(round_half_even(x / scale), -127, 127); each row's
 *            scale is emitted to the output tail and optionally copied to
 *            a_scale_dev by the wrapper.
 *   Rounding: VPU CVT_FP32_S8_RNI uses RN (round-half-even); TAE's host
 *   reference rounds half-away-from-zero, so exact .5 ties can differ by
 *   1 LSB (all non-tie values are bit-exact; see REPORT_QUANT.md).
 *
 * Task layout (current delivery):
 *   One VPU task per row: M tasks for an [M,K] tensor.  The wrapper runs
 *   them sequentially and copies each row's 4-byte scale out immediately
 *   (before the next row's task overwrites the previous task's tail).
 *   Why not one task for multiple rows?  The captured bin/packed shapes
 *   execute their per-call A stream with overlapping/out-of-order L1 access
 *   that is not documented as ordered across calls; any layout where dense
 *   row c aliases another row's input in the 2*K-byte A chunk is unsafe
 *   (measured on board).  Single-row tasks are self-contained and exact.
 *   A multi-row kernel would need a disjoint L1 layout (e.g. A bucket >=
 *   3*K + 256 with input at 0, dense at 2*K, scale at 3*K), which is a
 *   future optimization.
 *
 * Buffer contracts (important):
 *   - out_bytes(M,K) = M*K + (bucket_bytes(K) - K):
 *       K=1024 -> M*1024 + 1024   (bucket 2048, bin512)
 *       K=2048 -> M*2048 + 2048   (bucket 4096, bin1024)
 *       K=3072 -> M*3072 + 5120   (bucket 8192, packed 2048 words)
 *     The dense int8 A_i8 occupies exactly [0, M*K), row-major with row
 *     stride K.  The extra tail is the last task's VPU chunk tail: the task
 *     for row r writes a full bucket starting at row*K, so it also touches
 *     rows r+1/r+2 (or the guard); later tasks overwrite those rows with
 *     their own dense data.  Row r's 256-byte scale slot sits at
 *     row*K + K (word0 = f32 scale), i.e. inside that row's chunk, and is
 *     copied out by the wrapper before the next task runs.
 *   - in_bytes(M,K): each task loads a full bucket (2/4/8 KiB) starting at
 *     row*2*K; the returned value is max(M*2*K, (M-1)*2*K + bucket).  For
 *     K=1024/2048 this is exactly M*2*K; for K=3072 it is M*6144 + 2048
 *     (2 KiB readable padding after the last row is required).
 *   - a_scale_dev: if non-NULL (BPU-accessible pointer, e.g. s600_mem_alloc)
 *     the wrapper copies each row's f32 scale to a_scale_dev[row] right
 *     after that row's task.  If NULL, only the last row's scale survives
 *     in the out buffer at offset M*K (s600_own_quant_scale_offset(M,K,row)
 *     gives row*K + K; rows < M-1 are overwritten by the next row's dense
 *     output).
 *   - fixed mode needs no a_scale_dev and no caller scale buffer: the
 *     wrapper allocates a 16 KiB B scratch with inv_scale at word63 (the
 *     kernel reads B base word63 and broadcasts it; no U-register patch).
 *   - Zero row -> scale 1.0, q 0.  NaN/Inf input is not sanitized; amax
 *     propagates and CVT saturates.
 */
#ifndef S600OWN_QUANT_H
#define S600OWN_QUANT_H

#include <stddef.h>
#include <stdint.h>
#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Bytes required in a_i8_dev. */
size_t s600_own_quant_in_bytes(int M, int K);
size_t s600_own_quant_out_bytes(int M, int K);

/* Byte offset in a_i8_dev of row's 4-byte scale slot (per-row mode, only
 * valid for the LAST group if a_scale_dev==NULL; with a_scale_dev the
 * wrapper copies it out after every group). */
size_t s600_own_quant_scale_offset(int M, int K, int row);

/* Bytes of an x bucket for one task = VPU buffer size (2/4/8/12/16 KiB). */
size_t s600_own_quant_group_bytes(int K, int rows_per_task);

/* Advanced: fill a s600_kernel_t for one row task.  rows_per_task must be
 * 1 in the current delivery (K in {1024,2048,3072}); fixed=1 selects
 * fixed-scale mode.  img must be writable S600_VPU_IMAGE_LEN bytes. */
int s600_own_quant_make(int K, int rows_per_task, int fixed,
                        s600_kernel_t *out, uint8_t *img);

/* High-level zero-copy device runner.  See the header comment for buffer
 * contracts.  fixed_scale is only used when fixed=1 (must be > 0).
 * Returns 0 on success; *us (optional) gets the summed VPU task time in us. */
int s600_own_quant_f16(s600_ctx *ctx, int M, int K, int fixed,
                       float fixed_scale, const void *x_dev,
                       void *a_i8_dev, void *a_scale_dev, double *us);

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_QUANT_H */
