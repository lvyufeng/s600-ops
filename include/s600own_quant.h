/* s600own_quant.h -- device f16 -> dense int8 activation quantization (own VPU).
 *
 * Input : x    = device f16 [M, K] row-major contiguous.
 *   Per-row absmax (`fixed=0`) is emitted for K in {1024, 2048, 3072};
 *   per-row is supported for **M=1 only** (M>1 returns -1; see "Limits").
 *   Fixed scale (`fixed=1`) is emitted for K in
 *     {64,128,192,256,320,384,448,512,576,640,704,768,832,896,960,1024,
 *      1280,1536,1792,2048,2304,2560,2816,3072}.
 *   (Attention: Q/K/V K=128; probs K=Lpad in {64..1024,1280..2048,...}.)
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
 *            q = clamp(round_half_even(x / scale), -127, 127); the row's
 *            scale is emitted to the output tail and optionally copied to
 *            a_scale_dev by the wrapper.  Supported for M=1 only.
 *   Rounding: VPU CVT_FP32_S8_RNI uses RN (round-half-even); TAE's host
 *   reference rounds half-away-from-zero, so exact .5 ties can differ by
 *   1 LSB (all non-tie values are bit-exact; see REPORT_QUANT.md).
 *
 * Task layout (current delivery):
 *   fixed=1: one VPU task per row; M tasks for an [M,K] tensor (M=1 is one
 *   task; M=16 is 16 tasks).  Supports M=1,2,4,8,16 and arbitrary M.
 *   fixed=0: per-row absmax is **M=1 only** (1 task); M>1 returns -1.
 *   (For fixed=1 the wrapper runs the row tasks sequentially and copies
 *   per-row state only when requested.)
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
 *   - out_bytes(M,K) = M*K + (bucket_bytes(K) - K), where bucket is the
 *     smallest VPU A-buffer >= 2*K: 256 (K<=128), 512 (K<=256), 1024
 *     (K<=512), 2048 (K<=1024), 4096 (K<=2048), 8192 (K<=3072).
 *     Examples: K=1024 -> M*1024+1024; K=2048 -> M*2048+2048;
 *     K=3072 -> M*3072+5120; K=128 -> M*128+128; K=64 -> M*64+192.
 *     The dense int8 A_i8 occupies exactly [0, M*K), row-major with row
 *     stride K.  The extra tail is the last task's VPU chunk tail: the task
 *     for row r writes a full bucket starting at row*K, so it also touches
 *     rows r+1/r+2 (or the guard); later tasks overwrite those rows with
 *     their own dense data.  Row r's 256-byte scale slot sits at
 *     row*K + K (word0 = f32 scale), i.e. inside that row's chunk, and is
 *     copied out by the wrapper before the next task runs.
 *   - in_bytes(M,K): each task loads a full bucket starting at row*2*K;
 *     returned value is max(M*2*K, (M-1)*2*K + bucket).  For K=1024/2048
 *     this is exactly M*2*K; for K=3072 it is M*6144+2048; for K=64 it is
 *     M*128+128 (tail padding after the last row is required).
 *   - a_scale_dev: per-row mode (M=1) only.  If non-NULL (BPU-accessible
 *     pointer, e.g. s600_mem_alloc) the wrapper copies the f32 scale to
 *     a_scale_dev[0].  If NULL, the scale remains in the out buffer at
 *     offset M*K (= K for M=1), see s600_own_quant_scale_offset(M,K,row).
 *   - fixed mode needs no a_scale_dev and no caller scale buffer: the
 *     wrapper allocates a 16 KiB B scratch with inv_scale at word63 (the
 *     kernel reads B base word63 and broadcasts it; no U-register patch).
 *   - Fixed small-K bodies quantize in 256-element blocks: for K not a
 *     multiple of 256 the first K bytes of each row are exact and the tail
 *     of the chunk is spill (overwritten by the next row's task).  This is
 *     also why out_bytes has a per-row tail.
 *   - The kernel writes whole VPU chunks; dense rows are packed at row*K.
 *     If the CPU (not a device kernel) reads A_i8 right after the call,
 *     read it through s600_copy_* or touch with cache maintenance; a raw
 *     CPU read of a cacheable BPU mapping may be stale.  The test does the
 *     copy via the runtime copy engine.
 *   - Zero row -> scale 1.0, q 0.  NaN/Inf input is not sanitized; amax
 *     propagates and CVT saturates.
 */
/* Limits / unsupported:
 *   - fixed=0 (per-row absmax) with M>1 returns -1.  Multi-row per-row
 *     tasks were observed to occasionally corrupt part/all of one row
 *     (max_scale_err remains ~0; also on commit 95527ad); fixed-scale and
 *     M=1 per-row do not show this.  Callers needing per-row M>1 should
 *     run M=1 calls per row.
 *   - fixed=0 with K not in {1024,2048,3072} returns -1.
 *   - fixed=1 with K not in the fixed K list above returns -1.
 *   - rows_per_task must be 1.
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
