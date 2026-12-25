/* s600own_quant_mr.h -- fixed-scale f16 -> dense int8, 16 rows in ONE VPU task.
 *
 * Motivation: per-row tasks (s600_own_quant_f16) cost M tasks for M rows
 * (M=16 is ~2.6-7.3 ms).  This kernel puts 16 rows in one task using a
 * disjoint L1 layout: each active call c owns row c at L1 offset c*2K and
 * writes its dense K bytes in-place into the first K bytes of that same 2K
 * slot (never another row's slot).  One 16 KB pass holds rpp rows; multi-pass
 * buckets hold rpp*passes = 16 rows in one task.
 *
 * Supported: K in {128, 256, 512, 1024, 2048}; M > 0 and M % 16 == 0.
 * Fixed_scale only (fixed=1 semantics, q=clamp(round_half_even(x*(1/s)),
 * -127,127)); no per-row absmax / a_scale output.  Calibrate fixed_scale
 * per tensor (e.g. Q/K/V/probs separately); a power of two is convenient
 * because the kernel multiplies by f32 1/fixed_scale.
 *
 * Row-group variants (the wrapper picks the largest R that divides M):
 *   R=16  : all K (K=128/256/512 one pass; K=1024 two passes; K=2048 four)
 *   R=32  : K=1024 (bucket 64 KB, 4 passes) -- M=256 => 8 tasks
 *   R=64  : K=512  (bucket 64 KB, 4 passes) -- M=256 => 4 tasks
 *   (K=256 M=256 currently uses R=16 => 16 tasks; an R>16 K=256 variant
 *    (2 rows/call) was prototyped but not stable and is not emitted.)
 *   R = rows per task; a call handles g rows (g=1 in all emitted kernels).
 *   Output buffer size is unchanged (M*K bytes); head-major just permutes
 *   where the wrapper's compaction copy writes each 128 B slice.
 *   Copy caveat: per task the hm copy job has R*(K/128) segments, at most
 *   256 (R=16,K=2048 -> 256; R=64,K=512 -> 256); s600_copy_segs_async has
 *   no fixed low cap (checked up to 256) and the wrapper syncs per task.
 *   The task output (scratch) is cleaned before compaction; the destination
 *   is a device buffer consumed by a subsequent VPU task (no host read is
 *   needed in between; callers reading from CPU should go through
 *   copy/cache maintenance).
 *
 * API:
 *   int s600_own_quant_mr_supported(int K);
 *   size_t s600_own_quant_mr_in_bytes(int M, int K);
 *   int s600_own_quant_f16_mr(s600_ctx *ctx, int M, int K, float fixed_scale,
 *                             const void *x_dev, void *a_i8_dev, double *us);
 *   a_i8_dev is user [M,K] dense int8 (row stride K, 64B aligned).
 *   x_dev must be readable for s600_own_quant_mr_in_bytes(M,K) bytes:
 *     K=512/1024/2048: M*2K exactly; K=128/256: last task's 16 KB bucket
 *     reads past the 16 rows, so extra tail padding is included.
 *   us (optional) accumulates s600_run_ext task time (sum over tasks).
 *
 * Board results (M=16, task_us): K=128 ~485-490 (cold first task; steady
 * ~175), K=256 ~180-188, K=512 ~165-173, K=1024 ~170-177, K=2048 ~195-310.
 * M=256: K=256 2637 (16 tasks), K=512 676 (4 tasks, R=64), K=1024 1357
 * (8 tasks, R=32).  maxdiff=1 only from RN(half-even) vs host half-away ties.
 */
#ifndef S600OWN_QUANT_MR_H
#define S600OWN_QUANT_MR_H

#include <stddef.h>
#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

int s600_own_quant_mr_supported(int K);
size_t s600_own_quant_mr_in_bytes(int M, int K);
int s600_own_quant_f16_mr(s600_ctx *ctx, int M, int K, float fixed_scale,
                          const void *x_dev, void *a_i8_dev, double *us);
/* Head-major output variant: a_i8_dev is [K/128][M][128] int8 (same M*K
 * bytes, same M*K task inputs).  Q [M,2048] -> [16][M][128], K/V
 * [L,1024] -> [8][L][128]; K=128 is identical to token-major.  probs
 * [16*M,Lpad] is already [16][M][Lpad] in row-major, so use the token-major
 * function for probs.  Implemented in the wrapper compaction copy (no extra
 * VPU kernel); requires K % 128 == 0 (all supported Ks). */
int s600_own_quant_f16_mr_hm(s600_ctx *ctx, int M, int K, float fixed_scale,
                             const void *x_dev, void *a_i8_dev, double *us);
int s600_own_quant_mr_hm_supported(int K);
size_t s600_own_quant_mr_hm_in_bytes(int M, int K); /* same value as _mr_in_bytes */

#ifdef __cplusplus
}
#endif

#endif /* S600OWN_QUANT_MR_H */
