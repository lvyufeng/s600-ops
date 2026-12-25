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
 * fixed_scale only (fixed=1 semantics, q=clamp(round_half_even(x*(1/s)),
 * -127,127)); no per-row absmax / a_scale output.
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

#ifdef __cplusplus
}
#endif

#endif /* S600OWN_QUANT_MR_H */
