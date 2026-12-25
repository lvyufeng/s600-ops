/* s600own_quant_mr2.h -- 2-term (hi/lo) fixed-scale f16 -> int8 for Q/K/V.
 *
 * Fixed per-tensor scale s (caller supplies; e.g. s = amax / 32512):
 *     y  = x / s
 *     hi = clamp(round_half_even(y / 256), -127, 127)
 *     lo = clamp(round_half_even(y - 256*hi), -127, 127)
 *     x ~= s * (256*hi + lo)
 *
 * a_hi_dev / a_lo_dev are two separate int8 arrays, each M*K bytes:
 *   dense entry ..._mr2     : [M][K]           (row stride K)
 *   head-major entry ..._mr2_hm : [K/128][M][128]  (Q [16][M][128], K/V [8][L][128])
 * Input x is token-major f16 [M,K].  Supported K = 256, 1024, 2048; M > 0 and
 * M % 16 == 0.  No per-row dynamic scale (fixed scalar s only).
 *
 * Implementation: hi uses the existing MR fixed kernel with scale' = 256*s
 * (same RN-half-even), lo uses a dedicated kernel that computes
 * hi=round_even(y/256) (magic-number round) and lo=y-256*hi in f32 then
 * clamps/CVT/PRMT/ST int8.  Two VPU tasks per 16-row group (hi then lo);
 * wrapper compacts per-row/per-head via copy engine.  Cost ~2.0-2.5x 1-term.
 *
 * Input requirement: x_dev readable for s600_own_quant_mr2_in_bytes(M,K)
 * (same as mr_in_bytes: K=256 has tail padding, K=1024/2048 = M*2K).
 */
#ifndef S600OWN_QUANT_MR2_H
#define S600OWN_QUANT_MR2_H

#include <stddef.h>
#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

int s600_own_quant_mr2_supported(int K);
size_t s600_own_quant_mr2_in_bytes(int M, int K);
int s600_own_quant_f16_mr2(s600_ctx *ctx, int M, int K, float fixed_scale,
                           const void *x_dev, void *a_hi_dev, void *a_lo_dev,
                           double *us);
int s600_own_quant_f16_mr2_hm(s600_ctx *ctx, int M, int K, float fixed_scale,
                              const void *x_dev, void *a_hi_dev, void *a_lo_dev,
                              double *us);
/* Q head-order variant: writes heads in p=[0,2,1,3,4,6,5,7,8,10,9,11,12,14,13,15]
 * order (per 4-head group swap 1<->2; identity for K<512 heads<=2).
 * a_hi_dev/a_lo_dev layout is [p[h]][M][128]; hi and lo still separate arrays. */
int s600_own_quant_f16_mr2_hm_p(s600_ctx *ctx, int M, int K, float fixed_scale,
                                const void *x_dev, void *a_hi_dev, void *a_lo_dev,
                                double *us);
int s600_own_quant_mr2_hm_supported(int K);
size_t s600_own_quant_mr2_hm_in_bytes(int M, int K);

#ifdef __cplusplus
}
#endif

#endif /* S600OWN_QUANT_MR2_H */
