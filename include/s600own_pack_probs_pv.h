/* s600own_pack_probs_pv.h -- pack isa2 2-term softmax probs into PV A layout.
 *
 * Input probs_i8_dev: block-sparse per-row layout produced by isa2
 *   s600_own_softmax_heads_i8_run (H heads, T tokens, Lpad columns):
 *     rows = H*T, row = h*T + token, row stride = 4*Lpad bytes:
 *       +0          : hi  dense int8 [Lpad]   (columns >= L are 0)
 *       +Lpad       : s_row f32 (repeated in a Lpad-byte window; read word 0)
 *       +2*Lpad     : lo  dense int8 [Lpad]
 *       +3*Lpad     : unused
 * Output pv_a_dev: [nblk][48][M][64] int8, M=T, nblk=ceil(L/64),
 *   logical q = 3*h + t with t=0,1 both = phi (hi) and t=2 = plo (lo):
 *       A[b][3h+0][m][k] = hi [h*T+m][b*64+k]
 *       A[b][3h+1][m][k] = hi [h*T+m][b*64+k]
 *       A[b][3h+2][m][k] = lo [h*T+m][b*64+k]
 *   Columns beyond the available source columns (key >= Lpad) are zero.
 * Output scale_out_dev: f32 [H*T] compact, row order h*T+token.
 *
 * Copy-only helper (one copy job; copies 64 B per (block,q,m) plus 4 B per
 * scale row).  us = wall time of the copy job.
 *
 * s600_own_pack_probs_i8_pv() packs one 64-key block (nblk=1; L16 case).
 * s600_own_pack_probs_i8_pv_l() takes the actual L and packs nblk=ceil(L/64)
 * blocks; a partial last block beyond Lpad is zero-filled.
 */
#ifndef S600OWN_PACK_PROBS_PV_H
#define S600OWN_PACK_PROBS_PV_H

#include <stddef.h>
#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t s600_own_pack_probs_i8_pv_bytes(int T, int L);
size_t s600_own_pack_probs_i8_pv_l_bytes(int T, int L);
int s600_own_pack_probs_i8_pv(s600_ctx *ctx, int T, int H, int Lpad,
                              const void *probs_i8_dev, void *pv_a_dev,
                              void *scale_out_dev, double *us);
int s600_own_pack_probs_i8_pv_l(s600_ctx *ctx, int T, int H, int Lpad, int L,
                                const void *probs_i8_dev, void *pv_a_dev,
                                void *scale_out_dev, double *us);

#ifdef __cplusplus
}
#endif

#endif /* S600OWN_PACK_PROBS_PV_H */
