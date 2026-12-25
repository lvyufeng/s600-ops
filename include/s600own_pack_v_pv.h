/* s600own_pack_v_pv.h -- pack V hi/lo head-major arrays into PV B blocks.
 *
 * Input:  v_hi_dev, v_lo_dev : two int8 arrays [8][L][128] (head-major,
 *         row stride 128, head stride L*128), as produced by
 *         s600_own_quant_f16_mr2_hm[_p] (natural head order for V).
 * Output: out_dev : int8 [nblk][2][8][64][128] with nblk = ceil(L/64),
 *         term 0 = hi, term 1 = lo,
 *         B[block][term][head][k][d] = Vt[head][block*64 + k][d]
 *         for k < L, and 0 for key >= L (tail rows zero-filled).
 *         Output size = nblk * 2 * 8 * 64 * 128 bytes.
 *
 * Copy-only helper (no VPU kernel): one copy job; per (block,term,head)
 * contiguous chunk plus, for a partial last block, a zero-buffer segment.
 * Lpad is not needed: nblk is derived from L (PV only needs real key
 * blocks).  us (optional) is the wall time of the copy job in microseconds.
 */
#ifndef S600OWN_PACK_V_PV_H
#define S600OWN_PACK_V_PV_H

#include <stddef.h>
#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t s600_own_pack_v_i8_blocks_bytes(int L);
int s600_own_pack_v_i8_blocks(s600_ctx *ctx, int L,
                              const void *v_hi_dev, const void *v_lo_dev,
                              void *out_dev, double *us);

/* tae-facing aliases (same implementation) */
size_t s600_own_quant_pack_v_pv_bytes(int L);
int s600_own_quant_pack_v_pv(s600_ctx *ctx, int L,
                             const void *v_hi_dev, const void *v_lo_dev,
                             void *out_dev, double *us);

#ifdef __cplusplus
}
#endif

#endif /* S600OWN_PACK_V_PV_H */
