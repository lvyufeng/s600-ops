/* Internal table for the generated batched int8 matmul (BMM) TAE kernels.
 *
 * Each generated kernel is a single ACU-only program with batch dimension
 * BSLOTS (48 = 16 attention heads x 3 hi/lo terms).  Buffer order matches
 * the 3-D hbir.matmul graph:
 *   buf0 = Bmat (BSLOTS x K x N int8, row-major)
 *   buf1 = Amat (BSLOTS x M x K int8, row-major)
 *   buf2 = out  (BSLOTS x M x N f32, row-major), out = Amat @ Bmat
 */
#ifndef S600_TAE_BMM_INTERNAL_H
#define S600_TAE_BMM_INTERNAL_H

#include "s600ops.h"

typedef struct {
    int B; /* batch slots in the generated program (48 for 16 heads x 3) */
    int M, K, N; /* kernel dimensions (padded for TAE: K/N multiples of 64) */
    const s600_kernel_t *kernel;
} s600_tae_bmm_shape_t;

extern const s600_tae_bmm_shape_t s600__tae_bmm_shapes[];
extern const int s600__tae_bmm_nshapes;

/* Idempotent; also called by a constructor in the generated data file. */
void s600__tae_bmm_init_static(void);

#endif /* S600_TAE_BMM_INTERNAL_H */
