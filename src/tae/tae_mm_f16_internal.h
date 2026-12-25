#ifndef S600_TAE_MM_F16_INTERNAL_H
#define S600_TAE_MM_F16_INTERNAL_H

#include "s600ops.h"

#include <stddef.h>

/* Persistent worker pool shared with other TAE host-side kernels (bmm). */
typedef void (*s600_tae_task_fn)(void *ctx, int task);
void s600__tae_parallel_for(void *ctx, int ntasks, s600_tae_task_fn fn);

/* One entry of the generated int8 (ACU-only) Qwen3 matmul kernel table.
 * The kernel expects, in buffer-index order:
 *   in[0] = B (K x N int8 row-major)
 *   in[1] = A (M x K int8 row-major)
 *   out   = f32 M x N, value = A_int8 @ B_int8 (scale 1.0)
 */
typedef struct {
    int M, K, N;
    const s600_kernel_t *kernel;
} s600_tae_i8_shape_t;

extern const s600_tae_i8_shape_t s600__tae_i8_shapes[];
extern const int s600__tae_i8_nshapes;

/* Idempotent; also called by a constructor in the generated data file. */
void s600__tae_i8_init_static(void);

#endif /* S600_TAE_MM_F16_INTERNAL_H */
