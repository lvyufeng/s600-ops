/* s600own_add_rmsnorm.h -- separate-pointer rows x 1024 f16 add_rmsnorm
 * (own VPU kernels; no host pack/unpack).
 *
 *   h = f16(x + residual),  y = f16(h * rstd * w),
 *   rstd = 1 / sqrt(mean(h^2) + 1e-6)   (f32 accumulation)
 *
 * Device buffers (all rows*2048 bytes, contiguous f16 rows):
 *   x_dev [rows,1024], residual_dev [rows,1024], w_rep_dev [rows,1024]
 *   (w repeated rows times on device), h_dev [rows,1024], y_dev [rows,1024].
 * Two VPU tasks per call:
 *   task 1: s600_own_add_rows(rows)   (x + residual -> h)
 *   task 2: rmsnorm_rows kernel       (h, w_rep -> y)
 * rows in {1, 2, 4, 8, 16, 32, 64} (64 = 2 tasks of 32 rows).  No host data copies.
 *
 * Low-level (matches torchfl's per-kernel own slot style):
 *   s600_own_add_rmsnorm_sep_rmsnorm_make_rows(rows, &k, img)  -> rmsnorm kernel
 *   + the existing s600_own_add_rows(rows, &k, img) for the add.
 */
#ifndef S600OWN_ADD_RMSNORM_H
#define S600OWN_ADD_RMSNORM_H

#include <stddef.h>
#include <stdint.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct s600_add_rmsnorm_sep s600_add_rmsnorm_sep;

size_t s600_own_add_rmsnorm_sep_bufsize(int rows);
int    s600_own_add_rmsnorm_sep_rmsnorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img);
int    s600_own_add_rmsnorm_sep_create(s600_ctx *ctx, int rows, s600_add_rmsnorm_sep **out);
void   s600_own_add_rmsnorm_sep_destroy(s600_add_rmsnorm_sep *s);
int    s600_own_add_rmsnorm_sep_run(s600_add_rmsnorm_sep *s,
                                    const void *x_dev, const void *residual_dev,
                                    const void *w_rep_dev,
                                    void *h_dev, void *y_dev, double *us);

#ifdef __cplusplus
}
#endif
#endif
