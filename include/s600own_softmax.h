/* s600own_softmax.h -- fused causal-masked f32 row softmax (own VPU kernel).
 *
 * probs[r][c] = softmax_c( scores[r][c] + (c <= past + r ? 0 : -inf) )
 * Masked entries use -2^100 (finite, exp -> 0).  T is 16 (prefill chunk)
 * or 1 (decode); kv_len <= 2048.  Row stride is
 *   Lpad = next_pow2(max(256, kv_len))  for T=16
 *   Lpad = 2048                         for T=1
 * Columns in [kv_len, Lpad) are masked.  Internally the T=16 matrix is
 * processed in row slices so each task's buffers fit the packed ACU
 * shapes (1 task for Lpad<=512, 2 for 1024, 4 for 2048; T=1 is 1 task).
 * All slices are plain s600_run calls on the same ctx/stream.
 *
 * Buffers (device memory; all f32):
 *   scores : [T, Lpad] dense row-major
 *   probs  : [T, Lpad] dense row-major
 *   param  : s600_own_softmax_slice_bufsize(T, kv_len) bytes (8192 for
 *            T=1, 16384 for Lpad=256, 32768 otherwise).  The kernel reads
 *            one 32-bit header per 16 KiB pass at
 *            (pass * pass_size + pass_size - 1024), with
 *            pass_size = min(slice_rows*Lpad*4, 16384) and
 *            header = ((kv_len-1) << 16) | ((past + row_base +
 *            pass*rows_per_pass) & 0xffff).  Use
 *            s600_own_softmax_fill_param()/s600_own_softmax_run().
 *
 * For head loops (Qwen3 16 heads) pass scores_head/probs_head =
 * base + h*T*Lpad; TAE PV accepts probs head rows with stride Lpad.
 */
#ifndef S600OWN_SOFTMAX_H
#define S600OWN_SOFTMAX_H

#include <stddef.h>
#include <stdint.h>
#include "s600ops.h"

/* ---- head-batched API (layout [H, T, Lpad], H=16) --------------------
 * One call processes H heads x T rows; scores_head h at
 *   scores + h*T*Lpad   (row = h*T + token; causal mask uses token = row%T).
 * T is 16 (prefill chunk) or 1 (decode, Lpad=2048).  Each internal task
 * is a contiguous row block (<=96 KiB = 6 passes; 128 KiB buckets are not
 * reliable for this kernel).  For T=16,H=16,Lpad=256: tasks are 96+96+64
 * rows (3 tasks); Lpad=512: 48x5+16 (6 tasks); Lpad=1024: 24x10+16 (11
 * tasks); Lpad=2048: 12x21+4 (22 tasks); T=1: 12+4 rows (2 tasks).
 */
size_t s600_own_softmax_heads_bufsize(int T, int H, int kv_len);
size_t s600_own_softmax_heads_slice_bufsize(int T, int H, int kv_len);
int    s600_own_softmax_heads_slices(int T, int H, int kv_len);
int    s600_own_softmax_heads_run(s600_ctx *ctx, const void *scores_dev,
                                  void *probs_dev, void *param_dev,
                                  int T, int H, int kv_len, int past,
                                  double *task_us);
int    s600_own_softmax_heads_f32(const void *scores_dev, void *probs_dev,
                                  int T, int H, int kv_len, int past);

#ifdef __cplusplus
extern "C" {
#endif

int    s600_own_softmax_available(void);

/* Lpad used for (T, kv_len); 0 if unsupported. */
int    s600_own_softmax_lpad(int T, int kv_len);

/* Buffer bytes for full scores/probs: T * Lpad * 4. */
size_t s600_own_softmax_bufsize(int T, int kv_len);

/* Param buffer bytes (one task slice): 8192 (T=1), 16384 (Lpad=256),
 * or 32768 (Lpad>=512). */
size_t s600_own_softmax_slice_bufsize(int T, int kv_len);

/* Number of row-slice tasks used internally: 1 for T=1/Lpad<=512,
 * 2 for T=16 Lpad=1024, 4 for T=16 Lpad=2048. */
int    s600_own_softmax_slices(int T, int kv_len);

/* Build the kernel descriptor (image is copied into img; img must be
 * S600_VPU_IMAGE_LEN writable bytes). */
int    s600_own_softmax_make(int T, int kv_len, s600_kernel_t *out,
                             uint8_t *img);

/* Write the per-pass header words into param_dev (host-writable memory;
 * same convention as s600_mem_alloc).  Only the header words are written;
 * the rest of param_dev is ignored by the kernel. */
int    s600_own_softmax_fill_param(void *param_dev, int T, int kv_len,
                                   int past, int row_base);

/* Low-level: run on an existing ctx (synchronous).  Returns task_us if
 * non-NULL.  scores/probs/param are device pointers. */
int    s600_own_softmax_run(s600_ctx *ctx, const void *scores_dev,
                            void *probs_dev, void *param_dev,
                            int T, int kv_len, int past, double *task_us);

/* High-level (internal ctx, mutex-serialized).  Returns 0/-1. */
int    s600_own_softmax_f32(const void *scores_dev, void *probs_dev,
                            int T, int kv_len, int past);

/* ---- head-batched API (layout [H, T, Lpad], H=16) --------------------
 * One call processes H heads x T rows; scores_head h at
 *   scores + h*T*Lpad   (row = h*T + token; causal mask uses token = row%T).
 * T is 16 (prefill chunk) or 1 (decode, Lpad=2048).  Each internal task
 * is a contiguous row block (<=96 KiB = 6 passes; 128 KiB buckets are not
 * reliable for this kernel).  For T=16,H=16,Lpad=256: tasks are 96+96+64
 * rows (3 tasks); Lpad=512: 48x5+16 (6 tasks); Lpad=1024: 24x10+16 (11
 * tasks); Lpad=2048: 12x21+4 (22 tasks); T=1: 12+4 rows (2 tasks).
 */
size_t s600_own_softmax_heads_bufsize(int T, int H, int kv_len);
size_t s600_own_softmax_heads_slice_bufsize(int T, int H, int kv_len);
int    s600_own_softmax_heads_slices(int T, int H, int kv_len);
int    s600_own_softmax_heads_run(s600_ctx *ctx, const void *scores_dev,
                                  void *probs_dev, void *param_dev,
                                  int T, int H, int kv_len, int past,
                                  double *task_us);
int    s600_own_softmax_heads_f32(const void *scores_dev, void *probs_dev,
                                  int T, int H, int kv_len, int past);

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_SOFTMAX_H */
