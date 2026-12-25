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

/* ---- head-batched API (layout [H, T, Lpad], H=16 optimized) ---------
 * One call processes H heads x T rows; row = h*T + token; causal mask is
 * indexed by token = row % T (T=16) or token 0 (T=1 decode).
 * Scores/probs are row-major [H, T, Lpad] with
 *   Lpad = s600_own_softmax_heads_lpad(T, H, kv_len).
 * For T=16,H=16: Lpad<=256 uses 3 tasks (96+96+64 rows, <=96 KiB each),
 *   512 uses 6 tasks (48x5+16), 1024 uses 11 (24x10+16), 2048 uses 22
 *   (12x21+4).
 * For T=1,H=16: Lpad = next_pow2(max(256,kv_len)): L<=256 one 16 KiB
 *   task (~0.16ms), L<=512 one 32 KiB task (~0.18ms), L<=1024 one 64 KiB
 *   task (~0.24ms), L=2048 two tasks 12+4 rows (~1.15ms).
 * Tasks are <=96 KiB (6x16 KiB passes); 128 KiB packed buckets are not
 * reliable for this kernel.  H!=16 falls back per head (legacy T=1 Lpad
 * 2048).  heads_slice_bufsize is 98304 for H=16.
 */
int    s600_own_softmax_heads_lpad(int T, int H, int kv_len);
size_t s600_own_softmax_heads_bufsize(int T, int H, int kv_len);
size_t s600_own_softmax_heads_slice_bufsize(int T, int H, int kv_len);
int    s600_own_softmax_heads_slices(int T, int H, int kv_len);
int    s600_own_softmax_heads_run(s600_ctx *ctx, const void *scores_dev,
                                  void *probs_dev, void *param_dev,
                                  int T, int H, int kv_len, int past,
                                  double *task_us);
int    s600_own_softmax_heads_f32(const void *scores_dev, void *probs_dev,
                                  int T, int H, int kv_len, int past);

/* ---- 2-term per-row int8 probs (Lpad=256 only so far) ----------------
 * s_row = max_prob / 32512; hi = round(exp*127) = round(p/(256*s_row)),
 * lo = round((exp*127 - hi)*256) = round(p/s_row - 256*hi), pad columns 0.
 * Block-sparse output: for row = h*T + token (row stride Lpad*4 = 1024B):
 *   +0    hi dense int8[0..255]
 *   +256  s_row f32 repeated (word0 at +256)
 *   +512  lo dense int8[0..255]
 * Reconstruction: p ~= s_row * (256*hi + lo).
 * Caller buffer size = heads_bufsize(T,16,kv) (same sparse footprint as
 * f32 probs).  Supports T=16 H=16 kv<=256 (3 tasks, ~0.5ms) and T=1 H=16
 * kv<=256 (1 task, ~0.16ms).  Dense pack/scale array is a follow-up.
 */
#define S600_OWN_SOFTMAX_I8_HI_OFF    0
#define S600_OWN_SOFTMAX_I8_SCALE_OFF 256
#define S600_OWN_SOFTMAX_I8_LO_OFF    512
int    s600_own_softmax_heads_i8_run(s600_ctx *ctx, const void *scores_dev,
                                     void *probs_i8_dev, void *param_dev,
                                     int T, int H, int kv_len, int past,
                                     double *task_us);


#ifdef __cplusplus
}
#endif
#endif /* S600OWN_SOFTMAX_H */
