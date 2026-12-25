/* s600own_argmax.h -- device argmax for S600 (own VPU kernels).
 *
 * logits f16 [n] in device memory -> int32 token index (first max; ties keep
 * the smallest index, NaN compares as larger than +inf so the first NaN wins,
 * -inf is the minimum, -0.0 == +0.0; matches torch.argmax on cpu/cuda).
 *
 * Pipeline (see kernels/own/REPORT_EMBED_ARGMAX.md):
 *   1. scan   : up to 6 VPU tasks on packed binary.mul buckets (max 49152
 *               f16 = 96 KB per window).  Each ACU call handles one 1 KB
 *               chunk = 512 f16 = 4 x 64-word vectors and stores a packed
 *               monotonic score (key16 << 9 | (511 - local)) at the chunk's
 *               out word0 (1 KB stride).  No cross-call state, no L1
 *               scratch.  A partial final window is first copied into a
 *               padded scratch buffer by the copy job, so the kernels never
 *               read past logits + n*2.
 *   2. copy   : multi-segment device copy jobs (s600_copy_segs_async):
 *               optional tail pad copy (<=96 KB, only when n is not a
 *               multiple of the window), then nchunks x 4 B to compact the
 *               chunk scores into a dense array.
 *   3. combine: 1 VPU task (bin512, 2 calls): global max key -> smallest
 *               token index among chunks with that key; out word0 = token.
 * Total: <= 7 VPU tasks (1 for n<=4096, 2 for n<=49152, 4 for 151936,
 * 7 for 262144) + up to 2 copy jobs per call.  No host reduction, no logits
 * D2H; the host reads only the final 4-byte token id.
 *
 * Requirements / limits:
 *   - logits: contiguous f16 at a device (BPU-accessible) address, n = vocab
 *     passed to create (same n every call), 2-byte elements.  Exactly n*2
 *     bytes are read from the logits buffer (the partial tail is copied into
 *     a padded scratch window and padded positions are masked to -inf).
 *     logits must stay valid for the duration of the call.
 *   - 1 <= n <= 262144 (512 chunks of 512 f16).
 *   - f16 only (logits are f16 in the flagos pipeline).  f32 logits must be
 *     converted to f16 first (ties then resolve at f16 granularity, i.e.
 *     torch.argmax(logits.half()) semantics).
 *   - ABI: s600_ctx from s600_open(); kernel images are built for the
 *     runtime's EXT path (s600_run_ext).
 *
 * Usage:
 *   s600_argmax *am;
 *   s600_own_argmax_create(ctx, 151936, &am);
 *   s600_own_argmax_f16(am, logits_dev, 151936, token_dev, &tok, &us);
 *   s600_own_argmax_destroy(am);
 */
#ifndef S600OWN_ARGMAX_H
#define S600OWN_ARGMAX_H

#include <stdint.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct s600_argmax s600_argmax;

int  s600_own_argmax_create(s600_ctx *ctx, int vocab, s600_argmax **out);
void s600_own_argmax_destroy(s600_argmax *a);

/* Device argmax over logits[0..n).  n must equal the vocab given to create.
 * token_out_dev: optional device int32 buffer receiving the token id (a
 * 4-byte device write from the final kernel; no H2D data path).
 * token_host: optional host int32 receiving the id (the only host read is
 * this 4-byte value).
 * us: optional wall time (microseconds) for the whole call.
 * Returns 0 on success, <0 on error. */
int s600_own_argmax_f16(s600_argmax *a, const void *logits_dev, int n,
                        int32_t *token_out_dev, int32_t *token_host,
                        double *us);

/* Debug: internal device buffer (0=scan0 out, 1=scan0 mask, 2=dense chunk
 * scores, 3=combine out, 4..6=scan1..3 out, 7=tail pad buffer); tests only. */
void *s600_own_argmax_debug_buf(s600_argmax *a, int which);

/* Maximum VPU tasks per call (up to 6 scan windows + combine) and copy jobs
 * (chunk-score compact, plus one optional tail pad copy); scratch bytes =
 * all mask/scan-out windows + dense + combine out + optional tail buffer.
 * s600_own_argmax_last_timings fills t[0..5] (per-scan-task, copy, combine). */
int    s600_own_argmax_last_timings(s600_argmax *a, double *t, int n);
int    s600_own_argmax_num_tasks(void);
int    s600_own_argmax_num_copies(void);
size_t s600_own_argmax_scratch_bytes(void);

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_ARGMAX_H */
