/* s600own_kvwrite.h -- device KV-cache write for S600 (runtime copy engine).
 *
 * Writes the K/V rows of a prefill chunk (t tokens) or one decode token (t=1)
 * into a static head-major KV cache, expanding GQA n_rep when requested.
 * The data movement is done by the runtime's device copy engine
 * (s600_gather_rows_async / s600_copy_async): the calling host thread only
 * forms source/destination addresses and row indices and submits them, it
 * never reads or copies the K/V payload.
 *
 * This is intentionally a small glue module rather than a VPU kernel: the
 * VPU/TAE output streams are contiguous and the head-major cache rows of one
 * token are strided by S*D elements, so a single VPU task cannot scatter a
 * token across heads.  The runtime copy engine performs one gather job per
 * KV head (t row segments) and can run on its worker thread concurrently with
 * the main thread.  For an 8-head native cache (recommended) pass H=8,
 * n_rep=1; for the legacy expanded cache pass H=16, n_rep=2.
 */
#ifndef S600OWN_KVWRITE_H
#define S600OWN_KVWRITE_H

#include <stddef.h>
#include <stdint.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when the runtime device-copy engine is present and the KV write can run. */
int s600_own_kv_write_available(void);

/* 1 when the runtime exposes the batched multi-segment copy API
 * (`s600_copy_segs_async`): one copy job carries all K/V head segments, so
 * the host submits a single job instead of one gather job per head.  The
 * fallback (per-head s600_gather_rows_async) is correct but incurs ~6 us of
 * job overhead per head; Torch-FL should only turn on the KV fast path when
 * this returns 1. */
int s600_own_kv_write_batch_available(void);

/* Synchronous device KV write.  Returns 0 on success, -1 on bad arguments or
 * copy-engine failure.
 *
 *   kv_k, kv_v : device f16 cache [L, H, S, D], head-major and contiguous.
 *   k, v       : device f16 rows for t tokens in *token-major* layout
 *                [t, nkv, D] (the raw projection / qknorm output; nkv=H/n_rep).
 *                For t == 1 this is identical to the decode [1, nkv, 1, D]
 *                layout, so the same call serves both paths.  Passing the raw
 *                token-major K/V removes the head-major transpose that the old
 *                prefill path did before kv_write.
 *   n_rep      : GQA repeat factor; each KV head g is written to cache heads
 *                g*n_rep .. g*n_rep+n_rep-1 (TAE GQA mapping).
 *   layer, pos : destination layer and first token position
 *                (0 <= layer < L, pos >= 0, pos + t <= S).
 *   t          : number of tokens (1 decode, 16/64 prefill chunk, ...).
 *   H, S, D    : cache head count, max sequence length, head dim.
 */
int s600_own_kv_write_f16(void *kv_k, void *kv_v,
                          const void *k, const void *v,
                          int n_rep, int layer, int pos, int t,
                          int H, int S, int D);

/* Asynchronous form: submits the gather/copy jobs on the caller's stream and
 * returns immediately.  Ordering with later BPU work is the caller's
 * responsibility: submit later KV readers on the same stream, or sync with
 * s600_own_kv_sync(st) / s600_stream_sync(st).  The stream must belong to a
 * context whose copy queue is ordered with the BPU kernels that consume the
 * KV cache. */
int s600_own_kv_write_f16_async(s600_stream *st, void *kv_k, void *kv_v,
                                const void *k, const void *v,
                                int n_rep, int layer, int pos, int t,
                                int H, int S, int D);

/* Head-major variant: k/v are device f16 `[nkv, t, D]` (the layout the
 * current prefill path produces after `transpose(0,1).contiguous()` and the
 * layout `_s600_kv_write_chunk` consumes).  Each (KV head, repeat) is one
 * contiguous t*D*2-byte copy, so a prefill chunk needs only
 * nkv*n_rep*2 segments instead of nkv*n_rep*t*2; with the batched copy API
 * this is much cheaper for t>1.  For t==1 this is identical to the
 * token-major layout above, so the same pointer works for decode. */
int s600_own_kv_write_f16_headmajor(void *kv_k, void *kv_v,
                                    const void *k_hm, const void *v_hm,
                                    int n_rep, int layer, int pos, int t,
                                    int H, int S, int D);
int s600_own_kv_write_f16_headmajor_async(s600_stream *st, void *kv_k,
                                          void *kv_v, const void *k_hm,
                                          const void *v_hm, int n_rep,
                                          int layer, int pos, int t, int H,
                                          int S, int D);

/* Token-major cache variant (8-head native, n_rep==1):
 *   cache: kv_k/kv_v f16 `[L, S, nkv, D]` (token-major, no head padding);
 *   k/v  : f16 `[t, nkv, D]` token-major (raw qknorm / v_proj output).
 * Each of K and V is one contiguous `t*nkv*D*2` byte copy, so a write is
 * just two segments in one copy job; prefill needs no transpose/scatter.
 * This is the layout proposed to TAE for a `token_stride` GQA path. */
int s600_own_kv_write_f16_tm(void *kv_k, void *kv_v,
                             const void *k, const void *v,
                             int layer, int pos, int t,
                             int S, int nkv, int D);
int s600_own_kv_write_f16_tm_async(s600_stream *st, void *kv_k, void *kv_v,
                                   const void *k, const void *v,
                                   int layer, int pos, int t,
                                   int S, int nkv, int D);

/* Wait for all copies previously submitted on the internal sync stream. */
int s600_own_kv_sync(s600_stream *st);

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_KVWRITE_H */
