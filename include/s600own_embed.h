/* s600own_embed.h -- device embedding lookup for S600 (own VPU kernel).
 *
 * Row gather on device: out[t] = weight[id[t]]  (f16 rows of `hidden` f16;
 * hidden = 1024 -> 2048 B/row).  The table stays in device memory: the host
 * never reads the weight data; it only reads the token id scalars (from the
 * device id buffer or a host array) to form the row addresses, and the VPU
 * task performs the device->device row copy (no row copy on the CPU).
 *
 * The VPU has no indirect load, so the row address IS computed on the host
 * from the id (weight + id*row_bytes); the copy itself is one VPU task per
 * row (shape bin512, ~0.17 ms), or - when the runtime device copy engine is
 * available - s600_gather_rows_async / s600_copy_async (see lookup/env).
 *
 * Buffers: kernel buffer size = s600_own_embed_bufsize() = 2048 B.
 *   buf0 = weight + id*2048 (f16 row)   [device address, BPU-accessible]
 *   buf1 = same as buf0 (unused by the body; the shape needs 2 IN buffers)
 *   buf2 = out row (f16, 2048 B)
 * API:
 *   s600_embed *e;
 *   s600_own_embed_create(ctx, &e);
 *   s600_own_embedding_lookup(e, weight_dev, ids_dev, 0, n, out_dev, 1024, 151936, &us);
 *   s600_own_embed_destroy(e);
 * Token ids may live in device memory (int32 or int64) or on the host; a
 * cacheable device id buffer is invalidated before the host reads the ids.
 */
#ifndef S600OWN_EMBED_H
#define S600OWN_EMBED_H

#include <stddef.h>
#include <stdint.h>

#include "s600ops.h"
#include "s600vpu.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct s600_embed s600_embed;

/* kernel-level API (no state) */
size_t s600_own_embed_bufsize(void);                     /* 2048 */
int    s600_own_embed_make(s600_kernel_t *out, uint8_t *img);

/* batch state: owns image + kernel + stream; one per (ctx, mode) */
int  s600_own_embed_create(s600_ctx *ctx, s600_embed **out);
void s600_own_embed_destroy(s600_embed *e);

/* Device->device copy of one 2048 B row (VPU task, zero-copy EXT path). */
int s600_own_embed_row(s600_embed *e, const void *row_src, void *row_dst,
                       double *us);

/* Embedding lookup.  ids: device int32/int64 buffer when ids_from_device!=0,
 * else a host int32 array.  n rows are copied: out[t] = weight[id[t]];
 * hidden must be 1024.  mode: 0 = VPU row-copy tasks (default, independent of
 * the runtime copy engine); 1 = runtime device-copy engine (s600_gather_rows
 * / s600_copy, used when available).  */
int s600_own_embedding_lookup(s600_embed *e, const void *weight,
                              const void *ids, int ids_from_device,
                              int ids_i64, int n, void *out,
                              int hidden, int vocab, double *us);

/* same, ids always a host int32 array (convenience; prefill prompt ids) */
int s600_own_embedding_lookup_host(s600_embed *e, const void *weight,
                                   const int32_t *ids, int n, void *out,
                                   int hidden, int vocab, double *us);

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_EMBED_H */
