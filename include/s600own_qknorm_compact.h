/* s600own_qknorm_compact.h -- compact-table fused qknorm+rope (D=128).
 *
 * Same numerics as `s600_own_qknorm_*` (f32 RMSNorm eps=1e-6 -> one f16
 * rounding -> f16 rope), but the table input is ONE 1024 B block per token:
 *
 *   [ w(128 f16 = 256 B) | cos(128 f16 = 256 B) | sin(128 f16 = 256 B) | pad ]
 *
 * rather than repeating that block once per 4-row group.  For decode:
 *   rows=16, heads=16 (q): 4 ACU calls share the token block;
 *   rows=8,  heads=8  (k): 2 ACU calls share the token block.
 *
 * Buffers: x, table and out are each `s600_own_qknorm_compact_bufsize(rows)`
 * = rows*256 bytes.  Only the first `ntokens * 1024` bytes of the table are
 * read (ntokens = rows/heads); the rest is ACU-shape padding.  This makes the
 * persistent table 2 KiB/token/layer (q+k) instead of 6 KiB/token/layer, and
 * the block can be assembled on device from shared cos/sin + layer weight.
 */
#ifndef S600OWN_QKNORM_COMPACT_H
#define S600OWN_QKNORM_COMPACT_H

#include <stddef.h>
#include <stdint.h>

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Supported: (rows=8, heads=8), (rows=16, heads=16) for compact_make_rows;
 * shared-cs also supports prefill-chunk rows=128/heads=8 (k) and
 * rows=256/heads=16 (q).  Returns rows*256 for rows in {8,16,128,256}. */
size_t s600_own_qknorm_compact_bufsize(int rows);

int s600_own_qknorm_compact_make_rows(int rows, int heads,
                                      s600_kernel_t *out, uint8_t *img);

/* Shared-cos/sin variant (the target layout):
 *   B block (1024 B per token): [cos(256 B) | sin(256 B) | wq(256 B) | wk(256 B)]
 * q (heads=16) reads cos/sin and w at +512 B; k (heads=8) reads the same
 * cos/sin and w at +768 B.  The same 1 KiB block can be assembled on device
 * from a shared cs table (512 B/token, across all layers) and the layer's
 * wq/wk (512 B total per layer): persistent memory is then ~0.5 KiB/token
 * + 14 KiB for a 28-layer model instead of 168-224 KiB/token.
 * The B buffer passed to the kernel still has to be at least
 * `s600_own_qknorm_compact_bufsize(rows)` bytes (ACU shape size); only the
 * blocks at the token offsets below are read.
 *
 * Big rows (prefill chunk, 16 tokens):
 *   rows=256, heads=16 (q): B buffer = 64 KiB = 4 passes of 16 KiB; pass p
 *     contains tokens 4p..4p+3 at local offsets 0..3 KiB (1 KiB each).
 *   rows=128, heads=8  (k): B buffer = 32 KiB = 2 passes of 16 KiB; pass p
 *     contains tokens 8p..8p+7 at local offsets 0..7 KiB.
 * The packed ACU loads only that pass's 16 KiB B slice, so the per-layer
 * chunk table must be laid out in this pass-padded form (see
 * s600_own_qknorm_cs_block_offset).  Only 16 KiB (q) / 16 KiB (k) of real
 * data is needed per layer; the rest is padding, and the buffer is rebuilt
 * once per chunk, not per layer.  For rows=8/16 the buffer is a single
 * pass and the block is at offset 0. */
int s600_own_qknorm_cs_make_rows(int rows, int heads,
                                 s600_kernel_t *out, uint8_t *img);

/* Byte offset of token's 1 KiB [cos|sin|wq|wk] block inside the B buffer
 * for the shared-cs kernel (rows=8/16/128/256, heads=8/16). */
static inline size_t s600_own_qknorm_cs_block_offset(int rows, int heads,
                                                     int token)
{
    int tokens_per_pass;
    size_t pass, local;
    (void)rows;
    tokens_per_pass = (heads == 16) ? 4 : 8; /* 16 calls/pass / (heads/4) */
    pass = (size_t)token / (size_t)tokens_per_pass;
    local = (size_t)token % (size_t)tokens_per_pass;
    return pass * 16384u + local * 1024u;
}

#ifdef __cplusplus
}
#endif
#endif /* S600OWN_QKNORM_COMPACT_H */
