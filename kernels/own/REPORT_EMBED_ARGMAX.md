# Device embedding + argmax + f16->int8 quantize (own VPU kernels)

Status (this file is updated as work progresses; nothing here is committed by me):

| item | status |
|---|---|
| device embedding (`own_embed.*`) | **done / accepted** (HEAD a5f2325; board: ALL OK, bit-exact) |
| device argmax (`own_argmax.*`) | **done / accepted** (see REPORT_ARGMAX.md; historical analysis below) |
| device f16->int8 per-row quantize (`own_quant.*`) | **not started on device; ISA assessed, design below** |

---

## 1. Device embedding (`include/s600own_embed.h`, `src/own/own_embed.c`, `tests/test_own_embed.c`)

Row copy `out[t] = weight[id[t]]` on device, hidden=1024 (2048 B f16 rows):

* **own VPU path**: one identity/row-copy task per row on shape `bin512`
  (body = 4x LD A chunk / ST back; out buffer writeback reads the L1 A
  region, so a plain device->device row copy).  Kernel API:
  `s600_own_embed_bufsize()==2048`, `s600_own_embed_make(&k,img)`.
  Stateful API: `s600_own_embed_create(ctx,&e)`, `s600_own_embed_row`,
  `s600_own_embedding_lookup(e, weight, ids, ids_from_device, ids_i64, n,
  out, hidden, vocab, &us)`, `s600_own_embedding_lookup_host(...)`,
  `s600_own_embed_destroy`.
* **runtime copy engine path**: when the runtime provides
  `s600_gather_rows_async` (weak symbol), the lookup uses it
  automatically: one `s600_gather_rows_async` call does all n rows with
  system DMA (no VPU task); the own VPU row tasks are the fallback.
* Token ids: host int32 array or a device buffer (int32/int64); a cacheable
  id buffer is invalidated before the host reads the 4/8-byte id scalars.
  The weight table is never touched by the host (only the row addresses are
  formed, `weight + id*2048`).
* Board numbers (own VPU path, bucket 1024 x 2048 B table, `test_own_embed`):
  bit-exact vs weight rows (random, boundary ids 0 / vocab-1, out-of-range
  ids rejected); prefill 16 tokens ~1.84 ms (115 us/token, async pipeline).
  With the runtime copy engine (HEAD a5f2325 hardware run by lead): decode
  warm ~19 us, prefill 16 rows ~91 us.
* Limits: hidden must be 1024 (2048 B row); one VPU task per row on the own
  path; table must be BPU-accessible device memory (hb_bpu_mem_alloc /
  s600_mem_alloc).

## 2. Device argmax (`include/s600own_argmax.h`, `src/own/own_argmax.c`, `tests/test_own_argmax.c`)

Historical notes from the first prototype (the final implementation is in
REPORT_ARGMAX.md and passes `test_own_argmax` for 17/1000/151936).
Correctness target: f16 logits [n] in device memory ->
int32 first-max index (ties -> smallest index, NaN > +inf, -inf min), host
reads only the final 4-byte token id.

Current (in-tree) pipeline: 5 x 64 KiB scan tasks (bucket 16384, 64 chunks
each) + 1 combine task (bucket 8192) + 1 combine+fold task (bin512), 7 VPU
tasks + 22 small `hb_bpu_memcpy` copies, ~930-1300 us/call.  `test_own_argmax`
fails (`rc=-8`: final index out of range) for every vocab; the scan kernel's
per-pass result vector is garbage (rodata constants), so the defect is in the
scan body's L1-scratch chain, not in the C wrapper.

### What is verified on the board (probes in `kernels/own/build/amdbg/`)

* VPU primitives (int ALU): `IADD`, `IAND`, `IOR`, `IXOR`, `ISHL`/`ISHR` by
  U[1]=7/U[3]=2/U[7]=1, `IASHR` by U[2]=0x3f (== arithmetic >>31; logical
  ISHR by 0x3f is NOT usable), `IMAX`/`IMIN` (signed), `ISUB` (signed
  **saturating**: exact for our [-65535,65535] differences).  `IMUL` is NOT
  a 32-bit multiply (do not use).
* f32 `max` propagates NaN (returns NaN if either operand is NaN).
* Per-call f16 -> monotonic int key (h ^ sign-extend(sign)), negative-NaN
  canonicalisation to +max, even/odd lane key + index computation and
  strict-max combine **all work** (probe W1: crafted 2.0/4.0/8.0/-1/-2/
  +NaN/-NaN case exact, including tie -> smallest index).
* L1 scratch facts: cross-call ST/LD works for slots at `0xC000..0xC200`
  and at `0xC400/0xC800` (`0x3000`/`0x3100`/`0x3200` words); the region
  `0x8000..0xC000` is the captured image's rodata and must NOT be written;
  `0xC100..0xC200` seems to hold ACU state.  A single-vector IMAX chain
  (key only, no index) verified 64/64 chunks on bucket 16384 and 4 passes
  on bucket 4096.  On bucket 131072 (32 passes) the same chain shows 13
  wrong pass-0 chunks -> multi-pass buckets are not safe for L1-scratch
  chains; multi-pass/big buckets must be avoided or verified differently.
* Two-vector (key + index) chain with L1 scratch has NOT produced a correct
  pass result yet: the stored key/index end up as template rodata constants
  (`0x3F800000`, `0x7FFF`), i.e. the chain's `prev` value (or its select
  mask) is wrong for the two-slot layout.  This is the remaining bug.

### Suggested fix path (design, not yet implemented)

Use **stateless per-1KB-chunk key32** and single-vector chains only:
`key32 = (k_signed << 9) | (511 - jj)` (25 bits: value + local index within
512 f16), IMAX-reduced over 4 LD chunks and 64 lanes (SH + IMAX, both
verified) per call; out chunk word0 = key32 (no L1 scratch at all).  Then
reduce the per-chunk keys in a second kernel with a single-vector IMAX chain
(bucket 16384: 4 passes x 16 chunks, verified) where the chain value carries
`(key_signed << 13) | ((15-c)<<9) | rem13` (29 bits, fits).  The cross-pass
level needs the 4-bit pass index, which makes 16+18 = 34 > 32 bits in one
word: do it in two stages instead - stage A: global max value only
(single-vector IMAX chain over key16; 2-3 tasks), stage B: first index with
value == max (equality test + IMIN of masked local index; single-vector
IMIN chain; 2-3 tasks).  That is ~6 tasks and 0-2 DMA copies (results can be
left at 16 KB stride and read by the next kernel's per-call inputs), well
inside the <=0.5 ms target, and every primitive it needs has been verified
on the board.  The current 7-task/22-copy prototype should be replaced by
this rather than debugged further.

## 3. Device f16 -> int8 per-row quantize (`own_quant.*`) -- for w8

TAE status (from tae): per-channel w_scale is folded into the compact TAE
w8 kernel (weight_prepare_f16_scaled); the only missing piece is
`A_i8[M,K]` (int8, row-major, 64B aligned) + `a_scale[M]` f32 with
`a_scale[m] = max_k |A[m,k]| / 127`, `A_i8 = clamp(round(A / a_scale), -127,
127)`.

### ISA findings

* own ISA has **CVT16** (f16 even lanes -> f32, verified in rmsnorm/qknorm)
  and **CVT32** (f32 -> f16 low half, used in qknorm_big); there is **no
  verified f16/f32 -> int8 conversion opcode** in the own emitter tables.
  `docs/vpu.md` / `REPORT.md` only document these two CVTs.
* the captured `mm64` quantize template is f32 input, fixed 64x64, and its
  0x42c80000 (100.0f) command field is not a simple multiplicative scale
  (tae's probes: 50.0/200.0 both break it; the field is paired with the
  dequant block) -> not reusable for dynamic per-row f16 quantize.
* int8 *arithmetic* is still possible with the verified integer/float ALU:
  f16->f32 via CVT16, f32 absmax with f32 `max` + SH fold (both verified),
  scale = 127/absmax with f32 `rec` + `mul` (unary rec verified),
  round-to-int with the f32 "add 1.5*2^23 and subtract" trick (0x4B400000),
  clamp with signed `IMAX`/`IMIN` (verified), and int8 packing with
  `IAND`/`IOR`/shifts (verified).  What is missing is only a **dense
  4-int8-per-word packing** without a stride-2 permute (SH only does
  clamped shifts within 32-word halves), unless the output layout can be
  `2 int8 per 32-bit word` (50% memory) or TAE can consume a different
  layout / a captured int8-CVT opcode is found.

### Proposed interface (to align with tae / torchfl)

```c
/* s600own_quant.h (design; not implemented yet) */
typedef struct s600_quant s600_quant;
int  s600_own_quant_create(s600_ctx *ctx, int K, s600_quant **out);
void s600_own_quant_destroy(s600_quant *q);
/* A f16 [M,K] device row-major -> A_i8 int8 [M,K] (layout TBD with TAE:
 * dense row-major, or 2 int8/word), a_scale f32 [M], optional absmax [M].
 * per-row symmetric: a_scale[m] = absmax[m]/127, q = clamp(round(A/a_scale),-127,127)
 */
int  s600_own_quant_f16(s600_quant *q, const void *A_f16_dev, int M,
                        void *A_i8_dev, float *a_scale_dev,
                        float *absmax_dev, double *us);
```

ETA: ISA assessment done; with the fixed argmax out of the way, a per-row
M=1 quantize prototype (f16->f32, absmax, scale, quantize) on top of the
verified primitives is ~1 board session if a 2-int8/word or 4-int8/word
output layout workable for TAE is agreed; the open item is the dense int8
packing / int8 CVT opcode.

---

## Appendix (argmax debug session notes, for whoever picks this up)

Verified root-cause facts from the last probes (packs under `kernels/own/build/amdbg/`,
all on bucket 16384 unless noted):

1. **Per-call compute is correct**: one call that reads A rel 0..0xC0 and B mask
   rel 0..0xC0, computes monotonic int keys + even/odd lane keys + strict-max
   combine (`smax`), and stores `v8`->rel0, `v9`->rel0x40 produces bit-exact
   keys/indices for crafted 2.0/4.0/8.0/-1/-2/+NaN/-NaN input including the
   +NaN > +inf and tie->smallest-index rules (probe W1).
2. **L1/scratch m1 probe** (constant marker 0x7FFF stored at words
   0x3000 / 0x3040 / 0x3200, read back one call later at 0x2F00 / 0x2F40 / 0x3100):
   all three slots return the marker -> cross-call ST/LD of a constant vector
   works for these offsets.  The `0x3040` slot returned the *key* marker
   (0x7FFF) rather than the value stored there in one probe (v15 = v1+0x80) ->
   a vector derived from v1 did not survive the round trip; treat L1 scratch
   semantics as only partially characterised.
3. **Single-vector IMAX chain** (key only, value = input word): 512/512 chunks
   correct on bucket 131072 and 64/64 on bucket 16384 in one run (`z1_*`), but
   the identical control body failed in a later run (`q3`: chunk1 returned
   0x440 = chunk0 result + 0x400 instead of 0x80; chunk15 = 0x3f800000 rodata)
   -> **the cross-call L1-scratch chain is not deterministic / not safe**.
   Two-vector chains never produced a correct pass result (stored values are
   rodata constants 0x3F800000 / 0x7FFF).
4. `0x8000..0xC000` in L1 is the captured image's rodata: writing it breaks the
   template; reading it returns f32 constants (0x3F800000 etc.).  Safe scratch
   observed: 0xC000..0xC200 (plus 0xC400/0xC800 in the m1 probe).
5. A `LD`/`ST` offset is limited to the call's 16 KiB L1 windows: A = 0..0x4000,
   B = 0x4000..0x8000 (call_base = 0x400 * call_in_pass added by the ACU), so a
   single call can only see its own 1 KB chunk (+ mask); "gather other chunks
   with large LD offsets" does NOT work (addresses wrap inside L1).
   Out chunks are 1 KB each, so n results end up n KiB apart.

Consequences for the next attempt: do not rely on cross-call L1 scratch.
The clean route is (a) per-call stateless result into the out chunk, then
(b) **a second kernel that reads the 1 KB-strided results** — but since LD
cannot stride, the only ways to merge are the runtime copy engine
(`s600_copy`/`s600_gather_rows` on the now-merged runtime, one call for the
whole compaction) or a captured/own kernel that is verified not to need L1
scratch.  A viable concrete plan once the runtime copy engine is in the clean
tree: K1 (per-1KB-chunk key32, no scratch) -> `s600_gather_rows` 1 call to
compact the n_chunks words (dense) -> K2 (single task, each call reads 64
dense results at rel0 and tree-folds them, no scratch) -> K3 final fold.
That is 3 VPU tasks + 1 DMA call, and every per-call piece is already verified.
