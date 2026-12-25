# Device glue for Qwen3 prefill/decode: masks, KV write, compact tables

Tree: `tree-393c1681e6222d5c`
Tasks: `device-ops`, `mask-kvcopy-glue`, `device-tables`
Base: `5b38ab5` (runtime `s600_copy_segs_async` / global task budget / arena;
TAE `s600_tae_bmm_f32_gqa` + `_multi_gqa`, 8-head compact KV).

This report covers what belongs to the "all-device" glue work:

1. device causal mask generation (delivered, board-verified);
2. device KV write / cast into the static cache (delivered, board-verified;
   performance caveat below);
3. device table construction and the compact shared-cos/sin table design
   (audit + decode prototype, board-verified);
4. the remaining cast/transpose/fused-attention glue plan and interface
   changes for Torch-FL/executor.

No pre-existing isa/tae/runtime/torchfl file was modified in this work; new
files are listed at the end and are ready for lead acceptance.

---

## 1. Where the host/glue time currently goes

The executor (Torch-FL) is in `/home/sunrise/Torch-FL/torch_fl/accelerator/bpu/`
and its ATen backend in `/home/sunrise/Torch-FL/csrc/aten/backends/bpu/`.
Line numbers are from the copies pulled for this audit.

### 1.1 Prefill (`s600_prefill.py`)

Init-time (one-time, but large H2D):

| what | where | size / behaviour |
|---|---|---|
| `cos_all` / `sin_all` | 58-68 | device rotary per 32 positions -> `.cpu()` -> host `cat` -> `.to(device)`; **512 B/token** total |
| `qk_q_tables` | 90-98 | host `cat/expand/repeat` -> `.to(device)`; 4 KiB/token/layer |
| `qk_k_tables` | 90-98 | host `cat/expand/repeat` -> `.to(device)`; 2 KiB/token/layer |
| `qk_k_pair_tables` | 100-116 | host construction of 4 blocks per 2 tokens -> `.to(device)`; 2 KiB/token/layer |
| static `kv_k` / `kv_v` | 50-55 | `torch.zeros([28,16,512,128])` f16 (0.23 GiB expanded; ~0.11 GiB if 8-head native) |

Per chunk:

| glue | where | note |
|---|---|---|
| causal mask `torch.full(-inf)` + `arange` + `where` | 236-241 | pure Python/ATen; **outside the timed mark** and counted as Python overhead |
| `q = qo.view(T,H,D).transpose(0,1).contiguous()` | 342-345 | qknorm output becomes head-major; non-contiguous -> StridedCopy host path |
| `k = ko.view(T,nkv,D).transpose(0,1).contiguous()` | 342-345 | same for K (measured inside qknorm) |
| `v = buf["v"].view(T,nkv,D).transpose(0,1).contiguous()` | 342-345 | same for V |
| `_s600_kv_write_chunk` | 352 | `s600_runtime.cc:2268 KvWriteChunk` = **host memcpy loop** |
| `kf = kv_k[lay,:,:kv_len].unsqueeze(0).to(f32)`, `vf` | 354-357 | f16->f32 cast + slice; measured `attn_kv_copy_cast` 11.4-12.2 ms |
| `qf = (q.to(f32)*scale).contiguous()` | 357-358 | f16->f32 + scale; measured `attn_q_prep` 20.6-22.7 ms |
| `kf_t = kf[0].transpose(1,2).contiguous()` | 357-358 | f32 transpose/contiguous; part of `attn_q_prep` |
| `sc = sc + mask[qs:qe].unsqueeze(0)` | 376 | `attn_mask_add` 10.4 ms; separate full-score pass |
| `pv.to(f16)` | 389 | f32->f16 cast |
| `attn.permute(1,0,2).reshape(T,q_dim).contiguous()` | 394-395 | `attn_out_copy` 2.9 ms; head-major -> token-major |

Recent L16 split (from the compile-plan lines 994-1001): `attn_q_prep`
20.6 ms, `pv_bmm` 19.7 ms, `qk_bmm` 17.3 ms, `kv_copy_cast` 11.4 ms,
`mask_add` 10.4 ms, `softmax` 8.2 ms, `out_copy` 2.9 ms; `kv_write` is
2.8 ms per chunk (28 layers of host memcpy). `qknorm` is the largest single
block (213.4 ms over the whole model; includes the three transposes above).

### 1.2 Decode (`s600_exec.py`)

| glue | where | note |
|---|---|---|
| `_build_rope_tables` | 392-450 | device rotary -> `.cpu()` -> host `cat` -> `expand().contiguous().to(device)` for `cos_q/sin_q/cos_k/sin_k`, `cs_q/cs_k`, `qk_q_tables/qk_k_tables`; **init-only**, but CPU construction + H2D |
| static KV tensors | 197-210, 361-366 | 16-head expanded `[28,16,512,128]` currently |
| `torch_fl._C._s600_kv_write(...)` | 677 | `module.cc:_s600_kv_write` = host memcpy (8 kv heads x `n_rep=2` rows for K and V) |
| fused attention `_s600_attn_f16_out` | 743-745 | `TaeAttnF16`; TAE f16 QK/PV already supports GQA `n_kv_heads=8` with arbitrary `head_stride` |
| non-fused `sdpa_prep` | 685-712 | `q.to(f32)*scale`, `kv[lay,:,:L].unsqueeze(0).contiguous().to(f32)` etc.; host/glue fallback only |

Other decode work (embedding/argmax) is owned by isa/other agents; our
scope excludes it.

### 1.3 Torch-FL/TAE facts confirmed in this audit

- **TAE f16 GQA** (`src/tae/tae_bmm.c`, `f16_qk_b_gqa` ~1056-1125 and
  `f16_pv_task_gqa` ~1380-1435): with `n_kv_heads=8`, each group reads
  `k/v + g*head_stride`; within a head the token stride is fixed 128 f16
  elements. Constraint: `head_stride >= L*128` elements.
  * 8-head compact cache `[L,8,S,128]`: pass `n_kv_heads=8,
    head_stride=S*128` (elements). No head gather/expand.
  * existing 16-head expanded cache `[L,16,S,128]`: pass `n_kv_heads=8,
    head_stride=2*S*128`; TAE reads heads 0,2,...,14. Therefore the compiled
    path's 56 per-layer `kv[lay,0::2].contiguous()` 8-head materialisations
    are unnecessary in both layouts — just pass the base/stride.
- **Prefill f32 GQA**: TAE added `s600_tae_bmm_f32_gqa` and
  `_multi_gqa` (base `5b38ab5`): `n_kv_heads=8`, QK `b=[8,128,N]` compact
  K^T and PV `b=[8,K,128]` compact V, Q/O stay 16-head; no host expand.
  This unblocks the compact 8-head cache for prefill as well.
- **No hardware scatter DMA**: `s600_run`'s A output is one contiguous
  stream, so a single VPU task cannot scatter a token into 16 head-major KV
  rows. The runtime device copy engine is a worker thread doing
  `hb_bpu_memcpy` per segment (`s600_copy_async` / `s600_gather_rows_async`
  / `s600_copy_segs_async`); the host only submits addresses/offsets.
  `s600_copy_segs_async` (new in `e1ff2b3`) combines all segments into one
  copy job.
- **Torch-FL copy fallback**: non-contiguous ATen views
  (`transpose().contiguous()`, slice+copy) go through
  `at::native::flagos::bpu::StridedCopy` (`bpu_copy.h`), which is host
  `memcpy` on host-mapped device memory; `_s600_kv_write`,
  `_s600_kv_write_chunk` (`s600_runtime.cc:2268`) are explicit host memcpy
  loops. That explains the 11-23 ms `kv_copy_cast`/`q_prep` profile.

---

## 2. Delivered: device causal mask

Files:

- `include/s600own_mask.h`
- `src/own/own_mask.c` (generated by `kernels/own/own_mask.py`)
- `tests/test_own_mask.c`

### 2.1 Design

Two pieces, both device-side:

1. **Triangle kernel** `s600_own_mask_tri_make`: a bin256 own VPU kernel
   (1 KiB, one ACU call) that writes the constant 16x16 f32 block
   `tri[r][c] = 0.0f if c<=r else -inf (0xFF800000)`. The body derives the
   flat lane index from the A stream base (`J = v1 >> 2`), then
   `row = J>>4 + 4*vector`, `col = J&15`, and compares `col > row` with
   integer ALU ops, producing the exact bit pattern in registers; no host
   table is uploaded. It is generated once at module init on the device.
2. **Mask builder** `s600_own_causal_mask_f32(mask_dev, T, kv_len, past)`:
   uses the runtime device copy engine:
   - zero-fill `T*kv_len*4` bytes from a persistent zero buffer
     (one-time 128 KiB memset at init; chunked above that);
   - copy T triangle rows (T*4 bytes each) to `mask[r][past..past+T)`;
   - if `past+T < kv_len` (a max-seq-wide mask rather than the executor's
     compact `kv_len=past+T`), fill columns `[past+T,kv_len)` with `-inf`
     from a persistent `-inf` buffer.
   The host computes no mask values; it only passes pointers/lengths.

The result is bit-for-bit the matrix the Python prefill path builds with
`torch.full(-inf)` + `arange` + `where`: `mask[r][c] = (c <= past+r) ?
0.0f : -inf`. (VPU softmax replaces `-inf` with `-1e30f` internally and
keeps the all-masked-row NaN behaviour.)

API:

```c
size_t s600_own_mask_tri_bufsize(void);               /* 1024 */
int    s600_own_mask_tri_make(s600_kernel_t*, uint8_t*);
size_t s600_own_causal_mask_bufsize(int T, int kv_len); /* T*kv_len*4 */
int    s600_own_causal_mask_available(void);          /* 1 */
int    s600_own_causal_mask_f32(void *mask_dev, int T, int kv_len, int past);
```

Supported: `T=1..16` (prefill chunk is 16; T<16 uses the top-left T x T
triangle), arbitrary `kv_len >= T`, `0 <= past <= kv_len-T`.
Limitations: `T>16` returns -1 (a big-chunk M=64/256 mask needs either
T=16-built masks per 16 rows or a larger triangle kernel; the executor
currently has T=16). `s600_own_mask_*` is not thread-safe across threads
(one internal context/stream + mutex); the executor calls it once per chunk
from one thread.

### 2.2 Board verification (`5b38ab5`, `~/s600-ops-extra2`)

`tests/test_own_mask.c` checked 32 (T, kv_len, past) combinations:
T=16 with kv_len 16/32/48/64/128/256/512/1024/2048 and various past
values (including the compact `past=kv_len-T` and max-seq-wide cases),
T=8, T=1. All words compared against the host formula:

```
ALL OK   (32/32 cases bits_mismatch=0)
OK mask T=16 kv_len= 256 past= 128 bits_mismatch=0 build_us=249.96
OK mask T=16 kv_len= 256 past= 240 bits_mismatch=0 build_us=144.38
OK mask T=16 kv_len=  16 past=   0 bits_mismatch=0 build_us=112.04
OK mask T=16 kv_len=2048 past=2032 bits_mismatch=0 build_us=201.48
```

Per chunk the build is ~112-250 us (once per chunk, independent of layer
count; for a 16-layer model 16 chunks it is ~2-4 ms total). This is small
against chunk attention and removes the Python `torch.full` + `where`
overhead completely. The mask still has to be **added** to scores: in the
current prefill path `sc = sc + mask[qs:qe]` is a separate device elementwise
pass (`attn_mask_add` 10.4 ms). Fusing the mask into masked softmax or the
attention task is the next step (Section 6); the mask builder is the input
for that fusion.

---

## 3. Delivered: device KV write

Files:

- `include/s600own_kvwrite.h`
- `src/own/own_kvwrite.c`
- `tests/test_own_kvwrite.c`

### 3.1 API and layouts

```c
int s600_own_kv_write_available(void);          /* 1: function works */
int s600_own_kv_write_batch_available(void);    /* 1: s600_copy_segs_async */

int s600_own_kv_write_f16(void *kv_k, void *kv_v,
                          const void *k, const void *v,
                          int n_rep, int layer, int pos, int t,
                          int H, int S, int D);
int s600_own_kv_write_f16_async(s600_stream *st, ...same...);

int s600_own_kv_write_f16_headmajor(void *kv_k, void *kv_v,
                                    const void *k_hm, const void *v_hm, ...);
int s600_own_kv_write_f16_headmajor_async(s600_stream *st, ...);
int s600_own_kv_sync(s600_stream *st);
```

- Cache: device f16 `[L,H,S,D]` head-major, `H=16,n_rep=2` (legacy expanded)
  or `H=8,n_rep=1` (**recommended native 8-head**, matches TAE GQA mapping
  and halves KV memory/bandwidth).
- Token-major source (`..._f16`): `k/v = [t, nkv, D]` f16, exactly the raw
  qknorm / v_proj output. For `t=1` this is identical to decode's
  `[1,nkv,1,D]`, so one call serves both paths; prefill no longer needs
  `k/v.transpose(0,1).contiguous()` before KV write.
- Head-major source (`..._headmajor`): `k/v = [nkv, t, D]` f16, the layout
  the current prefill path already produces after
  `transpose(0,1).contiguous()` and the layout `_s600_kv_write_chunk`
  consumes. For `t=1` it is the same pointer as token-major.
- Mapping (TAE GQA): KV head `g` is written to cache heads
  `g*n_rep .. g*n_rep+n_rep-1`; layer/position bounds validated.
- Implementation: submits the row copies on the runtime device copy engine.
  With `s600_copy_segs_async` present, **all** segments (K and V, all heads,
  all tokens) go in **one copy job** (`s600_own_kv_write_batch_available()==1`).
  Without it, falls back to `s600_gather_rows_async` per head (token-major)
  or `s600_copy_async` per head (head-major). The module is thread-safe for
  the sync wrappers (mutex around a lazily created internal context/stream).

### 3.2 Board verification (`5b38ab5`)

All correctness cases pass with `mismatch=0`:

```
INFO kv write available=1 batch(multi-seg)=1
OK kvwrite n_rep=2 H=16 ... t=1 ... (pos 0,5,511)
OK kvwrite n_rep=1 H= 8 ... t=1 ...
OK kvwrite n_rep=2 H=16 ... t=16 (pos 0,16,496)
OK kvwrite n_rep=1 H= 8 ... t=16 (pos 0,32)
OK kvwrite_hm n_rep=2 H=16 lay=0 pos=0  t=16 mismatch=0
OK kvwrite_hm n_rep=2 H=16 lay=1 pos=48 t=16 mismatch=0
OK kvwrite_hm n_rep=1 H= 8 lay=2 pos=0  t=16 mismatch=0
OK kvwrite_hm n_rep=1 H= 8 lay=3 pos=48 t=16 mismatch=0
ALL OK
```

### 3.3 Performance — important caveat

The copy engine is **correct but much slower than host memcpy for these
small PCIe/host-mapped segments**, even with one `s600_copy_segs_async` job.
Measured on layer 0, sync call (includes waiting for the worker):

| case | segments / job | device copy engine sync | equivalent host memcpy | 28 layers device | 28 layers host |
|---|---:|---:|---:|---:|---:|
| decode t=1, 16-head expanded | 32 | 131.5 us | 5.0 us | 3.68 ms | 0.14 ms |
| decode t=1, 8-head native | 16 | 73.0 us | 2.5 us | 2.04 ms | 0.07 ms |
| prefill t=16, token-major 16-head | 512 | 1884.9 us | 79.5 us | 52.8 ms | 2.23 ms |
| prefill t=16, token-major 8-head (not printed; ~256 seg) | 256 | ~0.95 ms (est.) | 40.5 us | ~26 ms | 1.13 ms |
| prefill t=16, head-major 16-head | 32 | 800.6 us | 79.7 us | 22.4 ms | 2.23 ms |
| prefill t=16, head-major 8-head native | 16 | 407.1 us | 39.8 us | 11.4 ms | 1.11 ms |

Observations:

- Batching reduced decode 16-head from 211 us (32 gather jobs) to 131 us
  and prefill token-major from 1967 us to 1885 us; head-major cuts the
  segment count by `t` (16 segments for 8-head prefill) and gives the best
  device time (407 us), but that is still ~10x host memcpy for prefill and
  ~28x for decode.
- The per-segment runtime overhead is the bottleneck, not the K/V payload:
  16 tiny 256 B decode segments take 70 us (~4.4 us/segment); 16 4 KiB
  prefill segments take 447 us (~28 us/segment). `hb_bpu_memcpy` per segment
  plus job/sync overhead dominates; this is the same engine whose worker
  executes `hb_bpu_memcpy` for each segment.
- For decode, host memcpy is only ~2.5 us/layer (0.07 ms/step for 28 layers);
  KV write is not the decode bottleneck (the 28-layer hybrid chain is).
  For prefill, host memcpy is 80 us/layer (2.2 ms/chunk) and the host thread
  does stall on it, but the device copy engine as currently implemented is
  slower.

**Recommendation**: keep `FLAGOS_S600_OWN_KV` **off by default** and keep
the existing host KV write for now. Our module is the correct device-side
reference + future path. To make it a win, one of:

1. Runtime adds a fast path in the copy engine: when src/dst are
   host-mapped (which DOM allocations are), perform the segment copies with
   plain CPU `memcpy` (or one contiguous memcpy per run) instead of
   `hb_bpu_memcpy`; the host would still only submit addresses and the
   worker would run at host-memcpy speed off the main thread. We propose
   this to runtime: a `s600_copy_segs_async` host-mapped-memory fast path.
2. Fuse KV write into a VPU/hybrid task (Section 7): e.g. qknorm(k) writes
   K directly to an 8-head compact cache, so no copy job is needed at all.
3. Prefill only: if a device-side transpose already exists (Section 6),
   head-major 8-head is the least-segment option (16 segments of `t*D*2`
   bytes).

### 3.4 8-head KV cache decision summary

- **Decode**: TAE f16 GQA reads `n_kv_heads=8, head_stride=S*128` directly
  from a compact `[L,8,S,D]` cache; no expansion, no `kv[lay,0::2]` copy.
  Our `s600_own_kv_write_f16` with `H=8,n_rep=1` writes this layout.
- **Prefill**: TAE `s600_tae_bmm_f32_gqa/_multi_gqa` now accept compact
  8-head K/V with 16 Q heads; no host expand; our KV write with
  `H=8,n_rep=1` matches.
- For the legacy 16-head cache, no materialisation is needed either:
  TAE decode takes `head_stride=2*S*128`, and prefill can use
  `n_kv_heads=8` with `head_stride=2*S*128` if it supports arbitrary
  stride (verify with TAE; the new GQA API takes `n_kv_heads` and the
  8-head compact stride units are f16 elements).
- **Action for torchfl**: switch static KV to `[28,8,512,128]` (or arena
  offsets) and pass `n_kv_heads=8, head_stride=S*128`; delete the physical
  `0::2` slice+contiguous copies.

### 3.5 Token-major KV cache (proposed unified layout)

Measurements above show the head-major cache still costs 407-447 us/layer
for prefill (16/32 segments) and 72 us/layer for decode (16 segments),
because each segment is a separate `hb_bpu_memcpy`.  If the cache is
**token-major** `[L, S, nkv, D]` (for `nkv=8`), then:

* `s600_own_kv_write_f16_tm(kv_k, kv_v, k, v, layer, pos, t, S, nkv, D)`
  writes K and V each as **one contiguous `t*nkv*D*2` byte copy** (two
  segments in one `s600_copy_segs_async` job).  The source is the raw
  token-major qknorm / v_proj output; no transpose or scatter anywhere.
* TAE side (agreed with `tae`): add token-major variants
  `s600_tae_bmm_f16_qk_tm/_pv_tm/_pv_f32_tm` for decode (a `token_stride`
  of `nkv*128` in place of the fixed 128) and
  `s600_tae_bmm_f32_gqa_tm/_multi_gqa_tm` for prefill, where the host
  quantizer reads `K[(pos+n)*nkv*128 + g*128 + d]` directly into the
  `[g][k][n]` int8 tile (transpose for free) and V token-major rows for
  PV.  The old head-major APIs stay intact.

Board result on `61e48e8` (4 correctness cases, all `mismatch=0`):

| case | token-major write | head-major write | host memcpy |
|---|---:|---:|---:|
| decode t=1, 8-head | **23.2 us/层** (28层 0.65 ms) | 72.1 us/层 | 2.8 us/层 |
| prefill t=16, 8-head | **95.2 us/层** (28层 2.67 ms) | 447.2 us/层 | 42.9 us/层 |

That is 4.7x faster than head-major for prefill and 3.1x for decode, and it
removes all q/k/v transpose/scatter.  Host memcpy is still faster; a
runtime copy fast path (Section 3.3) or fusion into the hybrid task
(Section 7) closes the remaining gap.

---

## 4. Device tables: audit and compact shared-cos/sin design

### 4.1 Current table footprint (Qwen3 0.6B: D=128, heads=16, kv=8, L=28)

Each qknorm table block is 1024 B: `[w(256 B) | cos(256 B) | sin(256 B) |
pad(256 B)]`, one block per 4 rows.

| table | blocks / token / layer | bytes / token / layer | 28 layers / token | L=2048 total |
|---|---:|---:|---:|---:|
| `qk_q_tables` (16 heads -> 4 blocks) | 4 | 4 KiB | 112 KiB | 224 MiB |
| `qk_k_tables` (8 kv heads -> 2 blocks) | 2 | 2 KiB | 56 KiB | 112 MiB |
| `qk_k_pair_tables` (2 tokens -> 4 blocks) | 2 | 2 KiB | 56 KiB | 56 MiB |
| q+k (decode) | 6 | 6 KiB | **168 KiB** | **336 MiB** |
| q+k+kpair | 8 | 8 KiB | 224 KiB | 448 MiB |
| shared `cos_all/sin_all` themselves | - | 512 B | 512 B | 1 MiB |

The huge number is caused by:

1. `w` (256 B) repeated for every block/token instead of being a parameter;
2. `cos/sin` (512 B) repeated in every block (4x for q, 2x for k, 4 blocks
   per 2 tokens for kpair) and across all 28 layers;
3. 256 B pad per block.

The lead's 168 KiB/token (q+k) and 93-372 MiB init H2D match the q+k rows
above; kpair adds another 56 KiB/token (112 MiB at L=2048) when prefill
uses it. The cos/sin data itself is only 512 B/token (1 MiB at L=2048,
shared across layers).

### 4.2 Target compact layout

```text
persistent:
  cs[max_seq]    f16 [max_seq, 256]  = cos(128) | sin(128)   512 B/token  (shared by all layers)
  wq[L]          f16 [L, 128]                                256 B/layer
  wk[L]          f16 [L, 128]                                256 B/layer

per-token compact block (only if a kernel needs [w|cos|sin] adjacent):
  [ w(256 B) | cos(256 B) | sin(256 B) | pad(256 B) ]        1024 B
```

Persistent memory drops from 336 MiB (q+k, L=2048) to **1 MiB + 14 KiB**
(~300x); including kpair from 448 MiB to ~1 MiB (~450x).

The kernel must read `w` and `cos/sin` from separate sources or from an
assembled block. Since an own VPU kernel has only two input buffers (A=x,
B=table) and one output buffer, `w` cannot be a third runtime parameter in
the current bin shapes. Two practical variants:

**Variant A - one compact 1024 B block per token/layer (prototype delivered)**
Keep `[w|cos|sin|pad]` adjacent, but stop repeating it per 4-row group and
per head. The kernel computes the token block address from the ACU call
index and reads one block for all heads of a token. This reduces q+k from
6 KiB/token/layer to 2 KiB/token/layer (3x). It is also the basic building
block for on-device assembly by a copy kernel/runtime batch from `cs + w`.

**Variant B - true shared `cs` + `w` as a per-layer/activation parameter**
For decode (single pass, small rows), put `w` in the tail of the A buffer
and `cs` in B:

```
A: [ x (rows*256 B) | w (256 B) | pad ]    (output written to A[0..xsize); w survives)
B: shared cs block(s) [cos|sin]            (512 B per token; 1 token for decode)
```
The kernel reads x from A as before, reads `w` from the absolute A-tail
address (computed once per call from `v1` and the broadcast `call_base`),
and reads cos/sin from B's token block. For prefill T=16, B holds the 16
tokens' `cs` (8 KiB) and A would need `x + w` per layer; for M=64/256 the
A buffer exceeds the max 16 KiB pass and the pass resets A L1 each 16 KiB,
so the A-tail trick does not work for big-M. Big-M should use an
attention/super-task that takes `cs`+`w` directly (Section 7).

**Variant C - device generation of existing tables at init**
Keep the current expanded layout for compatibility, but build it on device
at init from `cs` + `w` instead of CPU `cat/expand/repeat` + H2D. This does
not reduce memory, only the 93-372 MiB H2D upload. The small device
prototype below shows the kernel-indexing mechanism this would use; a
dedicated scatter/repeat kernel would still be needed to expand to all
blocks.

### 4.3 Delivered prototypes: `s600_own_qknorm_compact` and `s600_own_qknorm_cs`

Files:

- `include/s600own_qknorm_compact.h`
- `src/own/own_qknorm_compact.c` (generated by
  `kernels/own/own_qknorm_compact.py`)
- `tests/test_own_qknorm_compact.c`
- `tests/test_own_qknorm_cs.c`

API:

```c
size_t s600_own_qknorm_compact_bufsize(int rows);  /* rows*256 */
int s600_own_qknorm_compact_make_rows(int rows, int heads,
                                      s600_kernel_t *out, uint8_t *img);
int s600_own_qknorm_cs_make_rows(int rows, int heads,
                                 s600_kernel_t *out, uint8_t *img);
```

Supported: `(rows=8, heads=8)` (decode k) and `(rows=16, heads=16)` (decode
q). The body is the same fused f32 RMSNorm (eps=1e-6) -> f16 -> f16 rope as
the isa qknorm kernel, with `w/cos/sin` read from a **single compact block
at B_base** instead of the per-4-row block. The token offset is derived
from the ACU call index:

```
v30 = broadcast(call_base)          # A call byte offset
v24 = v5 - v30                      # B_base + 4*lane
token = call_base >> (10 + log2(heads/4))
v24 += (token << 10)                # one 1024 B block per token
```

so all 4 calls of q (or 2 calls of k) read the same token's block.

Board result (`5b38ab5`, bit-exact against `s600_own_qknorm_*`):

```
OK qknorm_compact rows= 8 heads= 8 buf=2048 old_us=179.23 new_us=160.68 bit_mismatch=0
OK qknorm_compact rows=16 heads=16 buf=4096 old_us=168.28 new_us=200.90 bit_mismatch=0
ALL OK
```

The extra address setup is a handful of integer ops; task time is in the
same range (run-to-run board noise 160-200 us). Memory benefit: 1 block
per token instead of 4/2 for q/k (3x on q+k). It is the mechanism needed
for Variant A; to reach Variant B's 300x, the follow-up is to switch the
cos/sin loads to a shared `cs` table and place `w` in the A tail (decode)
or an attention super-task (prefill). We did not implement rows=64/128/256
compact because the packed `}>16 KiB` shape resets the A/B L1 streams per
16 KiB pass, so per-token compact blocks would need pass-aware padding
(or the fused attention path); this is the recommended next kernel work
with isa/tae.

The **shared-cs variant** is the direct implementation of the target
layout:

```text
B block (1024 B per token): [ cos(256 B) | sin(256 B) | wq(256 B) | wk(256 B) ]
  q (heads=16) reads cos/sin at +0/+256 and w at +512;
  k (heads=8)  reads cos/sin at +0/+256 and w at +768.
```

The same block serves q and k of one layer/token; cos/sin are shared.
Assembled on device from the compact tables, the persistent footprint is
`cs` = 512 B/token (shared by all layers) + `wq`/`wk` = 512 B/layer, i.e.
**~0.5 KiB/token + 14 KiB** for a 28-layer model (the lead's ~1 KiB/token
target). If the executor instead keeps one assembled 1 KiB block per
token/layer for all positions, that is **28 KiB/token** (6x smaller than
168 KiB/token, still 56 MiB at L=2048).

Board result (`a5f2325`, bit-exact against `s600_own_qknorm_*`, and
insensitive to flipping the unused weight in the block):

```
OK qknorm_cs rows= 8 heads= 8 old_us=167.03 new_us=167.05 bit_mismatch=0
OK qknorm_cs rows=16 heads=16 old_us=157.50 new_us=187.43 bit_mismatch=0
ALL OK
```

The B buffer passed to the kernel is still
`s600_own_qknorm_compact_bufsize(rows)` bytes (2 KiB k / 4 KiB q) because
of the ACU shape; only the first 1 KiB block is read. The caller can build
one 1 KiB block per (token, layer) on device from the shared cs + wq/wk
(512 B + 256 B + 256 B). For decode there is one token per step; the block
can be assembled into a small scratch buffer per layer (or one block per
layer once the runtime copy fast path is available). For prefill the same
1 KiB/token block is usable for a rows=16/64 compact call, but the current
big-M (rows=256) packed passes still need either a pass-aware compact
layout or the fused attention super-task; the per-token block layout is
the interface both should use.

### 4.4 Interface changes proposed for Torch-FL/executor

1. Build `cs[max_seq,256]` f16 once (device rotary -> keep on device; no
   `.cpu()`/host `cat`/H2D), and `wq[L,128]`, `wk[L,128]` f16 (device
   copy of the q_norm/k_norm weights).
2. Decode compact path (shared-cs block now): for each layer, assemble
   the 1 KiB block `[cos|sin|wq|wk]` into a scratch buffer (B buffer must
   still be `rows*256` bytes readable because of the ACU shape, but only
   the first 1 KiB is used); call `s600_own_qknorm_cs_make_rows`. With the
   runtime copy fast path, one `s600_copy_segs_async` can build all 28
   layers' blocks per step (cs 512 B once + wq/wk 256 B each per layer).
3. Decode/prefill true shared path (Variant B): a new kernel variant
   taking `B=cs` (cos/sin only) and `w` from A-tail (decode) or from a
   super-task context; tables then are only `cs` (1 MiB) + `w` (14 KiB).
4. `kpair`: the same per-token compact layout (one token's cos/sin) can
   halve kpair table memory (2 KiB/token/layer -> 1 KiB/token/layer
   without pad); a kpair compact kernel is a follow-up if prefill moves
   off the expanded table.
5. Keep the old expanded tables only as fallback until the compact path is
   validated on the full Qwen3 prefill/decode run.

### 4.5 FD (Torch-FL) buffer/stride contract for the shared-cs kernel

`s600_own_qknorm_cs_make_rows(rows, heads, &k, img)`:

* Supported now: `(rows=16, heads=16)` for decode q, `(rows=8, heads=8)`
  for decode k.  `s600_own_qknorm_compact_bufsize(rows)` = `rows*256`
  (4096 B / 2048 B) is the ACU shape buffer size for x, B and out.
* **B block** (only the first 1024 B of B are read):
  `[ cos(128 f16) | sin(128 f16) | wq(128 f16) | wk(128 f16) ]`
  at offsets 0 / 256 / 512 / 768 bytes.  The kernel reads cos at +0, sin
  at +256, wq at +512 (q) or wk at +768 (k).  The remaining B buffer
  bytes are ACU-shape padding and are ignored.
* **Persistent device tables** (the memory win):
  - `cs`: f16 `[max_seq, 256]` = `[cos(128) | sin(128)]` per token,
    512 B/token, **shared by all 28 layers** (built on device; no
    `.cpu()` / host `cat` / H2D);
  - `wq`, `wk`: f16 `[28, 128]` each (256 B/layer), device copies of the
    q_norm/k_norm weights.
* **Per-layer per-token block assembly** (one 1 KiB block for both q and
  k of a layer/token):
  1. copy `cs[pos]` (512 B) to `block + 0`;
  2. copy `wq[layer]` (256 B) to `block + 512`;
  3. copy `wk[layer]` (256 B) to `block + 768`.
  These are 3 segments of one `s600_copy_segs_async` job (or a small loop
  with `s600_copy_async`).  For decode (one token) build 28 blocks per
  step if the copy engine is used for all layers; for prefill build per
  layer/chunk.  `cs` can be copied once per token and shared if an
  assembler kernel is used later.
* **Call** (decode, per layer):
  - q: A = `x_q` (rows=16, rows*256 = 4096 B), B = `q_block` (4096 B
    buffer with the 1 KiB block at offset 0), out = `y_q` (4096 B); use
    only the first `16*256 = 4096 B` (all of it).
  - k: A = `x_k` (rows=8, 2048 B), B = the **same** `q_block` pointer
    (the kernel reads cos/sin/wk), out = `y_k` (2048 B).
* Memory if FD stores the assembled 1 KiB blocks per token/layer instead
  of assembling: 1024 B/token/layer = 28 KiB/token for 28 layers (6x
  less than the current 168 KiB/token q+k).  If FD assembles from shared
  `cs`+`w`, persistent memory is 512 B/token + 14 KiB total.
* Prefill: the same 1 KiB/token block layout is the intended interface,
  but the current kernels only cover rows=8/16 (one token per call).
  Using them per token in prefill would be 16 tasks/layer and is not
  recommended; prefill needs either the pass-aware compact kernel or the
  fused attention super-task (Section 5/7).

---

## 5. Cast / transpose / scale glue: analysis and recommended path

The remaining prefill glue is `attn_q_prep` (20.6-22.7 ms), `attn_kv_copy_cast`
(11.4-12.2 ms), `attn_mask_add` (10.4 ms), softmax (8.2 ms) and
`attn_out_copy` (2.9 ms) in the L16 profile.  We investigated putting the
q/k/v casts and transposes into own VPU kernels; the hardware/TAE shape
makes that unattractive, and the right fix is on the TAE input side.

### 5.1 Why an own VPU f16->f32 / transpose kernel does not pay off

1. **16 KiB per-pass slicing.**  Every captured bin shape is at most 4 KiB
   (4 ACU calls), and packed shapes (`binary.mul` buckets 2048..32768)
   loop in **16 KiB passes** with A, B and out buffers all the same size.
   The ACU loads A `[16p,16p+16K)` and B `[16p,16p+16K)` into L1 for pass
   `p`.  For f16->f32 the output is 2x the input, so output pass `p`
   needs input bytes `[8p,8p+8K)`; for `p=1` that is in the *previous* B
   slice, not the current one.  A single packed task therefore cannot do a
   large contiguous cast without the host pre-padding the input to 2x
   size (which is itself a host copy).  The same argument is much worse
   for a transpose: a 16 KiB output pass may need rows spread over the
   entire input buffer, which is not in L1.
2. **Per-task fixed cost.**  Own VPU tasks cost ~170-200 us each even for
   small buffers (see REPORT.md / REPORT_MULTIADD.md); a 64 KiB own add
   task is ~180 us.  A per-layer Q cast/transpose would need either one
   large task (impossible above) or 8-16 small tasks (1.4-3 ms/layer),
   far slower than the current host path (~80 us/layer for q_prep and
   ~45 us/layer for kv_copy_cast).
3. **TAE's f32 prefill BMM still reads A/B on the host.**  `bmm_prefill_qk`
   / `bmm_prefill_pv` (`src/tae/tae_bmm.c`) take `const float *a/b` and
   run `bmm_quant_head` / `mc_*_quant` host loops to quantize them into
   int8 tiles.  Even if a device kernel wrote f32 `kf_t`/`qf`, TAE would
   read that f32 on the host again.  Host traffic would only move around,
   not disappear.  (TAE's decode f16 path also quantizes in host loops,
   just from f16 rows.)

### 5.2 Recommended path: TAE accepts token-major (and f16) inputs

The cheapest and most effective changes are on the TAE input contract
(coordinated with `tae`):

1. **Token-major KV** (agreed, TAE implementing `_tm` APIs): cache
   `[L,S,8,128]`; our `s600_own_kv_write_f16_tm` writes it with two
   contiguous segments (95 us/layer prefill, 23 us/layer decode), and TAE
   reads it directly.  This removes the KV transpose/cast (`kf`, `kf_t`,
   `vf`) and the copy scatter.
2. **Token-major Q**: `qknorm` already produces token-major f16
   `[T,16,128]`.  TAE's host quantizer can read per-head rows at
   `a[(m*16+h)*128 + d]` just as easily as the head-major `[16,T,128]`
   layout (it is just an index change in `bmm_quant_head`/`mc_qk_quant`).
   Removing the Q transpose deletes `q.transpose(0,1).contiguous()` and
   the head-major `qf` materialisation.
3. **f16 inputs** (next TAE step): read `q_f16`/`k_f16`/`v_f16` in the
   host quantizer (`bmm_h2f`) instead of f32.  This halves host read
   traffic and lets Torch-FL delete `q.to(f32)*scale`, `kv.to(f32)`
   entirely; scale can be folded into the quantizer (as decode f16 QK
   already does).  TAE said this is feasible; we recommend prioritizing
   it right after `_tm`.
4. **PV output**: TAE's PV combine can write the `[T,16*128]` token-major
   f16 output directly (or f32 token-major) so `pv.to(f16)` +
   `attn.permute(1,0,2).reshape(...).contiguous()` (2.9 ms) disappears.
5. **Mask + softmax**: `s600_own_causal_mask_f32` removes the Python
   mask construction and gives a compact `[T,kv_len]` -inf mask.  The
   remaining `sc = sc + mask` (10.4 ms) is an ATen elementwise pass; the
   best fusion is inside `s600_vpu_row_softmax_f32`'s host staging
   (`stage_softmax_in` / `row_softmax_long_f32` in `src/vpu/vpu_reduce.c`)
   or a new `s600_vpu_row_softmax_masked_f32(ctx, rows, cols, x, mask, y)`
   that adds the mask while staging the rows for the VPU (saving one full
   score read+write).  That file is owned by vpu-sched/isa; we can supply
   the mask interface/implementation if they prefer a separate own
   kernel, but note the existing softmax is a multi-task chain and a
   from-scratch own masked softmax would likely be slower than extending
   it.

### 5.3 What we can still deliver on device without TAE changes

- `s600_own_kv_write_f16_tm` (done/board-tested) — token-major cache write.
- `s600_own_causal_mask_f32` (done/board-tested) — mask build.
- If the lead wants a measured prototype of the own Q cast+transpose
  anyway (for comparison or for a future TAE path), the only viable shape
  is a small-tile kernel (<=16 KiB output per task, e.g. one head or a
  half head); we can add it, but the report's recommendation is to spend
  the effort on TAE token-major/f16 input instead.
- `out_copy`/PV cast: best fused into TAE PV (item 4); a standalone own
  task (~180 us/layer) would exceed the 2.9 ms total current cost.

---

## 6. Torch-FL integration notes and symbol availability

- New own headers to add to `tools/gen_symmap.py` `HEADERS` (lead has been
  updating this list; current list includes `s600own_multiadd.h`,
  `s600own_qknorm_big.h`):
  - `include/s600own_mask.h`
  - `include/s600own_kvwrite.h`
  - `include/s600own_qknorm_compact.h`
- Availability symbols to bind:
  - `s600_own_causal_mask_available()`
  - `s600_own_kv_write_available()` / `s600_own_kv_write_batch_available()`
- **Mask**: safe to enable now for prefill: replace the Python mask
  construction (s600_prefill.py lines 236-241) with
  `s600_own_causal_mask_f32(mask_dev, T, kv_len, past)`; the buffer size is
  `s600_own_causal_mask_bufsize(T, kv_len)`. The mask is built once per
  chunk. `mask_add` can remain unchanged initially.
- **KV write**: keep `FLAGOS_S600_OWN_KV` **off** by default until runtime's
  copy engine fast path or hybrid fusion is available (Section 3.3). The
  API and 8-head compact layout are ready; `FLAGOS_S600_OWN_KV=1` can be
  used for functional tests of the 8-head cache.
- **8-head cache**: change static KV to `[L,8,S,D]`; for f16 decode pass
  `n_kv_heads=8, head_stride=S*128` to TAE; for prefill call
  `s600_tae_bmm_f32_gqa/_multi_gqa`; delete `0::2` slice+contiguous copies.
- **Tables**: the delivered `s600_own_qknorm_compact` supports decode
  `(rows=8,heads=8)` and `(rows=16,heads=16)`; integration requires the
  executor to pass the shared-cs `[cos|sin|wq|wk]` block (padded B buffer
  of `rows*256` bytes) via `s600_own_qknorm_cs_make_rows`. Prefill big-M
  needs the pass-aware compact layout or the fused attention super-task.

---

## 7. KV write in the hybrid super-task (long-term)

The decode budget requires a 28-layer hybrid chain on one core; adding a
separate KV-write task per layer is not acceptable (~110-170 us fixed task
cost each). The clean long-term design is:

- fold qknorm(k) -> KM write into the attention/task prologue: qknorm(k)
  output (8 heads x 128 f16 = 2 KiB for one token) is written directly to
  the compact 8-head cache at `kv[lay, g, pos, :]` while it is still in
  L1/registers, or the attention task reads K/V from a token-local staging
  buffer and scatters once per layer within the same hybrid node;
- prefill similarly can have the K/V projection + qknorm/rope write the
  compact cache directly (token-major K/V is contiguous per token; an
  in-task scatter to head-major cache still needs multiple destinations,
  so the super-task may keep KV in a chunk-local head-major staging buffer
  or write via the runtime copy engine with a head-major layout).

TAE is already developing multi-segment hybrid nodes; our `s600own_kvwrite`
API accepts both token-major and head-major inputs and supports 8-head
native, so it can be swapped into a hybrid node when ready.

---

## 8. Files delivered / test log / board notes

Already committed in `a5f2325` (lead):

```
include/s600own_mask.h
include/s600own_kvwrite.h
kernels/own/own_mask.py
src/own/own_mask.c
src/own/own_kvwrite.c
tests/test_own_mask.c
tests/test_own_kvwrite.c
```

New files pending lead commit (compact/shared-cs table prototypes + this
report):

```
include/s600own_qknorm_compact.h
kernels/own/own_qknorm_compact.py
src/own/own_qknorm_compact.c
tests/test_own_qknorm_compact.c
tests/test_own_qknorm_cs.c
kernels/own/REPORT_DEVICE_GLUE.md
```

`src/own/own_kvwrite.c` is hand-written (no Python generator);
`own_mask.c` and `own_qknorm_compact.c` are generated by the two `.py`
scripts above. The existing `src/own/own_qknorm.c` and `own_qknorm_big.c`
were not modified.

Board verification on `a5f2325` (`~/s600-ops-extra3`, built with the new
HEAD's runtime; all tests run under `~/bpu_lock.sh`, no kill -9):

```
INFO kv write available=1 batch(multi-seg)=1
... 14 correctness cases ... ALL OK
TIMING decode-token (layer0, t=1, 16-head expanded) sync=129.46 us ...
TIMING decode-token (layer0, t=1, 8-head native)    sync=73.01 us ...
TIMING prefill-chunk (layer0, t=16, 16-head expanded, token-major) sync=1884.94 us ...
TIMING prefill-chunk head-major (layer0, t=16, 8-head native)     sync=407.14 us ...
TIMING prefill-chunk head-major (layer0, t=16, 16-head expanded)  sync=800.58 us ...

test_own_mask: ALL OK (32 cases, bits_mismatch=0)
test_own_qknorm_compact: ALL OK
test_own_qknorm_cs: ALL OK
```

Lock discipline: all board runs used
`timeout 900 ~/bpu_lock.sh timeout 120 ./bin/tests/<name>` (or a bash
subshell running tests sequentially under one lock hold); no `kill -9`,
no lock removal; no commit/push.

---

## 9. Open items / next steps

1. Runtime: fast host-mapped path in `s600_copy_segs_async` (or per-run
   CPU memcpy) so device KV write can beat/replace host memcpy; then
   re-benchmark and enable `FLAGOS_S600_OWN_KV` for decode/prefill.
2. Torch-FL: bind mask API first; switch static KV to 8-head compact and
   use TAE GQA decode/prefill; remove `0::2` slice+contiguous copies.
3. Kernel next: Variant B shared-cos/sin qknorm (w in A-tail for decode;
   compact cs table) and big-M fused attention; compact rows=64/128/256
   with pass-aware layout or super-task.
4. Glue next: fused Q transpose+cast+scale, fused KV cast+GQA, fused
   PV cast+transpose+out-layout, masked softmax.
5. Lead: add the three new headers to `tools/gen_symmap.py`; accept/commit
   files after review.

---

## 10. Delivered: own masked f32 softmax (prefill/decode)

Files: `include/s600own_softmax.h`, `kernels/own/own_softmax.py` (+ `own_softmax_wrap.inc`), `src/own/own_softmax.c`, `tests/test_own_softmax.c`.

### 10.1 API and layout

* `scores_dev`, `probs_dev`: f32 **dense `[T, Lpad]`** row-major, where
  `Lpad = next_pow2(max(256, kv_len))` for T=16 and `Lpad = 2048` for T=1,
  `kv_len <= 2048`.  For each head of a Qwen3 score tensor `[16,T,Lpad]`,
  pass `scores_h = scores + h*T*Lpad`, `probs_h = probs + h*T*Lpad`
  (or use the stride-Lpad view).  Pad columns `c >= kv_len` are masked and
  written as 0.
* `param_dev`: `s600_own_softmax_slice_bufsize(T, kv_len)` bytes (8192 for
  T=1, 16384 for Lpad=256, 32768 otherwise), filled by `run()` /
  `fill_param()` per 16 KiB pass.  Header = `((kv_len-1)<<16) |
  (past + row_base + pass*rows_per_pass)`; the kernel reads it from A
  input at `pass_size-1024` and broadcasts it.  This gives the kernel the
  causal row offset without needing a pass-index register inside the VPU
  template.
* `s600_own_softmax_lpad`, `_bufsize` (full T*Lpad*4), `_slice_bufsize`,
  `_slices`, `_make`, `_fill_param`, `_run(ctx,scores,probs,param,T,kv_len,
  past,&us)`, `_f32(scores,probs,T,kv_len,past)` (internal ctx/param).
* One VPU task computes one `[rows, Lpad]` slice with in-kernel causal
  mask, f32 max/sum/exp/rec; masked entries use `-2^100` (not `-inf`,
  matching `vpu_reduce.c`'s exp handling).
* **Row slicing (legacy per-head API)**: the legacy per-head entry keeps
  1/2-pass tasks for compatibility:
  - T=16, Lpad=256/512: 1 task (16 rows; 16 KiB / 32 KiB container = 1/2
    passes of 16 KiB);
  - T=16, Lpad=1024: 2 tasks (8 rows each, 32 KiB bucket 8192, 2 passes);
  - T=16, Lpad=2048: 4 tasks (4 rows each, 32 KiB bucket 8192, 2 passes);
  - T=1, Lpad=2048: 1 task (8 KiB bucket 2048).
  NOTE: the earlier >2-pass failure was traced to using v7 as the mask
  constant (v7 is reserved by the VPU); the mask constant now lives in
  v28 and header broadcast uses v27.  With that fix, **4-pass (64 KiB
  bucket 16384) and 6-pass (96 KiB bucket 24576) tasks are reliable**
  for all Lpad bodies (verified relL2 ~5-7e-8).  Buckets >=128 KiB
  (32768/49152/65536) still fail for this kernel (bucket 32768 also has
  a 336-byte command layout); the reliable cap is **6 passes / 96 KiB**.
  The head-batched API below uses this larger cap.

### 10.2 Board verification (`c4edafd`, `~/s600-ops-extra5`)

CPU f64 reference `softmax_c(score + mask)`; `relL2`/`maxabs` over the
full `[T,Lpad]` (zero for masked/pad entries).  Three consecutive runs
all `ALL OK` (`/tmp/own_softmax_final.log`):

| T | kv_len | past | Lpad | relL2 | maxabs | task_us (all slices) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 0 | 256 | 4.372e-08 | 3.002e-08 | 158.9 |
| 16 | 128 | 112 | 256 | 7.047e-08 | 8.175e-09 | 158.9 |
| 16 | 256 | 240 | 256 | 5.713e-08 | 3.248e-09 | 158.2 |
| 16 | 384 | 368 | 512 | 5.882e-08 | 2.020e-09 | 159.1 |
| 16 | 512 | 496 | 512 | 6.139e-08 | 1.688e-09 | 159.4 |
| 16 | 1024 | 1008 | 1024 | 6.972e-08 | 1.075e-09 | 339.2 |
| 16 | 2048 | 2032 | 2048 | 7.163e-08 | 4.960e-10 | 1508.1 |
| 16 | 256 | 0 | 256 | 3.890e-08 | 3.551e-08 | 158.9 |
| 1 | 16 | 15 | 2048 | 1.401e-07 | 4.394e-08 | 225.3 |
| 1 | 256 | 255 | 2048 | 5.519e-08 | 1.896e-09 | 194.5 |
| 1 | 2048 | 2047 | 2048 | 4.429e-08 | 1.942e-10 | 262.6 |

Numerics are ~1e-7 relL2 vs f64 (the VPU exp/rec match the existing
softmax path's precision).  T=16 Lpad=2048 task_us varies ~1.0-2.0 ms
(4 slices, each ~250-500 us depending on board load).

### 10.3 Integration note (heads)

A task covers **one head's** `[T,Lpad]` (or a row slice of it).  For
Qwen3 prefill the 16 heads are 16 calls at Lpad<=512 (~2.5 ms per
layer-chunk at Lpad=256) — this is the comparison against the existing
`mask_add` 10.4 ms + softmax 8.2 ms (whole-forward profile), not a single
call for all 16 heads.  TAE's `_qk_gqa_tm_pad/_pv_gqa_tm_pad` take
`[16,M,Lpad]` with per-head stride Lpad; pass `scores_h = scores +
h*T*Lpad` to `s600_own_softmax_f32` and feed the resulting `probs_h` to
PV (TAE changing PV probs to device pointers / head stride was requested
and agreed).  If an all-heads single-task version is needed, a larger
bucket/image support or an ACU-level multi-row body would be required; the
current design trades tasks for reliable 32 KiB templates.

### 10.4 Head-batched API and updated board results

New API (layout **`[H, T, Lpad]` head-major**, matching TAE
`scores_token_major=0` / `probs_token_major=0`, causal mask by token
`row % T` for T=16 and token 0 for T=1):
`s600_own_softmax_heads_lpad(T,H,kv)`, `_heads_bufsize`,
`_heads_slice_bufsize` (98304 for H=16), `_heads_slices`,
`_heads_run(ctx, scores, probs, param, T, H, kv, past, &us)`,
`_heads_f32(...)`.  H=16 uses the batched plans below; other H falls back
to per-head calls.  Task plans (each <=96 KiB / 6 passes):
- T=16: Lpad=256 -> 3 tasks (96+96+64 rows, buckets 24576/16384);
  Lpad=512 -> 6 tasks (48x5+16); Lpad=1024 -> 11 tasks (24x10+16);
  Lpad=2048 -> 22 tasks (12x21+4).
- T=1, H=16: **Lpad = `heads_lpad` = next_pow2(max(256,kv_len))**
  (different from legacy per-head T=1 Lpad=2048): L<=256 -> 1 task
  (16 rows, 16 KiB bucket 4096); L<=512 -> 1 task (32 KiB bucket 8192);
  L<=1024 -> 1 task (64 KiB bucket 16384); L=2048 -> 2 tasks (12+4 rows).

Board (`tests/test_own_softmax_heads`, `ALL OK`, relL2 4.4e-8..7.5e-8;
`tests/test_attention_tm` chain `ALL OK` with head-batched softmax):

| case | tasks/slices | task_us |
|---|---:|---:|
| T=16 H=16 kv=16/128/256 Lpad=256 | 3 | 481-490 |
| T=16 H=16 kv=512 Lpad=512 | 6 | 1118 |
| T=16 H=16 kv=1024 Lpad=1024 | 11 | 2625-2711 |
| T=16 H=16 kv=2048 Lpad=2048 | 22 | 16722 |
| T=1 H=16 kv=16/256 Lpad=256 | 1 | 160 |
| T=1 H=16 kv=512 Lpad=512 | 1 | 160 |
| T=1 H=16 kv=1024 Lpad=1024 | 1 | 219 |
| T=1 H=16 kv=2048 Lpad=2048 | 2 | 1249 |

Prefill chain (`test_attention_tm`, hot after one warmup): M=16
L=16/128/256 Lpad=256 QK=589/1649/3452us, softmax wall=722/727/727us
(task=494/498/496us), PV=523/1713/3394us, host_read=128/576/1088KB,
host_write=96KB; L=512 Lpad=512 softmax wall 1573us (task 1128us),
host_read=2112KB, host_write=96KB.
Decode chain (`test_attention_tm`, host QK/PV APIs, hot): L=16 Lpad256
QK 396us, softmax wall 402us, PV 310us, host_read 68KB;
L=256 Lpad256 QK 1436us, **softmax wall 185us** (was 1101.6us per-head
at Lpad2048), PV 1399us, host_read 1028KB, host_write 48KB;
L=2048 Lpad2048 softmax wall 1875-2357us (task 1249us hot in the
heads test; the chain number includes cache invalidate/clean of the
16x2048 f32 scores+probs = 256KB per call and the 2-task split).
**T=1 L<=1024 meets the 0.3-0.5ms target; L=2048 still needs a dedicated
decode body** (the remaining redundancy is 8 calls/row each scanning the
full 8 KiB row in 3 passes; a phase-1/phase-2 or row-carry kernel that
computes one max/sum per row is the next step).

---

## 11. own VPU 段可复用模板清单与 super-task 接入建议（给 superlayer）

范围：只读 `kernels/tae/emit/super_emit.py` / `build_super_model.py` / `docs/acu_isa.md`
/ `REPORT_SUPER.md` 与 `kernels/own/*`，未改 superlayer 任何文件；本节的板测只新增
一个探针 case（`vpu2`，见 §11.6）。结论先行：

* **已经能进 super-task 的 own VPU 段**（模板是 `A.Skeleton('bin').assemble(body)`、
  buffer ≤ 4 KB）：`silu_mul`、`add`(rows=1/2)、`rmsnorm`(f16-math d=1024)、
  `add_rmsnorm` 的 rmsnorm 段、`qknorm`(rows=4/8/16)、**`qknorm_cs`（decode 的
  qknorm+rope：q=rows16/heads16 走 bin1024，k=rows8/heads8 走 bin512）**、
  `quant`(K≤1024)、`rope`(rows=4/8/16)、`mask_tri`、`embed`(单行段)。
* **需要 super_emit 补一小块**：`load_vpu` 目前只认 `T.SHAPES`（bin8..bin1024、
  un*/f16un*，buffer≤4 KB、≤4 call），**packed `binary.mul` bucket 段还不支持**；
  影响 `own_softmax`、`quant` K=2048/3072、`qknorm_cs` prefill rows=128/256、
  `rope` 大 rows、`silu_mul` 大 n、`add_rmsnorm` rows≥4 等（>4 KB buffer 的段）。
* **不建议做独立 f32→f16 cast 段**（1 KB 输出块约束下 2:1 比例写不出连续 f16）；
  改为给需要 f32 输入的 own 模板做生 f32 输入变体（`qknorm_cs_f32`、`silu_f32`、
  `quant_f32`），详见 §11.4。
* **大头仍是 attention**：TAE f16 QK/PV 是独立 TAE 内核（内部按 head 组
  `s600__tae_parallel_for` 拆多 task），不是 `AcuEmitter` 的 qwen_i8 mm 段；
  `own_softmax` 现在每 head 一个 task（decode L=2048 每 head 0.19–0.26 ms，16 head
  ≈ 3.2–4.2 ms/层）。要让 decode 真正“一层一 task”，attention 的 QK/softmax/PV
  必须段化（TAE 侧提供可作段的 f16/f32 attention 模板 + softmax 走 packed/多行
  段），或明确 attention 留在独立 task（每层 +2~3 task ≈ 0.4–0.5 ms，28 层
  ≈ 11–14 ms），其余段进 super-task。

### 11.1 super_emit 的 VPU 段契约（现状，对照 `super_emit.py`）

段描述（`SuperEmitter.emit(segs)`，`super_emit.py:693`）：

```python
{"dtype": "vpu", "shape_key": "bin512", "template_bytes": tpl,
 "gpr": {"b0": reg, "b1": reg, "b2": reg, "ro": reg},
 "buf": {"b0": buf_idx, "b1": buf_idx, "b2": buf_idx},
 "ro_key": ("vpu", "bin512")}          # 可选；同 key 共享 rodata
```

1. **shape**：`shape_key` 必须存在于 `own_asm.T.SHAPES`
   （`bin8..bin1024`、`un*`、`f16un*`）。`bin*`：3 个 buffer（A/B/out），
   `buf_size` = 256 B (bin8/bin64) … 4096 B (bin1024)，ACU call 数 = 1 (≤bin256)
   / 2 (bin512) / 4 (bin1024)。**没有 packed bucket**（`binary.mul` 2048..131072
   words 不在 `T.SHAPES` 里，`load_vpu` 也取不到它们的 shape text/cmd）。
   `"dtype": "vpu_single"` 会切掉第一个 `fc000000` barrier 之后的 call（只要第一
   个 1 KB chunk 时用）。
2. **buffer 角色/大小**：每段固定 3 个 buffer 角色 `b0/b1/b2`，声明大小都等于
   shape 的 `buf_size`；`emit()` 按 buffer 号**合并**（size 取 max；任一段把它当
   `b2`/out 则 usage=2）。所以一个段能消费/产出的张量不超过 4 KB（bin1024），
   但**多段可以共享 buffer**（layer2 的 `silu→rms→quant` 链就是这样）。
3. **rodata**：每段带该 shape 的 rodata（`ro_words*4`：bin256 ≈ 15.4 KB、
   bin512 ≈ 14.3 KB、bin1024 ≈ 12.3 KB），按 `ro_key` 去重。**同 shape 的段共用
   一个 `ro_key` 只付一次**（layer2 的 3 个 VPU 段都 `("vpu","bin512")`）。
4. **GPR**：每段 4 个角色（b0/b1/b2/ro）。规则：同 GPR 只能对应同一
   (kind, buffer/ro) 绑定；`own_segments` 的 GPR 号 ≥2 均可（2,4..31；3 是
   special、1 在 REPORT_SUPER §2.4 里坏）。**总预算 = 30 个 GPR** ⇒
   `#distinct buffers + #distinct rodata blocks + 1(reg3) ≤ 30`。两段若共用同一
   buffer，**必须给同一个 GPR**（否则报 `GPR x bound to ... and ...`）。
5. **模板要求**：`A.Skeleton('bin').assemble(body)` 产出的 per-call body
   （bin 骨架约定：A 流 v1=call_base+4j、B 流 v5、ST 走 out 流、相对 word 偏移
   ≤0x3FF；一个 call = 1 KB chunk；**无跨 call 状态**——跨 call 的 L1 scratch 在
   板上不确定，见 own argmax 的结论）。L1 0xC000..0xFFFF 的 per-call scratch
   （rel word 0x3000+）在段内安全；rodata 走 shape 的 ro 或体内构常数。
6. **拼接/同步**：每段自带 START/FIN/S4，`emit()` 逐字顺序拼 text；VPU call 是
   同步的（`VPU_COMMIT`），VPU 段背靠背、VPU↔TAE 依赖都已板测 PASS
   （docs/acu_isa.md §6、REPORT_SUPER §3），段间不需要额外 S1。
7. **image/blob 预算**：shared image 默认 8 MiB（runtime.c `S600_SHARED_IMAGE_SIZE`），
   layer2 现 299 KB；每加一个 VPU 段 = text(4–5.5 KB 的 shape text，暂未被去重)
   + cmd(256 B) + template + ro（新 shape 才 +12–15 KB）。**多段尽量用同一
   `shape_key`（bin512）并复用 `ro_key`**，template 尽量瘦（silu 1.1 KB、add 0.9 KB、
   rms_f16 4.2 KB vs rms_f32 18.9 KB、qknorm_cs 17.2 KB、quant K1024 10.1 KB）。

**板测新证据（本次，`vpu2`）**：一个 task 内放两个**不同 shape、不同模板、不同
rodata、不同缓冲**的 VPU 段并串成数据链：
`silu n=512 (bin256, tpl 1144 B, 1 call)` → `rmsnorm d=1024 (bin512, tpl 18872 B,
2 calls)`，`buf2` 由 silu 产出、rmsnorm 消费（跨段 buffer 合并 2048 B、usage=2），
GPR 10..16，image 65536 B、blob 2144 B、6 reloc。板测：

```
kernel super_vpu2 img=65536 blob=2144 nbufs=5 nseg=2 nreloc=6
  rc=0 iters=5 avg=0.279ms
  seg0 silu 1x512x512  ... relL2=2.937e-04 ... PASS
  seg1 rms  1x1024x1024 ... relL2=2.463e-04 ... PASS
```

（两个独立 task ≈ 0.32 ms；段在 super-task 里的边际开销主要是 image，不是 task
固定开销。）复现片段见 §11.6。

### 11.2 own VPU kernel → super 段模板清单

“✅”= 模板已是 bin 骨架、buffer ≤4 KB、可**直接**按 §11.1 的段描述塞进
super-task（板测状态注明）。“⚠”= 形状合规，只缺专门段测；“❌”= 需要 §11.3 的
改造。模板大小 `tpl` 为字节。

| kernel（模块） | 模板来源 / tpl | shape·buffer·calls | 板测/现状 | super 段 |
|---|---|---|---|---|
| silu_mul (`own_kernels.SILU_TPL`) | `silu_mul_body()` 1144 B | n=512/1024/2048 → bin256/512/1024；n=4096/49152 → packed 2048/24576 | layer/layer2 PASS；大 n 用 packed | ✅（≤2048，已验证） |
| f16 add (`own_multiadd.gen_body_add`) | 896 B | rows=1/2 → bin512/bin1024；rows≥4 → packed 2048..16384 | test_own_multiadd PASS | ✅ rows=1/2；rows≥4 ❌(packed) |
| rmsnorm d=1024 (`rmsnorm_gen`, f16-math / f32-math) | 4208 B / 18872 B | bin512（2 call） | layer/layer2 用 f32-math 变体 PASS | ✅ |
| add_rmsnorm 分离指针 (`own_add_rmsnorm.gen_body_rmsnorm_rows`) | 1294 指令槽（tpl ~11 KB） | rows=1 bin512、rows=2 bin1024 | test_own_add_rmsnorm PASS（2 task 版） | ⚠（形状合规；配 `own_add_rows` 段 = 2 段，decode rows=1 时各 2048 B） |
| qknorm D=128 (`own_qknorm.gen_body_qknorm`) | 16680 B | rows=4/8/16 → bin256/512/1024 | test_own_qknorm PASS | ⚠ |
| **qknorm_cs（融合 qknorm+rope，共享 cos/sin）** (`own_qknorm_compact.gen_body_compact`) | 17216 B | rows=8,heads=8 → bin512；rows=16,heads=16 → bin1024；prefill rows=128/256 → packed 8192/16384 | test_own_qknorm_compact PASS | ✅ **decode qknorm+rope = 2 段**（q、k 各一段；表 B 各 1–4 KB）；prefill ❌(packed) |
| rope (`rope_gen`, f16/f32) | 见 `rope_gen.py`（body 中等） | rows=4/8/16 → bin256/512/1024 | test_own_rope PASS | ✅ 可进；decode 已被 qknorm_cs 覆盖，prefill 看 TAE 是否原生带 rope |
| quant f16→int8 dense (`own_quant.build_body`) | K=1024: 10128 B；K=2048: 16848 B；K=3072: 23568 B；K≤512: 更小 | K≤1024 → bin512/bin1024；K=2048/3072 → packed 4096/8192 | layer2 的 K=1024 fixed PASS；REPORT_QUANT：单 call 读整行（1 pass 内可行） | ✅ K≤1024（已验证 K=1024）；K=2048 ⚠ 可试 bin1024（4 KB=1 pass）；K=3072 ❌(packed) |
| mask tri (`own_mask.gen_tri_body`) | 小（bin256, 1 call） | bin256 | test_own_mask PASS | ✅（段可用；但 causal mask 建议由 softmax 内建/或 TAE mask 段承担） |
| softmax (`own_softmax`) | 大模板 + 多 pass | A/param/out 各 8–32 KB，packed 2048/8192（≤2 pass/task） | test_own_softmax PASS（独立 task） | ❌：buffer>4 KB（要 packed 段）+ param 切片在 A 尾部按 pass 变化 + 每 head 一个 task；见 §11.3 |
| embed (`own_embed`) | bin512, tpl 小 | 一行 2048 B / 1 task | test_own_embed PASS | ⚠ 段内可行（1 行/段；prefill 要 T 段或留独立 task） |
| argmax (`own_argmax`) | 多 task + 2 copy job（scan/combine 模板是 bin512/packed） | — | test_own_argmax PASS | ❌ 不是单段：多 task + copy job + 跨段状态；保留独立 task（lm_head 已 f16，无需 cast） |
| kvwrite (`own_kvwrite`) | 非 VPU：runtime copy engine（token-major = 2 段连续 copy） | — | test_own_kvwrite PASS | ❌ 不是段；两条路：copy job（现状，见 §11.4）或加一个 2 KB **VPU copy 段**（见 §11.4） |
| cast f32↔f16 | （未交付，任务已撤销：FD lm_head 输出本身就是 f16） | — | — | 不建议独立 cast 段，见 §11.4 |

### 11.3 缺口与建议（按优先级）

1. **super_emit：支持 packed bucket 段**（`load_vpu_packed(bucket_words, tpl)`）。
   现有 `load_vpu` 只读 `T.SHAPES[shape_key]`；packed bucket 的 shape text/cmd 在
   `own_asm.build_packed_kernel_ext`（或 `vpu_progs.PROGS['binary.mul']['buckets']`）
   里，cmd 的 template/ro 指针同样是 `0xF0003048`/`0xF000401C` 两种写法（super_emit
   已经按 `tpl_off` 重写它们），因此只需给 `load_vpu` 增加一条从捕获 image 取
   `text/cmd/ro`、buffer 大小 = `bucket*4` 的路径；`skeleton` 仍是 bin。影响：
   `own_softmax`、`quant` K=3072、`qknorm_cs` prefill rows=128/256、`silu_mul` 大 n、
   `rope` 大 rows、`argmax` 的 scan 模板（不过 argmax 不建议段化）。
2. **GPR/buffer 预算**：layer2 已 24 buffer + 4 rodata + reg3 = 29/30，基本满。加
   decode 的 qknorm(q/k) 与 kvwrite 会超 30 → 建议 superlayer：
   (a) `SuperEmitter` 加预算检查/自动换 GPR 绑定检查（`check_budget()` 返回
   buffers/ro/GPR/image 用量，超限直接报错而不是产生坏 blob）；
   (b) 预算不够时把 decode 层拆 **2 个 super-task**：`[QKV mm → qknorm_cs(q,k)
   → kvwrite → (QK→softmax→PV) → O mm]` 与 `[gate/up → silu → rmsnorm → quant →
   down → add_rmsnorm]`；固定开销从 1×0.16 ms 变 2×0.16 ms/层（+4.5 ms/28 层），
   仍远好于逐算子 task。
3. **f32 输入的 own 段（替代独立 cast）**：TAE `qwen_i8` mm 的输出是 f32（Q/K/V/O、
   gate/up/down），own VPU 段大多是 f16 输入。**不要**加 f32→f16 cast 段：VPU 每个
   ACU call 输入 1 KB（256 f32）而 out chunk 固定 1 KB，f16 结果只有 512 B，
   **连续 f16 输出写不出来**（要么每 1 KB chunk 只填一半→不连续；要么 A/B 双输入
   交错→out chunk 交替 [A 块,B 块] 仍不连续）；packed 多 call 也只是同一约束。
   推荐给需要的模板加 f32 输入变体（改动局部）：`qknorm_cs_f32`（每 128 元素行
   把“LD f16x2 + CVT16 解偶/奇”换成“LD 两个 f32 向量 + CVT32”，其余 rms/rope 不变；
   输出仍 f16 ）、`silu_f32`（1 处）、`quant_f32`（1 处）；这样省 0 个额外段/ buffer。
   若真需要独立 cast 小张量（≤1024 f32）：bin1024 4 KB pass 内用**gather LD** 读
   A 里任意 f32、每 call 输出 512 f16（256 word）到 out chunk，1KB chunk 拼成连续
   2 KB 输出可行；>1024 f32 单段无解（>4 KB 需 packed 段且 2:1 比例仍不连续）。
4. **Decode qknorm+rope 具体方案（现在就能做）**：
   * 段 A（q）：`own_qknorm_compact.gen_body_compact(group_log2=2, shared_cs=True,
     heads=16)` 模板，`shape_key="bin1024"`（buffer 4096 B = 16 rows × 128 f16）；
     b0 = q 输入（4096 B），b1 = 表块（仅前 1 KB `[cos|sin|wq|wk]`，按
     `block_offset` 放 0，其余 3 KB 不读），b2 = q 输出（4096 B）。
   * 段 B（k）：同模板 `group_log2=1, heads=8`，`shape_key="bin512"`（2048 B）；
     b0 = k 输入（2048 B），b1 = 表块（1 KB），b2 = k 输出（2048 B）。
   * 若 TAE 的 Q/K 输出是 f32 → 用 §11.3.3 的 f32 输入变体（否则没有连续的 f16
     输入可给 b0）。
   * 段间/段后：q 输出直接作 QK（PV/attention）段的 A；k 输出可作 §11.4 的
     kvwrite 段输入。GPR 复用：q/k 两段若共用同一模板/ro_key 只需 1 个 ro GPR；
     表 buffer b1 的 GPR 各自绑定（q 表 4 KB，k 表 2 KB 可放同一 buffer 的
     0/4 KB 偏移——但段 buffer 大小按 shape 固定，4 KB vs 2 KB 不同需两个 buffer）。
5. **decode attention 是真正的瓶颈**：
   * TAE f16 QK/PV（`src/tae/tae_bmm.c` 的 `f16_qk_*` / `f16_pv_*`）现在是独立
     TAE 内核，且内部按 8/16 head 组 `s600__tae_parallel_for` → **一次 QK 本来就是
     多 task**；super_emit 的 `load_tae` 只支持 `AcuEmitter.emit(M,K,N)` 的
     qwen_i8 int8 mm 段。要让 attention 进单 task，superlayer 需要新增
     `load_tae_f16_attention`（把 QK/PV 的 ACU text/rodata 作为段，参考
     `bmm_tiling.py` 的 bmm48/bmm24 或 decode 小 GEMV，见 REPORT_SUPER §4 剩余项 1），
     并把 attention 拆成 `[QK mm 段] → [mask+softmax VPU 段] → [PV mm 段]`。
   * `own_softmax` 现在每 head 一个 task（decode L=2048 每 head 0.19–0.26 ms →
     16 head ≈ 3.2–4.2 ms/层）：即使 attention 段化，softmax 也需改成
     **多 head / 多行段**（bin1024 packed 段 + 参数从 B/固定位置读）或保留
     TAE 的 fused attention（独立 task）。
   * 建议与 superlayer 对齐：本阶段 decode super-task 先做 **非 attention 部分**
     （qknorm+rope、add_rmsnorm、silu、rmsnorm、quant、kvwrite），attention
     仍用现有 `s600_tae_attn_f16_out` 独立 task（或每层 2~3 个 task）；把 attention
     段化作为下一里程碑。
6. **KV 写入**（两种可选）：
   * 现状：`s600_own_kv_write_f16_tm` = 2 个连续 segment 的 copy job（token-major
     cache 1 token = `nkv*D*2` = 2048 B/份），与 super-task 在同一 stream 上顺序
     入队即可；代价是 1 个 copy job（host 仅提交 2 个 seg），没有 task 固定开销。
     顺序约束：token t 的 k/v 在 task t 里算出 → copy job 写 cache → task t+1 的
     attention 才能读到 token t；也就是**写当前 token 的 KV 后，attention 放下一
     个 task**（与 §11.3.5 的 attention 独立 task 正好一致）。
   * 或者把 KV 写入做成 **VPU copy 段**（bin512: 2 call，LD A ×4 → ST out ×4，
     tpl < 200 B），b0 = k（2048 B，新算出的行），b2 = `kv_k + (layer*S + pos)*2048`
     （out buffer 指针按 token 变）。runtime 侧 `S600_MAX_BINDINGS=640`、
     `S600_MAX_TASKS=900`（include/s600ops.h:28/31）：decode S≤512 时每 token 的
     新指针集正好在缓存内不会 churn；超出会 LRU 重绑定（每次一个新 task）。
     这只对 **token-major** cache（每 token 连续 2 KB）成立；head-major cache 的
     stride 仍只能靠 copy engine。
7. **数值/回归**：`tests/test_tae_super.c` 的 plan 语法（`silu/rms/quant/vadd`）
   可按 §11.4 的注册表扩展一个通用 `vpu <name> <N> <a> <b> <c>`，每种段自带参考
   类型；本次 `vpu2` 就是沿用现有 `silu`/`rms` plan 行验证的。

### 11.4 给 superlayer 的最小接口建议

1. 在 `kernels/own/` 加一个**模板注册表**（新文件 `own_segments.py`，或各模块导出
   `SEGMENTS`），条目示例：

   ```python
   SEGMENTS = {
     "qknorm_cs.q.r16": {"shape_key": "bin1024",
                          "template": lambda: tpl_of(rows=16, heads=16),
                          "ro_key": ("vpu", "bin1024"),
                          "desc": "qknorm+rope shared-cs q (16 rows = 1 token)"},
     ...
   }
   ```

   （模板用函数现生成，不在 repo 存二进制。）
2. `SuperEmitter` 增 `add_own(segs, name, buf, gpr=None)`：填默认字段、从空闲 GPR
   池分配并检查绑定一致性；增 `check_budget()` 返回
   `{buffers, ro_blocks, gpr_used, gpr_limit:30, image_bytes}`，超限报错（避免
   静默坏 blob）。
3. `load_vpu_packed(bucket_words, template_bytes)`（见 §11.3.1）。
4. 可选：`segs` 里用“buffer 生产/消费”自动推断顺序（现在按调用者顺序，已够）。

### 11.5 本次改动/文件

* 只改 `kernels/own/REPORT_DEVICE_GLUE.md`（本节）；未改 `kernels/tae/emit/*`、
  `src/own/*`、`include/*`、`tests/*`。新增探针目录 `/tmp/super/vpu2`
  （生成脚本见 §11.6），板端 `~/vpu2`。`own_cast`（f32→f16）未交付：任务已撤销
  （FD `s600_tae_mm_f16` 输出即 f16），相关草稿文件已删除。

### 11.6 复现（vpu2：混合 shape VPU 段）

```bash
# host
python3 - <<'PY'
import sys, os
sys.path.insert(0, 'kernels/tae/emit'); sys.path.insert(0, 'kernels/own')
from super_emit import SuperEmitter
import own_kernels as OK, rmsnorm_gen as R, own_asm as A
sk = A.Skeleton('bin')
silu_tpl = sk.words(sk.assemble(OK.silu_mul_body()))
rms_tpl = sk.words(sk.assemble(R.gen_body_f32(1024, True)))
se = SuperEmitter()
segs = [
  {"dtype":"vpu","shape_key":"bin256","template_bytes":silu_tpl,
   "gpr":{"b0":10,"b1":11,"b2":12,"ro":13},"buf":{"b0":0,"b1":1,"b2":2},
   "ro_key":("vpu","bin256")},
  {"dtype":"vpu","shape_key":"bin512","template_bytes":rms_tpl,
   "gpr":{"b0":12,"b1":14,"b2":15,"ro":16},"buf":{"b0":2,"b1":3,"b2":4},
   "ro_key":("vpu","bin512")},
]
ker = se.emit(segs, name="super_vpu2")
os.makedirs('/tmp/super/vpu2', exist_ok=True); ker.write('/tmp/super/vpu2')
open('/tmp/super/vpu2/segs.txt','w').write("nseg 2\nsilu 512 0 1 2\nrms 1024 2 3 4\n")
PY
# board（test_tae_super 已编译在 ~/test_tae_super；~ 即 /home/sunrise）
scp -r /tmp/super/vpu2 sunrise@192.168.100.167:~/vpu2
ssh sunrise@192.168.100.167 '~/bpu_lock.sh timeout -k 2 60 ~/test_tae_super ~/vpu2 5'
# -> seg0 silu PASS, seg1 rms PASS, avg=0.279ms
```
