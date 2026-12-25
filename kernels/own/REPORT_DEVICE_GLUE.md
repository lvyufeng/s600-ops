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

---

## 5. Cast / transpose / scale glue plan (next, not yet implemented)

These are the remaining host/ATen passes in prefill. They should become
device kernels (own VPU or TAE-adjacent), ideally fused with existing
kernels rather than added as extra tasks (fixed own task cost ~110-170 us).

Priority order (by measured cost):

1. **Fused Q transpose+cast+scale** (part of `attn_q_prep` 20.6-22.7 ms):
   input token-major f16 `[T,H,128]` (qknorm output), output f32
   `[H,T,128]` already scaled by `qk_scale`. One device pass replaces
   `transpose(0,1).contiguous()` (host StridedCopy) + `.to(f32)` +
   `*scale` + another `.contiguous()`.
2. **Fused KV cast+transpose for prefill f32 BMM** (`attn_kv_copy_cast`
   11.4-12.2 ms; `kf`/`kf_t`): read the compact 8-head f16 cache and write
   f32 `kf_t` `[8,128,L]` (and `v` `[8,L,128]`) with GQA mapping; or
   directly feed TAE `s600_tae_bmm_f32_gqa` with a compact f16->f32
   conversion so no intermediate 16-head f32 materialisation is needed.
   With TAE GQA, the output layout is already `[H,...]`.
3. **Fused PV f32->f16 + output transpose** (`pv.to(f16)` +
   `attn.permute(1,0,2).reshape(T,q_dim).contiguous()`, 2.9 ms + cast):
   write `[T,H*128]` f16 directly from the PV output, or have TAE's PV
   produce token-major f16 (fusing cast+transpose).
4. **Masked softmax / fused mask add** (`attn_mask_add` 10.4 ms +
   softmax 8.2 ms): our `s600_own_causal_mask_f32` removes mask
   construction; the next step is a masked softmax kernel that takes the
   compact mask (or generates the triangle on the fly from row/col) and
   applies `-inf` in the same pass as softmax, eliminating the
   `sc + mask` full-score read/write. That requires the score matrix's
   column padding/size to be compatible with the VPU softmax buckets
   (current softmax supports cols 1..2048); the mask is compact `[T,kv_len]`.
5. **KV write fusion** (Section 7): qknorm(k) output -> 8-head compact KV
   directly in the super-task, eliminating both transpose and copy.

We did not implement these yet; they should be scheduled after the
mask/KV/table interfaces settle, and the first two alone account for
~32 ms of the L16 prefill glue.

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
