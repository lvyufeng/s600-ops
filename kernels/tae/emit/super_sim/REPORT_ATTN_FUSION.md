# Decode attention-block fusion prototype (worktree `/tmp/s600ops_super`)

Base: s600-ops `11cab78` (worktree detached), Torch-FL `c501f551` (`s600ops-native`).
Timebox: 60–90 min. No main-tree files modified, nothing committed.

## 0. TL;DR

* **Delivered (board-verified, bit-exact):** `q + k` **qknorm+rope in ONE super-task**
  (2 VPU segments using the existing `own_qknorm.gen_body_qknorm()` template,
  `bin1024` for q rows=16 and `bin512` for k rows=8).
  * Correctness vs running the two existing `s600_own_qknorm_make_rows` kernels:
    **0/2048 + 0/1024 f16 differ (bit-exact)**.
  * Board timing (hot, `bpu_lock`, 100 iters, `s600_run_ext_ex` / `s600_run`):
    - own separate tasks: q(r16) 169–185 µs + k(r8) 183–203 µs = **353–387 µs/layer**
    - fused super-task (both segments): **238–250 µs** (≈ **1.42–1.48×** faster, saves **~105–150 µs/layer ≈ 2.9–4.2 ms / 28 layers**)
    - single-segment super-task for comparison: q-only **190 µs**, k-only **205 µs**
      → the 2nd VPU segment inside one task costs only **~55 µs** (vs ~185–200 µs as its own launch; fixed per-launch cost ≈ **130–150 µs**).
  * In FD wall terms (`qkn = 13.5 ms/step = 56 × 241 µs`, incl. wrapper+lock), replacing 2 launches/layer with 1 should save **~0.18–0.20 ms/layer → ~5–5.6 ms/step** (qkn 13.5 → ~8–9 ms).
* **Gap for the full `QK+softmax+PV` single task (not fused in this box; details §3):**
  the decode attention TAE kernels are **not** `AcuEmitter`/`super_emit` shapes (they are the
  separate `tae_bmm` family, and both QK and PV **quantize K/V/probs on the host CPU and
  H2D-copy them on every call**). A single-task attention needs either (a) a `load_tae_bmm`
  segment loader + a device-side quant (or pre-quantized KV cache) or (b) new f16/attention
  TAE templates in the emitter; own softmax (T=1,H=16) is already a single 160 µs task and
  can become a packed VPU segment (already supported by `load_vpu_packed`).

## 1. Recon: current FD decode attention (files/lines)

Source: `/home/lvyufeng/Project/Torch-FL-s600ops/csrc/aten/backends/bpu/s600_full_device.cc`
(`FdDecodeStep` loop, lines 805–1030) + `s600_runtime.cc`.

Per layer (kv8 token-major path, L = position+1, Lpad = `s600_own_softmax_heads_lpad(1,16,L) = next_pow2(max(256,L))`):

| stage | call | kernel(s) | data |
|---|---|---|---|
| qknorm q | `QkNormRopeExt(p->q, p->qtab[lay][pos], p->qn, 16)` | own `qknormrope.d128.r16` (4096 B buf, image 49152 B) | in q f16 [16,128], table 4096 B, out qn f16 |
| qknorm k | `QkNormRopeExt(p->k, p->ktab[lay][pos], p->kn, 8)` | own `qknormrope.d128.r8` (2048 B buf) | in k f16 [8,128], table 2048 B, out kn f16 |
| QK | `s600_tae_bmm_f16_qk_tm_dev(ctx, L, Lpad, qn, k_tm, 8, scale, scores)` | host quant + `bmm_find_kernel(16,128,64)` TAE int8 (2-term) | qn f16 [16,128], k cache f16 token-major [L,8,128]; out scores f32 [16,Lpad] |
| softmax | `s600_own_softmax_heads_run(ctx, scores, probs, param, 1, 16, L, L-1, NULL)` | own softmax T=1 H=16 (1 task for L≤1024) | f32 [16,Lpad] → f32 [16,Lpad] |
| PV | `s600_tae_bmm_f16_pv_tm_dev(ctx, L, Lpad, probs, v_tm, 8, out)` | host quant + TAE int8 bmm | probs f32 [16,Lpad], v cache f16 [L,8,128]; out f16 [16,128] |

* `qtab`/`ktab` layout (see `tests/test_own_qknorm.c`): per 4-row block 1024 B =
  `[w(256 B f16) | cos(256 B) | sin(256 B) | pad(256 B)]`; q rows=16 → 4096 B, k rows=8 → 2048 B.
  The table already contains the position's cos/sin (built by Torch-FL per token).
* KV cache (`kv8`): `[28, max_seq, 8, 128]` f16 token-major (`k_tm`, `v_tm` pointers).
* FD wall per step (token 389, 28 layers): **qk 12.0 ms (429 µs/layer), sm 5.6 ms (200 µs), pv 9.7 ms (346 µs), qkn 13.5 ms (482 µs = 2×241)**.

### 1.1 Why QK/PV are expensive (structure, `src/tae/tae_bmm.c`)

`s600_tae_bmm_f16_qk_tm_dev` (line 2002):
1. `hb_bpu_mem_cache_flush(q/k, INVALIDATE)`.
2. `f16_qk_prepare_a`: host-quantizes 16 q heads (f16 → 2-term int8, scale folded), memcpy+flush to device.
3. per 64-key chunk: `s600__tae_parallel_for(&qc, 8|16, f16_qk_b_gqa)` — **CPU callbacks**
   that read f16 K from cache, compute per-key absmax, quantize to 2-term int8 in host
   buffer `g_lbq` (3×128×64 B per group per chunk), then `memcpy` + `cache_flush` the whole
   quantized K to device, then launch **one TAE int8 mm task (M=16,K=128,N=64)**;
   `f16_qk_combine_chunk` reads the results back. L=389 → 7 chunks → 7 TAE tasks + 7 host
   quant/copy/flush rounds per layer.
4. PV (`f16_pv_task_gqa`) is the same pattern: host-quantizes probs (16×L) and V (L×128,
   2-term int8) per chunk, H2D copies, TAE mm tasks, host combine to f16.
5. softmax is already a single own VPU task (~160 µs at L≤512, 219 µs at L≤1024; measured
   wall 185 µs in `test_attention_tm`).

So QK/PV wall time is dominated by **host quantization + H2D copies + several small TAE
tasks**, not by FLOPs (L≤512 attention FLOPs are ~0.05 GFLOP/layer).

## 2. Delivered prototype: fused q+k qknorm+rope (1 task)

Files (all inside the worktree `/tmp/s600ops_super`, uncommitted):
* `kernels/tae/emit/super_sim/build_attn_fusion.py` — builds the super-task
  (`qknorm` = fused q+k; `q_only` / `k_only` for decomposition).
* `tests/test_super_qknorm_rope.c` — board test: runs the two existing
  `s600_own_qknorm_make_rows(16/8)` tasks as baseline, then the super-task, compares
  outputs bitwise and times both.

Build / run:
```bash
# local (analysis host) — worktree
python3 kernels/tae/emit/super_sim/build_attn_fusion.py /tmp/attn_fusion/qknorm qknorm
# board ~/attn_fusion: copy image/blob/meta + in_*.bin (inputs) ; compile the C test:
gcc -O2 -I/home/sunrise/s600-ops/include -o test_super_qknorm_rope \
    test_super_qknorm_rope.c /home/sunrise/s600-ops/libs600ops.a \
    -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread
~/bpu_lock.sh timeout 60 ./test_super_qknorm_rope ~/attn_fusion/qknorm 100
```

Task shape: `image 77,824 B`, `blob 2,304 B`, 6 buffers
(`0 q 4096 in, 1 qtab 4096 in, 2 qn 4096 out, 3 k 2048 in, 4 ktab 2048 in, 5 kn 2048 out`),
2 VPU segments (bin1024 then bin512), 9 GPRs (4..11 + special 3), 2 rodata blocks.

### Board results (hot, `bpu_lock`, 100 iters, run twice)

| measurement | run1 | run2 |
|---|---|---|
| own q (r16) | 169.19 µs | 169.46 µs |
| own k (r8) | 191.99 µs | 183.32 µs |
| **separate sum** | **361.18 µs** | **352.78 µs** |
| **fused super (q+k)** | **243.90 µs** | **250.05 µs** |
| speedup | 1.48× | 1.41× |
| `qn` / `kn` diff | **0/2048, 0/1024** | **0/2048, 0/1024** |

Decomposition (200 iters, `test_tae_real_layer`): q-only super = **0.190 ms**, k-only super = **0.205 ms**
→ fused adds the 2nd segment for ~55 µs; fixed per-launch overhead ~130–150 µs.

### FD integration notes (not done here — Torch-FL repo untouched)
* Load the super image/blob once in `FdInitSuper` (like Task2): 6 buffers, all at fixed
  addresses (`q, qtab, qn, k, ktab, kn` — note `qtab/ktab` are per-position tensors whose
  pointers change each token: they must be bound per call (dynamic binding), or FD copies
  the 4 KB/2 KB table into pinned slots; `q/kn` are already dynamic in FD).
* Replace the two `QkNormRopeExt` calls (`s600_full_device.cc:827/829`) with one
  `s600_run_ext_ex(ctx, &kern, devs, 6, all, all, &t)`; expected Fenwick wall 482 → ~290 µs
  (save ~190 µs/layer ≈ 5.3 ms/step).
* Getter for the super blob can be produced by `build_attn_fusion.py` (embed as C array or
  build at FD init from `image.bin/blob.bin`).
* **Gotcha found:** super-task **buffer indices must be dense `0..nbufs-1`**; sparse ids
  (e.g. 3,4,5 in a 3-buffer task) make `s600_run_ext_ex` return `-1`.

## 3. Gap analysis: QK^T + softmax + PV as one task

Not achievable with the current emitter in this timebox; concrete blockers:

1. **Shapes**: `AcuEmitter` (TAE i8, `super_emit.load_tae`) only has 12 shapes: M∈{1,16},
   K∈{1024,2048,3072}, N∈{1024,2048,3072,151936}. Attention needs (M=16, K=128, N=64/128/256)
   for QK and (M=16, K=Lpad, N=128) for PV. The attention kernels are the **separate
   `tae_bmm` family** (`src/tae/tae_bmm*.c`, static blobs in `tae_bmm_data.c`), runnable only
   via the C wrappers — `super_emit.load_tae` cannot emit them.
2. **GQA**: 16 Q heads share 8 KV heads; a single M=16 GEMM would need per-row-pair B, i.e.
   8 separate segments (or an 8× N-block diagonal with wasted compute).
3. **Host quantization is part of the current kernel**: QK/PV need K/V/probs in 2-term int8
   with per-token/per-head scales. In a single task this requires either
   (a) pre-quantized KV cache (write K/V as int8 2-term + scales at `kv_write` time) and
   VPU-side quant of probs after softmax, or
   (b) f16 TAE mm kernels (no f16 emitter templates exist; `tae_mm_f16.c` is C-side).
4. **Softmax** can be a single VPU task already (T=1,H=16: Lpad≤512 → 1 task, 160 µs;
   L=1024 → 1 task 219 µs) and `super_emit.load_vpu_packed` exists now, but own_softmax's
   16-head plan uses internal param plumbing (`pf_sm_param`, rows-per-pass slicing) that
   would need to be exposed as a single packed-bucket segment.

### Recommended next steps (in order of ROI)
1. **Land qknorm+rope fusion in FD** (this deliverable): ~5 ms/step for ~30 lines of C++.
2. **Cut the per-layer attention host work** without full fusion (cheap, 1–2 days):
   * keep the KV cache **pre-quantized** (write 2-term int8 + per-token scale in the
     kv_write/qknorm step; `super_emit` now supports TAE rodata in a DDR buffer via
     `ro_buf`), so QK/PV need no host quant and no H2D copies;
   * batch the `ceil(L/64)` chunk tasks into one `s600_tae_batch` / one super-task once (1)
     or a `load_tae_bmm` loader exists.
3. **Attention super-task** (target ≤0.25 ms/layer): 8 QK TAE segments (M=16/K=128/N=64..256,
   using a new `load_tae_bmm` or new AcuEmitter shapes) + own-softmax packed segment +
   8 PV TAE segments + prob/int8 quantization VPU segments; all device-resident.
   With pre-quantized KV the QK segment can use the existing `ro_buf` per-token scales.

## 4. Files / board dirs
* Worktree `/tmp/s600ops_super` (detached at `11cab78`, uncommitted):
  - `kernels/tae/emit/super_sim/build_attn_fusion.py`
  - `tests/test_super_qknorm_rope.c`
  - `kernels/tae/emit/super_sim/REPORT_ATTN_FUSION.md` (this file)
* Board `~/attn_fusion/`: `qknorm/` (image/blob/meta + in_0,1,3,4), `q_only/`, `k_only/`,
  `test_super_qknorm_rope` binary. Board lock left free.

---

# 5. attn-kv-prequant: KV pre-quantization microbenchmark (M=1 decode)

Task: `attn-kv-prequant` (worktree `/tmp/s600ops_super`, uncommitted).
Board: `~/attn_fusion/test_attn_kv_prequant` (source `tests/test_attn_kv_prequant.c`).

> **CORRECTION (lead, 2026-12-26):** "389" is the DEC24 **output token id**, not the
> context length. FD decode is prompt 8 + 24 greedy steps -> **L <= 32** (max_seq=320
> is only KV capacity). The FD_DEC_SPLIT numbers (qk 12.0 ms + pv 9.7 ms per step =
> 0.78 ms/layer) therefore correspond to **L <= 32** and match the L=24 baseline
> here (0.89 ms/layer). §5.2's L=389 row is only a long-context reference; §5.3
> item 4 ("baseline vs FD split" discrepancy) is resolved: no discrepancy, FD's L
> is <=32. The "do not wire into FD" conclusion in §5.4 was based on the wrong L
> premise and is superseded by **§6**.

## 5.1 What was built

Standalone board microbenchmark (no FD changes) comparing, at L = 24 / 256 / 389
(M=1 decode, H=16, G=8, D=128, f16 token-major KV cache):

* **baseline** (FD current, device-buffer f16 path):
  `s600_tae_bmm_f16_qk_tm_dev(L, Lpad, q, k_tm, 8, scale, scores)` + host softmax +
  `s600_tae_bmm_f16_pv_tm_dev(L, Lpad, probs, v_tm, 8, out_f16)`.
  Inside each call: host f16->2-term-int8 of K or V (O(L), 8 groups), memcpy + H2D
  cache flush per 128-key chunk, one TAE bmm per 64-key block, host combine.
* **new path (KV pre-quantized once at write time)**:
  * write-time (per token, O(1)): quantize the new token's K and V (8x128 f16 each)
    with fixed per-tensor scales `sK/sV = amax/32512` (2-term, contract
    `ATTENTION_I8_2TERM.md`) directly into the persistent device B layouts of the
    device-i8 kernels (`src/tae/tae_bmm_i8_internal.h`, `s600_tae_bmm_*_i8_2term_dev`):
    `b_qk [nblk][2][8][128][64]` (K^T) and `b_pv [nblk][2][8][64][128]` (V).
    Tail blocks are zero-padded once.
  * per step (O(1) in L for KV): quantize Q (16x128) -> `a_qk [2][16][M][128]` (head
    order p); call the device QK / PV kernels per 64-key block (NOTE: kernels are
    **M=16**; decode uses row 0, rows 1..15 zero); combine on host (microbenchmark
    only; production = VPU / own combine), probs quantized 2-term per row -> `a_pv
    [nblk][48][M][64]` (the same layout `s600_own_pack_probs_i8_pv` produces).

## 5.2 Measured (board, `bpu_lock`, hot, 30 iters, M=1 decode; µs per layer)

| L | base QK | base PV | base sum | new QK (dev) | new PV (dev) | new dev sum | new total incl. naive host* |
|---|---:|---:|---:|---:|---:|---:|---:|
| 24 | 502.8 | 384.9 | 887.8 | 201.8 | 200.7 | 402.5 | 453.0 |
| 256 | 1588.2 | 1332.7 | 2921.0 | 791.3 | 822.2 | 1613.5 | 1759.9 |
| 389 | 2653.7 | 2415.9 | 5069.6 | 1413.6 | 1465.4 | 2879.0 | 3095.3 |

Run-to-run spread on the shared board ≈ ±15%.  *naive host = uncached scalar C
(Q quant 28 µs, probs quant+pack 4–42 µs, combine 19–146 µs); production moves all
of it to VPU/own segments.

Accuracy vs f32 reference (f16 Q/K/V inputs):
* QK score relL2: base 5.3–5.7e-5, new 9.2e-5–1.06e-4 (fixed-scale 2-term, same order).
* PV output relL2: base 2.2e-4, new **1.3e-5–6e-6** (per-row prob scale + fixed sV is better).

Prequant write cost (host, naive C): **26.5 µs/token for K+V of one layer**
(16 µs K + 16 µs V... measured 26.5 total; 4096 quantizations) — O(1) per step.
In FD `FdKvWrite` already copies K/V on the host, so this is the only added work.

## 5.3 Findings

1. **KV pre-quantization works and removes the O(L) per-step host quantization**:
   QK+PV device time drops 1.76–2.2× (L=389: 5.07 → 2.88 ms/layer; total incl. host
   3.10 ms). Per-step host work becomes O(1) (≤~0.1 ms once combine is on VPU).
2. **Ceiling is the kernel launch cost, not quantization**: the device-i8 attention
   kernels are **M=16** kernels and `i8_run_blocks` launches **one kernel per
   64-key block**; each launch is ~165–180 µs (`REPORT_BMM_I8.md`, confirmed here:
   4 blocks -> 791/822 µs at L=256). Hence at L≤256 the 0.20–0.25 ms/layer target is
   **not reachable** with these kernels for decode (needs 4 QK + 4 PV launches
   ≥ 1.3 ms). To get ≤0.25–0.35 ms/layer we need either a multi-block kernel (loop
   over nblk inside one launch) or a decode-specialised M=1 kernel with N=128/256
   (the bmm24 48-slot family is also one launch per 64-key block).
   Prequant is a prerequisite for both (A/B already in the right device layouts).
3. **Library bug found**: `s600_tae_bmm_{qk,pv}_i8_2term_dev(ctx, M, nblk>1, ...)`
   on the board lib mis-flushes the A/C buffers (hb_mem invalidate errors like
   `buffer vaddr <a_qk_d> size 196608, Size should be (0, 65536]`; each call
   ~25 ms instead of ~0.7 ms; results wrong). The shape table in the lib is
   correct (`A=65536 B=131072 C=196608 Ablk=0 Bblk=131072 Cblk=196608` for QK;
   `A=49152 B=131072 C=393216 Ablk=49152 ...` for PV — printed by the test), so
   the nblk>1 loop / per-call buffer plumbing in `i8_run_blocks`
   (`src/tae/tae_bmm.c:423`) is suspect. Calling the same kernels with `nblk=1`
   per block (explicit loop in the caller) is **correct and fast** — the
   measurements above use that. Needs a fix before using nblk>1.
4. **Baseline vs FD split**: measured baseline here (L=256 QK 1588 / PV 1333 µs)
   matches the repo's own `test_attention_tm` numbers (QK 1436 / PV 1399 µs,
   `REPORT_DEVICE_GLUE.md` §10.4). The FD per-step split quoted for "token 389"
   (qk 12.0 ms + pv 9.7 ms = 0.78 ms/layer) is ~6.5× smaller than baseline at
   L=389 (5.07 ms/layer) and matches L≈16–24 instead — worth double-checking which
   L / path that split was measured with (possibly `max_seq`/position or an older
   build). If FD's real attention cost at L=389 is ~5 ms/layer, the prequant saving
   is ~2.2 ms/layer (≈60 ms/step) rather than ~0.35 ms/layer.

## 5.4 Recommendation

* **Do not wire the device-i8 kernels into FD decode as-is** for L>64 (slower than
  the f16 path at short L and still ~1.4 ms/layer per side at L=389).
* **Do adopt KV pre-quantization** as the storage format for any future device
  attention: it is cheap at write time (O(1)/token), bit-aligned with the
  `ATTENTION_I8_2TERM.md` contract, and removes all per-step host K/V quantization.
  Next steps: (a) fix `i8_run_blocks` nblk>1; (b) add a multi-block / M=1 decode
  kernel (or N=256 variant) — then QK+PV device ≈ 2×(2 launches × ~0.18 ms) ≈ 0.4–0.7 ms
  at L≤256 and drops further; (c) move Q quant / probs quant+pack / combine to VPU
  segments (skeleton exists: `s600_own_quant_f16_mr2*`, `s600_own_pack_probs_i8_pv`,
  i8 softmax, VPU combine).

---

# 6. attn-kv-prequant, corrected FD framing (L<=32) and 28-layer chain

All numbers: board, `bpu_lock`, hot, M=1 decode (H=16, G=8, D=128; device-i8 kernels
are M=16 with only row 0 used). Baseline = current FD path
(`s600_tae_bmm_f16_qk_tm_dev` + `s600_tae_bmm_f16_pv_tm_dev`, host softmax excluded
from both sides). New = KV pre-quantized at write time (O(1)/token) + device
`s600_tae_bmm_{qk,pv}_i8_2term_dev` (nblk=1 for L<=64) + host Q-quant / probs
quant+pack / combine.

## 6.1 Per-layer, isolated (30 iters, kernel hot; `test_attn_kv_prequant 8 ... 256`)

| L | base QK+PV (us) | new dev (us) | new host (us) | new total (us) | save/layer | save/step (28L) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 721 | 387 | 58 | 445 | 277 us | 7.7 ms |
| 16 | 784 | 399 | 57 | 456 | 328 us | 9.2 ms |
| 24 | 867 | 389 | 64 | 453 | 414 us | 11.6 ms |
| 32 | 962 | 380 | 60 | 440 | 523 us | 14.6 ms |
| 64 | 1303 | 396 | 66 | 462 | 841 us | 23.5 ms |
| 128 | 1616 | 776 | 82 | 857 | 759 us | 21.2 ms |
| 256 | 2763 | 1553 | 131 | 1684 | 1079 us | 30.2 ms |

* QK relL2: base 5.3–6.0e-5, new 8.0e-5–1.2e-4; PV relL2: base 2.1–2.2e-4, new
  6e-6–1.9e-5 (better). Host = Q read+2-term quant + probs 2-term+pack + QK/PV host
  combine (naive scalar C; for L<=32 cheaper than launching extra VPU tasks).
* KV prequant write: **26 us/token/layer** (K+V, host naive); constant in L.

## 6.2 28-layer decode chain (realistic: QK and PV alternate every layer)

`test_attn_kv_prequant chain <L>`: 28 layers, per step one new token written into
each layer's prequant buffers, then per layer Q-quant -> QK dev -> combine ->
probs pack -> PV dev -> combine. Baseline chain = 28 x (f16 QK + f16 PV).

**With the stock library the chain shows NO gain** (L=24: base 22.09–26.51 ms/step
vs new total 24.36–22.93 ms/step): the two device-i8 kernels are
**1.38 MB images each with `.reloc = 0`** in `src/tae/tae_bmm_i8_data.c`, so the
runtime takes the **legacy base-0 image path** for them: every QK<->PV switch
drains in-flight tasks, copies 1.3 MB, and invalidates the arena slot of the other
kernel -> **~+300 us/layer switch penalty** (probe: QK-only 201 us, PV-only 210 us,
alternating **703 us**).

**Fix verified on board**: in `src/tae/tae_bmm_i8_data.c` give the 4 i8 kernels a
non-null reloc pointer (same as `tae_bmm_data.c` does: `.reloc =
(const s600_reloc_t *)(const void *)&s600__tae_bmm_i8_shapes[0], .nreloc = 0`).
Built a patched object, replaced it in a lib copy (`~/attn_fusion/libs600ops_fix.a`
+ `test_attn_kv_prequant_fix`); switch probe becomes **QK-only 197 us, PV-only
206 us, alternating 401 us** (no penalty). Chain with fix:

| chain L | baseline (ms/step) | new dev | new host | new total | kvwrite | **net save/step** |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 26.51 (947 us/layer) | 13.60 | 2.73 | 16.32 | 1.00 | **9.19 ms** |
| 32 | 21.42 (765 us/layer) | 11.80 | 2.30 | 14.11 | 0.95 | **6.36 ms** |

(shared-board variance: baseline 0.77–0.95 ms/layer; new dev 0.42–0.49 ms/layer.)
KV prequant write per step = 0.95–1.00 ms for 28 layers (of which cache clean
0.17–0.20 ms, host quant 28 us/layer) — included in "net save".

## 6.3 FD integration plan (estimated +6–9 ms/step; no new kernels)

1. **tae fix (required)**: set non-null `.reloc` for the 4 `tae_bmm_i8_*` kernels in
   `src/tae/tae_bmm_i8_data.c` (or emit real reloc entries in `bmm_tiling.py
   --emit-i8-c`). Without it the whole saving is lost to image switching.
2. **FD buffers**: per layer persistent device buffers
   `b_qk[28][1][2][8][128][64]` (131 KB) and `b_pv[28][1][2][8][64][128]` (131 KB),
   zero-init once (L<=64 -> nblk=1). Scales: fixed per-tensor **sQ/sK/sV per layer**
   (calibration; amax/32512 over prompt/weights; clamp |x| <= 127*256*s).
3. **`FdKvWrite` (host)**: instead of f16 memcpy of K/V: read new token kn/v f16
   (2x2 KB), 2-term quantize with sK/sV, scatter into `b_qk[lay]` (K^T: 1 B per 64 B
   row) / `b_pv[lay]` (V row-major), clean touched blocks (131 KB x2 per layer).
   Measured: 28–45 us/layer, 0.95–1.0 ms/step total.
4. **attention per layer**: qn f16 (4 KB) -> 2-term quant with sQ -> `a_qk`
   [2][16][16][128] (row 0 of each head; rows 1..15 static zero) -> QK kernel
   (nblk=1, ~200–240 us) -> combine (16*L) -> softmax (unchanged own heads task)
   -> probs 2-term+pack `a_pv` [1][48][16][64] -> PV kernel (~200–240 us) ->
   combine -> f16 out [16,128]. Host total ~60–95 us/layer. No extra VPU/own tasks
   needed at L<=32 (host scalar beats a 160 us task). For L>64 switch to isa2
   `s600_own_softmax_heads_i8_run` + `s600_own_pack_probs_i8_pv` + multi-block
   (after `i8_run_blocks` nblk>1 is fixed).
5. Expected FD effect at L<=32: QK+PV **0.77–0.95 -> 0.50–0.59 ms/layer**
   (~0.30–0.42 ms/layer saved) minus KV write ~0.035 ms/layer =>
   **net ~6–9 ms/step** on a 101.8 ms/step step (6–9%). Combined with the
   qknorm+rope fusion (§2, ~5 ms/step) -> **~11–14 ms/step**.
6. Open items: per-layer fixed-scale calibration for K/V (must cover the whole
   24-step range; fallback = online amax at prompt/prefill or 1-term+2-term mix);
   KV cache memory: 2x131 KB x 28 = 7.3 MB (vs f16 cache 28*320*8*128*2 = 18.4 MB
   for max_seq=320; we can keep prequant buffers for L<=64 only and fall back to
   the f16 path if L>64).

## 6.4 Files
* `tests/test_attn_kv_prequant.c` (modes: per-L list, `chain L`),
  board `~/attn_fusion/test_attn_kv_prequant{,_fix}`,
  `~/attn_fusion/tae_bmm_i8_data_fix.c` + `libs600ops_fix.a`.
* `REPORT_ATTN_FUSION.md` §6 (this).

---

# 7. Real-data calibration, accuracy and FD integration spec

Scripts (worktree, uncommitted): `kernels/tae/emit/super_sim/dump_real_kv.py`,
`kernels/tae/emit/super_sim/analyze_real_kv.py`. Data on board:
`~/attn_fusion/real/{kv_k,kv_v}_L{8,16,24,32}.bin`, `states/` (32 files, pos 23),
`toks.txt` (24 tokens, last = **389**, matches dec_split).

## 7.1 Real data capture (FD, not random)

`dump_real_kv.py` runs the exact `dec_split.py` sequence (Qwen3-0.6B, prompt
576 x8 warmup, 24 greedy steps, final token 389; FD time 102.6 ms/step) and dumps
`fd_kv_k`/`fd_kv_v[:, :L]` (f16 `[28,L,8,128]`) after L=8/16/24/32, plus FD's own
layer-state dump at position 23 (`FLAGOS_S600_SUPER_DUMP=... FLAGOS_S600_SUPER_DUMP_POS=23`).
Q at pos 23 was reconstructed per layer from the dumped state `h_in` + f16 weights
(`q_proj`, `q_norm`, rope tables) with the exact own-qknorm+rope f16 semantics and
validated against FD's cached K at pos 23 (`k_recon` maxabs mean 0.021 / max 0.125 on
values up to 459, i.e. f16-matmul rounding level).

## 7.2 Calibration: K/V amplitude over the 24-step run

* Per-layer K amax (L=32): **22.3 .. 459.0**; V amax: **0.63 .. 47.6**.
  Layer 0 is an outlier (Kmax 459, Vmax 1.4); layer 13 has Kmax 23.8 but Vmax 37.9.
* **K/V grow during decode**: Kmax(L32)/Kmax(L8): min 1.00, median 1.15, **max 6.84**
  (layer 5: 18.0 -> 123.5; 13/28 layers > 1.3).
* **Prompt-only calibration is unsafe**: with sK = amax(L8)/32512, even x2 headroom
  leaves 94/672 tokens with clamped elements (worst 3.4x over the limit); simulated
  attn relL2 with prompt-calibrated scale: layer 5 **1.29e-1** (x7, no clamp) /
  **3.12e-1** (x1.5, clamped) — unacceptably large, comparable to the 0.19 int8
  Task2 budget.
* **Per-layer full-run calibration (amax over >=24 steps) works**: attn relL2
  lay0 1.87e-3, lay5 1.61e-3, lay13 1.44e-3, lay27 5.25e-4; with x2 headroom
  4.6e-3 / 3.0e-3 / 2.7e-3 / 8.5e-4; x4 headroom 7.5e-3 .. 2.5e-3 (still <=4% of
  0.19 per layer). Headroom is cheap because 2-term has ~16-bit mantissa.
* **Recommended calibration**: offline per-layer sQ/sK/sV from a calibration set
  (>= the target prompt length + 24 steps; ideally several prompts); store
  28x3 floats; pick s = 2 * max|.| / 32512 (x2 headroom). Runtime **overflow guard**:
  in `FdKvWrite` while quantizing the new token, compute amax of the layer's K/V;
  if `amax > 32512*s` (or > 0.97*limit) set `layer_overflow[layer]=1`; the attention
  for that layer (rest of the sequence) falls back to the existing f16 path
  (keep f16 KV cache for this: +18.4 MB at max_seq=320 is already allocated today).
  Q is quantized per step from `qn` (O(1)); Q amax can be computed on the host and
  clamped at 127*256*sQ with negligible effect.

## 7.3 Accuracy on real data (pos 23, L=24, all 28 layers)

Simulation of the exact 2-term fixed-scale path (q,k,v 2-term; 3-product QK;
softmax f32; probs 2-term per-row rowmax/32512; 3-product PV) vs f16 reference
(f32 math on f16 inputs), and vs an adaptive per-token/per-row 2-term
("baseline-like") path:

| metric | baseline-like | new (fixed per-layer scales) |
|---|---|---|
| QK scores relL2 (mean / max) | 1.12e-4 / 6.24e-4 | 1.57e-4 / 8.86e-4 |
| **attn out relL2 (mean / max)** | 4.55e-4 / 1.62e-3 | **7.83e-4 / 1.87e-3** |
| attn out maxabs (mean / max) | 1.84e-3 / 7.81e-3 | 2.09e-3 / 3.91e-3 |

* New path is ~1.7x the adaptive path's error, both ~1e-3 relL2 per layer.
* Reference points: int8 Task2 hidden-state relL2 ~ **0.19**; f16 1-ulp noise ~1e-3;
  worst-case 28-layer stack sqrt(28)*max = **9.9e-3** (~5% of the 0.19 budget).
  Per-layer attention error is ~**2 orders of magnitude below** the Task2 int8 error.
* Token-389 end-to-end match cannot be checked without wiring FD (out of scope for
  this box); risk is low given the magnitude above, but the FD integration should
  run dec24 and check `tok==389` and logits diff as the acceptance gate.

## 7.4 FD integration spec (fd2 / lead)

### Required tae fix (verified on board, `~/attn_fusion/tae_bmm_i8_data_fix.c`)
`src/tae/tae_bmm_i8_data.c` (generated by `kernels/tae/emit/bmm_tiling.py --emit-i8-c`):
the 4 kernel descriptors have `.reloc = 0, .nreloc = 0` -> runtime legacy base-0
image path -> every QK<->PV switch reloads 1.38 MB (+~300 us/layer). Give them a
non-null reloc pointer like the bmm48 kernels do (`.reloc = <non-null>, .nreloc=0`):
```c
.reloc = (const s600_reloc_t *)(const void *)&s600__tae_bmm_i8_shapes[0], .nreloc = 0,
```
(or emit real reloc entries in the generator). Better: add a real reloc table in the
generator so the arena path is used with correct relocations. 4 occurrences.
With this fix the 28-layer chain L=24 goes 26.5 -> 16.3 ms/step (net 9.2 ms saving
after KV write) and L=32 21.4 -> 14.1 (net 6.4 ms); without it there is no gain.

### New FD buffers (device, per layer; L<=64 -> nblk=1)
```
qk_b   : int8  [28][2][8][128][64]      // 131072 B each, zero-init once, 3.67 MB total
pv_b   : int8  [28][2][8][64][128]      // 131072 B each, zero-init once, 3.67 MB total
a_qk   : int8  [2][16][16][128]         // 65536 B shared (M=16; rows 1..15 zero once)
c_qk   : f32   [48][16][64]             // 196608 B shared (per-layer temp; reuse across layers)
a_pv   : int8  [48][16][64]             // 49152 B shared
c_pv   : f32   [48][16][128]            // 393216 B shared
sQ,sK,sV: f32 [28][3]                   // calibrated scales (host, for kv write + Q/probs)
overflow: uint8_t [28]                  // per-layer fallback flag
```
Total new persistent: 7.34 MB (vs f16 KV cache 18.4 MB kept for fallback).
For L>64 (nblk = ceil(L/64)): scale qk_b/pv_b by nblk up to L=256 (14.7 MB) or fall
back to the f16 path when `dec_L > 64` (FD dec24 max L=32, so nblk=1 in practice).

### `FdKvWrite` (host, per layer per token, O(1))
Replace the f16 memcpy of `kn`/`v` into `kv_k`/`kv_v` (keep it for fallback) with:
```cpp
// kn_dev: [8][128] f16 (post qknorm+rope k of the new token), v_dev: [8][128] f16
// role: new token is at position pos -> blk = pos/64, nn = pos%64
host_read(kn_dev, khost, 2048);                 // 2 KB
host_read(v_dev,  vhost, 2048);
for g in 0..7, d in 0..127:
    kx = f16_to_f32(khost[g*128+d]);
    q2(kx, sK[lay], &khi, &klo);                // round-half-even, clamp +-127
    if (fabsf(kx) > 32512.f * sK[lay]) overflow[lay] = 1;
    qk_b[lay][0][g][d][nn] = khi;               // K^T layout: [term][g][d][n]
    qk_b[lay][1][g][d][nn] = klo;
    vx = f16_to_f32(vhost[g*128+d]);
    q2(vx, sV[lay], &vhi, &vlo);
    if (fabsf(vx) > 32512.f * sV[lay]) overflow[lay] = 1;
    pv_b[lay][0][g][nn][d] = vhi;               // V: [term][g][n][d]
    pv_b[lay][1][g][nn][d] = vlo;
cache_clean(qk_b[lay], 131072);                 // touched block only (nblk=1)
cache_clean(pv_b[lay], 131072);
```
Measured 28-45 us/layer -> 0.95-1.0 ms/step for 28 layers (incl. clean 0.17-0.20 ms);
Prequantization of the full-prompt prefix (prefill L=8) uses the same routine per token.
(In the current FD the K/V caches are filled by prefill too; for the prototype prompt
it is 8 tokens.)

### Per-layer attention (decode, `dec_L <= 64`, `!overflow[lay]`)
```cpp
// 1) Q: qn [16,128] f16 (4096 B) on device
host_read(qn_dev, qhost, 4096); cache_invalidate(qn_dev, 4096);
memset(aq_stage, 0, 65536);
for h in 0..15:
    slot = qk_perm[h];                       // p = {0,2,1,3,...} (QK head order)
    for d in 0..127:
        q2(f16_to_f32(qhost[h*128+d]), sQ[lay], &hi, &lo);
        aq_stage[(0*16+slot)*16*128 + 0*128 + d] = hi;   // term, head, m=0, d
        aq_stage[(1*16+slot)*16*128 + 0*128 + d] = lo;
memcpy(a_qk_dev, aq_stage, 65536); cache_clean(a_qk_dev, 65536);
// 2) QK: one device kernel (M=16 kernel, row 0 valid), nblk=1
s600_tae_bmm_qk_i8_2term_dev(ctx, 16, 1, a_qk_dev, qk_b[lay], c_qk_dev);   // ~200-240 us
// 3) combine -> scores [16,256] f32 (host, ~10 us) or VPU segment
cache_invalidate(c_qk_dev, 196608);
for h, n<L: scores[h*Lpad+n] = (65536*C[s0][0][nn] + 256*(C[s1][0][nn]+C[s2][0][nn]))
                                * (sQ*sK*scale);   // s0,s1,s2 = qk2_cmap[h][0..2]
// 4) softmax: existing own T=1 H=16 heads task (unchanged, ~200 us wall)
s600_own_softmax_heads_run(ctx, scores_dev, probs_dev, sm_param, 1, 16, L, L-1, NULL);
// 5) probs 2-term per-row + pack a_pv [48][16][64] (host, ~10 us) or own i8 softmax+pack
for h: pmax = max(probs[h]); srow[h] = pmax>0 ? pmax/32512 : 1;
       q2(probs[h][n], srow[h]) -> a_pv[blk][3h+0=hi, 3h+1=hi, 3h+2=lo][0][nn]
memcpy(a_pv_dev, a_pv_stage, 49152); cache_clean(a_pv_dev, 49152);
// 6) PV: one device kernel
s600_tae_bmm_pv_i8_2term_dev(ctx, 16, 1, a_pv_dev, pv_b[lay], c_pv_dev);   // ~200-240 us
// 7) combine -> f16 attn out [16,128]
cache_invalidate(c_pv_dev, 393216);
out[h][d] = f16( sum_blk(65536*C[3h+0][0][d] + 256*(C[3h+1][0][d]+C[3h+2][0][d]))
                 * srow[h] * sV[lay] );
```
Combined with the existing softmax task this replaces the two f16 QK/PV calls
(`s600_tae_bmm_f16_qk_tm_dev` / `pv_tm_dev`) and their host quantization.

### Switches / fallback
* `FLAGOS_S600_DEC_ATTN_I8=1` (default 0 while validating): use the new chain when
  `kv8 && dec_L <= 64 && n_heads==16 && n_kv==8` and no layer overflow; else old path.
* Per-layer fallback on `overflow[lay]` (clamp detected at kv write) -> old f16 path
  for that layer (needs the f16 KV cache, which stays as today).
* Calibration file: `sQ/sK/sV[28][3]` produced offline; if missing -> disabled.
* L>64: either nblk = ceil(L/64) with the fixed `i8_run_blocks` (needs the tae
  nblk>1 fix) or fall back to f16 (`dec_L > 64`).

### Expected FD effect (L<=32)
Per layer QK+PV: 0.77-0.95 ms -> 0.42-0.49 ms dev + 0.06-0.10 ms host + 0.03 ms kv
write => **net ~6-9 ms/step** (28 layers), plus qknorm+rope fusion (~5 ms/step).
Acceptance: dec24 token == 389, logits maxdiff small, attn relL2 ~1e-3 vs f16;
`FD_DEC_SPLIT` qk/pv should drop from ~12.2/9.8 ms to ~6.5-7.5+... (dev 13.6-11.8 ms
total for QK+PV vs 22 ms).

---

# 8. Calibration artifact (`attn-i8-scales`)

Files:
* Script: `kernels/tae/emit/super_sim/calibrate_scales.py` (host worktree) /
  `~/attn_fusion/calibrate_scales.py` (board).
* Artifacts: `kernels/tae/emit/super_sim/attn_i8_scales.json` + `attn_i8_scales.h`
  (host worktree) / `~/attn_fusion/real/attn_i8_scales.{json,h}` (board).
* Generated from the real FD dec24 dumps in `~/attn_fusion/real/`
  (`kv_k_L{8,16,24,32}.bin`, `kv_v_L{8,16,24,32}.bin`, `states/` at pos 23).

Formula (validated in §7.2/§7.3): `s = HEADROOM * max_observed / 32512`,
default **HEADROOM = 2.0**; `K/V max_observed` = max over all dumped L
(8/16/24/32 = prompt 8 + 24 greedy steps); `Q max_observed` from the FD state
dump at pos 23 (largest-L position).  The runtime overflow limit is
`32512 * s` (= 2 x max observed).  Contents: 28-entry `sQ/sK/sV`,
`overflow_limit_{Q,K,V}`, `k_max/v_max/q_max`, `headroom`, `L_dumps`, formula note.

Verify with the artifact (real Q/K/V, pos 23, L=24, 28 layers):
* overflow elements: **0** ; tokens-with-overflow **0** (checked over all 32
  positions x 28 layers against the limits);
* attn output relL2 vs f16 ref: **mean 1.50e-3, max 4.05e-3**
  (lay0 4.05e-3, lay5 3.03e-3, lay13 2.78e-3, lay27 1.05e-3) — matches §7.2
  headroom-x2 numbers (1e-3..5e-3), ~50x below the 0.19 int8 Task2 error.

Re-calibration from any KV dump set:
```bash
# board (pure CPU python, no BPU lock needed); add --qmax "a0,a1,..." if no states/
env FLAGOS_ACCELERATOR=bpu FLAGOS_DISABLE_CUDA_SHIM=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  /home/sunrise/torchfl-venv/bin/python calibrate_scales.py <dumpdir> \
  --headroom 2.0 --json <dumpdir>/attn_i8_scales.json \
  --header <dumpdir>/attn_i8_scales.h
# (defaults: indir=/home/sunrise/attn_fusion/real, outputs inside indir; --no-verify to skip)
```
Runtime notes for fd2: Q is re-quantized every step -> clamp/guard with
`overflow_limit_Q[l]` (if the step's Q amax exceeds it, set the per-layer fallback);
K/V guard as in §7.4 (`overflow[l]` -> f16 path).  For a different model / longer
generation, rerun the script on new dumps (or offline calibration set, headroom>=2).
