# Qwen3-0.6B A3 full-device decode models (S600 BPU)

Six super-task kernels that run one Qwen3-0.6B transformer layer completely on
the S600 BPU (no per-token Python/CPU matmuls): A3 2-term int8 QKV projection,
compact QK4 attention, and the O / gate-up / down post-attention blocks.
The package is decode-only (batch 1, one BPU core, `L <= 64` tokens, no
prefill) and is driven by the `torch_fl` full-device backend (`FLAGOS_S600_A3=1`).

```
  h_norm ──► P' (a3qkv8s_k) ──► q0,q1,k,v,kn ──► A1 (a1q4b) ──► qk_a, scales, qn
                 │                                              │
                 │  host (13 µs/layer):                         ▼
                 │  qk_b, pv_b, sm_param, params_qk      A2 (a2qk4a) ──► attn (4 KB)
                 └──────────────────────────────────────────────►│
                                                                 ▼
   x ──► T1 (a3_t1: o-proj + residual + rmsnorm) ──► T2 (a3_t2: gate/up + SiLU)
                                                       │
                                                       ▼
                                         T3 (a3_t3: down + residual + rmsnorm) ──► x, h_next
```

Per layer (28 layers, async stream): enqueue P' -> event -> enqueue A1; while A1
runs the host writes `qk_b` (from `kn`), `pv_b`, `sm_param`; sync A1, write
`params_qk` (4 KB); enqueue A2, T1, T2, T3 back-to-back and sync once.  The host
only needs **3 waits per layer** (P', A1, T3).  Reference end-to-end result on
the S600 board (Qwen3-0.6B, prompt "DEC24...", 24 generated tokens, greedy):
**50.91 - 50.98 ms/step**, tokens match the f16 reference 24/24
(see `docs/dev/a3/A3_PACKAGE.md` and `docs/dev/a3/A3_BOARD_TESTS.log`).

## Contents

```
examples/qwen3_a3/
  models/
    a3qkv8s_k/   P'   Task-P' A3 QKV + k qknorm        17 segs, 19 bufs, 25 GPR, image 225,280 B
    a1q4b/       A1   qknorm/amax/repack -> QK4 qk_a   7 segs, 10 bufs, 17 GPR, image 159,744 B
    a2qk4a/      A2   QK4 attention, single attn out    8 segs, 15 bufs, 17 GPR, image 122,880 B
    a3_t1/       T1   o-proj + residual + postnorm     10 segs, 14 bufs, image 180,224 B
    a3_t2/       T2   gate/up + SiLU (3 chunks)        27 segs, 26 bufs, image 294,912 B
    a3_t3/       T3   down (3 chunks) + residual + norm 23 segs, 23 bufs, image 315,392 B
    qktab.bin    28 x 64 x [qtab 2048 B | ktab 2048 B] f16 rope/qknorm tables (7,340,032 B)
    a3_sK.bin    f32[28][8] calibrated K scales (896 B)
    a3_sV.bin    f32[28][8] calibrated V scales (896 B)
  MANIFEST.json  sizes / sha256 of every file, build commands, weight layout
  tools/         Python reference model + validation helpers (numpy)
  README.md      this file
```

Each model directory contains the `super_emit` output files: `image.bin`,
`blob.bin`, `meta.txt`, `kernel.json`, `spec.txt`, `bufroles.txt`
(`<idx> <name> <size> <usage>` with usage 1 = input, 2 = output, 0 = alias),
`alias.txt` where applicable, and `outs.txt` for P'/T1/T2/T3.
`MANIFEST.json` records the role, inputs/outputs, alias lines and sha256 of
every file.

### Model interfaces

| model | inputs (name: bytes) | outputs | alias.txt |
|---|---|---|---|
| `a3qkv8s_k` | `Aq3` 16 KB (int8 rows hi/lo/a2 + f32 `s` x256 at 3 K), `Wq0,Wq1,Wk,Wv` 2 MB each (bcat int8 `[1024,2048]`), `ro_q0,ro_q1,ro_k,ro_v` 32 KB each (f32 `[2048][4]`, `ro[:,1]=sB/4096`), `ktab` 2 KB | `q0,q1,k,v,kn` 2 KB each (f16) | `alias 6 5 16384` (ALIAS = C+16384) |
| `a1q4b` | `q0,q1` 2 KB each (f16), `qtab` 2 KB | `qk_a` 4096 B (QK4 layout), `scales` 4096 B (16 f32 inv; `sQ=1/inv`), `qn` 4096 B | - |
| `a2qk4a` | `qk_a` 4096 B, `qk_b` 163,840 B (20-slot QK4), `pv_b` 196,608 B (24-slot), `params_qk` 16 KB, `sm_param` 16 KB, `sv` 16 KB | `attn` 4096 B = `[heads 0..7 f16][heads 8..15 f16]` (= T1 ATT layout) | `alias 14 6 12288 16384` (c_pv_hi), `alias 11 8 2048 4096` (attn_hi = attn+2048) |
| `a3_t1` | `ATT` 8 KB, `WO` 4 MB bcat, `RO` 32 KB, `X` 8 KB, `PW` 2 KB (postnorm) | `AOUT,X1,H1,O16` | `alias 12 3 16384` |
| `a3_t2` | `AOUT` 48 KB, `Wg0..2`,`Wu0..2` 2 MB each, `Wr_*` 32 KB each, activations | `Gb,Ub,ACT` (9 x 8 KB) | `alias 14 13 16384` |
| `a3_t3` | `DW0..2` 2 MB each, `ROD` 32 KB, `ACT0..2` 8 KB, `x1`, `NW` (inputnorm l+1 / final_norm), ... | `Qb,S01,DF,D16,X2,HN,...` | `alias 7 6 16384` |

Notes for the driver:
- `a2qk4a` writes `attn` (buf 8) in place through `attn_hi` (alias at +2048).
  The hi-segment guard stores (calls k=2,3) also land at `attn+4096..6143`, so
  bind `attn` to an **ATT slot of at least 6 KB** (the shared ATT slot is 8 KB,
  only the first 4 KB are consumed).  T1 reads that 4 KB directly; there is no
  host copy after A2.
- `a1q4b` does not produce `kn` or `params_qk`: `kn` comes from `a3qkv8s_k`
  (buf 18); the host builds `params_qk` from `scales` (`sQ = 1/inv`) and `sK`:
  `f[h] = sQ[h]*sK[h//2]*(1/sqrt(128))` at words `64h..64h+63`, `65536.0` at
  words `1024..1087`, `256.0` at words `1088..1151`.
- `qk_b` / `pv_b` / `sm_param` layout (host writer, `L = pos+1`):
  `qk_b` = 20 slots `[128][64]` int8: `0..7` Khi0..7, `8` Khi0, `9` Khi7,
  `10..17` Klo0..7, `18` Klo0, `19` Klo1;
  `pv_b` = 24 slots `[64][128]` int8: `[3g+{0,1,2}] = {Vhi,Vhi,Vlo}` (`w = sV*(256*hi+lo)`);
  `sm_param` header at f32 words `3840..3903` = `uint32((L-1)<<16 | (L-1))`.
  (Details and the exact writer are in `docs/dev/a3/A3_PACKAGE.md`.)

## Rebuilding the models

Everything is built from the repository — no external weights or paths are
needed for the model files:

```sh
# rebuild all six release models into /tmp/qwen3_a3_build
python3 kernels/tae/emit/super_sim/build_qwen3_a3.py --out /tmp/qwen3_a3_build --verify
#   ... prints "VERIFY <name>: N files byte-identical" for all six models
```

`--models p,a1,a2,t1,t2,t3` selects a subset.  `--legacy` builds the
pre-async fallback set (`a3qkv8s`, `a1q4`, `a2qk4`), which is also what the
individual builders produce when invoked directly:

```sh
super_sim/build_a3qkv8s.py  --out DIR [--k | --no-k]        # default: legacy a3qkv8s
super_sim/build_taskA1_qk4.py OUTROOT [a1q4b | a1q4]        # default a1q4b
super_sim/build_taskA_qk4.py  --out DIR [--variant a2qk4a|a2qk4]
super_sim/mk_a3_full.py     --out DIR [--models t1,t2,t3|all] [--weights DIR] [--acts DIR]
```

The T1/T2/T3 builders can optionally also emit the legacy `in_<buf>.bin`
weight/activation fixtures with `--weights DIR --acts DIR`; they are not needed
for the model files and not shipped here (weights are large; see the layout
below).

Descriptor files are generated from the repository sources and are vendored
next to the builders:
- `super_sim/qk4_desc.json` — QK 4-term compact TAE (`qk4_extract.py`, from
  `kernels/tae/ir_bmm/bmm64_m1_k128_n64.ir`)
- `super_sim/bmm_seg_desc.json` — PV_c / QK 2-term compact TAE
  (`bmm_seg_extract.py`, from `src/tae/tae_bmm_i8_data.c`)

Rebuilding either descriptor reproduces the vendored file byte-for-byte.

## Required weight layout (runtime, not shipped)

The kernel files contain no weights.  At init the `torch_fl` A3 path loads
them from a weights root (`FLAGOS_S600_A3_WEIGHTS`, default
`~/.cache/torch_fl/s600ops/weights/qwen3-0.6b-a3-0.3.0`), exported from the
HuggingFace `Qwen3-0.6B` f16 checkpoint:

```
<weights_root>/
  qkv/  layXX_{q0,q1,k,v}_Whi.bin  int8[1024][1024]   (2-term high part, row-major [K][N])
        layXX_{q0,q1,k,v}_Wlo.bin  int8[1024][1024]   (low part; w = sB*(256*Whi+Wlo))
        layXX_{q0,q1,k,v}_scale.bin f32[1024]         (sB per output row)
        q0 = Q rows 0..1023 (heads 0..7), q1 = Q rows 1024..2047 (heads 8..15), k/v = K/V rows
  w2/   layXX_o_bcat.bin     int8[2048][2048]  + layXX_o_scale.bin     f32[1024]
        layXX_gate_bcat.bin  int8[1024][6144]  + layXX_gate_scale.bin  f32[3072]
        layXX_up_bcat.bin    int8[1024][6144]  + layXX_up_scale.bin    f32[3072]
        layXX_down_bcat.bin  int8[3072][2048]  + layXX_down_scale.bin  f32[1024]
        (bcat rows: row k = [Whi(k,0..N) | Wlo(k,0..N)]; w = sB*(256*Whi+Wlo))
  norm/ layXX_postnorm.bin f16[1024], layXX_inputnorm.bin f16[1024], final_norm.bin f16[1024]
        a3_sK.bin f32[28][8], a3_sV.bin f32[28][8]   (copy from models/ here, or point
        FLAGOS_S600_A3_SK / FLAGOS_S600_A3_SV at models/a3_sK.bin / models/a3_sV.bin)
```

Rope/qknorm tables `qktab.bin` are read from `$FLAGOS_S600_A3_MODELS/qktab.bin`
by default (`FLAGOS_S600_A3_QKTAB` overrides); the shipped file is
`[layer][pos][qtab 2048 B | ktab 2048 B]` for layers 0..27 and positions 0..63,
where each 2048 B table is two 1 KB blocks of `[w128, cos128, sin128, pad]` f16
(shared by the two q halves / the k half).

Provenance of the exported weights and table/scale calibration scripts:
`tools/qwen3/export_a3_weights.py` (`qkv/` export, "qktab",
`a3_prep_norm.py`).

## Running on the board

The A3 path lives in the `torch_fl` full-device backend (BPU), not in this
repository; this repo provides the kernel models, the C runtime (`libs600ops`)
and the test drivers.  On the S600 board:

```sh
# 1. build libs600ops + drivers
make -j4
make bin/tests/test_fusion_task bin/tests/test_fusion_task_alias bin/tests/test_bmm_seg bin/tests/test_tae_bmm_i8

# 2. run the kernel models standalone (generic runner; fills inputs deterministically)
bin/tests/test_fusion_task_alias examples/qwen3_a3/models/a2qk4a 200 /tmp/pt_a2
#    a2qk4a needs alias-aware runner; other models work with either runner.

# 3. end-to-end decode with torch_fl's A3 backend (FLAGOS_S600_A3=1):
export FLAGOS_S600_A3=1 FLAGOS_S600_A3_NLAYERS=28 FLAGOS_S600_A3_LOAD=real
export FLAGOS_S600_A3_MODELS=$PWD/examples/qwen3_a3/models
export FLAGOS_S600_A3_WEIGHTS=/path/to/weights_root      # layout above
export FLAGOS_S600_A3_SK=$FLAGOS_S600_A3_MODELS/a3_sK.bin
export FLAGOS_S600_A3_SV=$FLAGOS_S600_A3_MODELS/a3_sV.bin
# FLAGOS_S600_A3_ASYNC=1 (default) | 0 (sync fallback)
# FLAGOS_S600_A3=1 drives the 28 layers; see torch_fl docs for the executor entry.
```

Individual model timings measured standalone on the board (200 iters, generic
generic runner, includes the runner's ~70-80 µs sync wait per call): P'
0.3525 ms, A1 0.2996 ms, A2 ~0.27 ms (sync `s600_run_ext_ex` adds ~70-80 µs
per call versus `s600_run_ext_async`; the async end-to-end numbers are the
ones quoted at the top).  T1+T2+T3 run as one async batch in ~0.99 ms/layer.

## Limitations

- **Decode only**, batch 1, **single BPU core**; no prefill, no batching.
- **`L <= 64`** tokens: `qk_b` is a 20-slot 64-column QK4 layout and `pv_b` a
  24-slot 64-row PV layout.  Longer contexts need a different A2 variant
  (chunked online-softmax with partial-attention rescale); not provided here.
- **Qwen3-0.6B geometry baked in**: 28 layers, hidden 1024, 16 Q / 8 KV heads,
  head_dim 128, positions 0..63.  Other sizes need rebuilt kernels.
- **W2 + A3**: weights are the 2-term int8 bcat export of Qwen3-0.6B; the f16
  KV cache is quantized on the host per layer (`sK`/`sV` calibrated scales).
  The shipped `qktab.bin`/`a3_sK.bin`/`a3_sV.bin` are for Qwen3-0.6B.
- **Numerics**: layer attention relL2 ~1.2e-3 (A2, f16 noise floor), 28-layer
  chain drift `X2` max ~5.2e-3 / last ~3.3e-3, `HN` max ~4.7e-3 vs the HF f16
  reference; DEC24 greedy tokens match 24/24.
- The `a2qk4a` ATT-slot requirement (>= 6 KB, 8 KB slot) and the `attn_hi`
  alias must be honored by the driver.
- Only the `test_fusion_task*` runner and the torch_fl A3 backend were
  validated against these models; other generic runners must honor `alias.txt`
  and `bufroles.txt` usage flags (alias buffers are not allocated/filled).

## Tools (`tools/`)

- `taskA_real_ref_qk4.py` — numpy reference of the int8 A2/QK4 pipeline and
  the host writer (`gen` / `check` fixture helpers; also used by the FD tests).
- `a3_a1q4_ref.py`, `a3_a1q4_cmp.py` — A1 reference + harness-dump comparator.
- `check_a3qkv8s.py`, `prep_a3qkv8s_in.py` — P' real-weight input prep and
  accuracy checker (needs the `qkv/` + `norm/` weight roots).
- `make_manifest.py` — regenerate / `--check` `MANIFEST.json`.

Design notes, validation reports and round-by-round measurements:
`docs/dev/a3/` (`A3_PACKAGE.md`, `A3_BOARD_TESTS.log`).
