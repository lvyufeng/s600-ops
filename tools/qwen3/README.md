# Qwen3-0.6B A3 / Task-A weight export

One self-contained entry point exports the HF `Qwen3-0.6B` weights into the
S600 A3 Task-A layouts used by the FD/runtime kernels. No board paths, `/tmp`
paths, pre-exported `~/a2weights` or `/tmp/a3weights` are required.

## Quick start

```bash
# from the repository root (needs torch, numpy, transformers/safetensors)
python3 tools/qwen3/export_a3_weights.py \
    --hf-model /path/to/Qwen3-0.6B \
    --out /path/to/a3weights

# self-contained validation of the produced directory
python3 tools/qwen3/validate_a3_export.py \
    --hf-model /path/to/Qwen3-0.6B --out /path/to/a3weights
```

Optional flags:

| flag | meaning |
|---|---|
| `--only w2,qkv,norm,qktab,skv` | run selected stages (default `all`) |
| `--layers 0,13,27` / `0-3` | debug subset for w2/qkv/norm per-layer outputs; qktab/sK/sV stay full |
| `--calib-real REAL_ATTN_L24.bin` | re-derive `a3_sK/a3_sV` from a real attention dump instead of shipping the fixed defaults |
| `--no-skv` | do not write `a3_sK.bin/a3_sV.bin` |
| `--rope-from-hf` | compute qktab rope tables from the HF config on CPU instead of the bundled exact rope table |
| `--no-source-sha` | skip the sha256 of the 1.5 GB HF `model.safetensors` in the manifest |

On the board, `torch_fl` auto-loading may get in the way of plain PyTorch;
run with `TORCH_DEVICE_BACKEND_AUTOLOAD=0` (and the torchfl venv) there. A
normal x86/ARM PyTorch install does not need that variable.

## Output layout

`--out` contains (1012 files, ~1.13 GB for the full 28-layer export):

```
w2/    layXX_{q,k,v,o,gate,up,down}_{bcat,scale}.bin       392 files, 882.2 MB
       manifest.json
qkv/   layXX_{q0,q1,k,v}_{Whi,Wlo,scale,ro_sA1,ro_div4096}.bin
                                                            560 files, 239.0 MB
       manifest.json
norm/  final_norm.bin, layXX_{inputnorm,postnorm}.bin       57 files, 116 KB
       qktab.bin                                             7,340,032 B
       a3_sK.bin, a3_sV.bin                                  896 B each
manifest.json                                                 top-level provenance
```

### w2/ — W2 2-term Bcat

Byte-identical to the board export `s600_tae_mm_f16_export_bcat(K,N,W,b_nk=1)`:

- `bcat`: `int8[K, 2N]`, row `k` = `[Whi[k,0..N) | Wlo[k,0..N)]` (HF weight is
  `[N=out, K=in]`; the result is transposed to `K`-major).
- `scale`: `float32[N]`, `s[n] = max_k |W[k,n]| / 32512` (1.0 if all zero).
- Reconstruction: `w ~= s[n] * (256*Whi[k,n] + Wlo[k,n])`.
- Quantization formulas match the board code exactly: `inv = 1/(256*s)`,
  `qh = q_i8(x*inv)` (round half away from zero, clamp -128..127),
  `ql = q_i8(fma(x, inv*256, -(float)qh*256))`. The NumPy implementation
  reproduces the FMA residual with a float64 product+sum cast once to float32;
  **verified 0 byte differences on all 392 files** against `~/a2weights`.

Projections (`K,N`): q `(1024,2048)`, k `(1024,1024)`, v `(1024,1024)`,
o `(2048,1024)`, gate `(1024,3072)`, up `(1024,3072)`, down `(3072,1024)`.

### qkv/ — A3 Task-P' slices

Taken from the same q/k/v Bcat conversion, no extra quantization:

- `Whi`/`Wlo`: `int8[1024,1024]` row-major `[K][N]`; `out[n]=sum_k A[k]*W[k,n]`.
- `scale`: `float32[1024]` (`sB` per output row).
- `ro_sA1`: `float32[1024,4]`, `ro[:,1]=sB`, `ro[:,2]=1`.
- `ro_div4096`: `float32[1024,4]`, `ro[:,1]=sB/4096`, `ro[:,2]=1`.
- `q0` = q_proj output rows 0..1023 (heads 0..7), `q1` = rows 1024..2047;
  k/v each 1024 output rows.
- **Verified 0 byte differences on all 560 files** against the reference board export.

### norm/ — RMSNorm, qktab, fixed sK/sV

- `final_norm.bin`, `layXX_inputnorm.bin`, `layXX_postnorm.bin`: f16[1024],
  exact HF RMSNorm weights (`model.norm`, `input_layernorm`,
  `post_attention_layernorm`). **57 files verified 0 diff**.
- `qktab.bin`: 28 layers × 64 positions, each row = `q_row (2048B) + k_row
  (2048B)`; the row is `[w128 | cos128 | sin128 | pad128]` f16 repeated twice,
  with `w` = HF `q_norm.weight` (q row) or `k_norm.weight` (k row). Layout and
  bit values match the reference board export **exactly** (sha256
  `76e7fd0941841d396d247190aa863ebe254c1d2f4da54f56e8db708cfff4bec8`).
- `a3_sK.bin`, `a3_sV.bin`: fixed `float32[28][8]` per-layer per-KV-head 2-term
  K/V calibration. **They depend on real attention activations and cannot be
  derived from HF weights alone.** The release ships fixed calibrated defaults
  under `tools/qwen3/defaults/`; `--calib-real` re-derives them (see below).

## Fixed tables (`tools/qwen3/defaults/`)

| file | bytes | sha256 | source |
|---|---:|---|---|
| `a3_sK.bin` | 896 | `71265beaf849d0ccd411f0e5c00bd6a54981b359b2956635f8d020b0500e7d09` | real-activation calibration; same as the reference board export |
| `a3_sV.bin` | 896 | `2c3700d0660e15d5938b5e1c541e55160ab4c565ef42f84882c7a79ae54c0d4b` | real-activation calibration; same as the reference board export |
| `qktab_rope_cos.bin` | 16384 | `4cb89ab048f310fedb52ad1eb29848b70536601117ae569aaa87ffd7ff7fe2b6` | fixed rope cos table `[64][128]` f16 |
| `qktab_rope_sin.bin` | 16384 | `f8ff388bf86a39ebbd8803bcbd2b70d408d68e493db47093be2400b35bbc2f19` | fixed rope sin table `[64][128]` f16 |

- `a3_sK/a3_sV`: copied into `<out>/norm/` by default. Their `manifest.json`
  source explicitly says "bundled fixed calibration (real-activation derived;
  not derivable from HF weights alone)". To regenerate:
  ```bash
  python3 tools/qwen3/calibrate_a3_skv.py \
      --real-attn /path/real_attn_L24.bin --out /path/to/out/norm
  ```
  or `export_a3_weights.py ... --calib-real /path/real_attn_L24.bin`.
  Calibration formula: `sK[lay,g] = max_{pos,d}|K|/32512` (0 -> 1.0), same for
  sV, on post-qknorm/post-rope K/V of the real_attn_L24.bin dump.
  Verified on board against `real_attn_L24.bin` (from the reference board):
  output sha256 equals the bundled defaults exactly.
- `qktab_rope_{cos,sin}.bin`: 32 KB fixed rope table; makes `qktab.bin`
  byte-identical to the board/flagos-generated table. `--rope-from-hf` instead
  computes cos/sin from the HF config on CPU; that differs by at most 1 f16
  ulp (measured on board: cos 8/8192 and sin 1760/8192 values differ by 1 ulp;
  max abs diff 4.88e-4). The generated `qktab` always uses the HF q_norm /
  k_norm weights.

## Board validation (full 28-layer run)

Environment: board `torchfl-venv` Python 3.12 / torch + numpy + transformers
5.27.1, `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, HF model
`/path/to/Qwen3-0.6B` (`model.safetensors` sha256
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`).

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
PY=python3
$PY tools/qwen3/export_a3_weights.py \
    --hf-model /path/to/Qwen3-0.6B --out /path/to/a3export_full
```

Result: **16.40 s**, 1012 files, **1,128,648,448 B (1128.6 MB)**,
peak RSS 1146 MB (w2 882.2 MB, qkv 239.0 MB, norm 7.46 MB including qktab).

Bytewise comparison against the pre-existing board exports (`cmp` on every
file):

| group | reference | files | byte diffs |
|---|---|---:|---:|
| W2 `bcat`/`scale` | `~/a2weights` | 392 | **0** |
| QKV slices | the reference board export | 560 | **0** |
| norm + final_norm | reference export | 57 | **0** |
| qktab | the reference board export | 1 | **0** |
| a3_sK / a3_sV | reference export | 2 | **0** |

`validate_a3_export.py --hf-model ... --out ~/a3export_full`: **PASS**
(1012/1012 manifest sha256, 196 W2 layer-projection pairs recomputed from HF,
560 qkv files checked against W2 slices, 57 norm files vs HF, qktab and sK/sV).

## Backward-compatible wrappers

Old multi-step scripts are kept as thin wrappers (all hardcoded board/`/tmp`
paths removed):

| old script | now |
|---|---|
| `a2_export_all.py` | `export_a3_weights.py --only w2` (`--hf-model --out [--layers]`) |
| `export_a3_qkv.py` | `export_a3_weights.py --only qkv` (`--hf-model --out [--layers]`) |
| `a3_prep_norm.py` | `export_a3_weights.py --only norm,qktab,skv`; old `toks.txt` fixtures are no longer generated |
| `check_a3_qkv.py` | `validate_a3_export.py` |

## Limitations / notes

- Only the fixed Qwen3-0.6B geometry is accepted (28 layers, hidden 1024,
  16 heads, 8 KV heads, head_dim 128, 64 positions). Other Qwen3 sizes exit
  with an explicit error instead of writing wrong layouts.
- `sK/sV` are fixed calibration tables, not derivable from HF weights; see
  above. The exported `norm/a3_sK.bin`/`a3_sV.bin` are identical to the bundled
  defaults unless `--calib-real` is used.
- `qktab` is tied to 64 positions and the board A3 block layout
  (`[w|cos|sin|pad]` repeated twice per row). Without `--rope-from-hf` it uses
  the bundled 32 KB rope table for exact board compatibility.
- `--layers` is for debugging/smoke tests; `qktab.bin` and `a3_sK/a3_sV` are
  still full 28-layer outputs.
- No weight files are checked into the release tree; only the small fixed
  tables above (~34 KB) are bundled under `tools/qwen3/defaults/`.
- The exporter was validated on the board (ARM) with torch/numpy; on x86 it
  only needs torch, numpy, transformers/safetensors.
