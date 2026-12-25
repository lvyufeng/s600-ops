# `kernels/tae/emit/` — self-hosted ACU/TAE emitter

Stage-1 bootstrap for the self-hosted TAE/ACU emitter (new phase: emitter +
full runtime + all-device).  No `hbdk`/`hbdk4-x86` compiler is invoked; the
captured IRs are used only offline to derive compact schedule tables (like
`mm64k_model.json`).

## Files / ownership

| file | role |
|---|---|
| `build_qwen_i8_model.py` | derives `qwen_i8_model.json` from `kernels/tae/ir_qwen/*.ir` (offline; not used by the emitter at runtime) |
| `qwen_i8_model.json` | bootstrap Qwen i8 schedule tables (12 exact shapes + two K-affine families) |
| `acu_emit.py` | **ACU-only emitter core + CLI**: `M,K,N -> image/blob/bufs/patches/relocs/meta/spec`; owns instruction packing, image layout, .rodata, blob size fields, patches and relocations |
| `build_hybrid_model.py` | packages the three existing hybrid ACU+VPU IRs (`ir/mm{32,64,128}_8.ir`) into `hybrid_model.json` with symbolic `@VCMD4/@VTEXT4/@VTEXT8` tokens |
| `hybrid_model.json` | bootstrap hybrid schedule tables (ACU text + VPU command blocks + VPU templates + relocs) |
| `hybrid_emit.py` | **hybrid emitter core + CLI**: full five-piece packet (ACU + VPU cmd/template + both reloc kinds); reproduces mm32/64/128 si8 byte-for-byte; `add_vpu_call()` inserts a new VPU phase into a program |
| `../../tests/test_tae_emit_probe.c` | board-side numerical probe for an emitted directory (`meta.txt`, `image.bin`, `blob.bin`): int8 Qwen path (vs CPU exact) and f32 hybrid path (vs existing `s600_tae_mm{32,64,128}_si8`) |

**Stage-2 (`acu-shape` / M/N tiling) interface**: `acu_emit.py`
and the two emitters are owned by the emitter task.  To add a new shape or
tiling model, either append entries to the JSON schema below (via a builder)
or add a new module exposing the same `EmittedKernel` object; keep
`AcuEmitter.emit(M,K,N)` as the selection entry point and keep the returned
five-piece fields compatible with `s600_kernel_t`.  Do not rewrite
`acu_emit.py`/`hybrid_emit.py` in place without coordinating — a new
`*_emit.py` + model file is preferred so the existing self-tests stay green.

## Emitted packet (`EmittedKernel`)

`emit(...)` returns an `EmittedKernel` with:
- `image` (`bytes`): full ACU image, length = real mapped size (low region +
  `.rodata` + ACU `.text`, plus hybrid VPU command/template sections);
- `blob` (`bytes`, 1288B), `bufs` `[(idx,size,usage)]`, `patches`
  `[(kind,off,buf,delta)]`, `relocs` `[(image_off,kind)]`;
- `layout` (`ro_off`, `acu_off`, `text_bytes`, and for hybrid `vpu_cmd`,
  `vpu_text_off`, `vpu_text_len`);
- `.write(out_dir)` writes `image.bin`, `blob.bin`, `spec.txt` (mk_run
  grammar), `meta.txt` (probe/layout metadata) and `kernel.json`.

Always provide a non-NULL `reloc` array (even for `nreloc == 0`) when building
`s600_kernel_t`; runtime uses the arena path.  Static image/blob pointers must
stay alive for the lifetime of cached sessions/graphs (runtime requirement).

## Qwen i8 model schema (`qwen_i8_model.json`)

```
{
  "version": 1, "family": "qwen_i8", "low_len": 0xa0000,
  "rodata_q": [0, 1, 1, 0],
  "blob_template_b64": "...",            # zeroed metadata + variable size fields
  "shapes": {
    "16x1024x1024": {
      "M":16,"K":1024,"N":1024,"name":"tae_i8_m16_k1024_n1024",
      "layout": {"ro_off":..., "acu_off":..., "image_len":...},
      "text_bytes": 15040,
      "ops_b64": "...", "imms_b64": "...",   # uint32 LE arrays, 8B/insn
      "rodata": {"channels": N, "q": [0,1,1,0]},
      "blob_b64": "...", "bufs": [[idx,size,usage],...],
      "patches": [[kind,off,buf,delta],...], "relocs": [[off,kind],...]
    }, ...
  },
  "families": {
    "k_affine_16_n1024": {
      "family":"k_affine","M":16,"N":1024,"K0":2048,"Kstep":1024,
      "insn_count":1996,
      "ops_b64":"...","imms_b64":"...","dops_b64":"...","dimms_b64":"..."
    }
  }
}
```

Selection: exact `shape` first; otherwise `k_affine_{M}_n{N}` uses
`value = base + round_div(delta * (K-K0), Kstep)` for both `op` and `imm`
(32-bit wrap).  New shape buffers for Qwen i8 are:
`buf0=B(K,N) int8`, `buf1=A(M,K) int8`, `buf2=C(M,N) f32`; blob fields filled
at `0x0e0=buf1.bytes`, `0x138=buf0.bytes`, `0x190=N*16`, `0x1e8=buf2.bytes`,
`0x260=ACU text bytes`; layout defaults `ro_off=0xa0bc0`,
`acu_off=ro_off+16*N`, `image_len=max(0x150000, align_up(end,0x10000))`.

### Compact layout and per-channel quantInfo scales

`AcuEmitter.emit(M,K,N, scales=None, compact=False)`:
- `scales`: optional list/array of N floats written into each channel's
  quantInfo `q[1]` (`sumin_scale`).  The TAE kernel multiplies each raw output
  column by it (board-verified: output = `raw_int8_dot * scales[n]` exactly).
  Used by w8 per-channel weight scales; with `q[1] = w_scale[n] * a_scale` a
  fixed activation scale can be folded in as well.
- `compact=True`: puts `.rodata` at `0x1000` and ACU text right after it
  (`acu_off = align(ro_off + 16*N, 0x100)`), shrinking `1,1024,1024` from
  1,376,256B to 36,864B and rebuilding blob/patches with the new image deltas.
  Board-verified relL2=0; ACU text holds no absolute image addresses (only
  blob `IMG*` patches carry ro_off/acu_off), so compaction is safe.  Default
  remains non-compact so `--self-test` keeps byte-exact IR comparisons.

### Validated / known limits (stage 1)
- All 12 existing Qwen i8 shapes: image + blob **byte-identical** to the
  captured IRs (`acu_emit.py --self-test`), board probe `relL2=0`.
- K affine family: board-verified at `K=2048,2560,3072` (M=16 and M=1,
  N=1024, `relL2=0`).  **Not** valid at `K=1536`, `K=2304`, `K=4096`
  (board `relL2≈1` or garbage) — those need exact field/tiling rules.
- N affine interpolation `16x1024x1536` failed (board hang) and was removed;
  N=2048 uses a different tiling than N=1024 (same instruction count but
  non-affine fields).  Need structured tile model, not linear interpolation.
- No M>16 or arbitrary N in stage 1.

### Add a new shape / family (stage 2)
1. Add a `shapes["MxKxN"]` entry (exact table) **or** a new family with
   `family`, dimension selector fields matching `emit()` selection.
2. If a new family kind is needed, add a branch in `AcuEmitter.emit()` and
   keep the five-piece output unchanged.
3. For exact tables, layout/blob can be derived from the IR; for new layouts
   use the blob size-field formulas above and `_patches_for_shape`.
4. Verify: `python3 .../acu_emit.py --self-test` (exact matches) and board:
   `./bin/tests/test_tae_emit_probe <out_dir> [iters]` (int8 path compares
   against CPU exact `sum_k A[m,k]*B[k,n]`).  For f32 hybrid compare against
   the existing `s600_tae_mm*_si8`.
5. **Do not claim a new family without a board probe log**; include the
   K/M/N range tested and any negative results.

## Hybrid ACU+VPU model (`hybrid_model.json`) and super-task route

`hybrid_model.json["programs"][name]` stores:
- `shape` `[M,N,K,scale]`, `layout` (`rodata_off`, `acu_off`, `vpu_cmd`
  `[[addr,size]]`, `vpu_text_off`, `vpu_text_len`),
- `rodata` (`addr`, `channels`, `q`, optional `const_pre`/`const0`),
- `acu_ops_b64`/`acu_imms_b64`, `acu_tokens` `{insn_index: [kind,target_off]}`
  (`kind0` = `@VCMD4/@VTEXT4`, `kind1` = `@VTEXT8`),
- `vpu_cmd` blocks `{addr,size,pairs:[[off,reg,val,token_or_null]]}`,
- `vpu_text_b64` (packed `(off,imm,op,0)` words),
- `blob_b64`, `bufs`, `patches`, `relocs`.

`HybridEmitter.emit(name, addr_map=None)`:
- builds shared_low (decompressed from `shared_low.lz4`, first `0x7000` zeroed),
  quantInfo/const, ACU text, VPU command blocks, VPU templates, reloc table
  for all ACU and VPU-command token words; `addr_map` re-targets symbolic
  tokens when sections move to new addresses.
- Self-test: byte-identical image/blob/bufs/patches/relocs for
  `tae_mm32_si8`, `tae_mm64_si8`, `tae_mm128_si8`.
- Board: emitted `tae_mm64_si8` is bit-identical (`bitdiff=0/4096`) to the
  existing `s600_tae_mm64_si8` kernel.

### VPU call sequence (from llc-isa field map, verified in mm64 IR)
Each VPU call is 4 instructions at the call site (slot base `0x00` or `0x10`):
```
imm=0x00010000|(block_bytes/16)  op=0xf8c10000|base    # VPU ctrl word
imm=@VCMD4(cmd_block_addr)      op=0xf8c10001|base    # command block ptr
imm=1                           op=0xf8c10003|base    # 1
imm=1                           op=0xf8c10040|(base>>4) # commit/trigger
```
`@VCMD4(a)=0x10000000|(a>>4)`; VPU template selection (`f0003048`/`f000401c`)
lives in the command block (`@VTEXT4/@VTEXT8`), and `f00167f8/f00167fc` are
the per-block buffer addresses.  ACU is straight-line (no branches/loops);
multi-phase super-tasks are formed by concatenating ACU blocks and inserting
VPU call sequences with their command blocks/templates.

`HybridEmitter.add_segment(base_name, after_idx, src_block, slot,
new_block_addr)` (alias `add_vpu_call`) copies an existing command block to a
new image address and inserts a 4-insn VPU call after ACU instruction
`after_idx`, updating ACU text size (`blob 0x260`), `@VCMD4` and `@VTEXT*`
reloc entries.  New block addresses default past the VPU template area
(`vpu_text_off+vpu_text_len`); pass an explicit `new_block_addr` only if it
does not overlap.  `sync=True` on an insert appends S1
{1,4,0x4000,0x10000} after the call; per llc-isa's final semantics
(`docs/acu_isa.md §6.3/§6.6`):
  - FLAG sets are blocking waits for an engine class: S1 waits TAE
    (engines 0,1,7,8), S2 waits setup/CFG (4,0xc), S3 waits ptr (2,3,0xa),
    S4 waits fin (5,0xd); sets are not interchangeable (single bit of S1
    also works).
  - A VPU call (4x `f8c1xxxx`) can be issued back-to-back, same or different
    slot/block/channel, without any sync; commit itself is synchronous.  The
    SYNC triple (`fc0000XX`+`f840001d`+`f8f00008`) is a VPU-slot wait and is
    optional when the call is synchronous.
  - Minimal hybrid super-task pattern:
        ... [TAE batch] -> S1 -> [VPU call] -> S1 -> [TAE batch] ... -> S4
    plus 16-byte text alignment (pad with FLAG(0) before S4).
The emitter pads ACU text to an even instruction count (16-byte multiple)
with FLAG(0) before the trailing S4 flags; odd text lengths take ~23.7ms and
may corrupt results (llc-isa board probe).  `add_segments(base_name, inserts, new_name)` applies several
inserts (positions refer to the original program) for a multi-phase
ACU→VPU→ACU→VPU super-task.

Board results: inserts **inside the active program** (between TAE batches:
after call1/call2/call3/call4, or call1+call3) all keep the float output
bit-exact (`bitdiff=0/4096`) and 100-iter avg time goes from 0.159ms (base)
to 0.163ms with **two extra VPU calls** (+~2µs/call; 20-iter runs 0.172–0.180ms).
`mid_c1_slot0_and_c3_slot1` is the verified ACU→VPU→ACU→VPU sample.
The earlier "plus2 hangs" was a **probe bug**: `test_tae_emit_probe.c` had
`s600_reloc_t relocs[16]` and silently dropped the last 2 of 18 relocs for
two extra calls; with `relocs[64]` the byte-identical `vpu2_none`/plus2 image
passes at 0.234/0.237ms (`bitdiff=0/4096`).  The earlier 23.7ms barrier runs
were partly odd text length (384 + 8 + 3 = 1411 instructions) and have been
re-verified with pads: a barrier itself is ~0.197ms with even length.  S1
after a VPU call is a real wait (deleting it makes results wrong), so use
`sync=True` for dependent phases.  The exact FLAG/SYNC set semantics are
being finalized by llc-isa in `docs/acu_isa.md`; until then reuse the native
S1/S2 context from mm64.

### Pending hybrid work
- ACU↔VPU sync/barrier protocol: llc-isa has identified flag groups
  S1={1,4,0x4000,0x10000}, S2={0x100,0x200,0x1000000,0x2000000},
  S3={0x10,0x20,0x40,0x100000}, S4={0x400,0x800,0x4000000,0x8000000} and
  barrier triplets (`fc0000XX imm=0x20000000` / `f840001d` / `f8f00008`);
  which one is wait/signal is still unconfirmed.  Until then, reuse the exact
  sync sequences from `mm64_si8` around inserted calls.
- Super-task composition (`ACU segment -> VPU call -> ACU segment`) with
  section relocation (`addr_map`) and multiple templates (quantize/dequantize
  + own VPU subroutines: norm/rope/silu/softmax/argmax).
- Stage 2 M/N tiling model (M=64/128/256, arbitrary N) and w8 single-term
  weight layout; the emitter packet/API above is designed to stay unchanged.
