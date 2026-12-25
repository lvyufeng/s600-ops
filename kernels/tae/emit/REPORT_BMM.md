# 24-slot GQA prefill bmm kernels (8 KV heads) — model, evidence, interface

Status: **board-verified bit-exact** (`gqa24` vs existing 48-slot kernel
`bitdiff = 0`, f32 3-term `relL2 = 2.66e-5..2.70e-5` vs CPU double).
B upload shrinks by 40.0% (QK) / 44.4% (PV); device time is unchanged
(same instruction stream, only 24 setup CMD immediates + blob B-size field
patched). Nothing in `tae_bmm.c`, `tae_bmm_data.c`, `ir_bmm/*.ir` was
modified.

## 1. Problem and result

Qwen3 attention has 16 Q heads and 8 KV heads (each KV head shared by Q
heads `2g, 2g+1`). The 48-slot bmm kernels (`bmm48_m16_k128_n64` for QK^T
and `bmm48_m16_k64_n128` for PV) burn 48 A slots, 48 B slots and 48 C slots
per launch, so the host uploads B 16 times (one copy per Q head) although
only 8 KV heads exist. A 24-slot GQA kernel keeps A and C at 48 logical
slots (16 Q heads x 3 hi/lo terms) but drops B to 24 slots (8 KV heads x 3
terms).

| shape | A (48 slots) | B before | B after | C (48 slots) | A+B before | A+B after | saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| QK `M=16,K=128,N=64` | 98,304 | 393,216 | **196,608** | 196,608 | 491,520 | **294,912** | **-40.0%** |
| PV `M=16,K=64,N=128` | 49,152 | 393,216 | **196,608** | 393,216 | 442,368 | **245,760** | **-44.4%** |

The 48-slot kernel remains in use for `nkv=16`; the 24-slot kernels are
selected when 8 KV heads are detected (interface in §5).

## 2. What the 48-slot program looks like (model)

The ACU program is straight-line and fully unrolled. Each batch chunk is
described by three setup/FIN groups (see `docs/acu_isa.md` §4):

* **setup group** (10 slots, engine 4/0xc; bank1 half has `reg|0x80`):
  copies one chunk of a DDR buffer into local SRAM.
  * `F0` (reg `0x10`/`0x90`) encodes the chunk byte size:
    `chunk_bytes = (F0 + 1) * 0x80`.
  * `CMD` (`0x55`/`0xd5`, sub 0, arg `0x22`) is the **DDR byte offset /
    0x20**.  `ADDR` (`0x01`/`0x81`, sub 5/7) is the local destination.
* **TAE groups** (`0x400003`, `0x600003`, `0x1500003`, `0x12400003`) run the
  matmul on local SRAM buffers; their addresses are local and do not depend
  on which batch slots are being processed.
* **fin group** (`0x55`/`0xd5`, sub 4, arg `0x4022`): writes C to DDR; its
  `CMD` is the C byte offset / 0x20.

Slot byte sizes and chunk decomposition for the two shapes:

| shape | A slot | B slot | C slot | A chunks | B chunks | C FIN groups |
|---|---:|---:|---:|---|---|---|
| QK | 2048 (0x800) | 8192 (0x2000) | 4096 (0x1000) | 24 x 2 slots (0x1000), CMD 0x80*k | **24 x 2 slots (0x4000), CMD 0x200*k** | 24 x 2 slots, CMD 0x100*k |
| PV | 1024 (0x400) | 8192 (0x2000) | 8192 (0x2000) | 8 x 6 slots (0x1800), CMD 0xc0*k | **48 x 1 slot (0x2000), CMD 0x100*k** | 48 x 1 slot, CMD 0x100*k |

(`QK` also has 24 three-slot `0x1500003` and 24 `0x12400003` groups; `F0=0x07`
groups with CMD `0x10*k` are not part of A/B/C and are left untouched.)

Because only B's DDR offsets change, the 24-slot kernel is produced by
patching **only** the B setup `CMD` immediates (24 for QK, 48 for PV) and the
B-size field at blob offset `0x138` (`48*K*N -> 24*K*N`).  No instruction is
added/removed; S1/S2/S3/S4 barriers and all local addresses are untouched.

### 2.1 Why QK needs an A/C slot permutation

For PV each B chunk is a single slot, so logical slot `s = 3h+t` can simply
read B slot `b(s) = 3*(h//2) + t`; the 48 B chunk CMDs become `0x100*b(s)`.

For QK each B chunk is **two consecutive slots** `(q, q+1)`.  With the
natural logical order the 48 slots pair into chunks `(2k, 2k+1)`, i.e. B
pairs `(0,1) (2,0) (1,2) (3,4) (5,3) (4,5) ...` — for each KV head the three
pairs form a triangle on `{3g, 3g+1, 3g+2}`, which cannot be embedded as
adjacent pairs of a 24-slot array.  We therefore permute the A/C slot order
for QK so every chunk's two slots map to an adjacent B pair:

```
new A/C slot n -> (Q head h, term t):
    j = n // 4
    q = 2*j + (n % 2)          # B slot used by this slot (q, q+1 per chunk)
    L = (n // 2) % 2           # which of the two Q heads sharing kv head q//3
    g, t = divmod(q, 3)        # KV head, term
    h = 2*g + L
```

The first 8 new slots and their chunks:

| chunk c | new slots | B slots | A/C logical (h,t) |
|---:|---|---|---|
| 0 | 0,1 | 0,1 | (0,0) (0,1) |
| 1 | 2,3 | 0,1 | (1,0) (1,1) |
| 2 | 4,5 | 2,3 | (0,2) (2,0) |
| 3 | 6,7 | 2,3 | (1,2) (3,0) |
| 4 | 8,9 | 4,5 | (2,1) (2,2) |
| ... | | | |

Chunk `c` (new slots `2c, 2c+1`) reads B pair starting at `2*(c//2)`, so its
B `CMD` becomes `0x200*(c//2)` (old `CMD` was `0x200*c`).  The A/C buffers
keep 48 slots and the combine formula is unchanged; the host packs A in the
new order and unpermutes C on read (`s600__tae_bmm24_qk_map` / inverse).

PV uses the identity map (`new slot n = 3h+t`), exported as
`s600__tae_bmm24_pv_map`.

### 2.2 B layout (both shapes)

`B24[q] = (KV head g = q//3, term t = q%3)` for `q = 0..23`:
`t=0` Bhi, `t=1` Blo, `t=2` Bhi (same term packing as the 48-slot kernels).
`bmap` is exported for convenience.  `sb` shrinks from 16xN to 8xN; Q head
`h` combines with `sb[h/2]`.

## 3. Board verification

Test: `tests/test_tae_bmm24.c` (built on board as `~/acu_shape_work/bmm24_probe`,
source dirs generated with `bmm_tiling.py --mode base|gqa24`).
Raw-int8 phase uses deterministic int8 patterns and an exact integer
reference (C is f32 with integer values, so bit-exact is required).  f32
phase does the full 3-term hi/lo quantization, runs both kernels and applies
the real combine `sa*sb*(65536*o0+256*(o1+o2))`, compared with CPU double.

Command (under `~/bpu_lock.sh` + `timeout`):

```
for sh in qk pv; do
  ~/acu_shape_work/bmm24_probe ~/acu_shape_work/bmm/${sh}_base \
                               ~/acu_shape_work/bmm/${sh}_gqa24 5
done
```

Log (board, sunrise@192.168.100.167, 2026-12-26):

```
=== qk
kind=qk M=16 K=128 N=64  base: tae_bmm48_m16_k128_n64 B=393216 A=98304 C=196608  gqa24: tae_bmm24_m16_k128_n64 B=196608 A=98304 C=196608
  base48: rc=0 avg=0.237ms  gqa24: rc=0 avg=0.167ms
  base48 vs int-ref: relL2=0.000e+00 maxabs=0.000e+00 bad=0/49152
  gqa24  vs int-ref: relL2=0.000e+00 maxabs=0.000e+00 bad=0/49152
  gqa24  vs base48 : maxabs=0.000e+00 bitdiff=0/49152  (after unpermute)
  f32 3-term: gqa24 vs base48 bitdiff=0/16384  vs CPU-double relL2=2.702e-05 maxabs=4.477e-04
  20-iter device time (alternating): base48=0.166ms gqa24=0.165ms
  upload bytes: base48 A+B=491520  gqa24 A+B=294912  (-40.0%)
RESULT: PASS
=== pv
kind=pv M=16 K=64 N=128  base: tae_bmm48_m16_k64_n128 B=393216 A=49152 C=393216  gqa24: tae_bmm24_m16_k64_n128 B=196608 A=49152 C=393216
  base48: rc=0 avg=0.237ms  gqa24: rc=0 avg=0.165ms
  base48 vs int-ref: relL2=0.000e+00 maxabs=0.000e+00 bad=0/98304
  gqa24  vs int-ref: relL2=0.000e+00 maxabs=0.000e+00 bad=0/98304
  gqa24  vs base48 : maxabs=0.000e+00 bitdiff=0/98304  (after unpermute)
  f32 3-term: gqa24 vs base48 bitdiff=0/32768  vs CPU-double relL2=2.663e-05 maxabs=3.161e-04
  20-iter device time (alternating): base48=0.162ms gqa24=0.161ms
  upload bytes: base48 A+B=442368  gqa24 A+B=245760  (-44.4%)
RESULT: PASS
```

Notes:
* The single-run "avg" (0.237 vs 0.167ms) is warm-up/session-order noise;
  alternating 20-iteration timing shows device time is identical
  (0.166/0.165ms QK, 0.162/0.161ms PV), as expected from the identical
  instruction stream.  The gain is host->device upload, not device time.
* Upload-time estimate (tae prefill numbers: L=16 QK 608us / PV 542us with
  upload ~95%): QK B 393,216->196,608 B saves ~40% of upload (~0.24ms per
  chunk); PV A+B 442,368->245,760 B saves ~44.4% (~0.24ms per chunk).
  Exact host wall time will be measured by tae after integration.

## 4. Model / generator

Files:

* `kernels/tae/emit/bmm_tiling.py` — model and emitter:
  * `BmmModel(kind)` parses `ir_bmm/bmm48_m16_k*.ir` read-only, classifies
    setup ops by `F0` chunk size and `CMD` stride, validates that the CMD
    values are exactly `0..N-1` multiples, and verifies the slot maps.
  * `--list` / `--check` print/validate the model;
  * `--shape qk|pv --mode base|gqa24 --out-dir DIR` writes `image.bin`,
    `blob.bin`, `meta.txt` for the board probe;
  * `--emit-c` writes `src/tae/tae_bmm24_data.c` and
    `src/tae/tae_bmm24_internal.h`; it self-checks LZ4 roundtrip and that
    zero-low + decompressed-high + quantInfo fill equals the tested image.
* `kernels/tae/emit/build_bmm_model.py` — self-test / `--write` (writes
  `bmm24_model.json`) / `--emit-c`.
* `kernels/tae/emit/bmm24_model.json` — per-shape parameters, B patch list
  (`insn_idx, old_cmd, new_cmd, base_b_slot`), `ac_map`, `bmap`.
* `src/tae/tae_bmm24_data.c` (149,941 B; high regions LZ4: QK 9,176 B,
  PV 10,787 B), `src/tae/tae_bmm24_internal.h`.
* `tests/test_tae_bmm24.c` — board probe (raw int8 + f32 3-term + timing).

Reproduce:

```
python3 kernels/tae/emit/build_bmm_model.py --write --emit-c
python3 kernels/tae/emit/bmm_tiling.py --shape qk --mode gqa24 --out-dir /tmp/bmm/qk_gqa24
python3 kernels/tae/emit/bmm_tiling.py --shape qk --mode base  --out-dir /tmp/bmm/qk_base
# on board (under ~/bpu_lock.sh): compile tests/test_tae_bmm24.c and run
```

## 5. Interface for tae (integration)

`src/tae/tae_bmm24_internal.h`:

```c
typedef struct {
    int B;       /* 24: B slots (8 KV heads x 3 terms); A/C keep 48 slots */
    int M, K, N;
    const s600_kernel_t *kernel;
    const uint8_t (*ac_map)[2]; /* new A/C slot n -> (Q head h, term t) */
} s600_tae_bmm24_shape_t;

extern const s600_tae_bmm24_shape_t s600__tae_bmm24_shapes[]; /* [0]=QK, [1]=PV */
extern const int s600__tae_bmm24_nshapes;
extern const uint8_t s600__tae_bmm24_qk_map[48][2];
extern const uint8_t s600__tae_bmm24_pv_map[48][2];
extern const uint8_t s600__tae_bmm24_bmap[24][2];
void s600__tae_bmm24_init_static(void); /* idempotent; constructor calls it */
```

Kernel names: `tae_bmm24_m16_k128_n64`, `tae_bmm24_m16_k64_n128`.
Buffer sizes in `s600_kernel_t`: B = `24*K*N`, A = `48*M*K`,
C = `48*M*N*4`; patches are the same 26 entries as the 48-slot kernels
(blob B size at `0x138` already updated).

Host packing for 8 KV heads (`g = h/2`):

1. Quantize A per Q head/row -> terms t=0 Ahi, t=1 Ahi, t=2 Alo, scale `sa`
   (16xM, unchanged).  Logical slot `(h,t)` goes to new slot
   `inv_map[h][t]` where `inv_map` inverts `ac_map` (PV: `3h+t`; QK: see
   `s600__tae_bmm24_qk_map`).
2. Quantize B per KV head `g`/column -> terms t=0 Bhi, t=1 Blo, t=2 Bhi,
   scale `sb` (now 8xN), stored at slot `q = 3g+t`.
3. Combine per Q head h with `g = h/2`: read `o0,o1,o2` from C slots
   `inv_map[h][0..2]` and compute
   `C = sa[h]*sb[g]*(65536*o0 + 256*(o1+o2))` as before.

For `nkv=16` keep using the 48-slot kernels and 16xN `sb`.

Static-link note: `tae_bmm.c` strongly references `s600__tae_bmm24_shapes`
(or any symbol in `tae_bmm24_data.o`) so the archive member is pulled in and
its constructor runs; `s600__tae_bmm24_init_static()` is also safe to call
from `find_kernel` on first use (idempotent `static int ready`).

## 6. Not done / possible extensions

* Decode `M=1` 24-slot kernels (48-slot `bmm48_m1_*` shapes): the same
  model applies (setup `CMD`/`F0` rule), but decode uses the GQA row-packing
  path (two Q heads in row0/row1 sharing one KV slot), so its layout already
  saves B writes differently; not needed for the prefill bottleneck.
* `nkv != 8` (e.g., 4 KV heads) would need a different B compaction; the
  model's `bslot = 3*(h//n_rep)+t` generalizes, but the `ac_map` pairing
  constraint (chunk = 2 adjacent B slots) should be re-derived.
* The device time is the same as 48-slot (~0.16ms/launch); further win would
  require fewer launches / larger N tile, orthogonal to this change.
