# Device-int8 GQA bmm kernels (1-term and 2-term hi/lo, 48/24 slots)

Status: **board-verified** (L=16, M=16).  A/B/C are device buffers; there is
no host upload of tensor data inside the kernel — the runtime only programs
the 3 memspace base pointers from the device allocations.
Delivered: `kernels/tae/emit/bmm_tiling.py` modes `i8_1term` / `i8_2term`,
`kernels/tae/emit/bmm_i8_model.json`, `src/tae/tae_bmm_i8_data.c`,
`src/tae/tae_bmm_i8_internal.h`, `tests/test_tae_bmm_i8.c`.

## 1. Result table (board, sunrise@192.168.100.167, HEAD 688f15e)

| kernel | raw int8 exact-≠ / |diff|>2 | f32 QK scores relL2 | f32 attention relL2 | device (20 it) |
|---|---|---|---|---|---|
| 2-term QK `tae_bmm_i8_2term_qk_m16_k128_n64` | 1893/49152, maxabs 2, >2: 0 | **2.767e-5** | **2.675e-5** | 0.165 ms |
| 2-term PV `tae_bmm_i8_2term_pv_m16_k64_n128` | 651/98304, maxabs 1, >2: 0 | — | (same chain) | 0.179 ms |
| 1-term QK `tae_bmm_i8_1term_qk_m16_k128_n64` | 656/16384, maxabs 2, >2: 0 | 5.552e-3 | 5.559e-3 | 0.162 ms |
| 1-term PV `tae_bmm_i8_1term_pv_m16_k64_n128` | 206/32768, maxabs 1, >2: 0 | — | (same chain) | 0.177 ms |

Notes:
* Raw int8 exact comparison: C is f32; the TAE accumulator leaves a small
  rounding (max |diff| = 1..2, never >2).  The test accepts |diff| ≤ 2 and
  reports the exact-≠ count; the f32 2-term chain (2.7e-5) confirms the slot
  mapping is right.  1-term attention relL2 5.6e-3 matches the CPU simulation
  order (L=16 ~1e-2); 2-term is 2.7e-5.
* tae's independent run on the same kernels: f32 2-term QK relL2 2.767e-5,
  full chain 2.675e-5, QK 0.165 ms, PV 0.177 ms.  Host 2-term chain ref is
  2.36e-4 per tae; device path is the same order.
* Device time is the same as bmm24 (~0.16–0.18 ms/launch); the gain is that
  A/B are produced directly in device int8 (quant MR2 HM, isa2 probs) with
  no host quantize/upload.

## 2. Layouts (all per 64-key block, M=16; head order p = [0,2,1,3,4,6,5,7,
## 8,10,9,11,12,14,13,15], self-inverse; QK only, PV natural order)

### 2-term QK (3 product terms: o0=Qh·Kh, o1=Qh·Kl, o2=Ql·Kh)
```
A  [2][16][M][128] int8   hi: slots 0..15   lo: slots 16..31   (head p)
B  [nblk][2][8][128][64]  int8  K^T: hi 0..7, lo 8..15, natural KV g
C  [nblk][3][16][M][64]  f32   o0 | o1 | o2  (each head-p ordered)
```
Chunk CMD table (units of 0x20 bytes; chunk 3i / 3i+1 / 3i+2 = HH/HL/LH):
| chunk | A | B | C |
|---|---|---|---|
| 3i (HH) | 0x80·i | 0x200·(i//2) | 0x100·i |
| 3i+1 (HL) | 0x80·i | 0x800+0x200·(i//2) | 0x800+0x100·i |
| 3i+2 (LH) | 0x400+0x80·i | 0x200·(i//2) | 0x1000+0x100·i |
Combine: `scores[h,m,n] = sQ*sK/sqrt(128) * (65536*C[o0(h,m,n)] + 256*(C[o1(h,m,n)] + C[o2(h,m,n)]))`
where `(o0,o1,o2)` for head h are C slots `c_slots[h][0..2]`:
`c_slots[h][t] = t*16 + pos(h)` (`pos` = index in p, `s600__tae_bmm_i8_qk2_cmap`).

### 2-term PV
```
A  [nblk][48][M][64]  int8  logical 3h+t: t0=Phi, t1=Phi, t2=Plo
B  [nblk][2][8][64][128] int8  V: hi 0..7, lo 8..15, natural KV g; rows>=L zero
C  [nblk][48][M][128] f32  logical 3h+t: o0,o1,o2
```
Combine: `out = sum_blocks (prob_scale[row]*sV) * (65536*C[3h] + 256*(C[3h+1]+C[3h+2]))`;
`prob_scale` per row `row=h*M+m`.

### 1-term QK / PV (fallback / comparison)
```
1-term QK: A [16][M][128] int8 (head p); B [nblk][8][128][64] int8 K^T;
           C [nblk][16][M][64] f32 (head p);  c_slots[h][0] = pos(h)
1-term PV: A [nblk][48][M][64] int8 (3h+t all = Phi); B [nblk][8][64][128] int8 V;
           C [nblk][16][M][128] f32 (per head h); c_slots[h][0] = h
```
1-term scales: `sQ,sK,sV = amax/127`; PV `prob_scale[row] = rowmax/127`.

## 3. Buffer sizes and block strides (per 64-key block, M=16)

| kernel | A bytes | B bytes | C bytes | A stride | B stride | C stride |
|---|---:|---:|---:|---:|---:|---:|
| i8_2term_qk | 65,536 | 131,072 | 196,608 | 0 (Q shared) | 131,072 | 196,608 |
| i8_2term_pv | 49,152 | 131,072 | 393,216 | 49,152 | 131,072 | 393,216 |
| i8_1term_qk | 32,768 | 65,536 | 65,536 | 0 | 65,536 | 65,536 |
| i8_1term_pv | 49,152 | 65,536 | 131,072 | 49,152 | 65,536 | 131,072 |

`bufs[]` order in `s600_kernel_t`: `{idx 0 = B, idx 1 = A, idx 2 = C}` (same
as bmm24).  For block `blk`: pass `A + blk*A_block_stride` etc.; for QK the
Q buffer is block independent (stride 0).

## 4. Interface (src/tae/tae_bmm_i8_internal.h)

```c
typedef struct {
    int terms;        /* 1 or 2 */
    int kind;         /* 0 = QK, 1 = PV */
    int M, K, N;      /* 16, 128/64, 64/128 */
    const s600_kernel_t *kernel;
    int A_slots, B_slots, C_slots;
    unsigned A_bytes, B_bytes, C_bytes;
    unsigned A_block_stride, B_block_stride, C_block_stride;
    const int16_t (*c_slots)[3]; /* [head][t] -> C slot (t<terms) */
    const uint8_t *perm;         /* 16-byte head order (QK p; PV identity) */
} s600_tae_bmm_i8_shape_t;

extern const s600_tae_bmm_i8_shape_t s600__tae_bmm_i8_shapes[]; /* [0]2tQK,[1]2tPV,[2]1tQK,[3]1tPV */
extern const int s600__tae_bmm_i8_nshapes;
extern const int16_t s600__tae_bmm_i8_qk2_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_pv2_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_qk1_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_pv1_cmap[16][3];
extern const uint8_t s600__tae_bmm_i8_qk_perm[16];
extern const uint8_t s600__tae_bmm_i8_pv_perm[16];
void s600__tae_bmm_i8_init_static(void); /* idempotent; ctor calls it */
```
Reference `s600__tae_bmm_i8_shapes` from `tae_bmm.c` to pull the archive
member in (constructor then runs).  The generated file is a separate
translation unit (`src/tae/tae_bmm_i8_data.c`, 296,437 B; high region LZ4:
QK2 9,176 / PV2 10,790 / QK1 9,072 / PV1 10,648 B).

## 5. What quant/isa2 must produce

* Q/K/V 2-term head-major, hi and lo contiguous in ONE 2× device allocation
  (A and B each have a single memspace base): Q `[16][M][128]` per term with
  **head order p** (quant option `mr2_hm_p` or a 16-segment copy); K/V
  `[8][L][128]` natural KV order.  If quant only emits separate hi_dev and
  lo_dev, tae allocates a 2× buffer and passes `hi=base, lo=base+N`.
* K^T is **required** (the setup descriptor is a contiguous 1-D copy, no
  row stride/transpose): per 64-key block `[2][8][128][64]` (key pad 0);
  L16 = one block.
* V per 64-key block `[2][8][64][128]` (rows ≥ L zero).
* probs 2-term per 64-key block: `[48][M][64]` (Phi,Phi,Plo per head) from
  isa2 softmax block-sparse (row*Lpad*4 + (c/256)*1024 + (c%256), +512 for lo)
  packed dense; `prob_scale[row]` per row; 1-term: all 3 slots = Phi.

## 6. Reproduce

```
python3 kernels/tae/emit/bmm_tiling.py --emit-i8-c      # data + header + json
python3 kernels/tae/emit/bmm_tiling.py --shape qk --mode i8_2term --out-dir DIR
python3 kernels/tae/emit/bmm_tiling.py --shape pv --mode i8_2term --out-dir DIR
# board: gcc -O2 -I../s600-ops/include -o bmm_i8_probe tests/test_tae_bmm_i8.c \
#        ../s600-ops/libs600ops.a -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread
# ~/bpu_lock.sh timeout 60 ./bmm_i8_probe DIR_QK DIR_PV 5
```
`tests/test_tae_bmm_i8.c` does raw int8 (exact-≠ count + |diff|>2) and f32
end-to-end (QK scores relL2, full QK→softmax→PV attention relL2, 20-iter
timing) for both terms; passing both term dirs runs 2-term and 1-term
comparison.
