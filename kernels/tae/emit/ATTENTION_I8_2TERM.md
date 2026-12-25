# Attention device-int8 2-term (hi/lo) interface convention

Status: agreed 2026-xx (lead/acu-shape/quant/isa2/tae).  All A/B/C are BPU
device buffers; no host data copies.  Kernel slot layout reuses the existing
**bmm24** kernels (48 A/C slots, 24 B slots, 3 product terms per head):

  product(h) = 65536*o0 + 256*(o1 + o2)
  o0 = Ahi*Bhi, o1 = Ahi*Blo, o2 = Alo*Bhi   (Alo*Blo dropped)

## Quantization (2-term, fixed per-tensor scale for Q/K/V)

For a tensor X with fixed scale `s = amax / 32512` (s supplied by caller /
calibration; 2-term MR computes hi/lo):
  hi = round_half_even(X / (256*s))            (int8, [-127,127])
  lo = round_half_even(X / s - 256*hi)         (int8)
  X ~= (256*hi + lo) * s

Q/K/V are produced by `s600_own_quant_f16_mr*` 2-term variant (quant agent)
in **head-major** layout (H=16 Q, KV=8):

  Q:  [16 heads][M tokens][128]  per term (hi, lo)
  K:  [8 KV heads][L keys][128]  per term
  V:  [8 KV heads][L keys][128]  per term

## QK (bmm24 QK kernel: A=48x16x128, B=24x128x64, C=48x16x64 per 64-key block)

A/C slot order is the kernel's `qk_map` (`s600__tae_bmm24_qk_map[48][2]`):
new slot n corresponds to logical (h,t), i.e. new_slot(h,t) = inv_map[h][t],
where t=0,1,2 select the product terms:
  slot(h,0) = Ahi (Q hi)   paired with Bhi
  slot(h,1) = Ahi (Q hi)   paired with Blo
  slot(h,2) = Alo (Q lo)   paired with Bhi
B slots (24) are in natural KV order: q = 3*g + t,
  t=0: Khi, t=1: Klo, t=2: Khi  (per KV head g = h/2)
B is the **transposed** key matrix for each 64-key block: B[q][k][n] =
K(key n0+n, head g, dim k) term t.  A K^T pack/transpose is required
([8][128][L] per term; L16 = 8*128*16 = 16KB per term).
C raw f32 `[48][M][64]` is in the same qk_map slot order.

Combine (VPU / own, not host):
  scores[h,m,n] = (sQ*sK/sqrt(128)) * (65536*C[slot(h,0)] + 256*(C[slot(h,1)] + C[slot(h,2)]))
Note sQ*sK/sqrt(128) is a scalar with fixed per-tensor scales; if per-row
scales are ever used it becomes sQ[m]*sK[n]/sqrt(128).

## PV (bmm24 PV kernel: A=48x16x64, B=24x64x128, C=48x16x128 per 64-key block)

A/C slot order is identity: slot = 3*h + t (16 Q heads).
  t=0: probs hi, t=1: probs hi, t=2: probs lo
B slots: 3*g + t (8 KV heads):
  t=0: Vhi, t=1: Vlo, t=2: Vhi
C raw f32 `[48][M][128]`.

Probs are **2-term per-row** from isa2 softmax (`H*T = 16*M` rows):
  row = h*M + m
  s_row = rowmax / 32512
  phi = round(p / (256*s_row)), plo = round(p/s_row - 256*phi)
  probs_hi[row][n], probs_lo[row][n]  (int8, row stride Lpad; pad columns 0)
  prob_scale[row] = s_row (f32, H*T)
Softmax block-sparse output: element (row, c) at
  row*Lpad*4 + (c/256)*1024 + (c%256) bytes (hi) and +512 bytes (lo),
or packed dense [H*T][Lpad] per term (VPU pack; L16 Lpad=256 -> 2*64KB).
For the bmm24 PV A layout the dense per-term probs are packed into
`[48][M][64]` per 64-key block (hi duplicated into t=0,1; lo in t=2).

Combine (VPU / own):
  out[h,m,d] = sum_chunks sum_t  (prob_scale[row] * sV) *
               (65536*C[3h+0] + 256*(C[3h+1] + C[3h+2]))

## Chunking

* QK: one bmm24 call per 64-key block (N=64); `nchunks = N/64` (Lpad/64).
* PV: one bmm24 call per 64-key block (K=64), C accumulated over chunks
  before the final scale; for L<=64 one chunk (L16/Lpad256 uses only one
  real chunk, probs pad columns are zero).
* Each call: `bufs = {B_device, A_device, C_device}`; runtime `s600_run_ext_ex`
  programs the memspace base from the pointers, so A/B/C stay entirely in
  device memory (host bytes = 0).

## Expected precision (CPU simulation, M=16,H=16,G=8,D=128, causal)

| config | L16 | L32 | L64 | L128 | L256 |
|---|---|---|---|---|---|
| QK2+V2+P1row (probs 1-term/row) | 4.4e-3 | 7.9e-3 | 1.1e-2 | 1.6e-2 | 2.2e-2 |
| **QK2+V2+P2row (all 2-term)** | **3.6e-5** | **4.8e-5** | **5.6e-5** | **6.4e-5** | **7.0e-5** |
| QK1+V2+P2row | 5.3e-3 | 6.5e-3 | 6.2e-3 | 5.6e-3 | 5.1e-3 |

Chosen: all 2-term (48/24 slots, 3 product terms).
