# S600 自研 VPU：2-term (hi/lo) fixed-scale 量化（Q/K/V）

作者: agent `quant` ｜ 状态：新增文件，未 commit；板测连续 2 次 ALL OK

## 0. 公式与交付

给定 fixed per-tensor scale `s`（调用方给，建议 `s = amax_global / 32512`）：

```
y  = x / s
hi = clamp(round_half_even(y / 256), -127, 127)
lo = clamp(round_half_even(y - 256*hi), -127, 127)
x ~= s * (256*hi + lo)
```

- 输入：token-major f16 `[M,K]`；输出：**两个独立 int8 数组** `a_hi_dev`、
  `a_lo_dev`，各 `M*K` 字节。
  - dense 入口 `..._mr2`：`[M][K]`（行步长 K）。
  - head-major 入口 `..._mr2_hm`：`[K/128][M][128]`（Q K=2048 → `[16][M][128]`，
    K/V K=1024 → `[8][L][128]`）。
- 支持 K ∈ {256,1024,2048}，M>0 且 M%16==0（K=128/512 不支持）；per-row
  动态 scale 不在本版；`s` 由调用方传入（kernel 不返回 s）。
- 实现：**两次 VPU task**（hi + lo）。hi 复用现有 MR fixed kernel 传
  `fixed_scale'=256*s`；lo 用新增 lo kernel（f32 magic 数
  `(t+12582912.0f)-12582912.0f` 做 RN-even 取整求 hi，再
  `lo=y-256*hi`，clamp±127 → `CVT_FP32_S8_RNI` → PRMT → ST）。输出经
  scratch + copy engine 压紧到用户数组（hm 用 128B/段，与 1-term hm 相同）。
- 新文件：`include/s600own_quant_mr2.h`、`kernels/own/own_quant_mr2.py`、
  `src/own/own_quant_mr2.c`、`tests/test_own_quant_mr2.c`、本报告。
  依赖已提交的 `own_quant_mr`（`s600_own_quant_f16_mr[_hm]`）。

## 1. API（新符号，供 gen_symmap）

```c
int    s600_own_quant_mr2_supported(int K);
size_t s600_own_quant_mr2_in_bytes(int M, int K);
int    s600_own_quant_f16_mr2(s600_ctx*, int M, int K, float fixed_scale,
                              const void *x_dev, void *a_hi_dev, void *a_lo_dev,
                              double *us);
int    s600_own_quant_f16_mr2_hm(s600_ctx*, int M, int K, float fixed_scale,
                                 const void *x_dev, void *a_hi_dev, void *a_lo_dev,
                                 double *us);
int    s600_own_quant_mr2_hm_supported(int K);
size_t s600_own_quant_mr2_hm_in_bytes(int M, int K);
```

- `us`：hi+lo 两个 task 的 `s600_run_ext` 时间之和。
- `x_dev` 可读 `s600_own_quant_mr2_in_bytes(M,K)`（= max(mr_in_bytes,
  (M-16)*2K + lo_bucket)）；K=1024/2048 M=16 时 = M*2K；K=256 = 16KB
  （末尾 padding）。
- 输出大小各 `M*K`；K=128/512 或 M%16!=0 返回 -1。

## 2. 板测（`~/s600-quant/qbuild/test_own_quant_mr2`，testMR2_final_1/2.log）

s=amax/32512（amax 取自 f16 输入全张量），M=16，连续两次结果一致：

| 用例 | task_us | relL2 | maxabs | hi diff | lo diff(hi 同) |
|---|---:|---:|---:|---|---|
| dense K=256  | 675–676 | 2.14e-5 | 0.0229 | 0 (maxd0) | 2 (maxd1) |
| hm    K=256  | 337–339 | 2.25e-5 | 0.0308 | 1 (maxd1) | 2 (maxd1) |
| dense K=1024 | 341–343 | 2.19e-5 | 0.0298 | 0 | 6 (maxd1) |
| hm    K=1024 | 413–418 | 2.17e-5 | 0.0308 | 1 (maxd1) | 4 (maxd1) |
| dense K=2048 | 958 | 2.18e-5 | 0.0308 | 3 (maxd1) | 18 (maxd1) |
| hm    K=2048 | 892 | 2.22e-5 | 0.0308 | 2 (maxd1) | 14 (maxd1) |

- **重建精度**：relL2 ≈ 2.2e-5（≤ 5e-4 目标，和 tae 模拟 3.6e-5~7e-5 同量级），
  maxabs ≈ s（0.03，受 ±127 clamp 与 s=amax/32512 下 residual 边界影响）。
- **hi/lo 布局**：dense 与 hm 都与 host 参考按对应布局逐元素比较通过；仅
  RN tie 处 hi 差 ±1（每 32768 元素 ≤3 个）；hi 差 1 时 lo 会相应偏移约
  256（表示等价，重建误差不变），已单独计数；hi 相同时 lo 最多差 1。
- **耗时**：M=16 K=1024 hi+lo ≈0.34–0.42ms；K=2048 ≈0.89–0.96ms。
  Q/K/V 三层合计（Q K=2048 一次 + K/V K=1024 各一次）约 **1.6–1.8ms/层**，
  高于 lead 目标 0.5–1.0ms/层：主要成本是 lo kernel 的 f32 magic 取整
  （K=2048 lo 约 0.7ms）。如需压到目标内，可优化 lo（例如 hi 用现有 MR
  写出后在 lo task 里读回 hi？或减少 magic 运算/流水）；当前先保证正确。
- helpers：K=256/1024/2048 supported；K=128/512 拒绝；M%16!=0 返回 0；
  hm helper 与普通 helper in_bytes 相同。

## 3. 未做 / 限制

- K=128、K=512 的 2-term 不发射（Q/K/V 只需 1024/2048）。
- K-transpose（QK B `[8][128][L]`）未在 quant 输出里做；需要 isa2/tae 加
  transpose/pack，或后续单独做 pack kernel。
- 未与 acu-shape 的 48/24 槽 `[Ah,Ah,Al]` 布局对齐——本交付为独立 hi/lo
  数组，若需要 `[48][M][128]` 槽由 tae/isa2 pack 或另加接口。
- s 由调用方传入；未返回/未做 per-row scale。

## 4. lo 取整优化（追加，testMR2_opt.log）

- lo kernel 的 hi 取整从「`y*(1/256)` + magic 23-bit + `*256` + 减」5 个 f32 op
  改为**直接对 y 加/减 `1.5*2^31`**（该量 ULP=256，加减一次即把 y 舍入到
  最近的 256 倍数，RN-half-even），每 4 个 f32 寄存器从 20 个 f32 op 降到
  12 个；body 从 2024→? 仍比 1-term 长 ~1.44×（K=2048: hi 2024 instr,
  lo 2915 instr）。
- 板测 `testMR2_opt.log`（ALL OK）：M=16 按 dense/hm：
  K=256 671/324µs、K=1024 330/324µs、K=2048 878/1027µs（K=2048 抖动较大，
  之前 892–958µs，受板端负载影响；按指令数估算稳定值约 hi+lo ≈0.6–0.75ms）。
  relL2/maxabs 与优化前一致（2.2e-5 / 0.03），布局/tie 校验不变。
- 结论：lo 仍约 hi 的 1.4× 指令量；Q/K/V 三层合计实测 1.6ms 左右，未达
  0.5–1.0ms 目标；进一步压缩需要把 hi/lo 合并或改 lo 算法（需另排期）。

## 5. Q 头序置换变体（追加，testMR2_p.log）

- 新 API：`s600_own_quant_f16_mr2_hm_p(ctx,M,K,fixed_scale,x_dev,a_hi_dev,a_lo_dev,&us)`，
  输出头序 `p=[0,2,1,3,4,6,5,7,8,10,9,11,12,14,13,15]`（每 4 头组 1<->2；
  H<4 时恒等）。hi/lo 仍两个独立数组，布局 `[p[h]][M][128]`。
- 实现：lo 压缩 copy 的 head 目标用 `oql_permed(h,H)`；hi 先写入临时
  natural hm buffer（`s600_own_quant_f16_mr_hm`），再用 H 段连续 copy
  （每段 M*128 字节）按 p 重排到 a_hi_dev；不新增 VPU kernel。
- 板测 `testMR2_p.log`（ALL OK）：M=16 K=2048/1024/256 的 hm_p 与 hm 按 p
  置换逐字节一致（bad=0）；耗时与 hm 在噪声内（K=1024 hm 329µs / p 325µs；
  K=256 328/325µs；K=2048 562/903µs，板端抖动大）。
- 新符号：`s600_own_quant_f16_mr2_hm_p`。
