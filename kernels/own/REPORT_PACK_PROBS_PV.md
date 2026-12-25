# S600 probs 2-term → PV A 槽布局 pack helper

作者: agent `quant` ｜ 新增文件，未 commit；板测 ALL OK

## 0. 布局与 API

输入 `probs_i8_dev`（isa2 `s600_own_softmax_heads_i8_run` 输出）：行 `r=h*T+token`，
行步长 `4*Lpad`：`+0..Lpad-1`=hi dense int8，`+Lpad`=s_row f32（窗口内重复，
读 word0），`+2*Lpad..3*Lpad-1`=lo dense int8，`+3*Lpad` 未用；pad 列=0。

输出 `pv_a_dev`：`[nblk][48][M][64]`，`M=T`，`nblk=ceil(L/64)`；
`q=3h+t`，`t=0,1` 均为 phi（hi），`t=2` 为 plo（lo）：
`A[b][3h+t][m][k] = (t==2 ? lo : hi)[h*T+m][b*64+k]`；越界列补 0。
输出 `scale_out_dev`：f32 `[H*T]` 紧凑，顺序 `h*T+token`。
输出字节数：`nblk * 48 * T * 64`（L16: 48*16*64 = 49152）。

```c
size_t s600_own_pack_probs_i8_pv_bytes(int T, int L);     /* nblk=1 when L<=64 */
size_t s600_own_pack_probs_i8_pv_l_bytes(int T, int L);
int s600_own_pack_probs_i8_pv(s600_ctx *ctx, int T, int H, int Lpad,
                              const void *probs_i8_dev, void *pv_a_dev,
                              void *scale_out_dev, double *us);
int s600_own_pack_probs_i8_pv_l(s600_ctx *ctx, int T, int H, int Lpad, int L,
                                const void *probs_i8_dev, void *pv_a_dev,
                                void *scale_out_dev, double *us);
```

- `..._pv` 固定按 `nblk=1`（L≤64，即 L16 场景；copy 源列 0..min(64,Lpad)-1，
  isa2 已把 key>=L 的列置 0）；`..._pv_l` 支持任意 L，`nblk=ceil(L/64)`，
  超出 Lpad 的列由零缓冲补 0。
- copy-only：单个 copy job，每 `(b,h,t,m)` 64B 段 + 每行 4B scale 段；
  `us` 为 copy+sync 墙钟耗时。
- 新文件：`include/s600own_pack_probs_pv.h`、`src/own/own_pack_probs_pv.c`、
  `tests/test_own_pack_probs_pv.c`、本报告。
- 新符号（gen_symmap）：`s600_own_pack_probs_i8_pv`、
  `s600_own_pack_probs_i8_pv_l`、`s600_own_pack_probs_i8_pv_bytes`、
  `s600_own_pack_probs_i8_pv_l_bytes`。

## 1. 板测（`~/s600-quant/qbuild/test_own_pack_probs_pv`，testPROBS.log）

| 用例 | nblk | out_bytes | task_us | bad | bad_scale | pad_nonzero |
|---|---:|---:|---:|---:|---:|---:|
| T=16 H=16 Lpad=256 L=16 (`_pv`) | 1 | 49152 | 565.08 | 0 | 0 | 0 |
| L=16 (`_pv_l`) | 1 | 49152 | 580.86 | 0 | 0 | 0 |
| L=70 (`_pv_l`) | 2 | 98304 | 1003.44 | 0 | 0 | 0 |
| L=256 (`_pv_l`) | 4 | 196608 | 1871.87 | 0 | 0 | 0 |

- 布局/数值/scale/尾部零全部通过（`ALL OK`）。
- **耗时未达 L16 <100µs 目标**：565µs。原因：布局 `[48][T][64]` 与源行
  `4*Lpad=1024B` 步长之间无法合并，单 job 有 768 个 64B 段 + 256 个 4B
  scale 段 = 1024 段；copy engine 约 0.5µs/段（CPU fast path 每段
  cache 维护/memcpy 开销），总耗时与段数线性。要 <100µs 需要 VPU pack
  kernel（按 lane 地址 gather 64 字）或改源/目标布局使段更长；当前
  copy-only 版本实测如此。
