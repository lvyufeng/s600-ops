# S600 PV B-block pack helper（V hi/lo → `[nblk][2][8][64][128]`）

作者: agent `quant` ｜ 新增文件，未 commit；板测 ALL OK

## 0. 布局与 API

输入：`v_hi_dev`、`v_lo_dev`：各 `[8][L][128]` int8（`mr2_hm` 自然头序，行步长
128、head 步长 L*128）。输出：`out_dev`：`[nblk][2][8][64][128]`，
`nblk = ceil(L/64)`（PV 用真实 key 块，不用 QK 的 Lpad/64）；term0=hi、
term1=lo；每个 (block,term,head) 是连续的 `[64][128]`；`B[t][g][k][d] =
Vt[g][block*64+k][d]`（k<L），key>=L 的尾部行补 0。输出大小
`nblk * 2 * 8 * 64 * 128` 字节。

```c
size_t s600_own_pack_v_i8_blocks_bytes(int L);   /* = s600_own_quant_pack_v_pv_bytes */
int    s600_own_pack_v_i8_blocks(s600_ctx *ctx, int L,
                                 const void *v_hi_dev, const void *v_lo_dev,
                                 void *out_dev, double *us);
/* tae 别名（同一实现） */
size_t s600_own_quant_pack_v_pv_bytes(int L);
int    s600_own_quant_pack_v_pv(s600_ctx *ctx, int L,
                                const void *v_hi_dev, const void *v_lo_dev,
                                void *out_dev, double *us);
```

- copy-only：一个 copy job 提交全部 segment（每 (blk,term,head) 一段有效行
  `rows*128`；若末块 rows<64 再加一段零缓冲 `(64-rows)*128`）；零缓冲只在
  L%64!=0 时分配并 memset 0；`us` 为 copy+sync 墙钟耗时（含分配/建 stream）。
- 新符号（gen_symmap）：`s600_own_pack_v_i8_blocks`、
  `s600_own_pack_v_i8_blocks_bytes`、`s600_own_quant_pack_v_pv`、
  `s600_own_quant_pack_v_pv_bytes`。
- 文件：`include/s600own_pack_v_pv.h`、`src/own/own_pack_v_pv.c`、
  `tests/test_own_pack_v_pv.c`、本报告。

## 1. 板测（`~/s600-quant/qbuild/test_own_pack_v_pv`，testPV2.log）

逐字节校验全部元素（含尾部补 0）：

| L | nblk | out_bytes | task_us（首次） | warm_us（第2次） | bad / tail_nonzero |
|---:|---:|---:|---:|---:|---|
| 16 | 1 | 131072 | 105.43 | 98.38 | 0 / 0 |
| 64 | 1 | 131072 | 88.78 | 80.70 | 0 / 0 |
| 70 | 2 | 262144 | 191.20 | 189.60 | 0 / 0 |
| 128 | 2 | 262144 | 178.33 | 178.18 | 0 / 0 |
| 256 | 4 | 524288 | 364.73 | 360.78 | 0 / 0 |

- 布局/数值全部通过（`ALL OK`）。
- 耗时：L=16 约 98–105µs（lead 目标 <50µs，**未达标**）；主要受 128KB
  copy 带宽（有效 32KB + 零填充 96KB）与 copy job/sync 开销限制；L=128
  约 178µs，L=256 约 361µs。若要 <50µs，需要改布局（如不写满 64 行零/
  由 bmm kernel 忽略尾部）或 VPU 侧清零/拷贝，当前 copy-only helper 为
  实测值。
