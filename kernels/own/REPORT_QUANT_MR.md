# S600 自研 VPU：M=16 单 task fixed-scale 量化（disjoint 多行布局）

作者: agent `quant` ｜ 状态：新增文件（未 commit），板测 3 连 OK

## 0. 结论

- 新增 `s600_own_quant_f16_mr`：**fixed-scale** f16→dense int8，**一个 VPU
  task 处理 16 行**（M=16 时 1 task），K ∈ {128,256,512,1024,2048}；
  M 必须 >0 且为 16 的倍数（M=32 会拆成 2 个 16 行 task）。
- 板测（`~/s600-quant/qbuild/test_own_quant_mr`，连续 3 次 `ALL OK`）：
  | K | task_us (M=16 单 task) | diff/maxdiff |
  |---:|---:|---|
  | 128 | 484–486（进程内首个 task 含冷启动；稳态约 170–180） | 2 / 1 |
  | 256 | 180–187 | 6 / 1 |
  | 512 | 167–168 | 17 / 1 |
  | 1024 | 175–177 | 31 / 1 |
  | 2048 | 308–312 | 47 / 1 |
  数值只差 RN(half-even) vs host half-away 的 ±0.5 tie（maxdiff=1）。
- 相比 per-row 版本 M=16（K=1024 约 2.76ms、K=2048 约 4.67ms）：
  **K=1024 约 16× 加速（175µs），K=2048 约 15× 加速（310µs）**。
- **disjoint 布局关键**：每个 active call c 读 L1 `c*2K` 的 2K 输入槽，并把
  dense K 字节写回**同一 2K 槽的前 K 字节**（block 循环内 write-behind-read，
  256 元素一块；K=128 时写 256B 正好是整槽 2K）；各 call 的槽互不重叠，
  因此多 call 乱序/重叠也不串行。**此前多行失败根因是 dense 输出复用了其它
  行的输入/输出槽**，本布局从根上消除；单行 per-row M>1 偶发整行错也与此
  同类（见 REPORT_QUANT.md §0.2），MR 目前 3 连稳定。

## 1. 文件

| 文件 | 说明 |
|---|---|
| `include/s600own_quant_mr.h` | API、布局、限制 |
| `kernels/own/own_quant_mr.py` | 生成器（5 个 packed kernel + C wrapper） |
| `src/own/own_quant_mr.c` | 生成产物（Makefile wildcard 自动编入 libs600ops.a） |
| `tests/test_own_quant_mr.c` | 板测 M=16 K=128..2048 |
| `kernels/own/REPORT_QUANT_MR.md` | 本报告 |

## 2. 配置（R = rpp*passes = 16 rows/task）

| K | rpp(每16KB pass行数) | passes | bucket(B) | packed words | 说明 |
|---:|---:|---:|---:|---:|---|
| 128 | 16 | 1 | 16384 | 4096 | 16 calls active; 输出槽 c*256 前128B有效 |
| 256 | 16 | 1 | 16384 | 4096 | 16 calls active; 输出槽 c*512 前256B |
| 512 | 16 | 1 | 16384 | 4096 | 16 calls active; 输出槽 c*1024 前512B |
| 1024 | 8 | 2 | 32768 | 8192 | 每 pass 8 active calls |
| 2048 | 4 | 4 | 65536 | 16384 | 每 pass 4 active calls |

- call c (c<rpp) 映射 row=c：行输入 `v29 = v31 + c*2K`，输出 `v26 = v31 + c*2K`；
  `c>=rpp` 的 call 被 mask 到 L1 scratch `0xC000+...`（不写 A 有效区）。
- fixed inv 从 B 基址 word63 读并广播；wrapper 在 bscratch 的**每个 16KB pass
  的 word63** 写 `1/fixed_scale`（bucket 32/64KB 时每 pass B slice 都拿到 inv）。
- 输出 buffer 是内部 `os`（bucket 字节）；task 结束后 wrapper 用一个 copy job
  把 R 行 dense 从 `os + pass*16384 + c*2K`（长度 K）拷到用户
  `a_i8 + (row0+pass*rpp+c)*K`，同步后再跑下一组 16 行。
- 输入 x：每个 task 从 `x + row0*2K` 读满 bucket 字节；K=512/1024/2048 时
  R*2K=bucket 正好；K=128/256 时 bucket>16*2K，末组需尾部 padding，见
  `s600_own_quant_mr_in_bytes(M,K)` = max(M*2K, (M-16)*2K+bucket)。

## 3. API

```c
int    s600_own_quant_mr_supported(int K);
size_t s600_own_quant_mr_in_bytes(int M, int K);
int    s600_own_quant_f16_mr(s600_ctx *ctx, int M, int K, float fixed_scale,
                             const void *x_dev, void *a_i8_dev, double *us);
```

- K 必须 ∈ {128,256,512,1024,2048}；M>0 且 M%16==0；否则返回 -1。
- 仅 fixed scale；不做 per-row absmax / 不写 a_scale。
- a_i8_dev 为用户 dense [M,K]（行步长 K，64B 对齐）；x_dev 可读
  `in_bytes(M,K)`；`us` 累加 task_us。

## 4. 板测（testMR_1..3.log）

`cd ~/s600-quant/qbuild && ~/bpu_lock.sh timeout 60 ./test_own_quant_mr`

```
OK   MR M=16 K=128 task_us= 484.23 diff=   2 maxdiff=1
OK   MR M=16 K=256 task_us= 181.00 diff=   6 maxdiff=1
OK   MR M=16 K=512 task_us= 167.98 diff=  17 maxdiff=1
OK   MR M=16 K=1024 task_us= 175.35 diff=  31 maxdiff=1
OK   MR M=16 K=2048 task_us= 308.08 diff=  47 maxdiff=1
ALL OK
```
第 2/3 次结果一致（ALL OK）；本地副本
`kernels/own/build/testMR_1.log`..`testMR_3.log`。

## 5. 限制与后续

- M 目前按 16 行分组；probs 展平 `[16*M, Lpad]`（如 L=256 行）会是 16 个 task。
  后续可加 R=32/64 变体（bucket 64KB / 多 pass）或让 probs 按 K=Lpad 256/512
  走更大 R，目标进一步减少 task 数；需要时再做。
- 仅 fixed；f32 输入（probs 直接 f32→int8）尚未做，下一步按 tae 需求加
  `s600_own_quant_f32`（LD f32 + CVT32 路径，fixed K=256/512/1024/2048）。
- 未 commit；新文件与现有 `own_quant` 提交 `e0bd5ad` 互不影响。

## 6. R=32/64 probs 变体（追加，板测 testMR_final.log）

- 新增多行分组：wrapper 按 `M % R == 0` 选最大 R：
  - R=16：全部 K（K=128/256/512 1 pass；K=1024 2 pass；K=2048 4 pass）
  - R=32：K=1024（bucket 64 KB，4 passes）→ M=256 8 task
  - R=64：K=512（bucket 64 KB，4 passes）→ M=256 4 task
  - K=256 M=256 仍为 R=16 → 16 task（2 rows/call 的 R=64/128 原型未稳定，未发射）
- 板测（`testMR_final.log`，ALL OK）：
  M=16: K=128 491.56µs、K=256 188.95、K=512 172.83、K=1024 176.40、K=2048 197.98
  M=256: K=256 2636.89µs（16 task，R=16）、K=512 676.08µs（4 task，R=64）、
         K=1024 1357.37µs（8 task，R=32）；maxdiff=1（仅 tie）。
- 未做：f32 输入的 MR 版本（`s600_own_quant_f32`）尚未实现；K=256 R=64/128
  需把 2 行/call 的输入/输出地址再调通，当前未交付。
- 注意：M=256 K=256 的 R=16 16 task 仍约 2.6ms；若 probs 主场景是 Lpad=256，
  下一步应优先调通 K=256 的 2 rows/call 或改用 2 个 16KB pass 对齐布局。

## 7. head-major 输出变体（追加，板测 testMR_hm2.log）

- 新 API：`s600_own_quant_f16_mr_hm(ctx,M,K,fixed_scale,x_dev,a_i8_dev,&us)`，
  输出 `[K/128][M][128]`（Q `[16][M][128]`、K/V `[8][L][128]`）；K=128 与
  dense 相同；输入仍 token-major f16 `[M,K]`；不新增 VPU kernel，只改 wrapper
  的压紧 copy：每 task 段数 = R*(K/128) ≤ 256，源 `os+pass*16384+slot+h*128`，
  目标 `a_i8 + h*M*128 + row*128`，128B/段，单 job 提交并 sync。
- 辅助：`s600_own_quant_mr_hm_supported(K)`、`s600_own_quant_mr_hm_in_bytes(M,K)`
  （与 `mr_in_bytes` 同值）；另有 `s600_own_quant_mr_supported_r(K,R)`。
- probs `[16*M,Lpad]` 的 head-major `[16][M][Lpad]` 与行主序等价，直接用
  原 token-major `s600_own_quant_f16_mr` 即可。
- 板测（`testMR_hm2.log`，ALL OK）：
  - HM M=16：K=128 165.18µs、K=256 163.73、K=512 162.40、K=1024 167.83、
    K=2048 185.30；diff 为 tie（maxdiff=1）；与 dense 转置逐字节一致。
  - HM M=256 K=512（R=64）：654.18µs（dense 677.43µs，256 段 ×128B copy
    未增加耗时，反而在测量噪声内略低）。
  - 结论：per-head-row 128B copy 开销不可见（≤ 测量噪声 ~20µs）；主要成本
    仍是 VPU task（K=2048 ~185µs）。
  - 支持性/辅助函数检查通过（96 不支持，K=128..2048 支持，in_bytes 相同）。
- 新符号（供 gen_symmap）：`s600_own_quant_f16_mr_hm`、
  `s600_own_quant_mr_hm_supported`、`s600_own_quant_mr_hm_in_bytes`、
  `s600_own_quant_mr_supported_r`（R 变体新增）。
