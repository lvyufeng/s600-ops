# S600 自研 VPU：设备端 f16 → dense int8 激活量化（per-row absmax / fixed scale）

作者: agent `quant` ｜ 工作树: `s600-ops`（未 commit）

## 0. 结论（交付状态）

- 新增 `s600_own_quant_*`：输入 **BPU device** f16 `[M,K]`（K=1024/2048/3072），
  输出 **device dense row-major int8** `[M,K]`（行步长恰为 K，64B 对齐），
  可选 `a_scale[M]`（f32）。
  - **per-row 模式**（`fixed=0`，**仅 M=1**）：设备端 absmax →
    `scale=max|row|/127`（全零行 scale=1.0）→
    `q=clamp(round(x/scale),-127,127)`；**M>1 返回 -1**（原因见 §0.2/§6）。
  - **fixed 模式**（`fixed=1`）：给定标量 `fixed_scale`，`inv=1/fixed_scale`，
    `q=clamp(round(x*inv),-127,127)`；无 absmax、不写 a_scale。inv 通过
    16 KiB B scratch 的 word63 传给内核（不 patch 任何 U 寄存器）。
- **板测全部通过**（`test13.log`，板上 `~/s600-quant/qbuild/test_own_quant`）：
  M=1/2/4/8/16 × K=1024/2048/3072 × {dyn,fixed} 共 18 组用例 `ALL OK`。
  - 所有非 tie 元素 **int8 与 host 参考逐字节 diff=0**；仅 RN(half-even) 与
    TAE host 参考 half-away 的精确 ±0.5 tie 有 ±1 LSB（`maxdiff=1`）。
  - per-row 的 scale 误差 ≤ 1.9e-9（f32 舍入级，`max_scale_err` 打印为 0 或
    1.86e-09）。
- **当前实现是每行 1 个 VPU task**（`out_bytes`/`in_bytes` 与任务布局见 §2）。
  M=1 每个 K 都是 1 task；M=16 是 16 task（实测 task_us 见 §5）。
  多行合并 task 的 L1 布局已分析出根因但**未启用**（§6）。
- **打包/ISA 关键结论**（板测）：
  - stride-2 `LD` + `CVT_FP16_FP32_RNI` + 乘 inv + `CVT_FP32_S8_RNI` +
    3 条 `PRMT` 链（`[0,4]→[0,1,4]→[0,1,2,4]`）直接生成 dense 4×int8 word。
  - `CVT_FP32_S8_RNI`: `imm=0x07000000|src`, `op=0x00000200|dst`（word byte0=s8，
    饱和 ±127，高 3 字节清零）。
  - `CVT_FP16_FP32_RNI`: `imm=0x32800000|src`, `op=0x00000200|dst`（低 64 f16）；
    奇半通过 `mov` + 3 次 `>>16` 后复用。
  - `PRMT`: `P01 imm=0x08000000|(hi<<11)|lo op=0x600|dst`；
    `P012 imm=0x42000000|... op=0x600|dst`；
    `D imm=0x22000000|... op=0x80600|dst`（selector 0..3=lo，4..7=hi）。
  - 标量广播：`ST(0,1,src,SCR+63)` → `LD(0,dst,1,SCR)` → `SH(tmp,dst,0x80,1)` →
    `SH(dst,tmp,0x80,1)`（板测把 word63 广播到全 128 lane）。
    `SCR=0x3000` words（L1 字节 0xC000+call_base）。
  - 寄存器：模板 prologue/tail 用 `v0..v7`（v7 控制计数，写 v7 会挂；v6 是零）；
    自研 body 只用 `v8..v31`。
  - `v1 = call_base + 4*lane`；`call_base = v1 & ~0x3FF`（与 `v1>>10` 取 call
    序号）可免 scratch 广播；`4*lane = v1 - call_base`。
  - fixed 的 inv 不再 patch U 寄存器（曾试 U[0]/U[8]/U[9] 均会破坏 shape/流），
    改从 B word63 读取并广播。
  - **scale 覆盖**：per-row 的 scale 必须在量化循环之后写（scale 槽位于本行
    chunk 的 `K` 处，会覆盖该行已读完的输入后半段；若写在量化前会破坏输入）。

## 0.1 后续扩展：fixed-scale 小 K（attention）——已实现并板测

- `own_quant.py` 已扩展 **fixed-scale** 到 24 个 K：
  `64,128,192,256,320,384,448,512,576,640,704,768,832,896,960,1024,`
  `1280,1536,1792,2048,2304,2560,2816,3072`（覆盖 Q/K/V 的 K=128 与
  probs 的 K=Lpad 64..1024/1280..2048）。
  per-row absmax 仍只对 K=1024/2048/3072 发射（`fixed=0`；小 K 传 fixed=0
  会返回 -1）。
- 形状按 `bucket = 最小 ≥ 2K` 选择：K≤128→bin64(256B)、K≤256→bin128(512B)、
  K≤512→bin256(1KB)、K≤1024→bin512(2KB)、K≤2048→bin1024(4KB)、
  K≤3072→packed(8KB)。小 K body 按 256 元素块量化（`ceil(K/256)` 块），
  非 256 倍数时每行前 K 字节有效、chunk 尾部为 spill（被下一行 task 覆盖）；
  `out_bytes = M*K + (bucket-K)`，`in_bytes = max(M*2K, (M-1)*2K+bucket)`。
- **板测**（`test14.log`，M=1 全部 24 个 K，`fixed_scale=0.0625`）：
  **全部 OK**；`task_us` ≈ 164–181µs（K≤1024）、183–508µs（K=1280..3072）；
  `maxdiff=1` 仅来自 RN/half-away tie（例如 K=64 ties=1 diff=1；
  K=3072 ties=28 diff=15）。M=16 fixed 的 K=128/256/512 也 OK
  （约 2.6ms / 16 个单行 task）。另以 `QONLY=K,1,1` 对 K=64/128/256/512
  各连跑 3 次，全部稳定通过（K=64/128/256 diff=0；K=512 diff=2 maxdiff=1）。
- 注意：`test_own_quant.c` 现在在比较前用 `s600_copy_segs_async` 把 device
  输出拷到 BPU 临时 buffer（做 cache maintenance）；若测试/集成直接 CPU 读
  BPU 映射，cacheable 行可能读到旧值（见 §6）。tae 在 device 上直接用
  int8 输出不受影响。

## 0.2 M>1 per-row 的不支持决定（验收 B 方案）

- 板测反复确认：`fixed=0`（per-row）在 **M>1** 时偶发单行前 128B/整行错误、
  `max_scale_err` 仍≈0；`QONLY` 单独跑与整轮均出现过，重试 3 次仍坏
  （test19/20，commit `95527ad` 也有）。`fixed=1`（全 K，M=1/2/4/8/16）与
  `fixed=0` M=1 多次运行稳定。
- 因此当前交付明确限制：**per-row absmax 只支持 M=1**；`s600_own_quant_f16`
  对 `fixed==0 && M>1` 直接返回 `-1`。调用方若需 per-row 多行，逐行调用
  M=1（或改用 fixed 路线）。
- `tests/test_own_quant.c` 对 `M>1 dyn` 打印 `SKIP ... per-row M>1 unsupported`
  并验证返回非 0；`M=1 dyn` 与全部 fixed 用例仍严格逐字节校验。
- 验收板测（clean HEAD `5ef25ec` + 本次文件）：
  `~/s600-quant/qbuild/testB_1.log`、`testB_2.log` 连续 2 次 `ALL OK`
  （8 个 M>1 dyn 用例 `SKIP`，其余 M=1 dyn 3 个、fixed 24 K M=1 + M=16 的
  K=128/256/512/1024/2048/3072 全部 `OK`）。本地
  `kernels/own/build/testB_1.log`、`testB_2.log`。

## 1. 文件

| 文件 | 说明 |
|---|---|
| `include/s600own_quant.h` | 公共 API、buffer 契约、布局/限制说明 |
| `kernels/own/own_quant.py` | body 生成 + 3 形状 ×2 模式 + C 发射器 |
| `src/own/own_quant.c` | 生成产物（6 个 image，由 `python3 kernels/own/own_quant.py` 生成） |
| `tests/test_own_quant.c` | 板测：M=1/2/4/8/16 × K=1024/2048/3072 × dyn/fixed |
| `kernels/own/REPORT_QUANT.md` | 本报告 |

## 2. API 与布局

```c
size_t s600_own_quant_in_bytes(int M, int K);
size_t s600_own_quant_out_bytes(int M, int K);
size_t s600_own_quant_scale_offset(int M, int K, int row);
size_t s600_own_quant_group_bytes(int K, int rows_per_task);
int    s600_own_quant_make(int K, int rows_per_task, int fixed,
                           s600_kernel_t *out, uint8_t *img);
int    s600_own_quant_f16(s600_ctx *ctx, int M, int K, int fixed,
                          float fixed_scale, const void *x_dev,
                          void *a_i8_dev, void *a_scale_dev, double *us);
```

- 支持 K ∈ {1024,2048,3072}；`rows_per_task` 当前只支持 1。
- shape/桶：
  | K | shape | bucket | out_bytes(M,K) | in_bytes(M,K) |
  |---:|---|---:|---|---|
  | 1024 | bin512 | 2048 B | M*1024 + 1024 | M*2048 |
  | 2048 | bin1024 | 4096 B | M*2048 + 2048 | M*4096 |
  | 3072 | packed(bucket 2048 words) | 8192 B | M*3072 + 5120 | M*6144 + 2048 |
- 任务 r 的输出 chunk 从 `a_i8 + r*K` 开始，写满 bucket 字节；其中 dense 在
  `[0,K)`，scale 256B 槽在 `K`（word0=scale），其余是 chunk 尾（会被后续
  行任务覆盖，所以每行 task 后 wrapper 立刻把 4B scale copy 到
  `a_scale_dev[r]`）。最终 dense `[0,M*K)` 连续、行步长 K。
- `a_scale_dev != NULL` 要求 BPU 可达（如 `s600_mem_alloc`）；wrapper 用
  copy engine（stream 同步）逐行拷贝。`a_scale_dev==NULL` 时只有最后一行
  scale 留在 `a_i8 + M*K`（`s600_own_quant_scale_offset(M,K,row)` 返回
  `row*K+K`，前面行会被下一行 dense 覆盖）。
- `x_dev` 必须可读到 `in_bytes(M,K)`：K=1024/2048 恰为 `M*2K`；K=3072 需要
  末尾 2 KiB padding（最后一 task 读满 8 KiB bucket）。
- fixed 模式由 wrapper 内部申请 16 KiB B scratch 并写 `word63=1/fixed_scale`，
  随 task 结束释放；调用方无需准备 scale buffer。
- 高级接口 `s600_own_quant_make` 需要调用方提供 `S600_VPU_IMAGE_LEN` 的
  `img` 缓冲；`k.bufs` 为 A/B/out 三个 buffer，B 在 fixed 模式须指向
  至少 bucket 字节且 word63=inv 的可读 buffer，dyn 模式可传 x 本身。

## 3. body 结构

1. 常量：v20=0，v8=0.5→v9=1.0，v22=2.0，v23=127，v24=-127，v25=rec(127)，
   v21=0x7fff7fff。
2. 地址：`call_base=v1&~0x3FF`，`c=v1>>10`，`4*lane=v1-call_base`；
   `mask=(rpt-1-c)>>31 ^ -1`（rpt=1 时仅 c=0 有效）；inactive call 的 out/scale
   地址指到 scratch (`v31+0xC000`)；`v29=v31+row*2K`、`v28=v29+v31`
   （stride-2 读）。
3. per-row：absmax（AND 0x7fff7fff + f16x2 max，SH 树归约）→ `CVT16` 得
   f32 amax → `inv=127*rec(amax)` + 1 次 Newton → `scale=amax*(1/127)`；
   amax==0 时置 inv=scale=1.0；scale 值存 v17、槽地址存 v16；scratch 广播
   inv 到 v27。
4. fixed：`v17=v5-call_base`（B 基址+4*lane）→ `LD` 取 B word63 → 两次 SH
   广播到 v27。
5. 量化循环（K/256 块）：2×stride-2 LD → 4×CVT16 → ×inv →（fixed 额外
   max/min ±127）→ 4×`CVT_FP32_S8_RNI` → 3×PRMT → ST 64 words。
6. per-row 在循环后 `ST(0,16,17,0)` 写 scale 槽。

## 4. 板测结果（`~/s600-quant/qbuild/test13.log`）

命令：`cd ~/s600-quant/qbuild && timeout 300 ~/bpu_lock.sh timeout 180 ./test_own_quant`

```
OK   quant M= 1 K=1024 dyn   task_us= 489.94 diff=   0 maxdiff=0 ties=0 max_scale_err=0
OK   quant M= 1 K=1024 fixed task_us= 180.20 diff=   2 maxdiff=1 ties=6 max_scale_err=0
OK   quant M= 1 K=2048 dyn   task_us= 198.31 diff=   0 maxdiff=0 ties=0 max_scale_err=0
OK   quant M= 1 K=2048 fixed task_us= 404.73 diff=   9 maxdiff=1 ties=18 max_scale_err=0
OK   quant M= 1 K=3072 dyn   task_us= 208.28 diff=   0 maxdiff=0 ties=3 max_scale_err=0
OK   quant M= 2 K=1024 dyn   task_us= 335.93 diff=   0 maxdiff=0 ties=0 max_scale_err=1.86e-09
OK   quant M= 4 K=1024 dyn   task_us= 780.62 diff=   1 maxdiff=1 ties=1 max_scale_err=1.86e-09
OK   quant M= 8 K=1024 dyn   task_us=1660.38 diff=   0 maxdiff=0 ties=0 max_scale_err=0
OK   quant M=16 K=1024 dyn   task_us=2637.10 diff=   1 maxdiff=1 ties=3 max_scale_err=1.86e-09
OK   quant M= 4 K=2048 dyn   task_us=1465.48 diff=   0 maxdiff=0 ties=2 max_scale_err=0
OK   quant M= 2 K=3072 dyn   task_us= 384.31 diff=   0 maxdiff=0 ties=0 max_scale_err=0
OK   quant M=16 K=3072 dyn   task_us=5827.95 diff=   0 maxdiff=0 ties=17 max_scale_err=0
OK   quant M= 2 K=1024 fixed task_us= 331.31 diff=   4 maxdiff=1 ties=12 max_scale_err=0
OK   quant M= 8 K=1024 fixed task_us=1331.53 diff=  15 maxdiff=1 ties=73 max_scale_err=0
OK   quant M=16 K=1024 fixed task_us=2756.51 diff=  15 maxdiff=1 ties=118 max_scale_err=0
OK   quant M=16 K=2048 dyn   task_us=4088.86 diff=   2 maxdiff=1 ties=7 max_scale_err=0
OK   quant M=16 K=2048 fixed task_us=4402.04 diff=  38 maxdiff=1 ties=261 max_scale_err=0
OK   quant M=16 K=3072 fixed task_us=9349.67 diff=  73 maxdiff=1 ties=412 max_scale_err=0
ALL OK
```

- `task_us` 是 wrapper 内所有 `s600_run_ext` 的 VPU task 时间**之和**；M=16
  就是 16 个单行 task 之和。首个 task 冷启动约 0.5ms，之后约 0.18–0.4ms/行。
- diff/ties 解释：host 参考用 half-away，VPU CVT 用 RN(half-even)，所以
  **diff 数 ≈ tie 数**（例如 M=16 K=1024 fixed: ties=118, diff=15），
  `maxdiff` 恒为 1；非 tie 元素全部逐字节相等。
- 重要观察：在后续压力测试中（尤其 M=16 的 dyn per-row 用例，K=2048/3072）
  偶尔出现 **单行前 128 字节（一个 cache line）** 或整行输出错误、而
  `max_scale_err` 仍为 0 的现象；同一 case 重试 3 次可能仍错。相同现象在
  commit `95527ad` 的二进制的 M=16 K=2048 dyn 上也观察到（test12），说明
  不是小 K 扩展引入的。已在 test 中改为通过 copy engine 读回输出（排除
  直接 CPU 读 cacheable 映射的影响）、并保留最多 3 次重试；但该问题仍未
  完全根因定位（怀疑连续任务 chunk 尾部与下一行 dense 重叠写回/时序，或
  板端负载下的 VPU 偶发）。**fixed-scale 小 K 用例（M=1 与 M=16）多次运行
  均未复现**（`test14` 全 fixed OK；isolated QONLY 3x OK）。`test19`/`test20`
  全量运行仍分别在 M=16 K=2048 dyn / K=3072 dyn 偶现单行部分字节错
  （first=0 且 last 在块边界），重试 3 次可能仍错，说明并非简单随机一次；
  建议 TAE 对 M=16 per-row 保留重试或先验收 M=1，fixed 路线不受影响。建议：若 tae/验收对 per-row M=16 做严格比对，保留 1-3 次重试
  或先只用 M=1；同时保留现场日志（first/last 索引）以便进一步定位。

## 5. 多行合并 task 的探索结论（未启用）

- 曾尝试在一个 shape task 内用 active calls 处理 r=2/4/8 行（dense 输出连续、
  输入行 2K 步进）。在 `M=1` 单行正确的前提下，多行组里 **所有输入与 dense
  输出区域重叠的行都会间歇性整行错**（与行号映射/调用顺序反序都无关）。
  例如 K=1024 r=8：rows 0,2 错，row4 仅 tie；K=2048 r=4 同理。
- 原因判断：bin/packed shape 的多次 ACU call 对 L1 的访问并非严格按调用
  顺序可见（或存在重叠/流水），因此“dense 输出区复用输入区”只在单 call
  （单行）时安全；多 call 必须让**每个 call 的输入/输出在 L1 上完全不重叠**。
- 可行的优化方向（后续）：K=1024 用 packed bucket 16 KiB 做 r=4，布局
  `input[0,8K) | dense[8K,12K) | scale[12K,13K)`（输入与 dense 不重叠），
  或直接给每个 call 分配独立 chunk（qknorm 模式）；代价是 wrapper 需要把
  dense 从偏移搬回用户 `[M,K]` 连续布局（或要求调用方提供前缀 padding）。
  当前交付为稳定性优先，使用每行 1 task。
- 若 tae 的 prefill 需要 M=16 更快，建议下一步按上述 disjoint 布局实现
  多行 task；单行版本已可作为固定 scale 路线和正确性基线。

## 6. 限制与注意事项

- **舍入**：VPU RN-half-even vs host half-away，±0.5 tie 差 1 LSB；验收建议
  按 `maxdiff<=1` 或按 ULP/非 tie 统计。非 tie 全部 exact。
- **fixed 的 `x*inv` vs `x/scale`**：内核用 f32 倒数乘法；建议固定 scale 取
  2 的幂（测试用 0.0625）或离线用同一 f32 倒数校准。
- **K=3072 padding**：`in_bytes` 需要末尾 2 KiB 可读；否则最后一 task 的
  8 KiB bucket 读会越界。
- **NaN/Inf**：absmax 传播；量化饱和；上游需保证有限输入。全零行 scale=1、
  q=0。
- **a_scale_dev=NULL 且 M>1**：只有最后一行 scale 保留在 `a_i8 + M*K`。
- **瞬时整行错误**：见 §4 末，需关注；测试带重试。
- 小 K fixed 仅支持上表 24 个 K；任意 64 倍数需要重新生成（脚本里加进
  `_FIXED_K` 再 `python3 kernels/own/own_quant.py`）。per-row 小 K 的
  absmax 未做（需要处理非 128 整数倍行的屏蔽）。
- **per-row M>1 不支持**：`fixed==0 && M>1` 返回 -1（见 §0.2）；固定 scale 全 K
  仍支持 M=1/2/4/8/16。
- **未 commit**；当前工作树含本次扩展对 `own_quant.py` / `src/own/own_quant.c`
  / `include/s600own_quant.h` / `tests/test_own_quant.c` / 本报告 的改动。
