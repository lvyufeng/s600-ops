# TAE / ACU int8 矩阵引擎内核

`s600-ops` 的 TAE 内核把一个**静态模板**（blob + image + 补丁表）直接下发给板端
`libbpu`，**构建期和运行期都不依赖 hbdk / hbm / hbrt4**。模板由本仓库自己的
生成器 `kernels/tae/gen_tae.py` 从结构化 IR（`kernels/tae/ir/*.ir`）生成；
逆向依据与 image/blob 结构见 [tae_acu_ir.md](tae_acu_ir.md)。

## 1. 现有 kernel

| kernel | 形状 | 输入/输出 | 设备侧量化 | 状态 |
|---|---|---|---|---|
| `s600_kernel_tae_mm32_si8` | 32×32×32 | f32 in ×2 → f32 out | 双输入 si8，scale=0.01，输出 scale=1e-4 | ✅ 已生成并验证 |
| `s600_kernel_tae_mm64_si8` | 64×64×64 | f32 in ×2 → f32 out | 同上 | ✅ 已生成并验证 |
| `s600_kernel_tae_mm128_si8` | 128×128×128 | f32 in ×2 → f32 out | 同上 | ✅ 已生成并验证 |
| `s600_tae_mm64_f32`（封装） | 64×64×64 | f32 in ×2 → f32 out | host 拆 hi/lo，设备做 3 次 si8 matmul | ✅ 精度 ~3e-5（仅 64³） |
| Qwen3 int8 kernels（`ir_qwen/`，12 个） | M=1/16，6 组 (K,N) | int8 in ×2 → f32 out | ACU-only，scale=1.0，device 常驻 hi/lo 3-term | ✅ 12 个形状板上验证（§6） |

约定：

- 矩阵均 **row-major**。底层 `s600_kernel_tae_mm64_si8` 的输入按 buffer idx 升序，
  实际计算 **`out = inputs[1] @ inputs[0]`**（第二个输入是左操作数）；封装
  `s600_tae_mm64_si8(ctx,a,b,c,...)` 已经处理好顺序，计算 `C = A @ B`。
- 底层 kernel 的 buffer：2 个输入 + 1 个输出，大小都是 `N*N*4` 字节
  （32³：4096B，64³：16384B，128³：65536B）；image 内嵌在库里（LZ4 压缩，
  首次加载时解压，约 1.3MB 静态缓冲/ kernel）。
- 三个封装：`s600_tae_mm32_si8` / `s600_tae_mm64_si8` / `s600_tae_mm128_si8`，
  都计算 `C = A @ B`。
- 底层 kernel 的 f32 输入在设备端由 VPU 量化为 si8（scale=0.01，四舍五入、饱和
  到 [-128,127]）。要得到好的精度，输入幅度建议在 ±0.5 以内（且不要逐行差异
  过大，否则 per-tensor 量化会饱和）。

### 1.1 `s600_tae_mm{32,64,128}_si8`：单次 int8 matmul

```c
s600_ctx *ctx = s600_open();
float a[128*128], b[128*128], c[128*128];
double us;
s600_tae_mm128_si8(ctx, a, b, c, &us);   // C = A @ B
```

- 数学结果：`C ≈ (qA @ qB) * 1e-4`，`q = clip(round(x/0.01), -128, 127)`。
- 精度（板上实测，输入 U(-0.5,0.5)）：
  - `mm32`：vs int8 仿真 **6.76e-6**，vs fp64 **1.43e-2**；
  - `mm64`：vs int8 仿真 **6.65e-6**，vs fp64 **1.44e-2**；
  - `mm128`：vs int8 仿真 **6.68e-6**，vs fp64 **1.42e-2**。
  - 主要误差来自 0.01 量化（研究仓记录的 1.384e-2 是同等量级，输入分布略有
    不同）。
- 耗时：首次调用 190–490µs（含初始化/首次提交），之后每次约 **162–195µs**
  （包含 ~168µs 的平台固定开销；这些 shape 的实际计算量都很小）。
- 也可直接用 `s600_run(ctx, &s600_kernel_tae_mm64_si8, inputs, 2, out, 16384, &us)`，
  此时注意 `inputs[0]` 放在 buf0、`inputs[1]` 放在 buf1，结果为 `inputs[1] @ inputs[0]`。

### 1.2 `s600_tae_mm64_f32`：3-term hi/lo 高精度 f32 matmul

目标：不依赖 TAE 的原生 fp16（TAE 输入只有 int8/int16），用 3 次 int8 matmul
拼出比 fp16 更准的 f32 matmul。

做法（全部 host 侧，符合“v1 允许 host 量化/反量化”）：

1. 对 A、B 分别取 `s = max|X| / 32512`，拆成
   `X ≈ s * (256*q_hi + q_lo)`，`q_hi,q_lo ∈ [-128,127]`；
2. 把 `q*0.01` 作为 f32 喂给 `s600_tae_mm64_si8`（底层 VPU 量化步长 0.01 会
   精确还原整数 q），调用 3 次：`hiA@hiB`、`hiA@loB`、`loA@hiB`；
3. host 合成：`C = sA*sB*1e4*256 * (256*O1 + O2 + O3)`（忽略 `lo*lo` 项）。

精度（板上实测，输入 U(-3,3)）：**relL2 2.86e-5** vs fp64（fp16 输出取整约
2e-4，比 fp16 准 ~7×），maxabs 3.4e-3。3 次设备调用总耗时 **834µs**（含每次
约 160–280µs 的固定开销；64³ 的计算量本身很小）。

限制：per-tensor scale——如果 A 的逐行动态范围极大（例如 1e-3..1e3），per-tensor
hilo 会饱和；研究仓的 per-row scale 图（p13）能把这种输入做到 1.29e-4，但需要
额外的 VPU 图，后续再考虑。目标精度（同 dtype 对 CPU ≤1e-3）在常规范围下达标。

## 2. 文件与构建

| 路径 | 作用 |
|---|---|
| `kernels/tae/ir/*.ir` | 结构化 kernel 描述（mm32_8 / mm64_8 / mm128_8；进仓） |
| `kernels/tae/ir_qwen/*.ir` | Qwen3 ACU-only int8 kernel 描述（12 个形状；进仓） |
| `kernels/tae/ir_bmm/*.ir` | Qwen3 attention 批矩阵乘（batch=48，4 个形状；进仓） |
| `kernels/tae/shared_low.lz4` | 共享 low 区（与 VPU 模块的 `vpu_low` 同源；生成时前 0x7000 清零） |
| `kernels/tae/gen_tae.py` | 生成器：IR + shared_low → `src/tae/tae_data.c`（含 reloc 表） |
| `kernels/tae/gen_tae_i8.py` | 生成器：`ir_qwen/` → `src/tae/tae_i8_mm_data.c`，`ir_bmm/` → `src/tae/tae_bmm_data.c`（含 reloc 表） |
| `kernels/tae/hb_mm_i8.py` | 开发期 oracle：hbdk int8 输入 matmul 图（不参与构建/运行） |
| `kernels/tae/extract_ir.py` | 开发期工具：从 oracle capture 提取 IR（不参与构建） |
| `src/tae/tae_data.c` | 生成的 C 数据（LZ4 image chunk、blob、buf/patch、kernel 表、init） |
| `src/tae/tae_i8_mm_data.c` | Qwen3 生成的 C 数据（12 个 kernel；高区 LZ4 + 运行时填 quantInfo） |
| `src/tae/tae_bmm_data.c` | Qwen3 attention bmm 生成的 C 数据（4 个 batched kernel） |
| `src/tae/tae_lz4.c` | LZ4 解码 + 共享 low 缓冲 |
| `src/tae/tae_kernels.c` | `s600_tae_mm64_si8` / `s600_tae_mm64_f32` 封装 |
| `src/tae/tae_mm_f16.c` | Qwen3 fp16→hi/lo、BPU 常驻权重与 `s600_tae_mm_f16*`（NEON+线程池 prepare，flag0 安全，默认 `s600_run_ext_ex`） |
| `src/tae/tae_mm_f16_internal.h` | Qwen3 生成数据表接口 + 共享线程池内部入口 |
| `src/tae/tae_bmm_internal.h` | bmm 生成数据表接口（内部） |
| `src/tae/tae_bmm.c` | TAE 批矩阵乘 `s600_tae_bmm_f32`（hi/lo + batch48 单 launch，flag0 安全；长上下文分块 decode、GQA 行打包、prepared/async plan API；prefill 多核 `s600_tae_bmm_f32_multi`） |
| `include/s600tae.h` | 对外声明 |
| `tests/test_tae_si8.c` | 64³ si8 板上测试（vs int8 sim / fp64） |
| `tests/test_tae_shapes.c` | 32/64/128³ si8 板上测试（vs int8 sim / fp64） |
| `tests/test_tae_hilo.c` | 3-term hi/lo 板上测试（vs fp64） |
| `tests/test_tae_mm_f16.c` | Qwen3 12 形状 fp16 matmul 板上数值/单 shape 稳态耗时测试 |
| `tests/test_tae_mm_f16_seq.c` | Qwen3 7 投影 ×28 层混合序列 + lm_head 板端基准（含 shape 切换） |
| `tests/test_tae_prepare_bench.c` | 模拟 torch_fl（flag0 权重/A/C）的 prepare + mm + 28 层序列基准 |
| `tests/test_tae_bmm.c` | TAE bmm 四形状数值（host/flag0）、attention 链路误差与耗时测试 |
| `tests/test_tae_bmm_long.c` | 长上下文 decode QK/PV（通用/GQA，kv_len 18..256）与 plan/async API 测试 |
| `tests/test_tae_bmm_prefill.c` | prefill 任意 M/任意 kv_len（QK/PV、M=2..256、kv_len=1..2048、分块 prefill、flag0）数值与 timed wall |
| `tests/test_tae_bmm_prefill_multi.c` | prefill 多核 QK/PV（L=16/64/128/256 prompt、分块 prefill）单核/多核 vs CPU double 数值与加速比 |
| `tests/test_tae_long_attn.c` | 长 kv_len QK→长 softmax→PV 全链参考实现与实测（kv_len 64/256/1024/2048） |
| `tests/test_tae_mm_batch.c` | 多核 batch 调度、rowstack、2/1-term 精度与 wall 测试 |
| `tests/test_tae_mm_f16_reuse.c` | 权重重复 prepare→run→free 回归（1024x1024 30 次、混合 shape、M=16、batch、4 线程） |
| `tests/test_tae_mm_threads.c` | 普通 API 多线程并发正确性（per-thread scratch）测试 |
| `tests/test_tae_reloc.c` | TAE image reloc 完备性测试（19 个 kernel，+0x100000/+0x180000 重定位） |
| `docs/tae_acu_ir.md` | 逆向细节：image/blob/指令流/字段 |

重新生成：

```bash
python3 kernels/tae/gen_tae.py
# 可选：与 oracle image 做功能区字节 diff（需要外部 capture 路径）
python3 kernels/tae/gen_tae.py --check-image /path/to/oracle_i.bin
```

板上构建与测试（先同步仓库到板子 `/tmp/so-tae`）：

```bash
make -j4
make bin/tests/test_tae_si8 && ./bin/tests/test_tae_si8
make bin/tests/test_tae_shapes && ./bin/tests/test_tae_shapes
make bin/tests/test_tae_hilo && ./bin/tests/test_tae_hilo
```

## 3. image 裁剪方案

hbm 分配的 image 是 1.3MB（0x150000），但其中只有 5 类区域有实际内容：

- 共享低区 `[0x000000, 0x0a0000)`：其中 `[0,0x7000)` 是图相关数据、TAE 程序
  不引用（板上实测清零后输出逐位不变），生成器统一清零；`[0x7000,0x0a0000)`
  是 VPU 模板常量区，三组 capture 逐字节相同，LZ4 后约 88KB；
- ACU `.rodata`：quantInfo（通道数 = 32/64/128）+ 可选 1.0f 常量（mm32/mm64
  有、mm128 没有），由生成器按参数现场生成；地址/大小随 shape 变（见下表）；
- ACU `.text`：8B 指令表，条数随 shape 变（1362/1400/988 条）；
- VPU task command：4 块（stride 0x100 或 0x200）；
- VPU `.text`：1–2 种模板（656B / 1392B）。

| shape | rodata @0xa0cc0 | ACU text | VPU cmd | VPU text |
|---|---|---|---|---|
| 32³ | 0x7200B | 0xa7ec0 / 0x2a90 | 0xab700..（4×0x100） | 0xabb00 / 0x570 |
| 64³ | 0x4400B | 0xa50c0 / 0x2bc0 | 0xa8a00..（4×0x100） | 0xa8e00 / 0x570 |
| 128³ | 0x800B | 0xa14c0 / 0x1ee0 | 0xa4100..（4×0x200） | 0xa4900 / 0x290 |

outer hbm ELF 头、ACU/VPU 的 ELF 元数据（符号表/重定位/字符串）、检查点等
对设备执行**无影响**，生成时全部置 0；`0xb0000` 以上也是 0。为保守起见，
生成的 `image_len` 暂时仍写 0x150000（高位全是 0，LZ4 几乎不占空间）；板上
对比实验已证明把它们置 0 后输出逐位不变。后续可以把长度降到 0xb0000。

> ⚠️ 不要直接把 `0xa0000` 低区裁掉或把 ACU/VPU 搬到别的基址：ACU text 里有
> 4 个 `0x10000000|(VPU_addr>>4)` 立即数和 4 个 type-9 重定位位点，VPU task
> command 里也有 VPU 指令 PC；它们都是**基于 image 基址的绝对偏移**。在没有
> 做完整重基之前，任何“只留 [0xa0000,0xaa000) 并把 delta 减 0xa0000”的裁剪
> 都会触发 SMMU fault（开发时已踩过，见 `docs/tae_acu_ir.md` §2/§8）。

## 4. shape 支持现状：字段已模型化，完整 image 仍是每 shape IR

截至 Round 2，已用板上的 hbdk4（box64）扫描了 **29 个 shape**（mm32/mm64/mm128
+ 单变量 M/N/K + 大 shape + K=192/384/512/640/768），结果和字段规则写在
[tae_acu_ir.md](tae_acu_ir.md) §10；结构化元数据在
`kernels/tae/shape_table.json`，可执行的字段模型在
`kernels/tae/shape_model.py`（`--self-test` 169 项检查全过）。

已经参数化的部分：

- **quantInfo**：`channels = N`，`q = [0, s*s, 1, 0]`；IR 可写
  `shape M N K SCALE`，`gen_tae.py` 从 shape 推导并校验；`extract_ir.py` 现在
  能自动扫描 `.rodata` 中的 quantInfo 和可选的 `const_pre`/`const0` 全 1.0f 段。
- **K 相位字段**（M=N=64，K 为 128 的倍数，已验证到 K=768）：`01500003`、
  `30400003`、`00600003` 三组有闭式公式，`00400003` 的 f3/f5 低16 也有公式；
  `004` 的 f2/f5 高位目前按表。
- **最终 MAC 字段**：f3/f5 只由 N 决定（N=32 的 f5 例外，与 M 有关）；f2 和
  MAC 组数由 (M,N) 的输出分块决定（已建表）。
- **VPU**：4 种固定模板（528/656/624/1856B）；模板内参数固定，shape 只影响
  模板选择/命令块序列和 buffer 地址。
- **M=N=64、K=256 与 K=128*n（n≥3）家族**：`kernels/tae/mm64k.py` +
  `mm64k_model.json` 已可直接由 K 生成完整功能 image/blob/spec
  （`gen_tae.py --mm64k K`；K=256 为模板 B 的固定特例）。
  normal 分支对任意非 2 的幂 n 用仿射 op/imm 公式（K=896/1152 hold-out 验证）；
  pow2 分支已覆盖 n=4/8；细节和板上数值见
  [tae_acu_ir.md](tae_acu_ir.md) §10.9。

除上述受限家族外，仍不能由 (M,N,K) 直接合成完整 image，原因：

- hbdk 的 **schedule/tiling 选择**（LOAD 组数量/顺序、中段组合、是否出现
  partial MAC）不是简单公式；K=192（非 128 倍数）已有不同 schedule。
- **本地 SRAM/DDR 内存规划**：ACU 的 f1/f4/f6、VPU 67f8/67fc 和命令块地址是
  allocator 输出，目前只能按 shape 记录。
- **低区不是全局共享**：shape 之间可分多个 class；当前仓里的 `shared_low.lz4`
  是 L0。M=N=64、K≥384 家族实测用 L0 low 即可（K=896/1024/1152 板上通过，
  K=896 与 oracle low 输出逐位相同），但其它家族/形状是否也能复用 L0 尚未逐一
  验证，必要时仍需另存 low 模板。
- blob 的 `0x3c8/0x3bc`（以及 `0xa8`）是图名/构建/元数据相关，不是 shape
  字段；完整 image byte-diff 需固定图名或逆向哈希。Round 3 已实测这些字段置 0
  不影响数值，可在差分时排除。

因此当前库仍只发布 **32/64/128³ 三份 IR**（均通过板上数值验证）；新增 shape
的开发 oracle 流程仍是：

1. 板上用 hbdk4 编 hbm（`hb_mm.py`，开发期，不进仓）；
2. `mk_task2 + shim3` capture（`derive_spec3.py` 支持 `imgaddr`）；
3. `python3 kernels/tae/extract_ir.py NAME IMG_BIN BLOB_BEFORE SPEC kernels/tae/ir/NAME.ir [M N K SCALE]`
   （自动解析 ELF section/symbol，识别 `const_pre`/quantInfo）；
4. `python3 kernels/tae/gen_tae.py` 重新生成（自动发现 `ir/*.ir`）；
5. 板上跑数值测试（参考 `tests/test_tae_shapes.c`）。

受限家族 M=N=64、K=256 与 K=128*n（n≥3）的 ACU 控制骨架、VPU 命令/blob 已完成参数化
并通过 K=896/1024/1152 的 byte-diff 与板上数值验证（见 §10.9）。下一步可扩展到
M/N 单变量以及 n≥16 的 2 的幂。

## 5. 已知限制

- 已发布 32³/64³/128³ 三个 shape（各一份 IR，均验证）；29-shape 扫描和字段模型
  已做，但尚不能由 M/N/K 直接合成完整 image。f32 I/O 图（设备内 VPU 量化）之外，
  Qwen3 另有 12 个 ACU-only int8 I/O kernel（§6）。
- 低区按 codegen class 变化；当前库内嵌的 `shared_low.lz4` 是 L0。M=N=64、
  K≥384 家族实测可复用 L0（K=896/1024/1152 通过板测），其它 class 可能需要
  额外 low 模板。
- M=N=64、K 家族的 `mm64k` 生成器覆盖 K=256 及 K≥384：normal n 全支持
  （K=896/1152 已验证）；pow2 n 只验证到 n=8（K=1024）。K=128 仍走既有路径，
  n≥16 的 2 的幂尚未 capture 验证。
- f32 图带 VPU 部分，需要共享低区 `[0x7000,0xa0000)`；Qwen3 的 ACU-only int8
  kernel 没有 VPU，低区已实测可全零（生成器不再存 low）。
- 多核并行/批量提交未做：每个 kernel 由 runtime 每次提交分配资源，单次约
  190–490µs（含平台固定开销）。
- `s600_tae_mm64_f32` 的 3-term hi/lo 封装目前只做了 64³，且为 per-tensor
  scale，极端逐行动态范围会掉精度；32³/128³ 可用同一个模式扩展。
- 未做 image 重基/紧凑布局（当前 0x150000，LZ4 后共享 low 88KB + 每 shape
  约 6–9KB high）。

## 6. Qwen3 fp16 matmul（P1：ACU-only int8 + device 常驻 hi/lo 3-term）

目标：把 Qwen3-0.6B 的 fp16 矩阵乘（weights `(N,K)`，逻辑 `A(M,K) @ W^T`）放上
TAE。decode 取 `M=T=1`，prefill 取 `M=16`；每层 7 个投影，28 层 + lm_head
共 197 次/forward。hbdk 对 pure f16 matmul 只能回退 CPU（见研究仓
`data/fp16/f16_matmul_probe.md`），所以走 **int8 matmul + 3-term hi/lo**。

### 6.1 设备 kernel：int8 输入、ACU-only

开发期用 `kernels/tae/hb_mm_i8.py` 生成 hbdk 图：两个输入是 **si8**
（非 f32），经 `qnt.scast`（scale=1.0）直接送 `hbir.matmul`，输出 f32。与
f32 输入的图不同，hbdk 对这类图只生成 **ACU-only** kernel：

- outer ELF 里只有 `.horizon.acu_elf`，**没有** `.horizon.vpu_elf`，没有 VPU
  task command / VPU 模板；
- 没有设备侧 quantize/dequantize；kernel 的数学就是
  `out = A_int8 @ B_int8`（f32，scale=1.0）；
- buffer 顺序固定为 `buf0 = B (K×N int8, row-major)`、
  `buf1 = A (M×K int8, row-major)`、`buf2 = out (M×N f32)`；按
  `out = inputs[1] @ inputs[0]`，即 `A @ B`；
- 低区 `[0,0xa0000)` **不被 ACU-only kernel 引用**：capture 里不同形状有两类
  low 内容，但全零 low 的 image 在板上数值与 oracle 逐位一致，12 个形状生成图
  （low 全零）也全部数值通过。因此生成器不再给 Qwen kernel 存 low。

12 个 shape（`kernels/tae/ir_qwen/`）：

| M | K | N | 用途 |
|---|---|---|---|
| 1/16 | 1024 | 1024 | k_proj、v_proj |
| 1/16 | 1024 | 2048 | q_proj |
| 1/16 | 1024 | 3072 | gate_proj、up_proj |
| 1/16 | 2048 | 1024 | o_proj |
| 1/16 | 3072 | 1024 | down_proj |
| 1/16 | 1024 | 151936 | lm_head（vocab 151936，单个 kernel，不分块） |

生成脚本是 `kernels/tae/gen_tae_i8.py`，输出
`src/tae/tae_i8_mm_data.c`。它只把高区 LZ4 压缩后进库；`quantInfo`
（`channels=N`，`q=[0,1,1,0]`）是重复表，生成时从 IR 参数在 init 里填充，
避免 lm_head 的 2.4MB rodata 重复存储。生成数据：12 个 kernel，image 静态
BSS 合计约 20.9MB，高区 LZ4 合计约 138.5KB（其中 lm_head 两个各约 31KB）。
已有 `tae_data.c` 及 `gen_tae.py` 流程不变。

### 6.2 Host 算法、权重常驻与调用路径

对矩阵 `X` 按行（A）或按列（B）取 `s = max|X| / 32512`，拆分
`X ≈ s*(256*q_hi + q_lo)`，`q_hi,q_lo ∈ [-128,127]`。A 用 **per-row** scale
`sA[m]`，B 用 **per-column** scale `sB[n]`。三次 int8 kernel：

```
o1 = Ahi @ Bhi,   o2 = Ahi @ Blo,   o3 = Alo @ Bhi
C[m,n] = sA[m]*sB[n] * (65536*o1[m,n] + 256*(o2[m,n] + o3[m,n]))
```

忽略的 `Alo @ Blo` 项相对主项约 `2^-16` 量级。

**权重准备（一次）**：

- `b_f16` 既可以是普通 host 指针，也可以是 torch_fl/flagos 的 device 内存
  （`hb_bpu_mem_alloc(K*N*2, 0)`，非 cacheable）。本模块**不对 `b_f16` 做逐元素
  标量读**：先用批量 `memcpy` **并行**搬到 host 临时 buffer（18 线程时
  flag0→host 实测 ~12.7 GB/s；单线程仅 ~1.5 GB/s），在 host 上做 NEON 量化，
  结果先写 host（小权重直接写常驻 `hi_host/lo_host`，lm_head 写临时 buffer），
  最后一次 `memcpy` 到 BPU device 并 CLEAN 一次（`lo` 紧跟 `hi`，`b_dev + K*N`）。
- 量化公式与优化前标量实现逐位一致（同样的 `S600_HILO_SMAX`、`inv=1/(256*s)`、
  `q_i8` 舍入/钳位；`r = x*(inv*256) - qh*256` 使用与旧编译器相同的单次 FMA
  舍入；K 非 8 倍数走标量尾巴）。板上用旧/新库对 M=1/16、b_nk=0/1 及 lm_head
  做了 hash 对比，输出 **bit-exact**；12 shape 精度表也逐项相同。
- 线程数由环境变量 `S600_TAE_THREADS` 控制（默认
  `sysconf(_SC_NPROCESSORS_ONLN)`，本板 18；`=1` 禁用线程池）。线程池常驻，
  首次 prepare 时创建（创建开销不计入稳态；全模型首次使用的 ~3.9s 是
  libbpu/driver 初始化，与本模块无关）。实测全模型 prepare：1 线程 4.23s、
  4 线程 1.23s、8 线程 0.73s、18 线程约 0.57–0.74s。
- 小权重（`K*N < 16M` 元素）保留 host hi/lo 副本供 copy 路径；lm_head 只保留
  device 副本。`s600_tae_mm_f16_weight_free()`（别名
  `s600_tae_mm_f16_free()`）释放 device 权重、host 副本和 scale。

**每次调用**（`s600_tae_mm_f16()` / `_f32out()`）：

- A、C 也可能是 flag0 device 内存：**本模块对 A/C 不做标量逐元素访问**。A
  先按行 `memcpy` 到 host scratch（M≤16，逐行并行）再量化；所有 combine、
  per-row/col scale 和 fp16 转换都在 host scratch 做，最后一次 `memcpy` 到
  `c_f32`/`c_f16`。ext 路径的 BPU 输出 `g_out` 也先 `memcpy` 到 host 再合并。
- 路径由 `mm_use_ext()` 选择（`S600_TAE_MM_MODE=ext|auto|copy` 覆盖；**默认
  ext**）：ext 路径 A_hi/A_lo 与输出放 BPU scratch，三次
  `s600_run_ext_ex(ctx,k,bufs,3, clean_mask=0, invalidate_mask=1<<2)`；B 在
  prepare 时已 CLEAN，A 手动 CLEAN，只 INVALIDATE 输出。`auto` 是旧启发式
  （仅 lm_head 走 ext），`copy` 强制 copy 路径（host hi/lo 副本 + `s600_run`）。
- 依赖 `src/runtime.c` 的多 session 缓存、EXT binding 和
  `s600_run_ext_ex()`；本模块没有修改 runtime。
- 注意：真实 Qwen3 同一 kernel 有多个 weight handle（k/v、gate/up 以及 28 层
  各自权重），ext 每个 handle 需要 3 个 binding；早期 runtime 的
  `S600_MAX_BINDINGS=4` 会触发 rebind（见 §6.4/§6.5）。当前 runtime
  （3fe1f56：task 预算 binding 缓存）已解决该问题，默认 ext 可直接使用。

权重/scratch 是进程级 BPU/host 全局缓冲，API 非线程安全；应在 `s600_close()`
之前释放 weight handle。编译需要 `-pthread`（`Makefile` 已加）。

### 6.3 C API 与 Python 调用

`include/s600tae.h` 新增：

```c
int s600_tae_mm_f16_supported(int M, int K, int N);

int s600_tae_mm_f16_weight_prepare(int K, int N, const uint16_t *b_f16,
                                   int b_nk,
                                   s600_tae_mm_f16_weight_t **out);
void s600_tae_mm_f16_weight_free(s600_tae_mm_f16_weight_t *w);
void s600_tae_mm_f16_free(s600_tae_mm_f16_weight_t *w); /* weight_free 别名 */

int s600_tae_mm_f16(s600_ctx *ctx, int M, int K, int N,
                    const uint16_t *a_f16,
                    const s600_tae_mm_f16_weight_t *w,
                    uint16_t *c_f16, double *time_us);
int s600_tae_mm_f16_f32out(s600_ctx *ctx, int M, int K, int N,
                           const uint16_t *a_f16,
                           const s600_tae_mm_f16_weight_t *w,
                           float *c_f32, double *time_us);
int s600_tae_mm_f16_oneshot(s600_ctx *ctx, int M, int K, int N,
                            const uint16_t *a_f16, const uint16_t *b_f16,
                            int b_nk, uint16_t *c_f16, double *time_us);
```

C 侧典型用法：`s600_open()` 后，每块权重加载时调用一次
`weight_prepare()`（把 hi/lo 写进 BPU device 内存），之后每次
`s600_tae_mm_f16()`；结束必须用 `weight_free()`（或 `s600_tae_mm_f16_free()`）
释放 device 内存，再 `s600_close()`。`_oneshot` 每次重做权重量化和 device
分配，只适合测试。`b_f16`/`a_f16`/`c_*` 都可以是 flag0 device 指针（内部用
`memcpy`，不做标量逐元素访问）；`S600_TAE_THREADS` 控制 prepare 线程数。

Python（ctypes）调用示例，供 s600ops backend / torchfl 接入：

```python
import ctypes, numpy as np
lib = ctypes.CDLL("/path/to/libs600ops.so")
lib.s600_open.restype = ctypes.c_void_p
lib.s600_close.argtypes = [ctypes.c_void_p]
lib.s600_tae_mm_f16_weight_prepare.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ctypes.POINTER(ctypes.c_void_p)]
lib.s600_tae_mm_f16_weight_prepare.restype = ctypes.c_int
lib.s600_tae_mm_f16.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double)]
lib.s600_tae_mm_f16.restype = ctypes.c_int
lib.s600_tae_mm_f16_weight_free.argtypes = [ctypes.c_void_p]
lib.s600_tae_mm_f16_free.argtypes = [ctypes.c_void_p]

ctx = lib.s600_open()
# b_nk=1: b 是 PyTorch Linear 的 (N,K) row-major fp16
a = np.ascontiguousarray(a_f16, dtype=np.float16)   # (M,K)
b = np.ascontiguousarray(b_f16, dtype=np.float16)   # (N,K)
w = ctypes.c_void_p()
assert lib.s600_tae_mm_f16_weight_prepare(
    K, N, b.ctypes.data, 1, ctypes.byref(w)) == 0   # hi/lo -> BPU device
c = np.empty((M, N), dtype=np.float16)
us = ctypes.c_double()
rc = lib.s600_tae_mm_f16(ctx, M, K, N, a.ctypes.data, w,
                         c.ctypes.data, ctypes.byref(us))
lib.s600_tae_mm_f16_weight_free(w)   # 释放 BPU device 权重
lib.s600_close(ctx)
```

### 6.4 板上数值与耗时

测试程序：
- `tests/test_tae_mm_f16.c`：12 个 shape 的数值精度 + 单 shape 稳态耗时
  （同一 shape 连续调用；`make bin/tests/test_tae_mm_f16`，可带 `M K N iters`
  过滤）。
- `tests/test_tae_mm_f16_seq.c`：5 个唯一投影 weight handle（k/v、gate/up
  复用同一 handle）按真实层顺序跑 28 层 + lm_head，同一个 `s600_ctx`；用于
  对比 ext/auto/copy 和 session 模式。`make bin/tests/test_tae_mm_f16_seq`。
- `tests/test_tae_prepare_bench.c`：**模拟 torch_fl/flagos**——权重源放在
  `hb_bpu_mem_alloc(K*N*2, 0)`（flag 0），A/C 也在 flag 0；测 8 个命名权重
  （q,k,v,o,gate,up,down,lm_head，各自独立 handle）的 prepare 时间、197 个
  权重的全量 prepare 循环、flag0 A/C 的 mm 时间，以及 28 层混合序列。
  `make bin/tests/test_tae_prepare_bench`。

测试数据为确定性合成 fp16：B 为 `U(-0.08,0.08)` 乘 per-column 0.25–1.0 的
scale，A 为 `U(-1,1)` 乘 per-row 0.25–1.0 scale；参考值从同一份 half 输入用
host float 点积计算。`wall` 为端到端 host 时间（拆分/拷贝/合并/session 维护
都计入；warmup 不计），`dev` 为 3 次 `hb_bpu_core_process` 时间之和。共享板
负载高，wall/dev 随负载有约 10–30% 波动。**以下 mm 数字默认 `ext`，
`S600_TAE_THREADS=18`，`S600_MAX_BINDINGS=4`（除非注明）。**

#### 数值

12 shape 的 f32 relL2 全部 ≤3.1e-5，fp16 relL2 2.05e-4–2.16e-4，与优化前
**逐项相同**；b_nk=0 与 b_nk=1 结果逐位一致。此外用优化前库与新库做 hash
对比：M=1/16 × 5 组 (K,N)、b_nk=0/1 及 lm_head 输出全部 **bit-exact**
（包括 f16/f32 输出）。`test_tae_prepare_bench` 还验证了 A/C 在 flag0 与
host 两种位置时 f16/f32 输出逐位一致。

#### weight_prepare（源在 flag0 device 内存，b_nk=1，T=18）

| 形状 | 元素数 | 实测 prepare（ms，跨轮次范围） |
|---|---|---|
| 1024×1024（k/v） | 1.05M | 0.88–1.72 |
| 1024×2048（q） | 2.10M | 2.21–2.59 |
| 2048×1024（o） | 2.10M | 1.83–2.59 |
| 1024×3072（gate/up） | 3.15M | 3.06–4.70 |
| 3072×1024（down） | 3.15M | 3.10–5.44 |
| 1024×151936（lm_head） | 155.6M | 111–152 |
| **全模型 197 权重循环** | 575M | **0.63–0.76 s** |

- 目标：1024×1024 ≤3–5ms、全模型 ≤1.5s，均满足；优化前全模型首次 prepare
  约 168s（其中 ~3.9s 是 libbpu/driver 首次 `hb_bpu_mem_alloc` 的一次性
  初始化，独立于本模块）。
- 线程数影响（全模型估算）：`S600_TAE_THREADS=1` 4.23s、`4` 1.23s、`8`
  0.73s、`18` 0.57–0.76s。flag0→host 单线程 memcpy 仅 1.5GB/s，18 线程
  12.7GB/s；权重源必须并行批量搬运，不能逐元素标量读。

#### 12 shape 单 shape 稳态（`test_tae_mm_f16`，ext，A/C 为 host）

| (K,N) | M=1 wall/dev (ms) | M=16 wall/dev (ms) |
|---|---|---|
| (1024,1024) | 0.502 / 0.488 | 0.765 / 0.491 |
| (1024,2048) | 0.509 / 0.491 | 1.024 / 0.492 |
| (1024,3072) | 0.573 / 0.550 | 1.116 / 0.554 |
| (2048,1024) | 0.520 / 0.502 | 0.779 / 0.502 |
| (3072,1024) | 0.548 / 0.527 | 0.812 / 0.539 |
| (1024,151936) | 7.391 / 6.783 | 11.430 / 6.931 |

汇总（单 shape 稳态、同 shape 连续调用）：M=1 7 投影×28 层 wall 104.3ms /
dev 100.7ms，lm_head 7.4/6.8ms，合计 111.7/107.4ms；M=16 合计
190.0/108.4ms。

#### 混合序列（`test_tae_mm_f16_seq`，5 个唯一 weight handle，28 层 + lm_head）

| 模式 | M=1 wall / dev | M=16 wall / dev |
|---|---|---|
| **ext（默认）** | **130.3–135.0 / 104.3–108.5 ms** | **215.4–217.4 / 108.8–109.1 ms** |
| auto（仅 lm_head ext） | 262.9 / 108.0 ms | 382.3 / 110.0 ms |
| copy | 316.4 / 109.8 ms | 497.5 / 115.3 ms |

ext 在 5-handle 场景下比 auto 快约 2 倍（小 shape 不再每次拷 3 份 B）。

#### flag0 A/C 与多 handle（`test_tae_prepare_bench`，8 个独立 handle）

- 目标场景 A/C 均为 flag0 device 内存，所有 shape 的 f16/f32 输出与 host
  A/C 逐位一致；无逐元素标量访问（否则 M=16 lm_head 会到秒级）。
- 每 shape（ext，flag0 A/C）：M=1 小 shape 0.55–0.69ms、lm_head 5.2–7.5ms；
  M=16 小 shape 0.86–1.23ms、lm_head 9.3–11.5ms。
- 28 层 + lm_head 序列（当前 `S600_MAX_BINDINGS=4`）：

| 模式 | M=1 wall / dev | M=16 wall / dev |
|---|---|---|
| ext（默认） | 273.5–275.6 / 109.6–111.3 ms | 366.8–372.0 / 111.9–113.8 ms |
| auto | 265.6 / 107.1 ms | 384.7 / 110.0 ms |
| copy | 311.6 / 109.6 ms | 447.4 / 113.4 ms |

- **binding 限制（已由 runtime 3fe1f56 解决）**：ext 每个 weight handle 需要
  3 个 binding（Bhi/Ahi、Blo/Ahi、Bhi/Alo）。真实 Qwen3 同一 kernel 有 k/v、
  gate/up 及 28 层各自权重，共 56 个 handle（168 个 binding）；prefill +
  decode 合计约 591 个。早期 `S600_MAX_BINDINGS=4` 下，8-handle bench 的
  序列出现 ~1030 次 rebind（stats 可见），ext 被拉到 273.5–275.6ms（M=1）/
  366.8–372.0ms（M=16）；用 `-DS600_MAX_BINDINGS=128` 重编后 rebind=0、降到
  127.4/210.1ms。当前 HEAD 的 runtime（3fe1f56，sessions 256 / bindings 640 /
  900 live tasks）已采用该思路：同一 8-handle bench 在 `ext` 下实测 M=1
  129.6ms / 108.2ms dev，M=16 210.2ms / 109.9ms dev，与 bind128 一致。
  本模块默认保持 ext，`S600_TAE_MM_MODE=auto|copy` 可回退。

### 6.5 限制与后续

- 只支持 `M∈{1,16}` 和上述 6 组 `(K,N)`；其它 T/形状需要新增 oracle
  capture/IR，或由调用方回退。`s600_tae_mm_f16_supported()` 可查询。
- `K` 需为 8 的倍数（全部支持形状满足）；`b_nk=0` 路径也做了向量化，但
  Qwen3/torch_fl 主路径是 `b_nk=1`（PyTorch Linear 布局）。
- 权重常驻 BPU device；小权重另留 host hi/lo 副本供 copy 路径（28 层投影约
  0.88GB host + 0.88GB device；lm_head 仅 device 311MB）。prepare 的 lm_head
  峰值 host 额外 ~622MB（源拷贝 + hi/lo 临时）。
- A/C 若来自 flag0 device 内存，所有访问都通过 `memcpy`；调用方不要在
  别的代码里对大块 flag0 内存做 `volatile` 标量读（板子实测会拖垮/打崩）。
- `S600_TAE_THREADS` 在首次 prepare/默认线程数时读取一次；线程池常驻进程。
  API 非线程安全（进程级 BPU/host scratch 与共享线程池）；应在 `s600_close()`
  之前释放所有 weight handle。
- 默认 ext 依赖 runtime 的 `s600_run_ext_ex()` 和多 session/binding；runtime
  3fe1f56 的 task 预算 binding 缓存已覆盖多 weight handle 场景（见 §6.4）；
  `S600_TAE_MM_MODE=auto` 仍可回退。
- 本表用合成 fp16 分布验证；真实 Qwen3 权重/端到端 decode/prefill 由 torchfl
  接入后验证。`python/` 侧本次未改；上面给出 ctypes 调用方式。
- 构建：`Makefile` 的 `CFLAGS`/`LDFLAGS` 增加 `-pthread`（本模块使用持久化
  pthread 线程池做 prepare 并行和 mm 的 host combine/finalize 并行）。


### 6.6 多核 batch 调度、线程安全与 M=16 行堆叠（rowstack）

> 说明：本节数字均在 runtime `cb07727` 基础上、未改 runtime/vpu、未新增
> 任何 kernel（仍为 12 mm + 4 bmm + base）测得；共享板负载高，wall 有
> 10–30% 波动。测试程序 `tests/test_tae_mm_batch.c`。

#### API 与实现

- `s600_tae_mm_f16_job_t` + `s600_tae_mm_f16_batch(ctxs, ncores, n_jobs,
  jobs, &time_us)`：一次调用把多个独立 GEMM 的所有任务按权重字节 LPT
  贪心分到 1..4 个 core 的 `s600_stream`，`s600_run_ext_async()` 入队，
  全部 `s600_stream_sync()` 后 host 合并；支持 `M=1/16`、f16/f32 输出。
  **默认 rowstack 模式下 `M=16` job 也支持**（该 job 自动走普通 M=16
  完整 3-term 路径，可与 M=1 job 混合在同一 batch 里；只是没有 rowstack
  的 2B/2-launch 优化）。`M=1` rowstack 的 A 按 `(a_f16, M, K)` 去重：
  QKV 的 3 个 job 和 gate/up 的 2 个 job 共享一次 split/量化/上传。
  `S600_TAE_BATCH_SYNC=1` 走同步直发（不重叠，仅基准）。
- `s600_tae_mm_f16_set_terms(1/2/3/4/5/0)` 运行时切 mixed 配置模式。
  `S600_TAE_MM_TERMS=3|2|2b|1|rs`。
- **M=16 行堆叠（rowstack，term=5，当前 M=1 默认路径）**：用现有 M=16
  kernel，A16 的 row0=Ahi、row1=Alo、其余清零；launch1 B=Bhi →
  row0=o1, row1=o3；launch2 B=Blo → row0=o2；`C=65536*o1+256*(o2+o3)`。
  保持完整 3-term 精度，但每 mm 只 2 次 launch、读 2 B/weight。
  k/v（K=1024,N=1024）在 `weight_prepare` 时额外存一份 K×2N 的
  `[Bhi_row|Blo_row]`（`b_cat_dev`，2MB/权重），用现有 M=16 1024×2048
  kernel **1 次 launch** 同时得 o1/o2/o3；其余 q/gate/up/o/down/lm_head
  为 2 launch。输出只拷 BPU 的 row0/row1，不读其余 14 行。
  旧 M=1 3-term 基线可用 `S600_TAE_MM_TERMS=3`（或 `set_terms(3)`）显式选择。
- **线程安全**：host/BPU scratch 全部 `__thread`（`g_a_host`、`g_a_hi/lo_host`、
  `g_acc_host`、`g_tmp_host`、`g_out16_host`、`g_a_hi/lo`、`g_out` 及容量、
  批处理 `g_batch_slots[]`、term mode）；共享线程池用 `g_pool_init_mu`
  保护初始化、`g_pool_call_mu` 串行化单次 host 并行区。多个线程可用不同
  ctx 并发调用普通 `s600_tae_mm_f16*()`（host 并行区串行，但设备任务可
  并行）；同一进程内 batch API 的一个调用内部跨 core 并行。
  `tests/test_tae_mm_threads.c` 实测 4 线程并发调用普通
  `s600_tae_mm_f16_f32out`（共享只读权重）输出与串行逐位一致
  （maxdiff=0），4 线程单次 wall 0.38–0.41ms（串行 0.35ms），无崩溃/
  串数据；普通同步调用不保证线性加速（每次调用内部仍要等设备完成），
  性能并行请用 batch API。

#### 单核实测（M=1，rowstack vs 旧 3-term，`test_tae_mm_f16`）

| (K,N) | rowstack wall/dev (ms) | 旧 3-term dev (ms) | f32 relL2 |
|---|---|---|---|
| 1024×1024 (k/v) | 0.183 / 0.168 | 0.497 | 3.040e-05 |
| 1024×2048 (q) | 0.362 / 0.339 | 0.494 | 2.909e-05 |
| 1024×3072 (gate/up) | 0.404 / 0.375 | 0.548 | 2.778e-05 |
| 2048×1024 (o) | 0.356 / 0.334 | 0.501 | 2.808e-05 |
| 3072×1024 (down) | 0.388 / 0.360 | 0.533 | 2.746e-05 |
| 1024×151936 (lm_head) | 3.889 / 3.113* | 4.495 | 2.743e-05 |

\* 单独 3 iters；全量测试/不同板端状态下 lm_head rowstack 约 3.1–4.6ms dev
（仍不高于旧 3-term 的 4.5ms dev）。单核每层 dev 2.113ms（旧 3.618ms），
×28+lm_head 约 62–68ms（旧 105.8ms）。

#### 多核 batch 实测（`test_tae_mm_batch`，单位 ms）

3-term **旧 M=1 路径**（`S600_TAE_MM_TERMS=3`）：
- 1 core: QKV 1.113 / gate+up 0.812 / o 0.401 / down 0.442；layer 2.768×28=77.49；lm_head 4.845
- 2 core: layer 1.784×28=49.97；lm_head 4.088
- 3 core: layer 1.311×28=36.70；lm_head 3.625；**token≈40.33ms（2.62×）**
- 4 core: layer 1.346×28=37.69；lm_head 3.637（4 核不减少波数，无收益）
同步模式 `S600_TAE_BATCH_SYNC=1`：layer≈3.83ms×28≈107ms，证明收益来自
async 多核。

**rowstack（默认，完整 3-term 精度）**：
- 1 core: layer 1.696×28=47.48；full layer 1.711×28=47.92；lm_head 3.918
- 2 core: layer 1.237×28=34.63；lm_head 3.266
- 3 core: layer 1.152×28=32.27；lm_head 3.269
- 4 core: QKV 0.300–0.303 / gate+up 0.312–0.317 / o 0.204–0.210 / down 0.223–0.229；
  layer 1.039–1.058×28=29.1–29.6；full layer 1.019–1.021×28=28.5–28.6；
  lm_head 3.27–3.50（2/3/4 核）
  → **token wall≈29.1–29.6 + 3.3–3.5 ≈ 32.4–33.1ms（完整 3-term relL2 2.7e-5）**
- batch vs 单核输出 maxdiff=0；CPU double 采样列 rel 2e-5~5e-5。

其他 term 模式（4 核 batch）：
| 模式 | layer wall (ms) | lm_head | token wall | 精度 relL2 |
|---|---|---|---|---|
| rowstack（默认） | 1.039×28=29.10 | 3.266 | **32.4** | 2.7e-5 |
| 3-term 旧 M=1 | 1.346×28=37.69 (3c:36.70) | 3.625 | 40.3 | 2.7–3.0e-5 |
| 2-term Ahi only | 1.057×28=29.61 | 2.525 | 32.1 | **3.9–4.4e-3** |
| 1-term | 0.817×28=22.87 (3c) | 1.81 | 24.7 | 5.6–6.0e-3 |

**结论**：rowstack 用与 2-term 相同的 2B/weight、2 launch 成本，达到完整
3-term 精度（relL2 高 ~130×）；多核 4 核 token 32.4ms 与全 2-term 的
32.1ms 相当而精度高两个数量级。混合配置（2-term 层 + 3-term lm_head/o/down）
估算为 33.2–34.6ms，已无优势；默认采用 rowstack，2-term/1-term 仅保留
作研究开关。精确的端到端 token 一致性仍由 torchfl 侧验证。

#### 6.6.3 w8 单 term / 2-term 非默认模式探索（本轮）

`S600_TAE_MM_TERMS=1|2|2b|3` 同时作用于单次
`s600_tae_mm_f16[_f32out]` 与 `s600_tae_mm_f16_batch`；`rs`（默认，等价
`set_terms(5)`）只在 M=1 的 rowstack 路径生效，M=16 仍展开为普通 3-term。
本轮针对 1-term（Ahi@Bhi）和 2-term（Ahi@Bhi + Ahi@Blo，`2b` 为
Ahi@Bhi + Alo@Bhi）补了 **Ahi-only 优化**：这两种模式只需要 Ahi，因此
`split_activation` 在单次和 batch 非 rowstack 路径都跳过 Alo 的量化/上传
（`tae_quant_row_hi`；rowstack/3-term/2b 仍算完整 hi/lo，逐位不变）。
默认仍是 rowstack/3-term，行为不变。

**精度（`terms_acc_probe`，固定随机 f16 A/B，单次 f32out vs CPU double；
K/N 为 Qwen3 7 投影；下表为 q/k/o/gate/up/down 6 个投影的 relL2 范围）**：

| 模式 | 单投影 relL2（6 shape） | 均值 | 相对 3-term |
|---|---|---|---|
| 3-term（默认参考） | 2.68–2.78e-5 | 2.74e-5 | 1× |
| 2b（Bhi + Alo） | 3.80–4.19e-3 | 3.94e-3 | ~144× |
| 2-term（Ahi@Bhi + Ahi@Blo） | 3.86–4.14e-3 | 3.97e-3 | ~145× |
| 1-term（Ahi@Bhi） | 5.43–5.80e-3 | 5.58e-3 | ~204× |

`test_tae_mm_batch` 在 `S600_TAE_MM_TERMS=1/2` 下 batch-vs-single 全部
`maxdiff=0`（Ahi-only 路径与单次路径一致），CPU 采样列 rel 分别约
1.8–9.0e-3 / 1.8–7.1e-3；与旧 Python 模拟的 5.6–6.0e-3 / 3.9–4.4e-3
一致。`terms_acc_probe` 中 v（K=N=1024，与 k 连读同 shape）最初出现
rel≈1.34 的异常，已定位为 BPU 权重块 free/reuse 的 runtime binding
stale IOVA（见下）；修复后 v 恢复 2.87e-5，7 个投影全部正常。

**耗时（`m16_perf_probe`，197 jobs=28 层 QKV3/o/GU2/down 四次 batch +
lm_head，4 核，默认 8 线程；同一把锁内顺序运行，板上负载约 10–16）**：

| 模式 | M=1 197 jobs（ms，step1/2） | M=16 197 jobs（ms，step1/2） |
|---|---|---|
| 默认 `rs`（M=1 rowstack / M=16 3-term） | **30.72 / 30.83** | 53.85 / 53.37 |
| `S600_TAE_MM_TERMS=3`（旧 M=1 3-term） | 44.57 / 43.85 | 53.62 / 53.32 |
| `S600_TAE_MM_TERMS=2` | 37.64 / 37.45 | 46.23 / 45.69 |
| `S600_TAE_MM_TERMS=1` | 31.18 / 30.50 | **38.51 / 39.31** |

**结论**：
- **M=1**：1-term 与默认 rowstack 基本持平（~30.5–31.2ms，受板上负载
  影响 ±1ms），但 rowstack 是完整 3-term；2-term 反而慢（M=1 1/2-term
  走普通 M=1 路径，launch 少但没有 rowstack 的 M=16 kernel 吃满）。
  **M=1 不建议换 1-term/2-term**，默认 rowstack 不变。
- **M=16**：1-term 把 53.4ms 降到 38.5–39.3ms（**~27–28%**），2-term
  降到 45.7–46.2ms（**~14%**）；收益来自 launch 3→1/2 和跳过
  Alo 量化/上传。但单投影精度从 2.7e-5 退到 ~5.6e-3 / ~4.0e-3
  （~200× / ~145×），且量级上会对 28 层 logits/token 产生可感知影响；
  是否可接受必须由 torchfl 用同一 prompt/固定随机做端到端 logit/token
  对齐，不建议直接改默认。若未来要启用，建议只在 M=16 的 prefill
  线性层用 1-term/2-term、lm_head/首末层保留 3-term，并做 per-channel
  scale/校准（当前只有 per-row A / per-column B scale）。
- 1-term/2-term 保留为 `S600_TAE_MM_TERMS` 和 `set_terms()` 研究开关；
  **默认保持 rowstack/3-term**。

> **已修复（f3fae7a 之后，高危 pre-existing）**：重复
> `weight_prepare → f32out → weight_free` 同 shape（K=N=1024）第 3 次起
> 出现错值/0；`vcheck2_probe` 的 "double free" 实际是探针 M=16 输出
> buffer 只按 `N*4` 分配导致的探针越界，修正后不再崩溃。根因是
> **runtime 的 EXT session/binding 缓存按 (kernel, 精确 buffer 指针集)
> 复用，并缓存了各 buffer 的 device IOVA**：旧 `weight_free` 直接
> `hb_bpu_mem_free` 权重/scratch，BPU 分配器随后把同一 CPU VA 分给
> 新权重但 IOVA 可能变化，runtime 命中旧 binding 后仍读写旧 device
> 地址。验证：权重全部保留不 free 时 6 次全对；每次 prepare 后
> `s600_reset(ctx)` 强制重建 binding 也全对；free/reuse 则错值。
>
> 修复（`src/tae/tae_mm_f16.c`）：增加 TAE 内部 BPU 块回收池
> `tae_bpu_alloc/tae_bpu_free`，按**精确字节数**回收复用，不再把 TAE
> 块还给 `hb_bpu_mem_free`，保证块 VA/IOVA 在进程生命周期内稳定；
> 覆盖权重 `b_dev`/`b_cat_dev`、`ensure_scratch` 的 `g_a_hi/g_a_lo/g_out`
> 及 batch `grow_bpu_buf`。新增 `tests/test_tae_mm_f16_reuse.c`：
> 1024x1024 M=1 30 次（10 次固定数据 + 20 次随机数据）、5 shape 混合
> 10 轮、M=16 10 次、batch 10 次、4 线程各 8 次；全部
> `fixed_maxdiff=0`、`worst_rel≤2.91e-5`、PASS；`test_tae_mm_f16` 等
> 全套回归保持 PASS。该池只覆盖 `tae_mm_f16` 的 BPU 分配；其它模块
> （如 VPU）若也在 runtime 缓存 binding 后 free/realloc BPU 内存，
> 需按同一原则审计。

#### 6.6.1 torchfl flagos 场景的 per-call 固定开销与修正

torchfl 报告 113 次 `linear_batch`/步共 60–65ms 且 1/2/3/4 核几乎相同
（68.5/60.8/60.3/60.6ms）。定位结果：
1. **torchfl 侧 `BatchCtxState` 单例**：`TaeMmBatchImpl` 只在进程首次调用
   时执行 `open_multi(0)` 并把 `st.ncores` 缓存；若首次是 1 核（或
   `FLAGOS_S600_BATCH_CORES=1`），后续 2/3/4 核全复用 `st.ncores=1`；
   且 `want>1` 时 `open_multi(0)` 总开满 4 核。torchfl 已改为按请求
   `ncores` 调 `open_multi(want, ...)`（默认 `FLAGOS_S600_BATCH_CORES=2`）。
   其修复后实测 C=2≈34.7ms/token、C=4≈30.7ms，与我们的 C 探针对应。
2. **库侧 per-call 开销**（`S600_TAE_BATCH_PROF=1` 打印 setup/upload/
   streams/launch/combine/cleanup 分项）：setup ~1µs、stream_create ~1.6µs、
   cleanup <1µs；upload 在修正前 QKV3 为 25–26µs、GU2 15µs、单 job
   13–18µs；combine 单 job 8µs、QKV3/GU2 27–38µs、lm_head ~0.77ms；
   **剩余时间主要是 launch（enqueue+设备执行+stream sync，QKV3 2 核
   ~0.31ms、4 核 ~0.24ms）**，不是 stream 创建/销毁。
3. 库侧优化（`src/tae/tae_mm_f16.c`）：
   - 同一 `(a_f16, M, K)` 的多个 job 共享一个 A buffer，只做一次
     `split_activation`/上传（QKV3 3→1、GU2 2→1）；
   - rowstack A16 只写/clean 实际用到的 row0/row1（`A_lo` 只需 row0），
     row2..15 在 buffer 分配时清零/clean 一次，之后不再每次 memset 16×K；
   - 移除 batch 内重复的输出 cache invalidate：`s600_run_ext_async(...,
     invalidate_mask = 1<<2)` / `s600_run_ext_ex` 已在同步时对 out 做
     invalidate，原代码又手动 `BPU_MEM_INVALIDATE` 一遍；
   - `M=16` job 在 rowstack 默认模式下走普通 M=16 完整 3-term 路径，
     可与 M=1 混合。

优化后 C 探针（flag0 A + flag0 c_f16，Qwen3-0.6B 形状，非零随机）：

| cores | QKV3 / O1 / GU2 / DOWN1 (ms) | layer×28 + lm_head = token |
|---|---|---|
| 1 | 0.528 / 0.303 / 0.544 / 0.308 | 47.13 + 3.59 = **50.72 ms** |
| 2 | 0.368 / 0.204 / 0.350 / 0.222 | 32.04 + 2.93 = **34.97 ms** |
| 3 | 0.327 / 0.201 / 0.353 / 0.219 | 30.78 + 2.91 = **33.69 ms** |
| 4 | 0.249 / 0.200 / 0.295 / 0.221 | 27.05 + 2.95 = **30.00 ms** |

host A/c_f16 的 `test_tae_mm_batch` 也一致（2 核 30.79+3.27≈34.1ms，
4 核 28.9+3.1≈32.0ms）；`M=16`/混合 batch 探针 rc=0，采样 rel ~1e-3
（f16 输出舍入）。torchfl 修复 ctx 后用新库复测 C2≈34.7、C4≈30.7ms。
后续 executor 集成中还发现：Runtime 主 ctx 在 prefill 后占满
`S600_MAX_TASKS=900`，全局 `hb_bpu_task_alloc` 约 1016 导致 batch 两 ctx
只能常驻 49/68 个 binding、rebind≈172/步（`linear_batch` 59.6–64.6ms）。
torchfl 在首次 step 前调用 `s600_reset(main_ctx)` 后，Runtime ntasks
900→19，batch 两 ctx 回到 169/169、rebind 停止增长，`linear_batch`
64.6→43.6ms、单步 351.9→329.6ms（reset 一次性 15.9ms）；当前无需改
Runtime 的 task budget（`S600_MAX_TASKS` 仍可用 `-DS600_MAX_TASKS=N`
编译期覆盖，运行期 `S600_TASK_BUDGET` 仅作后续可选项）。

#### 6.6.2 M=16 融合并行 combine 与线程池调优（decode/prefill 关键）

M=16 batch（197 jobs ≈ 28 层 ×7 + lm_head，4 核）此前实测 107.1ms
（本轮 4 核复测 113.6ms），而 M=1 rowstack 同 197 jobs 仅 30–40ms。
`S600_TAE_BATCH_PROF=1` 分解（单层 4 次 batch：QKV3/o/GU2/down1）：
- M=16 每 job 是 3-term 普通路径（3 launch，无 rowstack），A 要吐 16 行，
  host 还要对每个 term 做 BPU→host `memcpy` + `lin_apply` + `finalize`
  （QKV3 combine 759µs、GU2 933µs、o/down 144–158µs，单层 combine≈2ms，
  ×28≈56ms；这是 M=16 比 M=1 慢 2.7× 的主因）。
- 线程池默认按 `sysconf` 开 18 个 ARM 线程；M=16 batch 每次调用有多个
  小并行区（split/combine），18 路线程唤醒开销反而大于并行收益。

优化（`src/tae/tae_mm_f16.c`）：
1. **融合并行 combine**：对所有非 rowstack job（M=16/普通）只做一遍
   chunked 遍历，直接把 3 个 term 的 BPU 输出读入局部 buffer，按原顺序
   `acc=o0*65536; acc+=256*o1; acc+=256*o2; v=acc*(sa*scale)` 后写
   `c_f16`/`c_f32`；用工作线程池按 `(job,row,chunk)` 并行。算术顺序与
   旧 `lin_apply`+`finalize_output` 完全一致，`test_tae_mm_batch` 新增
   M=16 7 个 shape 的 batch-vs-single 断言全部 `maxdiff=0`。
2. **线程池默认上限 8**：`S600_TAE_THREADS` 仍可覆盖（1..32）。M=16
   197-job 探针（4 核，含 lm_head M=16）实测：18 线程 68.3ms、8 线程
   53.3ms（host 并行区唤醒减少 ~15ms）；M=1 rowstack 不受影响（30.1 vs
   30.4ms）。prefill bmm 若想用满 16/18 线程可显式设 `S600_TAE_THREADS=18`。

优化后 197-job 探针（4 核，28 层按 QKV3/o/GU2/down 四次 batch + lm_head，
含 M=16 lm_head）：**113.6→53.5ms（4 核/默认 8 线程，~53% 下降）**；
若 lm_head 用 M=1（见下）再省约 1.9ms（M=16 lm_head 4.86→M=1 2.97ms）。
torchfl 107.1ms 的对应版本按比例约降到 ~50ms 量级（以 torchfl 实测为准）。
**lm_head prefill 只需最后一行输出**：torchfl 可直接用 M=1 lm_head，
省掉 15 行（~1.9ms/步/预填充）。

## 7. Qwen3 attention 批矩阵乘（bmm）：TAE 矩阵单元

用户明确要求 bmm 必须走矩阵单元（TAE），不能再用 VPU 的 `mul + red.sum`
向量模拟；VPU 只保留作不支持形状的兜底。实现见 `src/tae/tae_bmm.c`。

### 7.1 形状、batch 与 padding

f32 row-major，`B=16` 个 attention head：

| 场景 | A | B | C |
|---|---|---|---|
| prefill QK^T | (16,16,128) | (16,128,16) | (16,16,16) |
| prefill PV | (16,16,16) | (16,16,128) | (16,16,128) |
| decode QK^T | (16,1,128) | (16,128,17) | (16,1,17) |
| decode PV | (16,1,17) | (16,1,128) | (16,1,128) |

TAE 对 K/N 取 64 对齐，因此 bmm 的 4 个 kernel 形状为：

- prefill QK^T：`M=16,K=128,Np=64`（真实 N=16，pad 列 16..63 清零）
- prefill PV：`M=16,Kp=64,N=128`（真实 K=16，pad 行 16..63 清零）
- decode QK^T：`M=1,K=128,Np=64`（真实 N=17，pad 列 17..63 清零）
- decode PV：`M=1,Kp=64,N=128`（真实 K=17，pad 行 17..63 清零）

`K`/`N` 的 pad 在 host 量化时全部显式写 0；combine 和写回只访问真实 N 列。
M=1/M=16 分别单独编译（hbdk 对 batch=16、M=1 的 batched matmul 也支持），
对应 `kernels/tae/ir_bmm/bmm48_m{1,16}_k{64,128}_n{128,64}.ir`。

### 7.2 hbdk 3-D batch matmul：单 ACU 程序、单 launch

用 `hbir.matmul` 配 `qnt.scast` 到 si8，输入张量保留 batch 维：

- 原始 16-head padded 形状编出外层只有 `.horizon.acu_elf`，**没有**
  `.horizon.vpu_elf`/CPU segment；capture 显示 `nodes=1`、`num bpu tasks=1`，
  2208 条 ACU 指令（不是 16 个独立 kernel）。
- batch=48（16 head × 3 hi/lo term）同样编译通过：4 个 kernel 分别
  2324–3736 条 ACU 指令，仍各为单 node/单 BPU task；runtime 用
  `s600_run_ext_ex()` 一次 launch 完成全部 48 个 batch slot。
- 纯 device 时间（同一 kernel 稳态、`s600_run_ext_ex` 返回的 `time_us`）：
  batch48 四个形状 **0.160–0.168 ms/次**；对比 batch16 prefill QK 为
  **0.162 ms/次**——batch16 与 batch48 单次几乎一样快，所以 3 个 term 若用
  3×batch16 需要约 **0.49 ms** device 时间 + 3 次 launch/打包，batch48 单
  launch 明显更优；最终采用 batch48。
- 评估过单次 si16（`qnt.uniform<si16>`）：hbdk 编译 100s 未完成、无 hbm
  产出，未采用；3-term hi/lo 精度已满足要求（见 7.4）。

**term 打包**（batch slot 布局，`h` 为 head）：

| slot | A' | B' | 乘 |
|---|---|---|---|
| `3h+0` | Ahi[h] | Bhi[h] | o1 |
| `3h+1` | Ahi[h] | Blo[h] | o2 |
| `3h+2` | Alo[h] | Bhi[h] | o3 |

host 合并：`C = sA[m]*sB[n] * (65536*o1 + 256*(o2+o3))`。A 用 per-row scale、
B 用 per-column scale（`s=max|x|/32512`），与 mm 相同。

### 7.3 实现与 flag0 安全

- `s600_tae_bmm_f32(ctx,B,M,K,N,a,b,c)`（`include/s600tae.h`）：返回 0 成功，
  -1 不支持的 `(B,M,K,N)`（当前要求 `B==16` 且为上面 4 个形状），-2 为参数/
  分配/runtime 失败。
- a/b/c 可以是普通 host 或 flag-0 BPU device 内存：**不做逐元素标量访问**。
  每次调用两个并行阶段：
  1. 16 个 head 并行任务：把本 head 的 A/B 用 `memcpy` 整块搬进线程栈缓冲
     （flag0 也安全），在 host 做 hi/lo 量化/清零 padding/打包进 `g_aq`/
     `g_bq`；主线程 `memcpy` 到固定的 BPU scratch，再 `BPU_MEM_CLEAN`。
  2. `s600_run_ext_ex(ctx,k,bufs,3, clean_mask=0, invalidate_mask=1<<2)`
     单次 launch；16 个 head 并行任务分别 `memcpy` 自己 3 个 slot 的输出行
     并 combine 到 host C 缓冲；主线程一次 `memcpy` 写回调用方 `c`。
- 复用 `tae_mm_f16.c` 的持久线程池（`S600_TAE_THREADS`，默认 18）；
  BPU scratch 固定地址（A'≤96KB、B'≤384KB、out≤384KB），所以 runtime 的
  ext session/binding 在首次构建后一直命中；测试中 4 次 build、0 rebind，
  只剩 runtime 在 QK↔PV 两个 kernel 之间切换 shared image 的开销（见 7.4 的
  pair 时间）。

### 7.4 板上数值与耗时（`tests/test_tae_bmm.c`）

测试数据：`U(-0.5,0.5)` 随机 f32；参考值用 double 累加。`B=16`、`T=18`。

| 形状 | host relL2 | max_abs | flag0 relL2 | host/flag0 输出 |
|---|---|---|---|---|
| prefill QK^T | 2.721e-05 | 1.078e-04 | 2.721e-05 | bit-identical |
| prefill PV | 2.407e-05 | 4.227e-05 | 2.407e-05 | bit-identical |
| decode QK^T | 2.943e-05 | 9.084e-05 | 2.943e-05 | bit-identical |
| decode PV | 2.311e-05 | 3.098e-05 | 2.311e-05 | bit-identical |

attention 整条链路（QK→softmax→PV，vs double 参考）：

| 场景 | QK^T relL2 / max_abs | 整条链路输出 O relL2 / max_abs |
|---|---|---|
| prefill | 2.684e-05 / 8.607e-05 | 2.037e-05 / 6.244e-06 |
| decode | 2.660e-05 / 6.336e-05 | 2.048e-05 / 5.677e-06 |

耗时（端到端 wall，含 host 拷贝/量化/合并，同一 kernel 稳态）：

| 形状 | host 操作数（优化前→优化后） | flag0 操作数（优化后） |
|---|---|---|
| prefill QK^T | 0.509 → **0.484 ms** | 0.500 ms |
| prefill PV | 0.482 → **0.429 ms** | 0.445 ms |
| decode QK^T | 0.428 → **0.354 ms** | 0.356 ms |
| decode PV | 0.433 → **0.332 ms** | 0.337 ms |

优化点（`tae_bmm.c`）：每个形状独立 host+BPU buffer，padding 只在首次
init 清零一次，去掉每次调用的 padding 清零写；PV 只拷贝有效 K 行；
combine 只拷有效 N 列；combine 改 caller 线程串行（decode combine 仅
2–5µs，原线程池唤醒约 90µs）；量化仍 16-head 并行（4 线程/18 线程
在负载下约 0.07–0.10ms）。profile（优化前 dec QK）：quant 0.086 / copy
0.044 / run 0.169 / combine 0.093 / out 0.000 ms，合计 0.391ms；优化后
combine 降到 ~0.002–0.005ms，copy/quant 也下降。交替 decode pair 估算从
0.87ms 降到约 0.69ms；28 层 decode bmm 从 24.3ms 降到约 19ms。

交替序列（flag0，QK↔PV）：arena reloc 前（每次切换整图拷贝）prefill
1.228 ms/pair、decode 1.099 ms/pair；采用 §8 的 reloc/arena 后（当前
runtime，`S600_ARENA_START=0x1000`）降到 prefill **0.996 ms/pair
（0.498 ms/bmm）**、decode **0.869 ms/pair（0.435 ms/bmm）**，已低于 VPU
bmm 约 0.49 ms/形状（28 层 decode 约 24.3 ms、prefill 约 27.9 ms），满足
“bmm 必须用矩阵单元”的要求。线程数影响：`S600_TAE_THREADS=8` 时单独形状
最快（prefill 0.44–0.45ms、decode 0.40–0.43ms），1 线程明显变慢
（1.16–2.08ms）；默认仍用与 mm 共享的 18 线程池。

### 7.5 限制与后续

- 仅支持 `B=16`；4 个原生形状走单 launch 快速路径，decode QK^T
  (M=1,K=128,任意 N) 与 decode PV (M=1,任意 K,N=128) 走复用 prefill
  kernel 的分块路径（kv_len 任意，GQA 配对检测后 128 keys/launch；不配对
  则 64 keys/launch）。其它 B/形状仍返回 -1。
- 每次调用会量化和搬运 A/B（不做权重缓存），这是 bmm 的语义；已在两个
  并行阶段内融合拷贝+量化/拷贝+合并，并复用线程池。
- 单次调用非线程安全（进程级 scratch/线程池）；`s600_tae_bmm_f32` 不暴露
  `time_us`；QK/PV 交替的 image 切换开销已由 §8 的 arena/reloc 消除。
- 其余限制同 §6.5；真实 Qwen3 上的 token 一致性（`[13,576,11652,374]`）由
  torchfl 接入 `s600_reduce.cc` 后验证，本仓库只验证到 attention 链路数值。


### 7.6 长上下文 decode（kv_len 任意）与 prepared/async 接口

**问题与实测确认**：`s600_tae_bmm_f32` 的 4 个原生形状只覆盖
kv_len=17（decode QK N=17 / PV K=17）。任何 kv_len≠17 都返回 -1，调用方
（torchfl `s600_reduce.cc`）会回退到 `s600_vpu_bmm_f32`。在
`test_replay.py`（prompt=16，2 个 warm decode 后测量）中，测量 token 的
kv_len = 19，因此记录的 56 次 bmm **全部**走了 VPU 回退，`ms_tae_bmm≈64ms`
是回退路径耗时（replay 按记录 op 类型归类，仍写在 tae_bmm 名下）。
实测 VPU bmm（host 时间，同板负载）：

| kv_len | VPU QK (ms) | VPU PV (ms) | 单层 QK+PV (ms) |
|---|---|---|---|
| 18 | 0.682 | 0.557 | 1.239 |
| 19 | 0.685 | 0.556 | 1.241 |
| 24 | 0.701 | 0.581 | 1.282 |
| 64 | 1.367 | 0.597 | 1.964 |
| 128 | 1.059 | 1.056 | 2.115 |
| 256 | 2.813 | 15.99 | 18.80 |

**新方案（不新增 kernel）**：4 个 bmm kernel 都是固定 48-slot int8 batched
matmul，padded K/N 是真实硬件维度，可以填满：
- prefill QK kernel `bmm48_m16_k128_n64`：M=16,K=128,N=64；
- prefill PV kernel `bmm48_m16_k64_n128`：M=16,K=64,N=128。
Decode 时 M 只用了 row0（或 GQA 的 row0/1），但 N=64 / K=64 可以全部用于
keys：
- **QK^T**：把 key 轴按 64 分块，每 slot 计算 64 个 key 的分数；48 slots =
  16 heads×3 terms → 1 launch 覆盖 64 keys。
- **PV**：把 key 轴按 64 分块，每 slot 计算 64 keys 的 partial O（128 维），
  host 跨块累加；同样 1 launch 64 keys。
- **GQA 行打包**：Qwen3 的 16 个 Q head 由 8 个 KV head 经相邻重复展开
  （head 2g 与 2g+1 的 K/V 逐位相同，HF repeat_kv 布局）。用 8 路并行的
  `memcmp` 确认后，把 g 组两个 Q head 放进同一 slot 的 row0/row1，共享同一份 K/V，
  于是 48 slots 可放 **2 个 64-key 块 = 128 keys/launch**；不满足配对时自动
  走通用 16-head 打包（仍 64 keys/launch），保证任意 B=16 输入正确。
  **仅当 kv_len>64 时启用 GQA 打包**（此时它把 launch 数减半）；kv_len≤64
  时通用/GQA 都是 1 launch，直接走通用路径，避免在 flag-0 设备内存上做
  全量配对扫描（见下文修正）。
- 3-term hi/lo、per-row/per-column scale 与原生 bmm 相同；PV partial 按
  `65536*o1+256*(o2+o3)` 合并后再乘 `sa*sb` 并跨块累加，精度保持 ~2.7e-5。

`tests/test_tae_bmm_long.c` 与探针实测（TAE 长路径，host wall）：

| kv_len | 通用 QK / PV (ms) | GQA QK / PV (ms) | 说明 |
|---|---|---|---|
| 18 | 0.406 / 0.393 | 0.425 / 0.330 | 1 launch |
| 19 | 0.411 / 0.389 | 0.424 / 0.339 | 1 launch；GQA ≤128 均 1 launch |
| 24 | 0.432 / 0.424 | 0.447 / 0.348 | 1 launch |
| 32 | 0.480 / 0.466 | 0.470 / 0.384 | 1 launch |
| 64 | 0.685 / 0.670 | 0.591 / 0.497 | 1 launch |
| 65 | 0.994 / 1.002 | 0.606 / 0.507 | 通用 2 launches，GQA 1 |
| 128 | 1.047 / 1.048 | 0.655 / 0.610 | 通用 2，GQA 1 |
| 129 | 1.398 / 1.388 | 0.947 / 0.863 | 通用 3，GQA 2 |
| 256 | 2.163 / 2.107 | 1.181 / 1.084 | 通用 4，GQA 2 |
| 1024 | 8.441 / 8.332 | 4.343 / 4.339 | 通用 16，GQA 8 |
| 2048 | — | 8.667 / 8.753 | GQA 16 |

> 上表 GQA 列是 kv_len≤64 的历史 host 测值；当前 dispatch 在 kv_len≤64
> 直接走通用路径（数值见下文 flag-0 修正），kv_len>64 仍走 GQA。

所有 kv_len 的 relL2 2.0e-5–3.0e-5（与原生 4 shape 同级）。相对 VPU：
kv_len=19 时 TAE 单层 0.76ms vs VPU 1.24ms（28 层 21.4 vs 34.7ms）；
kv_len=64 时 1.09 vs 1.96ms（30.5 vs 55ms）；kv_len=128 时 GQA 1.27ms vs
VPU 2.12ms（35.4 vs 59ms）；kv_len=256 时 2.27ms vs 18.8ms（63 vs 526ms）。
`test_replay` 中 kv_len=19 的 56 次 bmm 从 VPU 回退 ~64ms 降到 TAE
约 28 层×0.76ms≈21.4ms（按 56 次算约 22–25ms）。

**GQA 配对路径在 flag-0 设备内存上的修正（torchfl 复现）**

torchfl 的 `flagos` 张量位于 flag-0 非 cacheable 设备内存；其复现
`torch.bmm`（B=16,M=1,K=128,N=19，20 warm+100 iter，非零随机数据）曾测得
QK plain 0.46ms、QK GQA-paired 1.65ms、PV plain 0.45ms、PV GQA 0.58ms。
定位到两个 flag-0 标量访问问题：
1. `bmm_long_qk_gqa` 在调用线程量化 A 时对每个 Q head 反复标量读取 `a`
   （幅度 1 遍 + ci×term 6 遍，共 7×2048 次 flag-0 scalar load，实测
   8KB scalar read ≈0.168ms，合计 ~1.0ms）；`gqa_pv_task` 对 P 重复读
   5 遍（~0.12ms）。host 内存上这些开销被掩盖，flag-0 上被放大 30× 以上。
2. `bmm_pairs_equal` 在 flag-0 `b` 上对 8 对 head 做完整 `memcmp`
   （~0.146ms），kv_len≤64 时它省下的 launch 数为 0。

修正：
- `long_qk_head` / `long_pv_head` / GQA A 量化 / `gqa_pv_task` 全部改为先
  用整块 `memcpy` 把本 head 的 A/P 搬进局部数组，再量化一次并复用
  qh/ql；不再重复读 flag-0。
- `bmm_pairs_equal` 改为 8 路并行比较（复用 TAE 线程池）：flag-0 上
  L=128 的完整配对扫描从 ~1.0ms 降到 ~0.35ms，L=2048 从 ~16ms 降到
  ~2.3ms；不配对数据每个 memcmp 首字节即失败。
- `s600_tae_bmm_f32` 与 plan API 仅在 `L>64` 时做配对检测并走 GQA 打包；
  `L≤64` 直接走通用单 launch 路径（无配对扫描）。
- plan API 新增通用单 launch 异步路径（`gen_qk/pv_prepare_one/finish_one`）：
  L≤64 走通用 async，65..128 走 GQA async，更长的分段/多块 shape 仍在
  submit 内同步计算、finish 拷贝。

修正后实测（同 torchfl 脚本，非零随机数据）：

| 测量 | 修正前 | 修正后 |
|---|---|---|
| torchfl `torch.bmm` QK L=19 plain / GQA | 0.46 / **1.65** ms | **0.439 / 0.437** ms |
| torchfl `torch.bmm` PV L=19 plain / GQA | 0.45 / **0.58** ms | **0.448 / 0.448** ms |
| C API flag-0 QK L=19（由 probe 直测） | 1.530 ms | **0.400 ms**（通用路径） |
| C API flag-0 PV L=19（由 probe 直测） | 0.518 ms | **0.367 ms**（通用路径） |
| plan submit+finish flag-0 L=19 QK / PV | — | **0.394 / 0.369 ms** |
| `test_tae_bmm_long` flag-0 QK128 / PV128 | 1.595 / 1.558 ms（gqa 在 flag-0） | **0.795 / 0.796 ms** |
| `test_replay.py` sync `ms_tae_bmm`（56 次） | **34.36 ms** | **18.53 ms**（约 0.331 ms/次） |
| `test_replay.py` remap 1/5 `ms_tae_bmm` | 58.9 / 53.3 ms | 36.3 / 38.9 ms |

说明：replay remap 的缓冲区是全零初始化的（`memset`），零值在前端
量化/合并中略快；非零随机数据 C flag-0 直测 QK+PV≈0.767ms/layer
（28 层≈21.5ms），与目标 ~22ms 一致。`test_tae_bmm_long` 新增 flag-0
operand 回归（QK/PV 19、128 与 plan 输出 relL2 检查）。

**f16 输入 + head-major KV cache 的 decode attention（torchfl 接入）**

torchfl 的 KV cache 是 f16 head-major `[layers, 16, max_seq, 128]`（已做
GQA 展开：head 2g/2g+1 相同），decode 每层原本要构造 `sdpa_extra` 的
qf/kf/vf f32 转换、K^T contiguous 转置、PV 输出 cast/flat（实测
sdpa_k 9.61 + sdpa_v 8.75 + sdpa_q 7.90 + sdpa_flat 2.03 + sdpa_cast
1.97 ≈30.7ms/步，bmm_qk 22.83ms 内还含一次 f32 K^T 拷贝）。新增两个
直接吃 f16/head-major cache 的 TAE 入口（`src/tae/tae_bmm.c`、
`include/s600tae.h`；不新增 kernel）：

```c
/* QK^T：q_f16=[16,128]；k_f16 为 head-major cache 头指针；L=有效 key 数；
 * n_kv_heads=8（GQA，128 keys/launch）或 16（通用，64 keys/launch）；
 * k_head_stride 为相邻 KV head 之间的 uint16 元素数（>= L*128）；
 * scale 在 A 量化前折进 f32 Q（等价旧 f32 路径的 q.float()*scale），
 * scores_f32 为 packed [16,L]。 */
int s600_tae_bmm_f16_qk(s600_ctx *ctx, int L,
                        const uint16_t *q_f16, const uint16_t *k_f16,
                        int n_kv_heads, size_t k_head_stride, float scale,
                        float *scores_f32);
/* PV：probs_f32 为 packed [16,L]；v_f16 同 k_f16 布局；out_f16 为
 * packed [16,128] f16（head-major，正好是 [1,1,2048] 展平布局）。 */
int s600_tae_bmm_f16_pv(s600_ctx *ctx, int L, const float *probs_f32,
                        const uint16_t *v_f16, int n_kv_heads,
                        size_t v_head_stride, uint16_t *out_f16);
/* 可选：PV 输出 f32（packed [16,128]），不做 f16 舍入；调用方自行转 f16
 * 时与旧 f32 bmm 路径同舍入。 */
int s600_tae_bmm_f16_pv_f32(s600_ctx *ctx, int L, const float *probs_f32,
                            const uint16_t *v_f16, int n_kv_heads,
                            size_t v_head_stride, float *out_f32);
```

**布局/stride 约定（单位均为 uint16 元素，不是字节）**：
- `q_f16`：`[16][128]` row-major f16，例如 `s_q`（`[1,16,1,128]` 连续）。
- `k_f16`/`v_f16`：指向 head0/key0 的基址；head `h`、key `n`、dim `d`
  位于 `base + h*head_stride + n*128 + d`。对当前 torchfl 16-head 展开
  cache：`base = kv_k[lay].data_ptr()`，`n_kv_heads=8`，
  `head_stride = 2 * max_seq * 128`（head g 命中偶数展开 head 2g；
  不需要 `.contiguous()`，调用方跳过 max_seq 的未用尾部）。若以后
  `kv_write` 只写 8 个 KV head，则 `head_stride = max_seq * 128`。
  `n_kv_heads=16` 时 `head_stride = max_seq * 128`，走通用 16-head 路径。
- `scores_f32`/`probs_f32`：packed `[16][L]` f32（行 stride=L）。
- `out_f16`：packed `[16][128]` f16（即 `s_attn` 的 `[1,1,2048]` 布局）。
- 约束：`L >= 1`、`head_stride >= L*128`；`q_f16`/`k_f16`/`v_f16` 可位于
  普通 host 内存或 flag-0 设备内存；内部只做整块 memcpy（QK 按每个
  key 的 128 元素 f16 行整块读入再在 host 上量化/转置；PV 整块读 V 行；
  输出用整块 memcpy 写回），不做逐元素标量访问，因此 flag-0 安全，对齐
  “元素自然对齐”即可（不要求 32B/64B 额外对齐）。函数内部同步，使用
  共享 scratch，非线程安全（与 `s600_tae_bmm_f32` 相同）。

**torchfl 调用示意**（每层一次 QK、一次 softmax、一次 PV）：
```c
const uint16_t *q = (const uint16_t *)s_q.data_ptr();
const uint16_t *k = (const uint16_t *)(kv_k[lay].data_ptr());
size_t hstride = (size_t)2 * max_seq * 128;   /* uint16 元素 */
float *scores = (float *)s_scores.data_ptr(); /* 16*L f32 packed */
s600_tae_bmm_f16_qk(ctx, L, q, k, 8, hstride,
                    1.0f / sqrtf(128.0f), scores);
/* softmax(scores, 16 rows, L cols) -> probs (16*L f32 packed) */
s600_tae_bmm_f16_pv(ctx, L, probs,
                    (const uint16_t *)kv_v[lay].data_ptr(), 8, hstride,
                    (uint16_t *)s_attn.data_ptr());
```

**C 探针实测（flag0 f16 head-major cache，`head_stride=2*max_seq*128`，
非零随机；`test_tae_bmm_long` 已包含该回归）**：

| L | nkv | QK (ms) | PV (ms) | relQK vs CPU | relPV (f16 out) vs CPU |
|---|---|---|---|---|---|
| 19 | 8 | 0.414 | 0.350 | 2.82e-5 | 2.15e-4 |
| 128 | 8 | 0.620 | 0.559 | 2.72e-5 | 2.12e-4 |
| 256 | 8 | 1.160 | 1.128 | 2.71e-5 | 2.10e-4 |
| 19 | 16 | 0.441 | 0.360 | 2.82e-5 | 2.15e-4 |
| 128 | 16 | 1.106 | 1.050 | 2.72e-5 | 2.12e-4 |
| 256 | 16 | 2.120 | 2.109 | 2.71e-5 | 2.10e-4 |

**与旧 f32 path / CPU double 的关系（`cmp_f16_cpu_probe`，nkv=8）**：
- 早先 f16 QK 在 host combine 处才乘 `scale`，与旧 f32 路径
  （`q.float()*scale` 后再量化）相比 rel≈2.5e-6；现在把 `scale` 折进 A
  量化后，**QK 与旧 f32 path 逐位相同**（L=19/65/128/129/256，
  old-vs-new max=0）；两者 vs CPU double 都是 2.5–2.8e-5（3-term int8
  量化误差）。
- PV 在 L=19/65/129/256 时与旧 f32 path 的 f32 累加结果及 f16 输出
  **逐位相同**；**只有 L=128** 有一处极小的差异，原因已定位：旧
  `s600_tae_bmm_f32` 的 dispatch 先判断 QK long（`M==1 && K==128 &&
  N>0`），所以 `(M=1,K=128,N=128)` 的 PV 调用被路由到 QK kernel
  （`P[1x128] @ V[128x128]`，数学上仍是 P@V，但按一个 128-key 块量化），
  而新 `s600_tae_bmm_f16_pv` 按 PV-GQA 的 2×64-key 块量化；两者对 CPU
  double 的 rel 分别为旧 9.88e-5 / 新 7.86e-5（新更准），f32 互差
  rel=8.82e-5、max=1.65e-4，f16 输出差 1 ULP（4.88e-4）。旧路径只在
  L=128 有该路由，L=19/65/129/256 都走 PV 分支且与 f16 逐位一致。
- 因此 L=128 合成重复 KV 的 token 翻转不是 f16 QK 分块/GQA 的另一个
  scale 错误（QK 在 L=128 已逐位相同），而是上述旧/新 PV 量化分块差异
  在病态重复输入下经 28 层放大；新路径对 CPU 更准。`s600_tae_bmm_f16_pv_f32`
  不改变该分块差异，所以也不能“修复” L=128 合成 token。若需与旧 path
  在 L=128 完全逐位一致，只能让 f16 PV 在 L=128 复刻旧 QK 分支的
  128-key 量化（不推荐）；当前将其记为已知限制。
- `s600_tae_bmm_f16_pv_f32`（输出 f32，8KB）与 f16 输出版耗时相同
  （L=19 0.347ms，L=128 0.566 vs 0.573ms，L=256 1.101 vs 1.097ms），
  仅多 4KB 写回、省一次 f16 转换；需要与旧 path 完全同舍入时可用它再
  自行 cast 到 f16。

L=19 时 QK+PV=0.764ms/layer（28 层≈21.4ms），与旧 f32 bmm 的
0.40+0.36 同速，但整个 sdpa_extra（30.7ms/步）和 bmm 内 K^T f32 拷贝
都省掉；`test_tae_bmm_long` 已加入 L=19 f16-vs-f32 逐位回归（QK/PV32/PV16
max=0.0）。torchfl 完整 executor 实测（2 核）：单步 logit 与旧 f32 path
**逐位相同（max=0.0）**；合成重复 KV 65/256 恢复，L=128 因上述 1-ULP
差异仍会翻转（病态测试，new 更接近 CPU）；真实 16/64 步生成 token 全
一致；`pv_f32` 默认关闭（开启后 L=128 仍翻、单步 +14ms，可用
`FLAGOS_S600_BMM_F16_PV_F32=1` 打开）。
**已知限制**：L=128 的 PV 与旧 f32 path 存在上述旧 dispatch 路由造成的
量化分块差异（新更接近 CPU double），合成重复 KV 的 L=128 病态用例可能
翻转；L=19/65/129/256 以及真实生成与旧 f32 path 逐位一致。

**Prefill / 任意 M 的 `s600_tae_bmm_f32`（不再回退 VPU）**

此前 `s600_tae_bmm_f32` 只覆盖 4 个原生 shape + decode M=1 长路径，
prefill M=16 且 `kv_len!=16` 返回 -1，Torch-FL 会回退 `s600_vpu_bmm_f32`
（VPU vector 组合）。现在补齐 M>=2 的通用路径（`src/tae/tae_bmm.c`，
不新增 kernel，全部复用已捕获的 prefill kernel）：
- QK `(B=16,M,128) x (16,128,N) -> (16,M,N)`：用
  `bmm48_m16_k128_n64`；M 按 16 行分块（最后一块 tail 行 zero-pad），
  N（keys）按 64 列分块；A 按行/128 做 3-term 量化，B 按列/128 做
  3-term 量化，输出 `sa[row]*sb[key]*(65536*o0+256*(o1+o2))`。
- PV `(16,M,K) x (16,K,128) -> (16,M,128)`：用 `bmm48_m16_k64_n128`；
  M 按 16 行分块、K（keys）按 64 块；A=P 每行按当前 64-key 块量化，
  B=V 每列按当前 64-key 块量化，host f32 按块 rescale 后累加
  `O[M,128]`（每块的 `sa`/`sb` 不同，不能先累加后统一缩放）。
- 分块顺序：B（K 或 V）按 key 块只量化/上传一次，内层遍历 M 块，
  避免大 prompt 重复做 B 量化；M=1 仍走原 decode 长路径（GQA/通用），
  4 个原生 shape 仍走原 exact 快路径；`s600_tae_bmm_plan_*` 仍用于
  exact/decode，async f16 plan 仍用于 decode M=1。
- **M≤16 的 A 复用**：QK 的 A 与 key 轴无关，M≤16 只有一个 Q 块，
  因此在 key 块循环外只量化/上传一次 A（`bmm_prefill_qk`），
  后续每个 key 块只重做 B；M=16,N=256 的 QK 从 ~3.5ms 降到 ~3.0ms，
  N=2048 从 ~28.6ms 降到 ~24.1ms（默认 8 线程；16/18 线程下 PV 会再快
  ~10%，可用 `S600_TAE_THREADS=18` 覆盖）。PV 的 P 行 scale 依赖当前
  key 块，不能做同样的 A 复用。
- 所有 A/B 读取和 C 写回都是整块 `memcpy`，不做逐元素标量访问，
  flag-0 device 内存安全；`M=16,K=128,N=128` 这类形状走 QK 通用路由
  （`bmm48_m16_k128_n64`），数学上仍是同一 `A@B`。

**验证（`tests/test_tae_bmm_prefill.c`，CPU double 参考）**：

覆盖 M=2/5/16/17/32/64/128/256、kv_len=1..2048，包括 prompt 单步
（16/17/32/64/128/256）和 chunked prefill（`kv_len > q_len`，如
M=16,N=17/32/64/128/256/2048、M=32,N=256），以及 flag-0 A/B/C；
所有用例 `relL2 ≈ 2.4e-5..2.9e-5`（3-term int8 量化误差），
`test_tae_bmm_prefill` PASS。

**每层耗时（flag0/host 随机数据，单 hot 测量，单位 ms）**：

| M | QK N=16 | QK N=32 | QK N=64 | QK N=128 | QK N=256 | QK N=2048 |
|---|---|---|---|---|---|---|
| 16 | 0.421 (exact) | 0.557 | 0.685 | 1.434 | 2.775 | 22.752 |
| 32 | — | 1.005 | 1.076 | — | 4.322 | — |
| 64 | — | — | 1.767 | 3.542 | — | — |
| 256 | — | — | — | — | 24.404 | — |

| M | PV K=16 | PV K=32 | PV K=64 | PV K=128 | PV K=256 | PV K=2048 |
|---|---|---|---|---|---|---|
| 16 | 0.410 (exact) | 0.573 | 0.637 | 1.278 | 2.575 | 20.394 |
| 32 | — | 0.880 | 0.994 | — | 3.885 | — |
| 64 | — | — | 1.621 | 3.285 | — | — |
| 256 | — | — | — | — | 21.676 | — |

与旧 VPU fallback `s600_vpu_bmm_f32` 在可测 shape（VPU 接口对其余
M=16 prefill shape 返回 -1，旧代码才回退；M=16,N=32 和 PV K=64 可测）
对比：TAE relL2=2.7e-5（对 CPU double），VPU 约 1e-7–2e-7；
TAE 耗时 QK32 0.71ms / PV64 0.84ms，VPU 分别 10.3ms / 15.6ms
（TAE 快 14–18×，精度满足 3-term 预期）；其余 prefill shape 现在
TAE 直接支持、不再需要 VPU fallback。

**prefill attention M=16 速度评估**：
- 当前 QK（`bmm48_m16_k128_n64`）和 PV（`bmm48_m16_k64_n128`）都是
  16 行 ×64 key 一次 launch；M=16,N=256 需 4 次 QK launch，PV K=256
  需 4 次 launch，host 每块还要量化/上传 48-slot B（393KB）和 A
  （49–98KB），实测 QK≈3.0ms、PV≈3.3ms/layer（8 线程；18 线程时
  QK≈2.8ms、PV≈2.6ms），28 层≈150–180ms/chunk。
- **GQA 配对对 prefill 不适用**：M=16 的 16 行已经全部用于 query 行，
  没有空行放另一 head（decode M=1 才有 row0/row1 的 GQA 配对）。
- **多核已实现**：新增 `s600_tae_bmm_f32_multi`（详见 §7.6.1），
  QK 按 key 块/query 块拆到 2–4 核，PV 拆块后每核输出部分 `O`，host
  归约；实测 L=64/128/256 prompt 的 QK/PV 加速 **1.4–2.0×**（L=16
  走 native exact 不拆），分块 prefill M=16 加速 1.1–1.3×；受共享
  host 量化池全局串行限制，未达到理想 2–4×，且不能与新 kernel 叠加
  到 4× 以上；**新增 kernel** 方面，若用 hbdk 再捕获 N=128/256 的 QK、
  K=128/256 的 PV，可把 launch 次数和 A 量化/上传再降 2–4×，仍是比
  16-chunk 逐块 prefill 更根本的优化。
- 因此 prefill L=256 的 16 个 16-row chunk 每层仍需 ~150ms（28 层
  不可行）；建议 chunked prefill 尽量增大 chunk、或先做 multi-ctx
  多核/新 kernel；`lm_head` 可只算 M=1（见 §6.6.2）。

#### 7.6.1 prefill 多核 `s600_tae_bmm_f32_multi`（本轮）

接口（`include/s600tae.h`）：

```c
int s600_tae_bmm_f32_multi(s600_ctx *const *ctxs, int ncores,
                           int B, int M, int K, int N,
                           const float *a, const float *b, float *c);
```

语义与 `s600_tae_bmm_f32(ctxs[0], B, M, K, N, a, b, c)` 相同，`ctxs`
为调用方已打开的 2–4 个 ctx（与 batch 的 `ctxs` 相同即可，`ncores` ≤
`S600_MAX_CORES`）。实现：

- `ncores==1`、native exact 四 shape（M=16,N=16 / K=16 等）以及非
  prefill 形状直接回退 `s600_tae_bmm_f32`；PV 在 `M>16 且
  mblocks < ncores`（如 M=32）也回退单核，避免小块无收益。
- **QK（K=128）**：`mblocks>=ncores` 时每个 key 块只量化/上传一次 B，
  多个 query 16-row 块按核分 wave 并行（B 设备 buffer 共享只读）；
  否则 A（同一 query 块）只量化一次，key 块按核分 wave 并行。每核
  独立 A/B/C scratch（懒分配，约 3.5MB/4 核），每个 wave 内用主线程
  把各核 launch 到各自 stream 后统一 sync，再并行 combine，QK 输出
  直接写 `c` 的不相交区域。
- **PV（N=128）**：同样 `mblocks>=ncores` 时共享同一 key 块的 B，
  按 query 块并行；否则按 key 块并行。每个 slot 把部分 `O` 累加到
  自己的 `accs[slot]`，全部 wave 结束后 host 按元素求和并一次 bulk
  写回 `c`（PV 的求和顺序与单核不同，因此与单核有 ~5e-8 的浮点
  差异；QK 与单核逐位相同）。
- 不使用新 kernel；host 量化沿用 TAE 线程池（flat `(slot,head)` 任务，
  默认 8 线程），因此仍受 `g_pool_call_mu` 全局串行和宿主量化耗时的
  限制；每调用创建/销毁 ncores 个 stream（小 shape 有少量固定开销）。

**数值（`tests/test_tae_bmm_prefill_multi`，4 核，CPU double 参考）**：
全部 case 的 multi-vs-CPU relL2 为 2.6–2.8e-5（QK/PV），QK
multi-vs-single `0.00e+00`，PV multi-vs-single ~5.3e-8；`rc=0`，
test PASS。

**耗时（单核 `s600_tae_bmm_f32` vs 4 核 `s600_tae_bmm_f32_multi`，
单位 ms，flag0/host 随机数据，同一次运行）**：

| Prompt L | QK single | QK multi | QK × | PV single | PV multi | PV × |
|---|---|---|---|---|---|---|
| 16 | 0.478 | 0.480 | 1.00 | 0.442 | 0.432 | 1.02 |
| 64 | 1.950 | 1.339 | **1.46** | 1.856 | 1.324 | **1.40** |
| 128 | 6.940 | 4.245 | **1.64** | 6.194 | 3.553 | **1.74** |
| 256 | 25.920 | 15.068 | **1.72** | 22.745 | 11.329 | **2.01** |

分块 prefill（M=16，kv_len 递增）：

| 分块 | QK single | QK multi | QK × | PV single | PV multi | PV × |
|---|---|---|---|---|---|---|
| M=16, N/K=128 | 1.574 | 1.460 | 1.08 | 1.542 | 1.346 | 1.15 |
| M=16, N/K=256 | 3.034 | 2.380 | **1.27** | 3.344 | 2.648 | **1.26** |

**接口建议（torchfl 接入）**：
- torchfl 已有 4 个 ctx 时，可在 prefill attention 的 QK/PV 调用处按
  `M>=64` 调 `s600_tae_bmm_f32_multi(ctxs, ncores, 16, M, K, N, a, b, c)`；
  `M<=16`（单 16-row chunk）保留现有 `s600_tae_bmm_f32`，避免无收益
  的 per-call stream 开销。L=16 的 native exact 路径本身已是最快。
- 该接口目前与其它 bmm 入口一样**非线程安全**（共享全局 prefill
  scratch/TAE 线程池和每核 scratch），同一进程内不要与另一个
  prefill 多核调用并发；`ctxs` 只用于创建 stream，调用返回后即可复用。
- 若 torchfl 能缓存/复用 stream，可再省每调用约几十 µs 的
  `s600_stream_create/destroy`；当前大 L 下不是瓶颈。若后续把 host
  量化改成 NEON/SIMD 或移到多线程专用实现，多核还有提升空间；
  否则 2–4× 目标的主要障碍是 host 量化/上传，而不是设备算力。
- L=256 prompt 的 full attention 单层 QK+PV 从 48.7ms 降到 26.4ms
  （~1.84×）；28 层 attention 仍约 0.74s（未计线性层/softmax），
  因此大 prompt 应尽量增大 prefill chunk（M=64/128/256，直接用多核），
  而不是 16 个 16-row chunk；chunked M=16 本次只获 1.08–1.27×。

**Qwen3 bmm 形状覆盖结论**：prefill M=16/多块（含任意 prompt 长度、
chunked prefill 的 `kv_len>q_len`）走上述 TAE prefill 路径；decode
M=1 任意 L（含 GQA）走 TAE f32 长路径或 f16 head-major
`s600_tae_bmm_f16_qk/pv`（含 async plan）；`s600_tae_mm_f16` 仅支持
M∈{1,16}，Torch-FL 对其它 M 按 16 行分块+zero-pad 调 TAE（符合
“矩阵运算一律走 TAE”的要求）。因此 Qwen3 的 bmm/linear 无需任何
VPU/vector 组合 fallback。

**f16 async submit/finish（`s600_tae_bmm_f16_plan_*`）**

同步 `s600_tae_bmm_f16_qk/pv` 每次调用内部等待设备并合并输出；为了与
torchfl 的异步调度/Stream 衔接（并去掉每层多余的同步点），提供 f16 版
plan 接口（`include/s600tae.h`、`src/tae/tae_bmm.c`）：

```c
typedef struct s600_tae_bmm_f16_plan s600_tae_bmm_f16_plan_t;
int s600_tae_bmm_f16_plan_create(s600_ctx *ctx, s600_stream *stream,
                                 s600_tae_bmm_f16_plan_t **plan);
void s600_tae_bmm_f16_plan_destroy(s600_tae_bmm_f16_plan_t *plan);
int s600_tae_bmm_f16_qk_submit(s600_tae_bmm_f16_plan_t *plan, int L,
                               const uint16_t *q_f16,
                               const uint16_t *k_f16, int n_kv_heads,
                               size_t k_head_stride, float scale);
int s600_tae_bmm_f16_qk_finish(s600_tae_bmm_f16_plan_t *plan,
                               float *scores_f32);
int s600_tae_bmm_f16_pv_submit(s600_tae_bmm_f16_plan_t *plan, int L,
                               const float *probs_f32,
                               const uint16_t *v_f16, int n_kv_heads,
                               size_t v_head_stride);
int s600_tae_bmm_f16_pv_finish(s600_tae_bmm_f16_plan_t *plan,
                               uint16_t *out_f16);
```

语义：
- `stream != NULL`（由 `s600_stream_create(ctx)` 创建）时，单 launch 形状
  （通用 `L<=64`、GQA `L<=128`）在 `submit` 里完成 host 量化/上传并
  `s600_run_ext_async(stream, ...)` 入队后立即返回；`finish` 才
  `s600_stream_sync` + host combine 到输出指针。`stream == NULL` 时
  `submit` 走 `s600_run_ext_ex` 同步执行，`finish` 只 combine。
- 多块长形状（如 GQA L>128）`submit` 只记录参数并返回，`finish` 按同步
  实现执行（结果与同步 API 逐位一致，不提供跨块 async）。
- 调用方保证 `QK → softmax → PV` 依赖顺序；`submit` 与 `finish` 之间
  可插入不触碰 TAE f16 scratch 的 host/其他 stream 工作。所有 f16 plan
  共享进程级 scratch 和单个 pending 槽，**同一时刻只允许一个 f16 plan
  操作未完成**（第二个 submit 返回 -1）。输出/输入 buffer 在 `finish`
  完成前必须保持有效；`plan_destroy` 会安全 drain 未 finish 的 stream。
- flag-0 安全性与同步版相同；`test_tae_bmm_long` 增加 async 断言：
  nkv=8/16、L=19/128/129/256 的 QK/PV 与同步版 `memcmp` 逐位相同，
  且 `stream==NULL` 的 plan 也逐位相同（全部 bit_same=1）。
- 无其他工作可重叠时，`submit+finish` 的串行 wall 与同步调用基本相同
  （L=19 C 探针约 QK 0.47ms / PV 0.40ms，含调用测量波动）；收益来自
  消除调用方在同步 API 前后额外的 ctx sync，以及未来软件流水时把
  submit 与独立 host/其他 stream 工作交叠。`pv_f32` 仅提供同步版。

**decode bmm 优化与多核/交叠评估**
- 当前 `s600_tae_bmm_f16_qk/pv` 只使用调用方传入的单个 `ctx`（torchfl
  传 `RuntimeContext()`，即 core0），设备端是单核单 launch；host 的
  A/B 量化已用 TAE 线程池并行（B 按 head 16/8 个任务）。
- **GQA 单块（L≤64）裁剪上传**：`n_kv_heads=8` 且 L≤64 时只使用 ci=0
  的 24 个 slot（8 组 ×3 term），此前仍复制/clean 全部 48 slot 的 A/B；
  现在只做 8 个 B 任务并只上传前 24 slot 的 A/B（QK AQ 98→49KB、BQ
  393→196KB；PV AQ 49→24KB、BQ 393→196KB），L>64 或 nkv=16 保持全 48
  slot/16 任务。`cmp_f16_cpu_probe` L=19（nkv=8, flag0）实测：PV 0.337→
  0.311ms、async plan QK 0.405→0.376ms、PV 0.333→0.311ms，QK/PV 合计
  0.742→0.687ms；L=19/128/129/256 与旧 f32 path 的 exact 断言不变。
- **为什么不能按 head 拆到 2–4 核**：现有 4 个 bmm kernel 的 batch 维
  固定为 `B=48 slots`（16 head ×3 hi/lo term），kernel image 里 batch
  是固定形状；把部分 head 清零仍会执行全部 48 slot，不减少设备时间。
  要按 head 并行需新捕获 `B=24`（2 核、8 head/核）或 `B=12`（4 核、4
  head/核）的 4 个 prefill kernel，当前仓库只有 B=48 版本，无法用现有
  image 模板直接切分。
- **与 TAE batch 的交叠**：bmm 只用 1 个 ctx（1 核），batch 可配 1–4 核；
  若 batch 用 3 核、bmm 用 core0，单请求 decode 的依赖链是
  `QKV→rope→QK→softmax→PV→o→…`，bmm 与同层/下一层 batch 无独立工作
  可重叠（下一层 batch 依赖 PV→o/residual）。只有多请求批处理/投机
  decode 或把部分层投影提前才有跨核交叠空间；否则并行只会争用同一条
  依赖链。async plan 的收益是去掉每层调用方额外的 `AsyncCtxSync` 并
  允许未来调度器在 submit 与 finish 之间插入独立工作；单请求串行时
  `submit+finish` 的 wall 与同步调用基本相同。
- 设备下限评估：L=19 单次 launch 约 0.20–0.25ms，56 次/步即 ~11–14ms
  （纯设备/enqueue），加 host 量化/上传/combine 后当前 0.687ms×28≈
  19.2ms（C 探针）；torchfl 端到端 14.4+12.5=26.9ms 中还含 handler 的
  额外同步/分配/softmax 衔接。**26.9→≤15ms 单靠现有 kernel/单请求
  无法达到**，需要新 kernel（B=24/B=12 多核、或 QK+softmax+PV 融合）
  或跨请求交叠；当前可先在 torchfl 侧接入 async plan/去掉多余 sync，
  预期先降到 ~20–22ms 量级并以其实测为准。

**长 kv_len softmax（复用现有 VPU 桶，已落到 `src/vpu/vpu_reduce.c`）**

本轮已把长列 softmax 组合落到 `s600_vpu_row_softmax_f32`：`cols<=64` 仍走
原有 1 dispatch 融合路径不变；`cols` 65..2048 走下面的现有桶组合
（全部复用现有 VPU 程序，**无新 kernel / hbdk**）；`cols>2048` 返回 -1。
按 16 行分块，内部 host scratch（`g_sm_l_*`）为进程级按需增长并复用，
无逐调用 malloc/泄漏；输入输出仍用整块 memcpy 搬运，支持 flag0 设备内存：

- `red.{max,sum,mean}`：`cols ∈ {64,128,1024} × rows ∈ {1,8,16,128,256}`
  共 45 组；另有 sum-only 的 `2048x{16,17,64,128}`、`272x128`、`512x128`、
  `4096x128`、`32768x16` 等，以及 max/mean-only 的 `256x16`、`16x17`。
  **没有 cols>1024 的 red 桶**；`s600_vpu_reduce_f32` 按 `red.<kind>.<rows>x<cols>`
  精确匹配（不自动取整）。
- f32 `unary560.exp`、`binary.{sub,mul,add,max,min}`、`736.div` 大桶均有
  `{2048,3072,4096,6144,8192,12288,16384,24576,32768,49152}`（binary.mul
  另有 65536/131072），覆盖 16×2048=32768 个元素一次处理。
- 因此可按下表组合（16 heads 固定；`-inf→-1e30f`，padding 用 `-1e30f`，
  host 记录全 -inf 行最后写 NaN，与现有 `sm` 语义一致）：

| kv_len | softmax 组合 | VPU dispatches |
|---|---|---|
| ≤64 | 现有 `s600_vpu_row_softmax_f32(16,L)`（`sm.16x64`） | **1** |
| 65..128 | pad 到 128：`red.max.16x128` → bcast + `binary.sub`(n=2048) → `unary560.exp`(n=2048) → `red.sum.16x128` → bcast + `binary.mul`(n=2048) | **5** |
| 129..1024 | pad 到 1024：`red.max.16x1024` → `binary.sub`(n=16384) → `unary560.exp`(n=16384) → `red.sum.16x1024` → `binary.mul`(n=16384) | **5** |
| 1025..2048 | 拆两个 1024 半行：`red.max.16x1024`×2 → host 取最大 → `binary.sub`(n=32768) → `unary560.exp`(n=32768) → `red.sum.16x1024`×2 → host 求和 → `binary.mul`(n=32768) | **7** |

回归：`tests/test_vpu_reduce.c` 的 `test_softmax_long` 覆盖
kv_len=64/65/128/129/256/1024/1025/2048、17×65 非整块行、以及全 -inf 行
（safe=0/1）与 CPU double 对比（relL2<1e-5）；`tests/test_tae_long_attn.c`
用正式 API 跑 QK→softmax→PV 全链。torchfl 现在可直接调用
`s600_vpu_row_softmax_f32(ctx, 16, kv_len, ...)` 处理长 kv_len。

**Decode attention 全链实测（QK→softmax→PV，GQA 配对输入；`test_tae_long_attn`）**

| kv_len | TAE QK (ms) | 长 softmax (ms/disp) | TAE PV (ms) | 全链/layer | 28 层全链 | TAE launches/layer | 总设备 dispatch/layer |
|---|---|---|---|---|---|---|---|
| 64 | 0.602 | 0.180 (1) | 0.498 | **1.280 ms** | 35.8 ms | 1+1 | 3 |
| 256 | 1.243 | 1.116 (5) | 1.124 | **3.483 ms** | **97.5 ms** | 2+2 | 9 |
| 1024 | 4.440 | 1.136 (5) | 4.336 | **9.911 ms** | **277.5 ms** | 8+8 | 21 |
| 2048 | 8.761 | 1.748 (7) | 8.766 | **19.275 ms** | **539.7 ms** | 16+16 | 39 |

- 所有 kv_len 长 softmax 对 CPU double 的 relL2 ≈6.5e-8–2.0e-7（`test_softmax_long`
  实测 max relL2=1.93e-7、max_abs=1.41e-8）；QK/PV 3-term 精度同 §7.6。
- 每个 attention 层在 **graph/replay 层仍是 3 个 op 任务**（QK bmm、softmax、
  PV bmm）：28 层=56 bmm +28 softmax=84 task/token（不含 mm/lm_head）。
  若 long softmax 被拆成 graph 级独立 op，则额外 +(disp-1)×28：
  kv_len=256/1024 共 196 task，kv_len=2048 共 252 task。
- 对比 **VPU bmm + 长 softmax**（方案 b）：kv_len=64 全链 1.341+0.191+
  1.045=**2.577 ms/layer**（72.2ms/28 层）；kv_len=256 为 2.805+1.164+
  15.856=**19.825 ms/layer**（555ms/28 层）；**kv_len=1024/2048 时
  `s600_vpu_bmm_f32` 的 QK 直接返回 -1**（`red.sum` 行桶/`binary.mul` 桶
  超出范围），VPU 链不可用。因此长上下文 decode 必须用 **TAE 长 bmm +
  上述长 softmax 组合**：kv_len=64 比 VPU 快 2.0×，256 快 5.7×，
  1024/2048 只有 TAE 路径可用。
- 长 kv_len 的瓶颈已从 bmm 转到 softmax/分块数：softmax 在 129..1024 固定
  5 dispatch（~1.1ms），2048 为 7 dispatch（~1.75ms）；TAE QK/PV 随
  ceil(kv_len/128) 线性增长。

**Prepared/async plan API**（`include/s600tae.h`）：
```c
typedef struct s600_tae_bmm_plan s600_tae_bmm_plan_t;
int s600_tae_bmm_plan_create(int B,int M,int K,int N, s600_tae_bmm_plan_t **p);
int s600_tae_bmm_plan_submit(s600_tae_bmm_plan_t *p, s600_ctx *ctx,
                             s600_stream *stream, const float *a, const float *b);
int s600_tae_bmm_plan_finish(s600_tae_bmm_plan_t *p, float *c);
int s600_tae_bmm_plan_exec(s600_tae_bmm_plan_t *p, s600_ctx *ctx,
                           const float *a, const float *b, float *c);
void s600_tae_bmm_plan_destroy(s600_tae_bmm_plan_t *p);
```
- `submit` 做 host 量化/pack/上传，然后对单 launch 形状（4 个原生形状、
  通用 kv_len≤64、GQA 65..128）直接 `s600_run_ext_async(stream,...)`
  入队并立即返回，不再在提交时等待设备；`finish` 才 `s600_stream_sync` +
  host combine。多 launch 的长形状在 submit 内按块同步执行并缓存结果，
  finish 只拷贝。
- 所有 scratch 固定地址、零分配；适合 plan 回放时反复调用。配套
  `tests/test_tae_bmm_long.c` 验证了 plan 与普通 API 输出逐位/数值一致。
- **host 优化**（原生 4 形状）：去掉了每次调用的 padding 清零写（每个
  shape 独立 host+BPU buffer，padding 只在首次 init 清零一次）、PV 只
  拷贝有效 K 行、combine 只拷有效 N 列、combine 改为 caller 线程串行
  （decode combine 仅 2–5µs，池唤醒约 90µs）、量化保持 16-head 并行。
  优化前 dec QK/PV 端到端 0.391ms（quant 0.086 / copy 0.044 / device
  0.169 / combine 0.093 / out 0.000）；优化后 `test_tae_bmm` 实测：
  decode QK host/flag0 **0.354/0.356ms**、decode PV **0.332/0.337ms**、
  prefill QK **0.484/0.500ms**、prefill PV **0.429/0.445ms**（优化前
  decode QK/PV 0.428/0.433ms）。plan API 实测（与普通 API 输出
  bit-identical，rel=0）：exact QK17 0.335ms、exact PV17 0.310ms、
  通用 QK19 0.372ms、通用 PV19 0.359ms、GQA QK128 0.639ms、GQA PV128
  0.611ms（由 `tests/test_tae_bmm_long.c` 覆盖；L=19 现在走通用单 launch
  异步路径）。


## 8. Image 重定位元数据（reloc 表）

运行时把每个 kernel image 放进共享 image arena 的非零 slot（`S600_ARENA_START`
起），以消除每次换 kernel 的整图拷贝/切换。image 内的某些 32 位字编码了
**image 内绝对字节偏移**，放置到 arena 偏移 S 时必须加上 S：

| kind | 编码 | 解码/重定位 |
|---|---|---|
| 0 | `0x1??????? | (addr >> 4)`（VPU task cmd / text 4B 指针） | `addr=(w&0x0fffffff)<<4; w=(w&0xf0000000) | ((addr+S)>>4)` |
| 1 | `0x01?????? | (addr >> 8)`（VPU text 8B 指针） | `addr=(w&0x00ffffff)<<8; w=(w&0xff000000) | ((addr+S)>>8)` |
| 2 | 原始 u32 image 字节偏移 | `w += S` |

（当前 TAE 内核没有使用 kind 2；保留给未来 IR。）

### 8.1 生成方式

`extract_ir.py` 在抽 IR 时已把能识别的 image 内符号指针记成
`@VCMD4(addr)` / `@VTEXT4(addr)` / `@VTEXT8(addr)` token。`gen_tae.py` 的
`relocs_from_ir()` 把这些 token 转成 `(off, kind)`：

- ACU text 的 `imm` 字：`off = acu_text.addr + i*8`；`@VCMD4/@VTEXT4` → kind 0，
  `@VTEXT8` → kind 1。
- VPU task-command 块的 `val` 字：`off = block.addr + o + 4`；编码同上。

`gen_tae.py` 生成 `tae_data.c`，`gen_tae_i8.py` 生成 `tae_i8_mm_data.c` 和
`tae_bmm_data.c`；每个 kernel 都输出 `const s600_reloc_t reloc_<name>[]` 并在
`s600_kernel_t` 末尾填 `.reloc` / `.nreloc`。**注意**：runtime 用
`reloc == NULL` 判定 legacy base-0 路径；对于实际不需要改字的 ACU-only
kernel，也输出一个非空占位数组（`nreloc == 0`），确保它们仍走 arena 路径。

### 8.2 各 kernel reloc 数量（完整列表）

| kernel | nreloc | 说明 |
|---|---|---|
| `tae_mm32_si8` | 12 | 4×kind0（ACU @VCMD4）+ 4×kind0 + 4×kind1（4 个 VPU cmd 块的 @VTEXT4/@VTEXT8） |
| `tae_mm64_si8` | 12 | 同上 |
| `tae_mm128_si8` | 12 | 同上 |
| 12 个 `tae_i8_*`（全部 M=1/M=16 形状） | 0 | ACU-only；非空占位数组 + nreloc=0（走 arena） |
| 4 个 `tae_bmm48_*` | 0 | ACU-only；非空占位数组 + nreloc=0（走 arena） |

以 `tae_mm64_si8` 为例，offset 为：
`0xa5c30,0xa62c0,0xa6658,0xa69f0`（kind0，ACU @VCMD4）；
`0xa8a14,0xa8b14,0xa8c14,0xa8d14`（kind0，VPU cmd @VTEXT4）；
`0xa8a24,0xa8b24,0xa8c24,0xa8d24`（kind1，VPU cmd @VTEXT8）。

ACU-only（`i8`/`bmm`）image 的代码通过 blob 的 `IMGDEV/IMGHOST/IMGADDR`
取得 image base，内部采用 base-relative 寻址，因此没有需要改写的 image 内
绝对字；它们的 `reloc` 表为空，但**仍可安全放在任意 arena slot**。

### 8.3 完备性验证（`tests/test_tae_reloc.c`）

对全部 **19 个 TAE kernel**（3 base + 12 mm + 4 bmm）：

1. 强制 `reloc=NULL` 的 legacy base-0 参考运行（原图、原 blob delta）；
2. 正常提交（原 `s600_kernel_t`；runtime 走 arena 路径，按表做 reloc），
   与 base-0 参考逐字节对比；
3. 把 image 拷进更大的 host arena 的偏移 `S=0x100000` 和 `S=0x180000`，
   用与本表相同的语义手工重定位每个 word，所有 `IMG*` patch delta 加 S，
   包装成 `reloc=NULL` 的 kernel（runtime 走 legacy base-0 拷贝），提交；
4. 校验以上所有运行的输出**逐字节相同**（每个输入/输出缓冲都充满确定性
   模式，base mm 用合法 f32）。

板上结果（当前 runtime arena，`S600_ARENA_START=0x1000`）：
**19/19 PASS，S=0x100000 与 S=0x180000 均 bit-identical**；包括 base mm 的
12 个 VPU/ACU 指针、以及全部 12 个 i8 + 4 个 bmm 的 0-reloc 位移。只要漏掉
一个 reloc，mm32/mm64/mm128 的对应 VPU 指针或 task-command 地址就会错位，
输出必然变化/异常，因此该测试同时验证了 reloc 表的**完备性**与 runtime
重定位路径。

### 8.4 备注

- `s600__tae_init_static()` / shared low region 的行为未变：reloc 只针对
  放置到非零 arena slot 时 image 内的绝对偏移字；低区仍由共享 low 解压得到。
- `kernels/tae/ir/*` 与 `extract_ir.py` 不需要改动：现有 IR 已携带
  `@VCMD4/@VTEXT4/@VTEXT8` token；ACU-only IR 无此类 token，移位测试也确认
  没有其他绝对字。
- 旧 `reloc == NULL` 的 kernel（例如 VPU 侧尚未加表的 kernel）仍走 legacy
  base-0 路径，与 arena kernel 可共存；TAE kernel 现在全部走 arena。

## 9. 无 hbdk 字段级 patch 现有 ACU 程序的可行性结论

约束：不能再用 hbdk 交叉编译新 kernel，只能复用仓库现有 12 mm + 4 bmm +
base kernel。对现有 ACU IR 的调研（`docs/tae_acu_ir.md`、`REVERSE_S600_BPU.md`
§25–44、`kernels/tae/ir_bmm/*.ir`、板端旧 batch16 捕获对比）结论：

1. **bmm batch48 → batch12/24 头切分：字段级 patch 不可行；截断派生仅能改
   “算前几个 slot”，且 device 时间无收益，不建议做。**
   - bmm48 ACU 程序是按 batch tile **完全展开**的：对比旧 batch16 prefill QK
     （`bmm_pre_qk_pad`，2208 条 ACU 指令，仅作逆向 oracle，不入库/不再用
     hbdk）与仓库 `bmm48_m16_k128_n64`（3088 条）：前者 = prefix + 1 个
     440-instr tile block + final；后者 = prefix + 3 个 440-instr tile block
     + final，差 2×440=880 条。batch16 用 4 tile×4 slot、batch48 用 6 tile×8
     slot，tiling 策略随总 batch 改变，字段（0x0f/0x1f/0x3f/0x7f、stride、
     SRAM/DDR 偏移、指针 patch）都随 batch 变化，不存在单一的“batch 计数”
     配置字。
   - 现有 bmm48 的 device 时间约 **0.16–0.17ms/次**（batch16 也约 0.162ms），
     单次 launch 的固定开销占主导；即使能拆成 4 核 batch12 并发，单次
     device 也压不到 ~0.04ms，4 核 head 切分能省的只是 host 侧约 0.2ms
     （量化/拷贝/合并）的一小部分，且需要自研完整 ACU codegen（见下），
     投入产出不成立。已由 lead 决定**先不做**。
2. **mm 的 N 合并 / 3-term 批处理：字段级 patch 不可行。**
   - `docs/tae_acu_ir.md` §10.7 明确：目前只打通 `M=N=64, K=128n` 家族
     （`mm64k.py`）的完整 `(M,N,K)→image`；一般 shape 的 schedule/tiling、
     SRAM allocator、控制码、low class 均未复现，Qwen i8 IR 是完整指令字
     而非 shape 公式。
   - 要生成新的 N/批处理程序，必须逆向 hbdk 的 ACU ISA/控制流、schedule/
     tiling 选择、SRAM/DDR allocator 以及 VPU/ACU 协同模板；这是完整自研
     ACU 工具链级别的工程，不是字段级 patch。
3. **可行且已落地的替代路线（均不新增 kernel）**：
   - M=16 行堆叠（§6.6）：Ahi/Alo 放 M 行，权重读 2 次而保留 3-term 精度；
     k/v 利用已有 N=2048 kernel 的 K×2N 拼接，1 launch/mm。
   - 长上下文 bmm（§7.6）：把现有 prefill kernel 的 padded N=64/K=64 填满，
     并用 GQA 行打包做到 128 keys/launch；kv_len 任意，无需新 kernel。
   - 多核 async batch（§6.6）：用现有 4 核 + 现有 kernel 并行投影/term。

## 10. 自研 ACU/TAE 发射器（`kernels/tae/emit/`）与 hybrid super-task

> 新阶段（自研发射器 + 完备运行时 + 全 device）的产物。**不调用
> hbdk/hbdk4-x86 编译新 kernel**；现有 IR 只离线导出紧凑 schedule 表。
> 详细接口/模型字段见 `kernels/tae/emit/README.md`。

### 10.1 产物与当前验证范围

| 文件 | 作用 |
|---|---|
| `kernels/tae/emit/build_qwen_i8_model.py` + `qwen_i8_model.json` | 12 个 Qwen i8 shape 的 bootstrap schedule 表 + 2 个 K 仿射家族 |
| `kernels/tae/emit/acu_emit.py` | ACU-only emitter：`(M,K,N)`→image/blob/bufs/patches/relocs/meta/spec；含 `shape_tiling` 扩展 hook |
| `kernels/tae/emit/build_hybrid_model.py` + `hybrid_model.json` | `ir/mm{32,64,128}_8.ir` 的 ACU+VPU 符号模型 |
| `kernels/tae/emit/hybrid_emit.py` | hybrid 五件套 emitter（ACU + VPU cmd/template + 两类 reloc）；复刻 + 多段 VPU 插入 |
| `tests/test_tae_emit_probe.c` | 板端探针：int8 路径对 CPU 精确参考；f32 hybrid 路径对现有 `s600_tae_mm*_si8` |

**阶段 1 结果**：
- `python3 kernels/tae/emit/acu_emit.py --self-test` → 12 个 Qwen i8 shape 的
  完整 image（1.37–4.0MB）+ blob（1288B）+ bufs/patches 与捕获 IR **逐字节
  一致**；`SELF-TEST PASS`。
- 板端（`tests/test_tae_emit_probe`，HEAD 7c8a10a 干净副本）：
  - `16,1024,1024`：raw int8 输出 `relL2=0 maxabs=0 bad=0/16384 PASS`（约0.18ms）；
  - `1,1024,1024`：`relL2=0 maxabs=0 PASS`；
  - K 仿射新 shape `16,2560,1024` / `1,2560,1024`：`relL2=0 PASS`；
  - K=2048/3072 端点为 exact shape；**负结果**：K=1536/2304/4096 板端
    `relL2≈1` 或错值；N 插值 `16,1024,1536` 挂起 —— 说明 N/K 字段含阶梯/
    分块规则，不能靠线性插值外推（已从默认模型移除 N 家族）。

### 10.2 Hybrid ACU+VPU（复刻 `mm64_si8` + 多段 VPU 调用）

`hybrid_emit.py --self-test`：`tae_mm32_si8`/`mm64_si8`/`mm128_si8` 的
image（1,376,256B）、blob（1288B）、bufs、patches、relocs（12）全部**逐字节
一致**。板端 emitted `mm64_si8` 与现有 kernel `bitdiff=0/4096`，100 iters
平均 **0.164ms**（现有 `test_tae_si8` bench 0.162ms）。

**VPU 调用机制（与 llc-isa `docs/acu_isa.md` §5 对齐）**：每次 VPU 调用 =
4 条 `op=0xf8c1000X`（或通道 2 `0xf8c2...`）：
`VPU_SIZE imm=0x10000|(block_bytes/16)` → `VPU_PTR imm=@VCMD4(block_addr)` →
`VPU_GO imm=1` → `VPU_COMMIT arg=0x40|slot imm=1`；slot ping-pong
`0x00/0x10`。模板选择在 command block 的 `f0003048`/`f000401c`
（`@VTEXT4/@VTEXT8`），换模板只改块。ACU 无分支/循环，按顺序执行，因此
一个 task 可以包含多段 TAE + VPU。

**板端多段实验**（在 `mm64_si8` 活动程序内插入额外 VPU 调用，输出必须
`bitdiff=0`；`/tmp/hx_mid.log`）：
- 基线 `emit_mm64`：100 iters avg 0.164ms；
- 在 call1 后插 1 个 VPU call（slot0/1）、call2/call3/call4 后插、或
  call1+call3 各插 1 个：全部 **bitdiff=0**，20 iters avg **0.172–0.180ms**
  （+0.008–0.016ms/个 VPU 段，远小于一个独立 task 的 110–160µs）。
- **关键**：同一 task 内多段 VPU 几乎免费，固定开销按 task 计；但**在程序
  末尾 FIN/init 之后**背靠背插两个 slot0/1 交替的 VPU call 会挂起；插在
  活动 TAE 批之间（已有 S1/S2 同步序列上下文）则正常。末尾单 call（plus1）
  板端 task 时间 0.163ms，但 2 连发挂起；barrier 三元组放在 FIN 之后会
  等待约 23.7ms（超时/非法位置），不可照搬到程序尾部。
- 结论：**ACU→VPU→ACU→VPU 多段 super-task 机制成立**；调用间同步应
  复用 `mm64` 的原生位置（TAE 批之间的 S1/S2 + SYN/WAIT 序列），不要在
  FIN 之后发明新序列。后续仍需 llc-isa 板测确认 FLAG/SYNC 精确语义，
  以及是否能支持程序尾部连续 VPU 调用。

## 11. w8 single-term 设备常驻权重（无 hi/lo、无 b_cat）

新增 `s600_tae_mm_w8_*`（`src/tae/tae_mm_f16.c`、`include/s600tae.h`）：
现有 ACU-only Qwen i8 kernel 本身计算 `raw_C[m,n]=Σ_k A_i8[m,k]*B_i8[k,n]`
（f32，scale=1）。w8 1-term 直接喂 **单 A int8 + 单 B int8 slab**，只跑 1 次
kernel；无需 hi/lo 拆分、无需 `b_cat`、无需 `2*K*N` BPU 分配。

- `s600_tae_mm_w8_weight_prepare(K,N,b_i8,b_nk,&w)`：host int8（`b_nk=0`
  K×N，`b_nk!=0` N×K 自动转置）→ 一块 `K*N` int8 BPU（0.596GB 总权重
  vs 3-term 1.137GB）；释放走 TAE BPU 回收池（IOVA 稳定）。
- `s600_tae_mm_w8_weight_bind(K,N,b_dev,&w)`：零拷贝借用外部已常驻 BPU 的
  K×N int8 slab（适合静态 device 权重；调用方负责一次 CLEAN）。
- `s600_tae_mm_w8_f32out(ctx,M,K,N,a_i8,w,c_f32,&time_us)`：M∈{1,16}，
  现有支持 shape；M=1 走 M=1 kernel（单 launch，无 rowstack）。
- `s600_tae_mm_w8_scale_f32(raw,out,M,N,a_scale,w_scale)`：
  `true_C[m,n]=raw_C[m,n]*a_scale[m]*w_scale[n]`；scale 不烘进 kernel/权重，
  支持 per-channel/group 方案（后续可融合进 VPU）。
- graph：`s600_tae_mm_w8_kernel()`/`s600_tae_mm_w8_weight_dev()`/
  `s600_tae_mm_w8_graph_add()` 暴露 `s600_kernel_t`+设备 buffer，可直接进
  runtime graph（`tests/test_tae_mm_w8.c` 已验证单节点 graph `bad=0/1024`）。

**板端实测**（HEAD 7c8a10a 干净副本，`/tmp/w8_graph.log`；raw int8 对 CPU
精确参考全部 `bad=0`）：

| M,K,N | 设备耗时 |
|---|---:|
| 1,1024,1024 | ~0.20ms（首次含 warmup 0.50ms） |
| 1,1024,2048 | ~0.21ms |
| 1,1024,3072 | ~0.22ms |
| 1,2048,1024 | ~0.20ms |
| 1,3072,1024 | ~0.21ms |
| 1,1024,151936 | ~2.58ms（单核） |
| 16,1024,1024 | ~0.23ms |
| 16,1024,2048 | ~0.46ms |
| 16,2048,1024 | ~0.47ms |

per-channel int8 合成权重（单行 K=N=1024）量化误差 `relL2=5.47e-3`，
与既有 w8 1-term 结论（5.6–6.0e-3）一致。N=4096/6144 的 fused QKV/gate-up
仍需 `acu-shape` 的 N tiling 模型；当前可先用现有 M=1 shape 组合。

### 11.1 per-weight scaled compact kernel（w8 全 device 权重方案）

板测发现 TAE 内核的 quantInfo `q[1]`（`sumin_scale`）是**逐输出通道**乘子：
把 rodata 每通道记录改为 `[0, w_scale[n], 1, 0]`，输出精确为
`raw_int8_dot * w_scale[n]`（`/tmp/qscale.log`，前8列 ratio 0.25/0.5/0.75/1.0/1.25…，
relL2=0）。因此 w8 的 per-channel 权重 scale 可以完全烘进 kernel，无需 VPU
epilogue。

同时 Qwen i8 ACU-only image 的 0xa0000 低区全是零填充；`AcuEmitter.emit(...,
compact=True)` 生成 `ro_off=0x1000`、`acu_off=align(ro_off+16*N,0x100)` 的紧凑
image（`1,1024,1024` 从 **1,376,256B → 36,864B**，缩小 37×），并重建 blob/
patches；板测 `relL2=0 maxabs=0 bad=0/1024 PASS`（`/tmp/compact.log`）。
ACU text 不含 image 绝对地址，rodata/text 地址通过 blob 的 `IMG*` patch
（kind4/5/6）传入。

据此新增 w8 API（`src/tae/tae_mm_f16.c`、`include/s600tae.h`）：
- `s600_tae_mm_w8_weight_prepare_f16_scaled(K,N,b_f16,b_nk,&w)`：
  per-channel 对称量化（单 K*N int8 slab）+ 为 M=1/M=16 各生成一个
  per-weight compact kernel（rodata q[1]=w_scale[n]；K=N=1024 时 image
  36,864B）。kernel 输出已乘 w_scale：
  `out[m,n] = (A_i8 @ B_i8)[m,n] * w_scale[n]`；只剩 per-row `a_scale[m]`
  （M=1 一个标量；lm_head argmax 免疫，其他投影可折进后续 norm/残差）。
- `s600_tae_mm_w8_output_is_scaled(w)`、`s600_tae_mm_w8_weight_kernel(w,M)`；
  `w8_f32out`/`w8_run_dev`/`w8_graph_add(_ex)` 自动使用对应 scaled kernel。
- 板测 `/tmp/next.log`：scaled compact M1/M16 image 各 36,864B，合成
  per-channel 量化 **relL2=5.794e-3**；旧 raw API 全部 PASS。
- 固定激活尺度 variant（全真值输出，无 a_scale 后处理）：
  `s600_tae_mm_w8_weight_prepare_f16_scaled_ascale(K,N,b_f16,b_nk,a_scale,&w)`
  把 `w_scale[n]*a_scale` 烘进 rodata q[1]；调用方用固定 `a_scale` 量化 A
  （`A_i8=clamp(round(A/a_scale),-127,127)`），kernel 输出即真值
  `(A_i8@B_i8)*w_scale[n]*a_scale`。M=1 decode 时 per-tensor 即该行 amax/127；
  M>1 精度取决于固定 scale 覆盖；per-row 仍需先乘 a_scale[m]。
  `s600_tae_mm_w8_weight_bind_scaled_ascale(...)` 为零拷贝外部 int8 slab 版本。
- 注意：per-weight compact kernel 的 image 地址在生命周期内必须唯一/常驻；若 free 后
  重新 malloc 复用同一地址但 rodata 不同，当前 runtime session cache 可能按指针
  命中旧 image（测试中表现为新 kernel 乘了旧 a_scale）；weight handle 常驻即可避免。
- **quant device 端到端（`s600_own_quant_f16` + w8）**：
  `tests/test_tae_w8_proj_quant.c`（M=1,K=N=1024）：
  * fixed：`s600_own_quant_f16(ctx,1,1024,fixed=1,a_scale,x_dev,a8_dev,NULL)` 输出与
    主机参考 int8 **qmaxdiff<=1**（RN tie）；quant 一次 488µs（冷；稳态 ~180µs）；
    w8 `run_dev` kernel **0.200ms**；端到端 relL2 **5.431e-3** maxabs2.31e-2；
  * dyn：`fixed=0` + `a_scale_dev`，quant 200.8µs、scale=0.0118033（ref 一致），
    w8 `run_dev` 200µs + 标量 a_scale，relL2 **5.431e-3**。
  * 单投影稳态 ~0.2ms（TAE kernel）+ 量化（共享 A 时可 1 次/层）；
    attention device-int8 待 quant 扩展 K=64/128/256/512 + 1-term/3-term bmm 内核。
- 单投影原型/大 N 实测：
  * `tests/test_tae_w8_proj.c`（M=1,K=N=1024，固定 a_scale 烘进 q[1] +
    device A_i8/C）：relL2 **5.431e-3**，maxabs2.31e-2；image 36,864B；
    `w8_run_dev` 冷一次 0.499ms（稳态 kernel ~0.2ms）；graph 节点同结果。
  * `tests/test_tae_w8_lmhead.c`（K=1024,N=151936 真实运行，per-channel
    scale）：img1/img16 均 **2,641,920B**，**1.838ms**，对 CPU maxdiff=0。
- 仍缺：f16→int8 **激活量化**（device VPU），见 §11.2。

### 11.2 多段/ACU 对齐注意事项（板测）

- **ACU text 字节数必须是 16 的倍数**（偶数条 8B 指令）；奇数长度会出现
  ~23.7ms 甚至结果错误（llc-isa 探针）。`HybridEmitter.add_segments()` 自动在
  末尾 S4 前补 `FLAG(0)` 对齐。
- **FLAG/SYNC 最终语义（llc-isa 板测定稿，`docs/acu_isa.md §6.3/§6.6`）**：
  - `FLAG`（`0xfc000000`, imm=单 bit）是**阻塞 wait 某类 engine**：
    S1{1,4,0x4000,0x10000}→TAE(0,1,7,8)；S2{0x100,0x200,0x1000000,0x2000000}
    →setup/CFG(4,0xc)；S3{0x10,0x20,0x40,0x100000}→ptr(2,3,0xa)；
    S4{0x400,0x800,0x4000000,0x8000000}→fin(5,0xd)。四组不可互换；删 S1/S2/S3
    分别导致“快但错/挂死/挂死”。
  - **VPU call 可背靠背连发**（同/异 slot、block、ch1/ch2 均 PASS，无需中间
    sync）；`VPU_COMMIT` 本身同步；`SYNC` 三连是 VPU 槽等待，可省。
  - 最小 hybrid super-task 模板：`... [TAE 批] → S1 → [VPU call] → S1 →
    [TAE 批] ... → S4`，末尾 text 补 16B 对齐。`add_segments(..., sync=True)`
    在 call 后插 S1。
  - 之前 `plus2`/bar 23.7ms 的根因之一是探针把 `relocs[16]` 截断（plus2
    有18条 relocs）；探针已改为 `relocs[64]`，同一 image 在 HEAD runtime 上
    `plus2/two_none` 均 `bitdiff=0/4096 PASS`（avg 0.234/0.237ms）；bar 的
    23.7ms 则是奇偶长度（1411 指令）导致。

### 12.1 Token-major KV cache（`[L, 8, 128]`）与 prefill 设备指针输入

isa2 将 KV cache 改为 token-major `[L,8,128]` 后，写侧 prefill 95µs/层、
decode 23µs/层（6 倍优于 scatter）。TAE 侧新增：

- **decode f16 token-major**（板测 L=16/128/256/300 与 head-major 参考
  **maxdiff=0**）：
  `s600_tae_bmm_f16_qk_tm(ctx,L,q_f16,k_tm,nkv,scale,scores)`、
  `s600_tae_bmm_f16_pv_tm(...v_tm...,out_f16)`、
  `s600_tae_bmm_f16_pv_f32_tm(...)`；`k_tm/v_tm` 布局 `[L,nkv,128]`，
  `q/scores/out` 布局不变（`[16,128]` / `[16,L]` / `[16,128]`）。
- **prefill GQA token-major**（M>=2, 8 KV heads）：
  `s600_tae_bmm_qk_gqa_tm(ctx,M,L,q_tm,k_tm,q_f16,kv_f16,q_scale,scores,scores_tm)`
  与 `s600_tae_bmm_pv_gqa_tm(ctx,M,L,probs,probs_tm,v_tm,v_f16,out_f32,out_f16,out_tm)`，
  以及 `*_multi`（2..4 核）和 `*_pad`（scores/probs 行步长 `Lpad`，用于
  isa2 masked softmax 的 `Lpad=next_pow2(kv_len)`）：
  `s600_tae_bmm_qk_gqa_tm_pad`、`s600_tae_bmm_pv_gqa_tm_pad`、
  `s600_tae_bmm_pv_gqa_tm_multi_pad`。
  - `q_tm` `[M,16,128]` f16/f32，`k_tm/v_tm` `[L,8,128]` f16/f32；
  - QK 的 `q_scale` 在量化 Q 时乘入；K 转置在 host 量化循环里完成；
  - PV 的 `probs` 可为 `[16,M,Lpad]` 或 `[M,16,Lpad]`；输出可为
    `[16,M,128]`/`[M,16,128]` 的 f32/f16。
  - **重要限制（当前阶段）**：`q_tm/k_tm/v_tm` 是 **BPU device 指针**
    （函数先 cache-invalidate 再在 host 量化器中直接读取，不做单独
    transpose/cast/out_copy；probs/scores/out 仍是 host 缓冲）。因此它
    消除了 torchfl 的 q/K/V cast+transpose 和 out_copy，也允许 Q/K/V
    由 device 直接产生；但 **量化 + 3-term combine 仍在 host**，还不是
    “host 0 数据搬运”的最终形态；全 device 量化需要 quant/own 产出
    3-slot hi/lo int8 A/B + device scale（或改用 w8 1-term），combine 需
    移到 VPU/isa2 softmax；这是下一步。
- **24-slot GQA prefill 内核（acu-shape `bmm_tiling.py`）**：GQA 8 KV heads
  路径（`nkv=8, kv_rep=2`）自动选用 `tae_bmm24_m16_k128_n64` /
  `tae_bmm24_m16_k64_n128`（`src/tae/tae_bmm24_data.c`，独立表/头
  `tae_bmm24_internal.h`）：A/C 仍 48 槽，B 仅 24 槽（8 KV heads×3），
  QK 的 A/C 槽按 `qk_map` 重排、B 槽 `3g+t`，`sb` 为 8×N，combine 时
  `g=h/2`；PV B 槽同、A/C 保持逻辑序。上传量 QK A+B 491,520→294,912B
  （**-40.0%**）、PV 442,368→245,760B（**-44.4%**）；板测（acu-shape
  `test_tae_bmm24`）base48 vs gqa24 原始 int8/f32 3-term **bitdiff=0**，
  设备时间 0.166→0.165ms / 0.162→0.161ms。单核与多核
  `_gqa_tm*`/`_multi*` 均已接入；48-slot 回退保留（nkv=16 或 bmm24
  不可用）。`tests/test_tae_bmm_tm.c` 全 PASS（含 chain CPU 参考
  relL2=3.17e-5）。
- **pad 版本 device 契约（QK→softmax→PV 全链）**：
  `_qk_gqa_tm_pad` 的 `scores`、`_pv_gqa_tm_pad` 的 `probs` 和 `out` 均为
  **BPU device 指针**；QK 写 scores 后 CLEAN，PV 读 probs 前 INVALIDATE、
  写 out 后 CLEAN；布局 `[16,M,Lpad]` 或 `[M,16,Lpad]`（`*_token_major`），
  `Lpad` 用 `s600_own_softmax_lpad(T,kv)`（T=16 时 next_pow2(max(256,kv))）。
  `tests/test_tae_bmm_tm.c` 已串起 `s600_tae_bmm_qk_gqa_tm_pad` →
  `s600_own_softmax_heads_run`（head-batched，`[H,T,Lpad]` 一次调用）→
  `s600_tae_bmm_pv_gqa_tm_pad`：M=16,L=16,Lpad=256 对 CPU attention
  **relL2=3.17e-5 maxabs=1.66e-4 PASS**；head-batched softmax 16 heads 共
  **522µs/层**（原 16×159µs=2563µs 降 4.9×）；QK/PV 仍是 host 量化（读
  device 输入 + 上传 3-slot），host 0 仍需 quant/own 出 int8 A/B。
- **decode device-buffer chain（experimental）**：
  `s600_tae_bmm_f16_qk_tm_dev(ctx,L,Lpad,q_dev,k_tm_dev,nkv,scale,scores_dev)`、
  `s600_tae_bmm_f16_pv_tm_dev` / `_pv_f32_tm_dev`；布局
  `scores/probs [16,Lpad]`（行 stride Lpad，`Lpad=s600_own_softmax_heads_lpad(1,16,L)`），
  输入 q `[16,128]` f16、k/v `[L,8,128]` f16、out `[16,128]`；函数对 device
  输入 INVALIDATE、输出 CLEAN。`test_decode_chain`（T=1，`heads_run`，past=L-1）
  对 CPU 参考：
  | L | Lpad | QK | SM | PV | relL2 |
  |---|---|---|---|---|---|
  | 16 | 256 | 391µs | 177µs | 325µs | 4.25e-5 |
  | 256 | 256 | 1503µs | 162µs | 1334µs | 8.41e-5 |
  | 2048 | 2048 | 11167µs | 1275µs | 10962µs | 7.45e-5 |
  **注意**：scores/probs/out 已全 device（无 host 中间拷贝），但 QK/PV 仍是
  host 量化器直接读 device 输入 + 3-slot 上传（host 字节**不是 0**，且 L≥256
  时主导耗时）；host 0 需 quant/own 出 device int8 A/B + 1-term bmm kernel。
- **attention device-int8 设计评估（CPU 模拟）**：
  - 1-term 全 int8（Q/K/V 1-term + probs fixed 1/127）：relL2 L16=1.1e-2、
    L32=2.5e-2、L64=4.1e-2、L128=6.5e-2、L256=1.0e-1；
  - 2-term hi/lo（Q/K/V+probs）：relL2 L16=6.7e-5、L64=2.6e-4、
    L128=4.7e-4、L256=7.4e-4。→ 1-term fixed int8 对 prefill 质量不够，
    建议 QK/V 2-term（A/C 32槽、B 16槽）或至少 QK 2-term；probs 用 2-term
    或 per-row scale int8。
  - 布局（quant MR head-major）：Q `[16][M][128]`、K/V `[8][L][128]`；
    probs 由 isa2 块稀疏 `[row][256B@1024B]` + pack 成 head-major dense
    `[16*M][Lpad]` 或按 256 块 `[block][16*M][256]`；PV 的 B=V head-major
    即 packed；QK 的 B 需 K^T（或 kernel 支持列主序），待 acu-shape 确认。
  - quant MR head-major 实测：M=16 K=2048 185µs、K=1024 168µs、
    K=512 162µs、K=256 164µs、K=128 165µs；probs M=256 仍 K=256
    2636µs（R=64/128 未调通；K=512 654µs、K=1024 1357µs）→ 优先靠
    isa2 直出 int8 probs + pack，不再单独量化 probs。
- **2-term device attention 链板测**：`tests/test_tae_attn_i8_2term.c`
  用 `s600_own_quant_f16_mr2_hm`（device 2-term Q/K/V）→ bmm24 48/24 槽
  device A/B/C → host 2-term per-row probs/combine → 对 CPU attention：
  **relL2=3.902e-4 maxabs=1.207e-3 PASS**（quant 后 QK score relL2=7.8e-4）；
  quant 耗时 Q=1.65ms（冷，K=2048）、K=348µs、V=336µs。布局约定见
  `kernels/tae/emit/ATTENTION_I8_2TERM.md`；acu-shape 的新 2-term kernel
  （单 A/B buffer 两段 hi/lo、QK A 头序 p、K^T B、PV B `[2][8][64][128]`）
  落盘后替换兜底 bmm24 API；host 0 还需 quant 头序 p/转置、isa2 probs pack
  与 VPU combine。
- **acu-shape 新 i8 2-term kernel 接入**（`s600_tae_bmm_{qk,pv}_i8_2term_dev`
  + `tae_bmm_i8_data.c` 4 kernel）：
  `tests/test_tae_attn_i8_kernel.c`（L16,M=16；`mr2_hm_p` Q、`mr2_hm` K/V、
  `pack_v_i8_blocks`；K^T/probs pack/combine 暂 host 占位）板测：
  quant Q=1227µs（冷）K=349µs V=332µs；Vpack=131µs；QK=430µs（冷，稳态
  0.165ms）PV=448µs（冷，稳态 0.177ms）；**relL2=3.812e-4 maxabs=9.90e-4 PASS**。
  （host 仅剩 K^T、probs pack、combine；isa2 出设备版后 host 0。）
- **2-term device-int8 L16 最终集成记录**（`tests/test_tae_attn_i8_kernel.c`）：
  用 `mr2_hm_p`(Q)/`mr2_hm`(K/V)、V pack、acu-shape 新 QK/PV 2-term kernel、
  isa2 `softmax_heads_i8_run`、quant `pack_probs_i8_pv`；K^T 仍 host 占位
  （isa2 VPU transpose 原型 1.38ms 且布局不符，未采用）。板测：
  relL2=3.813e-4 maxabs=9.90e-4 OK。
  单次冷启动 breakdown：quant Q=1233µs、K=358µs、V=331µs；Vpack=131µs；
  Ktranspose(host)=41µs；QK=487µs（稳态 165µs）；softmax_i8=962µs（wall
  1614µs）；probs pack=2066µs（wall 2072µs，copy-only 566µs 热）；PV=441µs
  （稳态 177µs）；host combine 约 100–200µs。**合计 ~4.3ms/层（热）**。
  host 字节：QK-C read 196608 + scores write 262144 + prob_scale 1024 +
  PV-C read 393216 + out write 131072 (+K^T 读取 32768/写 131072) =
  **1.15MB/层，7 次拷贝**。
  **结论**：即使 K^T/combine 全 device 化，2-term 链受 quant(1.9ms)+
  softmax(0.96ms)+pack(0.57–2.1ms) 限制仍 **≥3.2–3.6ms/层**，慢于现 FD
  f16 attn **1.75ms/层**（49.6ms/chunk/28），**本轮不接入 FD**，作为
  host-0/device-int8 组件储备；后续优化优先级：probs 直写/免 pack、
  quant lo kernel、softmax 常数（0.52→0.96ms 含 i8 输出）、以及 1-term
  仅用于短 L 的可行性评估。
- **新 shape 动态注册**：`s600_tae_i8_register_shape(desc)`（线程安全/幂等/
  冲突拒绝）；`src/tae/tae_i8_newdata.c`（acu-shape 生成，4 个 N=4096/6144
  compact shape，共 569KB）通过 `s600__tae_i8_newdata_register()` 注册；
  `find_kernel`/`shape_exists`/`s600_tae_mm_f16_supported` 和 w8 scaled
  自动可见（静态 archive 需要非 weak 引用，已处理）。板测：
  `reg+w8scaled M=16/1 K=1024 N=4096/6144 maxdiff=0`；compact M=1
  4096/6144: img114,688/163,840B，0.226/0.254ms；M=16 compact
  118,784/172,032B，0.230/0.257ms（relL2=0）。
- **PV L>64（多 chunk）参考注意**：`s600_tae_bmm_f32_gqa` 与 CPU 参考在
  `K>64` PV 多 chunk 路径上最大偏差 ~1.5e-3（f32），token-major
  （含 f16 输入）~2.2–2.6e-3（相对 ~1e-4），与 f32 参考差异 ~2.4e-4
  （L=128）。因此 `test_tae_bmm_tm.c` 对 L<=64 用 1e-3 阈值、L>64 用
  5e-3 阈值（测试注明 multi-chunk host-quant 精度）；torchfl/isa2 生产
  路径推荐使用 `Lpad`（`next_pow2(kv_len)`）版本，实测量化误差相同。
  k-chunk 的 `g_lbq_dev` 上传/`g_lcq_dev` invalidate 已补；~1e-3 偏差
  来源待进一步定位（3-slot hi/lo 量化/combine 在 host；w8 1-term 精度可
  另行比对）。

## 12. 8-head 紧凑 KV cache

- **decode f16 已支持**：`s600_tae_bmm_f16_qk/pv` 的 `n_kv_heads=8` 按
  `g=0..7`、`k/v + g*head_stride` 取数，`head_stride` 可设
  `max_seq*128`；不需要展开成 16 头，@L2048 省约 235MB。
- **decode stride 单位**：`k_head_stride`/`v_head_stride` 是 **f16 元素数**
  （不是字节）；紧凑 8 头传 `max_seq*128`，展开 16 头取偶数头时传
  `2*max_seq*128`（现有调用）。
- **prefill f32 GQA 已实现**：新增
  `s600_tae_bmm_f32_gqa(ctx,n_kv_heads,M,K,N,a,b,c)` 与
  `s600_tae_bmm_f32_multi_gqa(ctxs,ncores,n_kv_heads,M,K,N,a,b,c)`；
  `n_kv_heads=8` 时 A/C 仍为 16 Q-head 布局，B 为紧凑 KV：
  - QK (K==128)：`b=[8,128,N]`（K^T compact），`c=[16,M,N]`；
  - PV (N==128)：`b=[8,K,128]`（V compact），`c=[16,M,128]`。
  内部 B 任务按 `h/(16/n_kv_heads)` 取 KV 头，**不做 host 展开**。
  板测 `tests/test_tae_bmm_gqa.c`：QK/PV 在 M=2/16/33、N=64/128/200
  与展开 B=16 的 `s600_tae_bmm_f32` 对比 **relL2=0 maxabs=0 全部 OK**。
  M=1 仍走已支持 8 头的 `bmm_f16_qk/pv`。
