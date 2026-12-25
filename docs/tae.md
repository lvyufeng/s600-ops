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
| `src/tae/tae_bmm.c` | TAE 批矩阵乘 `s600_tae_bmm_f32`（hi/lo + batch48 单 launch，flag0 安全） |
| `include/s600tae.h` | 对外声明 |
| `tests/test_tae_si8.c` | 64³ si8 板上测试（vs int8 sim / fp64） |
| `tests/test_tae_shapes.c` | 32/64/128³ si8 板上测试（vs int8 sim / fp64） |
| `tests/test_tae_hilo.c` | 3-term hi/lo 板上测试（vs fp64） |
| `tests/test_tae_mm_f16.c` | Qwen3 12 形状 fp16 matmul 板上数值/单 shape 稳态耗时测试 |
| `tests/test_tae_mm_f16_seq.c` | Qwen3 7 投影 ×28 层混合序列 + lm_head 板端基准（含 shape 切换） |
| `tests/test_tae_prepare_bench.c` | 模拟 torch_fl（flag0 权重/A/C）的 prepare + mm + 28 层序列基准 |
| `tests/test_tae_bmm.c` | TAE bmm 四形状数值（host/flag0）、attention 链路误差与耗时测试 |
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

| 形状 | host 操作数 | flag0 操作数 |
|---|---|---|
| prefill QK^T | 0.509 ms | 0.513 ms |
| prefill PV | 0.482 ms | 0.483 ms |
| decode QK^T | 0.428 ms | 0.432 ms |
| decode PV | 0.433 ms | 0.437 ms |

交替序列（flag0，QK↔PV）：arena reloc 前（每次切换整图拷贝）prefill
1.228 ms/pair、decode 1.099 ms/pair；采用 §8 的 reloc/arena 后（当前
runtime，`S600_ARENA_START=0x1000`）降到 prefill **0.996 ms/pair
（0.498 ms/bmm）**、decode **0.869 ms/pair（0.435 ms/bmm）**，已低于 VPU
bmm 约 0.49 ms/形状（28 层 decode 约 24.3 ms、prefill 约 27.9 ms），满足
“bmm 必须用矩阵单元”的要求。线程数影响：`S600_TAE_THREADS=8` 时单独形状
最快（prefill 0.44–0.45ms、decode 0.40–0.43ms），1 线程明显变慢
（1.16–2.08ms）；默认仍用与 mm 共享的 18 线程池。

### 7.5 限制与后续

- 仅支持 `B=16` 和上述 4 个 Qwen3 attention 形状；其它 B/shape 返回 -1，
  由调用方回退到 VPU bmm。若需支持其它 B，可按同样方式为对应 batch 编译
  batched kernel（kernel 的 batch 是编译期常量，不能直接换 B）。
- 每次调用会量化和搬运 A/B（不做权重缓存），这是 bmm 的语义；已在两个
  并行阶段内融合拷贝+量化/拷贝+合并，并复用线程池。
- 单次调用非线程安全（进程级 scratch/线程池）；`s600_tae_bmm_f32` 不暴露
  `time_us`；QK/PV 交替的 image 切换开销已由 §8 的 arena/reloc 消除。
- 其余限制同 §6.5；真实 Qwen3 上的 token 一致性（`[13,576,11652,374]`）由
  torchfl 接入 `s600_reduce.cc` 后验证，本仓库只验证到 attention 链路数值。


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
