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
| `kernels/tae/shared_low.lz4` | 共享 low 区（与 VPU 模块的 `vpu_low` 同源；生成时前 0x7000 清零） |
| `kernels/tae/gen_tae.py` | 生成器：IR + shared_low → `src/tae/tae_data.c` |
| `kernels/tae/extract_ir.py` | 开发期工具：从 oracle capture 提取 IR（不参与构建） |
| `src/tae/tae_data.c` | 生成的 C 数据（LZ4 image chunk、blob、buf/patch、kernel 表、init） |
| `src/tae/tae_lz4.c` | LZ4 解码 + 共享 low 缓冲 |
| `src/tae/tae_kernels.c` | `s600_tae_mm64_si8` / `s600_tae_mm64_f32` 封装 |
| `include/s600tae.h` | 对外声明 |
| `tests/test_tae_si8.c` | 64³ si8 板上测试（vs int8 sim / fp64） |
| `tests/test_tae_shapes.c` | 32/64/128³ si8 板上测试（vs int8 sim / fp64） |
| `tests/test_tae_hilo.c` | 3-term hi/lo 板上测试（vs fp64） |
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
  已做，但尚不能由 M/N/K 直接合成完整 image。只支持 f32 I/O（设备内 VPU 量化）。
- 低区按 codegen class 变化；当前库内嵌的 `shared_low.lz4` 是 L0。M=N=64、
  K≥384 家族实测可复用 L0（K=896/1024/1152 通过板测），其它 class 可能需要
  额外 low 模板。
- M=N=64、K 家族的 `mm64k` 生成器覆盖 K=256 及 K≥384：normal n 全支持
  （K=896/1152 已验证）；pow2 n 只验证到 n=8（K=1024）。K=128 仍走既有路径，
  n≥16 的 2 的幂尚未 capture 验证。
- 需要共享低区 `[0x7000,0xa0000)`（f32 图带 VPU 部分）；纯 int8 kernel 可去掉。
- 多核并行/批量提交未做：每个 kernel 由 runtime 每次提交分配资源，单次约
  190–490µs（含平台固定开销）。
- `s600_tae_mm64_f32` 的 3-term hi/lo 封装目前只做了 64³，且为 per-tensor
  scale，极端逐行动态范围会掉精度；32³/128³ 可用同一个模式扩展。
- 未做 image 重基/紧凑布局（当前 0x150000，LZ4 后共享 low 88KB + 每 shape
  约 6–9KB high）。
