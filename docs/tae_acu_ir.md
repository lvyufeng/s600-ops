# TAE / ACU 结构化逆向与生成器说明

本文档记录 s600-ops 里 TAE（Tensor engine，ACU 控制程序 + 矩阵单元）int8 matmul
模板的来源、image/blob 布局、指令流与配置字段的逆向结论，以及自研生成器的
工作方式。

> **边界（方案 A）**：hbdk 生成的 hbm / capture 只作为开发期 oracle（板上比对
> 精度、做字节 diff）。`s600-ops` 仓库里不存放 hbdk 的原始 `.bin/.hbm/capture`；
> 库里的 kernel 由 `kernels/tae/gen_tae.py` 从结构化 IR
> （`kernels/tae/ir/*.ir`）重新生成。IR 里是**指令序列模板 + 配置字段/查询表**，
> 且所有与分配地址相关的字段都已符号化（见 §4.3、§6）。

---

## 1. 数据流

```
 hbdk 编译 (研究阶段)           板端 capture (开发期 oracle)            s600-ops 仓
 ─────────────────────          ────────────────────────────          ──────────────
 hbir.matmul (si8)      ──►   mk_task2 + shim2/3  ──►  blob + image
                                                       + spec
                                                         │
                                                         ▼  extract_ir.py (开发期一次性)
                                              kernels/tae/ir/*.ir  (结构化描述, 进仓)
                                                         │
                                                         ▼  gen_tae.py (纯 Python, 生成)
                                              src/tae/tae_data.c   (LZ4 image chunk +
                                                                    blob/buf/patch 表 +
                                                                    const s600_kernel_t)
```

运行期（`s600_run`）只做：分配设备 buffer → 把 16384B 输入拷进去 → 从静态 image
拷一份到设备（flag 513）→ 用 patch 表修补 blob 副本 → `hb_bpu_task_pt_config` /
`hb_bpu_core_process`。**不碰 hbdk / hbm / hbrt4**。

当前已结构化的 kernel：`tae_mm64_si8`（64×64×64 si8，f32 I/O，设备侧量化
scale=0.01）。另有 host 侧 3-term hi/lo 封装 `s600_tae_mm64_f32`（见 `docs/tae.md`）。

---

## 2. Image 布局

以 fresh capture 的 64³ si8 kernel（下称 mm64_8）为例，hbm 分配 0x150000 字节。
实际有意义的区域如下（偏移都是 image 相对偏移）：

| 区域 | 偏移 | 大小 | 内容 |
|---|---|---|---|
| **共享低区** | `0x000000` | `0x0a0000` | 前 `0x7000` 字节图相关（TAE 程序不引用，生成时清零）；`[0x7000,0xa0000)` 为 VPU 模板共享常量区 |
| outer hbm ELF | `0x0a0000` | `~0x9d18` | `.horizon.{hbm,string,binary}_info`、`acu_elf`、`vpu_elf`、checksum、symtab 等 |
| ├─ **ACU `.rodata`** | `0x0a0cc0` | `0x04400` | 64×quantInfo（1024B）+ constant_0（4096×1.0f） |
| ├─ **ACU `.text`** | `0x0a50c0` | `0x02bc0` | 1400 条 8B ACU 指令（11200B） |
| └─ **VPU `.text`** | `0x0a8a00` | `0x00970` | 4 个 VPU task command（各 0x100B）+ 4 个 VPU 模板（2×528B + 2×624B） |
| 其余 | — | — | 0xff 填充 / 旧数据 / 周期性标记 / 元数据 |

**只需保留加粗的 5 个功能区**（`low`、`rodata`、`acu_text`、`vpu_cmd`、`vpu_text`），
其余全部置 0 即可运行。已做的安全板测（image 长度保持 0x150000、只把某段置 0）：

- T1：把 outer hbm ELF 头 `[0xa0000,0xa0900)` 置 0 → 输出与全图逐位一致。
- T2：在 T1 基础上把 `[0xb0000,0x150000)` 置 0 → 输出与全图逐位一致。
- T3：把 ACU/VPU ELF 的元数据（dynsym/dynstr/rela/symtab/note 等）也置 0，只留
  5 个功能区 → 生成出来的 image 直接跑 `test_tae_si8` **PASS**（见 §8）。

> 说明：`0xa0900..0xa0cc0` 是 ACU ELF 头/动态符号/重定位，`0xa7c80..0xa8a00` 是
> ACU `.dynamic`/symtab + VPU ELF 元数据，`0xa9370..` 是 VPU 元数据/填充。它们
> 只服务于 hbm 加载/重定位（host 侧），运行期设备不解析 ELF。

### 2.1 共享低区 0xa0000

实测三组 fresh capture（mm32/mm64/mm128）后修正了早期结论：

- `[0x000000, 0x007000)` 是**图相关**的：mm64 是一组 float 查表（[-4..4] 等），
  mm32/mm128 是另一组内容（两者彼此相同）。**TAE 程序不引用这段**：把 mm64
  image 的 `[0,0x7000)` 全置 0，板上输出逐位不变（实测）；mm32/mm128 用
  mm64 的非零 head 也照样 PASS。因此生成器对 TAE 统一把该 head 清零。
- `[0x007000, 0x0a0000)` 在早期三组 capture（mm32/mm64/mm128）间**逐字节相同**，
  是 VPU 模板共享的常量/查表区。f32 I/O 的 TAE 图带 VPU quantize/dequantize 模板，
  会读这片区域，所以 f32 kernel **必须**带它；不是“残留垃圾”。
  **Round 2 修正**：29 个 shape 的扫描表明这段并不是全局公共的，而是按
  codegen class 分成至少 3 类（L0=与 mm64 相同；L1=K∈{192,384,512}，与 mm64
  差 34322B；L2=6 个大 128/256 shape，差 33230B；另有 L3=mm32/mm128，差 4434B）。
  `shared_low.lz4` 目前只是 L0；生成新 class 的 kernel 需要相应的 low 模板或
  补丁，详见 §10。
- 纯 int8 I/O、没有 VPU 部分的图（如 p15 io8）可以不要低区——这是后续做
  纯 TAE int8 kernel / hilo 设备化的方向。
- 体积：整片 0xa0000 用 LZ4 压到 88KB（`kernels/tae/shared_low.lz4`；其中
  0x7000 的 head 已由生成器在运行时清零）。TAE 与 VPU 模块目前各自嵌入一份。

### 2.2 ACU ELF（e_machine=0x169）

内层 ELF 起始 `0x0a0900`，文件大小 `0x7ba8`。关键 section（ELF 内偏移 → image 偏移）：

| section | ELF 偏移 | image 偏移 | 大小 | 说明 |
|---|---|---|---|---|
| `.dynsym/.dynstr/.rela.dyn` | 0x1c8.. | 0xa0ac8.. | — | 4 个未定义符号 `_vpu_task_command_{0..3}` + 4 条 `rela.dyn`（type 9） |
| `.rodata` | 0x3c0 | **0xa0cc0** | 0x4400 | constant_1 + constant_0 |
| `.text` | 0x47c0 | **0xa50c0** | 0x2bc0 | `_hb_..._funcCall_0`，1400×8B |
| `.dynamic` | 0x7380 | 0xa7c80 | 0xc0 | — |
| `.comment/.symtab/...` | 0x7440.. | 0xa7d40.. | — | 元数据（运行期不需要） |

符号（`.symtab`）：

- `_hb_mm64_8_bpu_segment_0_funcCall_0` = ELF 0x57c0 → image `0xa50c0`，size 11200
- `_hb_mm64_8_bpu_segment_0_constant_1` = ELF 0x3c0 → image `0xa0cc0`，size 1024
- `_hb_mm64_8_bpu_segment_0_constant_0` = ELF 0x7c0 → image `0xa10c0`，size 16384

### 2.3 VPU ELF（e_machine=0x168）

内层 ELF 起始 `0x0a8500`，`.text` 在 ELF 0x500 → image `0xa8a00`，大小 0x970：

| 偏移 | 符号 | 大小 | 内容 |
|---|---|---|---|
| 0xa8a00 | `_vpu_task_command_0` | 240 | VPU task command（寄存器地址/值对） |
| 0xa8b00 | `_vpu_task_command_1` | 240 | 同上 |
| 0xa8c00 | `_vpu_task_command_2` | 256 | 同上 |
| 0xa8d00 | `_vpu_task_command_3` | 256 | 同上 |
| 0xa8e00 | `_vpu_inst_0/_1` | 528 | VPU 模板（quantize 类） |
| 0xa9100 | `_vpu_inst_2/_3` | 624 | VPU 模板（dequantize 类） |

### 2.4 不同 shape 的布局差异（实测）

hbdk 对每个 shape 生成的 ELF 布局并不相同，所以 IR 里**显式记录** rodata/text/
VPU 各段的地址与长度（extract_ir 从 ELF section/symbol 自动解析），生成器不再
假设固定偏移。三组 fresh capture 的对比如下：

| 项 | mm32_8 | mm64_8 | mm128_8 |
|---|---|---|---|
| ACU `.rodata` @0xa0cc0 | 0x7200（32×quantInfo + 7168×1.0f） | 0x4400（64×quantInfo + 4096×1.0f） | 0x800（128×quantInfo，无 1.0f） |
| ACU `.text` 地址 / 大小 | 0xa7ec0 / 0x2a90（1362 条） | 0xa50c0 / 0x2bc0（1400 条） | 0xa14c0 / 0x1ee0（988 条） |
| VPU task commands | 0xab700..（4×stride 0x100） | 0xa8a00..（4×stride 0x100） | 0xa4100..（4×stride 0x200） |
| VPU 模板 | 2 种（528B + 624B，共 1392B） | 2 种（528B + 624B，共 1392B） | 1 种 656B（4 个符号共用） |
| 低区 head `[0,0x7000)` | 非零（图相关，TAE 不用） | 非零（图相关，TAE 不用） | 非零（同 mm32） |
| 低区 `[0x7000,0xa0000)` | 公共 | 公共 | 公共 |

观察（**Round 2 修正**：单变量 shape 证明以下部分早期说法需要修正）：

- `.rodata` 的 quantInfo 通道数 = **N**（不是 M 或 N 相关维度；M 改变不改变
  channels，N 改变 channels 精确等于 N）。f32 输出图还有 0/1/2 段全 `1.0f` 常量
  缓冲；矩形/非 64 倍数 shape 可能在 quantInfo **之前**也放一段全 1.0f 常量
  （`const_pre`），见 §3.5/§10。生成器已按 `const_pre/channels/q/const0` 参数生成。
- ACU text 长度和内容随 shape 变（代码特化）；VPU task command 数量**不固定**
  （实测 2/3/4/6 个），块大小 240/256/272/336，模板有 4 种（528/656/624/1856B）；
  命令序列按 shape 从模板集合中选择（§4/§10）。
- blob 的长度在所有 29 个 shape 上都是 **1288B**；patch 偏移布局有差异（mm128 的
  第二个 image 指针在 0x188 而非 0x130 等），直接记录在各自 IR 的 `spec` 段。
- 低区不是全局公共，按 class 变化（见 §2.1/§10）。

---

## 3. ACU 指令流（结构化描述）

### 3.1 编码

- 8 字节/条：`(imm32, op32)` 小端，与 VPU 指令同构；1400 条 = 11200B。
- op32 高位分布很广（top nibble 0/1/2/3/4/5/7/8/10/12/13/15），说明它同时承载
  多种指令/配置写。**未做完整反汇编**（研究仓多次尝试 `llc -march=acu` /
  `hbrt4-disas` / hbdk 内部接口均失败，见 `data/quant_matmul/acu_probe.md`）。

开头几条（`tae_mm64_si8` 第 0..7 条）：

```
0000: imm=00000001 op=f8300000
0001: imm=00000000 op=40100000
0002: imm=00000000 op=40200000
...
```

### 3.2 已识别的类别（来自 `acu_probe.md` Round 15-17 的差分）

| 类别 | 特征 | 备注 |
|---|---|---|
| 配置写（TAE 寄存器） | `op=0x50xxxxxx/0x51xxxxxx/0x520xxxxx` 等，跟一个 imm | 如 1232..1250 附近的配置块；shape/stride/dtype/位宽字段都在这类里 |
| 输出位宽相关 | `imm=bits-1`（7/15/31）、`bits*4`、`bits*8`、`bits*12` | i8/i16/i32/f16/f32 输出差分得到；op byte2 字段号 0x15/0x16/0x17 随类型组变 |
| 常量/池 | 开头一段 double 常数（4/8/16/32/128/256/512/1024…） | 与 VPU 类似 |
| 启动/同步 | 末尾 `op=0xfc000000` + imm 0x400/0x800/0x4000000/0x8000000 等 | — |
| VPU task-command 指针 | `imm = 0x10000000 \| (image_addr >> 4)` | 见 §3.3 |
| 重定位位点 | 4 处（见 §3.4） | 由 hbm loader 用 `rela.dyn` 填 |

### 3.3 VPU task-command 指针（4 处）

ACU 程序在 4 个位置用立即数引用 4 个 VPU task command：

| ACU text 内偏移 | image 偏移 | 指令 | imm 值 | 指向 |
|---|---|---|---|---|
| 0x0b70 | 0xa5c30 | `@VCMD4(0) f8c10001` | `0x1000a8a0` | task_cmd_0 @0xa8a00 |
| 0x1200 | 0xa62c0 | `@VCMD4(1) f8c10011` | `0x1000a8b0` | task_cmd_1 @0xa8b00 |
| 0x1598 | 0xa6658 | `@VCMD4(2) f8c10001` | `0x1000a8c0` | task_cmd_2 @0xa8c00 |
| 0x1930 | 0xa69f0 | `@VCMD4(3) f8c10011` | `0x1000a8d0` | task_cmd_3 @0xa8d00 |

编码：`imm = 0x10000000 | (addr >> 4)`。在 IR 里写成绝对地址符号 `@VCMD4(0xa8a00)`，生成器按 `0x10000000|(addr>>4)` 还原。

### 3.4 重定位位点

`rela.dyn` 的 4 条 type-9 重定位在 ACU text 内偏移 0x1b70/0x2200/0x2598/0x29f0
（image 0xa6c30/0xa72c0/0xa7658/0xa79f0），正好比上面的 4 个 `@VCMD4` 位点晚
0x1000 字节；符号是 `_vpu_task_command_{0..3}`。捕获到的 8 字节指令字分别为：

```
a6c30: 00010008 80700000
a72c0: 00000000 00000011
a7658: 03124000 00001005
a79f0: 00000000 000080d0
```

重定位 type 9 的具体语义（写 32 位还是 64 位、加什么基址）**尚未解出**；目前
IR 里原样保留这 8 字节（它们与 image 基址无关，因为两张不同基址的 image
逐字节相同）。后续要支持“自己布局/重基”时需要把这两处（以及 §3.3）一起符号化。

### 3.5 `.rodata` / quantInfo

`.rodata` 由 quantInfo 和 0/1/2 段全 `1.0f` 常量缓冲拼成；**quantInfo 不一定在
`.rodata` 起始处**（矩形/非 64 倍数 shape 会在它前面放一段全 1.0f 常量）。

- quantInfo：`channels = N` 个 16B 记录：`[bias=0, sumin_scale, output_scale=1.0, 0]`
  - mm64_8：`sumin_scale = 1e-4`（即输入量化 scale 0.01 的平方），输出 f32。
  - 研究仓 p9（scale=0.01）同型；p15（int8 输出）这里是 `[0, 0.01, 1, 0]`。
  - 单变量扫描（M、N、K 分别改）确认：**channels 只等于 N**，与 M/K 无关。
- 全 `1.0f` 常量：可能在 quantInfo 之后（`const0`，mm64 4096 floats），也可能在
  之前（`const_pre`，如 M32_N64_K64 有 6144 floats 的 pre-buffer）；或两段都有、
  或都没有（mm128/k128/K=256）。段数和大小的规律见 §10。
- `extract_ir.py` 已改为在 `.rodata` 中扫描最长的 quantInfo 记录串，自动识别
  `const_pre` 与 `const0`；IR 里 `rodata` 的地址是 **quantInfo 的地址**，
  可选 `const_pre 0xADDR count=N value=1` 行；生成器按参数现场拼出，不存字节。

### 3.6 形状/位宽字段现状

- **scale 不进 ACU text**：只改 quantInfo（rodata）即可（`s_0p02` 与基线 text md5 相同）。
- **形状是代码特化的**：mm32/mm64/mm128、K=128 的 ACU text 长度和内容都不同
  （mm32: 10896B，mm64: 11200B，mm128: 7904B，k128: 6928B；p7 单变量：m128 9408B、
  n128 9392B）。同一套配置块里同时编码 M/N/K/stride/dtype，逐字段语义只解出
  了“位宽派生”那部分（Round 17，见上表）。
- 目前已为 **mm32_8 / mm64_8 / mm128_8** 各建一份 IR（`ir/mm32_8.ir` 等），
  三组都完成了板上数值验证（见 §7）。它们仍是“每 shape 一份指令模板”，
  尚未把 M/N/K 解成公式；下一步是把 fresh 的 mm32/mm64/mm128（以及 p7 的
  m128/n128/k128 单变量变体）的 ACU text 对齐做约束求解，把配置块里的
  M/N/K/stride 字段解出来，让生成器直接合成 `.text`。在解出之前，生成器对
  未知字段的策略是“集中放在 IR 里、明确标注为 oracle 常量”，不假装它们是
  可推导的。

---

## 4. VPU task command（0xa8a00..0xa8e00）

每个 block 是若干 8 字节 `(reg32, val32)` 对（寄存器地址 + 值），0x100 字节槽位，
全 0 的对省略。mm64_8 的 4 个 block 转储在 `ir/mm64_8.ir` 的 `vpu_cmd` 段。

已知字段：

- `0xf0003048`：`0x10000000 | (VPU_PC >> 4)`，指向 VPU 模板入口。
- `0xf000401c`：`0x01000000 | (VPU_PC >> 8)`，同上模板入口的另一种编码。
- `0xf0016000..0xf0016038`、`0xf00167f4..0xf00167fc`：VPU 模板参数。
  **Round 2 结论**：这些值完全由**模板类型**决定（同模板的 6004..6038 在所有
  shape 上逐字段相同），不随 shape 变；shape 相关的只有：
  1. 模板指针 `0xf0003048`（以及 `0xf000401c`）；
  2. 每个 command 块的两个 buffer 地址/长度寄存器 `0xf00167f8`/`0xf00167fc`
     （由编译器的内存规划决定，随 shape 变，见 §10）；
  3. command 块的数量/大小与模板序列（见 §10 表）。
- 目前有 4 种 VPU 模板（按从 capture 的 `_vpu_inst_*` 符号读取的字节计算）：
  | 模板 | 字节数 | 常见 command 块大小 | md5 前 8 位 | 用途（推断） |
  |---|---|---|---|---|
  | A | 528 | 240 | `856006b1` | quantize（小/常规张量） |
  | B | 656 | 272 | `0c82a088` | quantize（较大/特定 shape） |
  | C | 624 | 256 | `0aa4c946` | dequantize |
  | D | 1856 | 336 | `eb6e4610` | 大张量融合模板 |
  （A/B/C 固定寄存器值如下：A 的 `6008=0x3f,600c=2,6010=0xf00,6014=01ffff80,
  6018=00010080,601c=1,6020=ff000001,6024=42c80000,6028=ffffffff,602c=0x80`；
  B 的 `6008=2,600c=0xffc,6010=01ffff80,6014=00010080,6018=1,601c=ff000001,
  6020=42c80000,6024=00004000,6028=01ffffe0,602c=00010020,6030=00800001,
  6034=ffffffff,6038=0x80`；C 的 `6020=00004000,6024=01ffffe0,...`。D 为 1856B
  合并模板，字段尚待逐项录入。）

IR 里把 `0x1000a8e0` 这类值写成 `@VTEXT4(0xa8e00)`、`0x01000a8e` 写成
`@VTEXT8(0xa8e00)`，生成时按 VPU 模板基址算出。

---

## 5. Blob（PT config）结构

blob 是 `hb_bpu_task_pt_config(task, blob, size)` 的参数，mm64_8 为 1288 字节。
它由 hbdk 的 `hbrt4BpuTaskConfig` 生成，**大部分是固定的任务描述/程序表**，
只有指针和少数与分配相关的字段在 run 时由我们 patch。

### 5.1 Patch 种类（`s600_patch_t.kind`）

| kind | 名称 | 写入值 | 字段宽度 |
|---|---|---|---|
| 0 | `CORE` | 0（清除 `0xffffffff` 占位） | 4B |
| 1 | `ADDR` | buffer 的 host 进程 VA | 8B |
| 2 | `DEV` | buffer 的 device iova | 8B |
| 3 | `HOST` | buffer 的 host iova | 8B |
| 4 | `IMGDEV` | image device iova + delta | 8B |
| 5 | `IMGHOST` | image host iova + delta | 8B |
| 6 | `IMGADDR` | **image host 进程 VA + delta** | 8B |

`IMGADDR` 是本次逆向新发现的（研究仓原 `derive_spec.py` 只有 0..5）：blob 里
还有指向 image 的**进程虚拟地址**字段（不是 iova），例如 mm64_8 的：
`0x130 → image_va + 0xa0cc0`、`0x258 → image_va + 0xa50c0`。f32 I/O 图里 VPU
部分需要它们；p15（纯 int8 I/O）不碰所以以前能跑。已在 `include/s600ops.h`
定义为 `S600_PATCH_IMGADDR = 6`，runtime 写入 `(uintptr_t)image + delta`。
`derive_spec3.py` / `mk_run3` 是开发期支持 `imgaddr` 的版本（研究仓外工具）。

### 5.2 mm64_8 的补丁表（26 项）

| 字段 | 偏移 | 种类 | 对象 |
|---|---|---|---|
| core | 0xb4 | CORE | — |
| buf0 | 0xd8/0xe8/0xf0/0x110/0x120 | ADDR/DEV/HOST/HOST/DEV | 输入 0 |
| buf1 | 0x188/0x198/0x1a0/0x1c0/0x1d0 | 同上 | 输入 1 |
| buf2 | 0x1e0/0x1f0/0x1f8/0x218/0x230 | 同上 | 输出 |
| img rodata | 0x140/0x148/0x168/0x178 | IMGDEV/IMGHOST/IMGHOST/IMGDEV | delta 0xa0cc0 |
| img code | 0x268/0x270/0x298/0x2b0 | 同上 | delta 0xa50c0 |
| img VA | 0x130 / 0x258 | IMGADDR | delta 0xa0cc0 / 0xa50c0 |

blob 里还有两个词（0x3b8/0x3c8 附近）在不同分配之间会变（疑似校验/随机），但
**不影响执行**（p15 一直用旧值也能跑）；生成器保留捕获到的常量。
Round 2 进一步确认：真正随图名/构建变的是 0x3bc/0x3c8（同一 shape 改名重编就
变，见 §10.6）；0xa8 只随 shape 变。

### 5.3 canonical blob 模板

`extract_ir.py` 把 `blob_before` 里所有被 patch 的字段清零（core 位置保留
`0xffffffff`），得到 1288B 的 canonical 模板，存进 IR 的 `blob_hex`。运行期
`patch_blob` 按补丁表把新地址写进去。这样模板里不残留任何一次捕获的地址。

**尚未解出的 blob 字段**：程序表/段描述（0x0..0xb0 一带的偏移/size/flag）、
0x2b8..0x3f0 的字符串与参数（"BASIC_END"/"BINARY"、命令名
`unamed_hbir.matmul_id_3...`、最大/最小值等）、0x3b8/0x3c8。当前按 oracle 常量
保留在 IR 里，集中管理；改 shape 时需要解的部分主要在 `0x2c8..0x3d0` 与
0x3b8 附近。

---

## 6. IR 格式（`kernels/tae/ir/*.ir`）

纯文本、可读可 diff：

```
kernel tae_mm64_si8
shape 64 64 64 0.01          # 可选；有则 gen_tae 推导 quantInfo
                             # (channels=N, q=[0,s^2,1,0]) 并校验 IR 里的值
image_len 0x150000
outer_elf 0xa0000            # 仅记录，生成器忽略
low_region shared_low.lz4 0x0
rodata 0xa0cc0 channels=64 q=0,1e-4,1,0 const0=0xa10c0 count=4096 value=1
                             # mm128 没有 const0 字段；mm32 是 channels=32 count=7168
                             # 有 shape 时 channels/q 可省略（由 shape 推导）
const_pre 0xa0d00 count=6144 value=1   # 可选：quantInfo 之前的全 1.0f 段

acu_text 0xa50c0
  00000001 f8300000          # imm32 op32；imm 可用 @VCMD4(addr) 等符号
  ...

vpu_cmd
block 0xa8a00 240            # 每块显式给出绝对地址与大小（不同 shape stride 不同）
  00 0001001b 00000000       # 8B 槽位偏移 reg32 val32；val 可用 @VTEXT4/@VTEXT8
  ...
vpu_text 0xa8e00
  15400400 000002e0          # VPU 模板指令（mm64 174 条；mm128 82 条）

blob_hex 00000080...         # 1288B canonical 模板
spec
  buf 0 16384 1
  ...
  imgdev 320 658624
  imgaddr 304 658624
  ...
```

符号：

- `@VCMD4(a)` = `0x10000000 | (a >> 4)`
- `@VTEXT4(a)` = `0x10000000 | (a >> 4)`
- `@VTEXT8(a)` = `0x01000000 | (a >> 8)`

生成器 `gen_tae.py` 还负责：

- 载入 `shared_low.lz4`（解压 0xa0000），并把 `[0,0x7000)` 清零为 TAE 的
  canonical low（见 §2.1）；
- 按每个 IR 的 `rodata / acu_text / vpu_cmd blocks / vpu_text` 绝对地址拼出
  整张 image（0x150000，未用区域填 0），切成 high=`[0xa0000:]`；
- LZ4 压缩 high（mm64_8 约 8.6KB、mm32 约 9KB、mm128 约 6KB）与共享 low
  （88KB）一起写进 `src/tae/tae_data.c`；
- 生成 blob / bufs / patches / 每个 kernel 的 `const s600_kernel_t`；
- 生成构造函数：先把 low 解压到共享缓冲，再对每个 kernel 拷 low + 解压 high 到
  各自的静态 image 缓冲（`s600__tae_img_*`）。

---

## 7. 已验证结果

- 字节 diff（`gen_tae.py --check-image ORACLE`，忽略被生成器清零的 low head）：
  mm64_8 / mm32_8 / mm128_8 各自对 oracle 的 `low_common`、`rodata`、`acu_text`、
  `vpu_cmd`、`vpu_text` 全部 **0 字节差异**。
- 板上（core0，`tests/test_tae_shapes`）：
  - `tae_mm32_si8`：vs sim `6.76e-6`，vs fp64 `1.43e-2`
  - `tae_mm64_si8`：vs sim `6.65e-6`，vs fp64 `1.44e-2`（bench 162µs）
  - `tae_mm128_si8`：vs sim `6.68e-6`，vs fp64 `1.42e-2`
- `test_tae_hilo`（mm64，3-term hi/lo）：vs fp64 `2.86e-5`，3 次设备总时间 834µs。

## 8. 已知限制与后续

1. **shape 仍是每 shape 一份 IR**：已有 mm32/mm64/mm128 三份并验证通过；
   Round 2 已把扫描扩到 29 个 shape 并解出大量字段公式（§10），但 hbdk
   的 schedule/tiling 选择与本地 SRAM 内存规划仍未完全公式化，所以还没有做到
   任意 (M,N,K) 直接合成完整 image。下一步优先在受限家族（如 M=N=64、
   K 为 128 倍数且 ≥256）把 880 条 ACU 骨架 + VPU/blob/low-class 参数化，
   再推广到 M/N。
2. **image 未重基**：当前沿用 hbm 原始绝对偏移（0xa0000 low + 原 offset），所以
   image 是 0x150000（实际用 0xb0000）。若要把 ACU/VPU 搬到紧凑布局，需要连带
   重定位 ACU text 里的 `@VCMD4`（已符号化）、`rela.dyn` 4 处（未解）、VPU
   task command 里的 `@VTEXT4/@VTEXT8`（已符号化）以及 VPU 代码里可能隐藏的
   绝对偏移。**未做重基前不要裁剪 low 区或改 vpu_cmd/vpu_text 基址**，否则会
   SMMU fault（开发中踩过）。
3. **ACU ISA 未完整解码**：op32 语义、重定位 type 9、配置字段完整映射仍需继续；
   逆向素材（p6/p7/p8 hbm）在研究仓，可 re-capture 做差分。
4. **VPU ELF 依赖**：当前 f32 kernel 需要 VPU 的 quantize/dequantize 模板与共享
   低区；纯 int8 kernel（如 p15 io8）不依赖 VPU，后续 hilo 若走“host 拆分 +
   纯 TAE int8”路线可省掉这部分。
5. **多核/吞吐**：当前每个 kernel 由 runtime 每次提交分配资源；1024³ int8 的
   p15 模板尚未结构化（只做了 64³（f32 I/O）这一条闭环）。

---

## 9. 开发期 oracle 流程（研究仓外）

```bash
# 1) 在板上抓 hbm（示例：p6/mm64_8.hbm -> fresh capture）
DUMMY_SIZE=0 HBM_DUMP=/tmp/out_i.bin LD_PRELOAD=/tmp/shim3.so \
  timeout 60 /tmp/mk_task2 /tmp/hbm/mm64_8.hbm mm64_8 /tmp/out_before.bin
# mk_task2 退出时把 blob_after 写到 /tmp/blob_after.bin；shim3 在 exit 写 image
# 2) 推导含 imgaddr 的 spec
python3 derive_spec3.py mk.log out_before.bin /tmp/blob_after.bin spec.txt
# 3) 直发验证 / 做两基址对比
/tmp/mk_run3 blob image spec out.bin in0.bin in1.bin
```

`shim3.c` / `derive_spec3.py` / `mk_run3.cpp` 只在开发期使用，不进库；capture 文件
也不进仓。研究仓原有 `derive_spec.py`/`mk_run.cpp` 没有 `imgaddr`，对新 capture
会得到全零输出，注意不要混用。

### 3.6.1 形状字段的初步对比（mm32 / mm64 / mm128）

三份 fresh capture 的 ACU `.text` md5 与研究仓记录一致
（mm32 `f8e446f592`、mm64 `ba29d60325`、mm128 `401e28fbed`）。按 op32 对齐后，
shape 相关差异主要集中在反复出现的配置块（以 `op=0x00400003` 开始，后跟若干
`(imm, op)`，常见长度为 13 条）以及末尾的 `fc000000` 序列。

以各 shape **最后一个** `0x00400003` 块后的 5 个 imm 为例（`S` 为 32/64/128）：

| 块内第 2 条 op | mm32 (S=32) | mm64 (S=64) | mm128 (S=128, 第二组) |
|---|---|---|---|
| 0x00150000 / 0x00110000 | `0007ffe0` | `001fff80` | `00fcfe00` |
| 0x0020000f | `001f0001` | `003f0003` | `00ff0001` |
| 0x00300000 | `00010000` | `00020001` | `00040000` |
| 0x00510000 / 0x00550000 | `0013ffb8` | `001ffea0` | `00f9ff00` |
| 0x00700000 | `00010010` | `00040001` | `00080001` |

（表中列按块内相对位置对齐，具体行号见各 IR；mm128 在末尾 `0x00400003` 块
之前还有一组按 64 编码的同类块，例如 `0x0020000f` 的 imm=`0007003f`。）

初步观察：

- `op=0x0020000f` 的 imm 明显含 `S-1` 字段：mm32 `0x1f`、mm64 `0x3f`、
  mm128 第一组 `0x3f`、第二组 `0xff`。它更像一个 32 位打包字（两个 16 位
  子字段），另一个子字段取 1/3 等值（可能是 tile 数/stride 相关）。
- `op=0x00300000`、`0x00700000` 的 imm 也随 S 有规则变化
  （`00010000/00020001/00040000`，`00010010/00040001/00080001`），是候选的
  维度/tile 字段。
- 其余大量 imm（如 `0007ffe0`、`001fff80`、`00fcfe00`、`0013ffb8` 等）看起来是
  TAE 本地 SRAM 的 buffer 基址/偏移，随 shape 和调度一起变，不能直接当维度
  字段。
- mm128 的 text 只有 988 条（mm64 1400 条），且内部出现两组不同规模的配置块；
  hbdk 对大 shape 采用了不同的分块/循环结构。

结论：仅凭 3 个 shape（且 M=N=K 同时变）无法把“维度字段”和“调度/偏移字段”
完全分离。下一步应抓 **p7 的单变量 hbm**（m128 / n128 / k128：只有 M/N/K 之一
从 64 变 128），对同一位置做三向差分，把维度字段固定下来；然后再回到
mm32/mm64/mm128 验证公式。当前生成器仍采用“每 shape 一份 IR”（三份 IR 均
已通过板上数值验证），不假装字段已解出。

---

## 10. Round 2：单变量 shape 扫描与字段语义（29 shapes）

> 本节是 Round 2 的结果，修正/细化了 §2.1、§2.4、§3.5、§4、§8 的早期结论。
> 所有 oracle 均在板上用 `hbdk4-x86`（box64）现场编译，capture 流程同 §9。
> `hb_mm.py`、`mk_task2`、`shim3`、`derive_spec3` 与 capture 文件都不进仓；
> 进仓的是由逆向得到的结构化表 `kernels/tae/shape_table.json` 和字段模型
> `kernels/tae/shape_model.py`。

### 10.1 在板上编译新 shape（开发期）

板子上有 `~/hbdk4-x86`（x86_64 hbdk4 4.7.5 + box64 + Python 3.11）。设置 x86
库路径后可以直接用 box64 跑 hbdk 编译任意 `hbir.matmul`：

```bash
export BOX64_LD_LIBRARY_PATH=/home/sunrise/box64-src/x64lib:/home/sunrise/box64-src/x86lib
cd ~
~/hbdk4-x86/bin/box64 ~/hbdk4-x86/python/bin/python3.11 hb_mm.py NAME M N K 0.01 out.hbm
```

`hb_mm.py` 构造 `hbir.matmul`：输入 A(1×M×K)、B(1×K×N) 先 `qnt.qcast` 成 si8
（scale 0.01），`hbir.matmul` 输出 f32；函数名/图名用 `NAME`，march=nash_p，
opt=2。
每次编译约 14–60s（box64 下），编译结束的 ION 分配错误可以忽略（hbm 已写出）。
然后按 §9 的 `mk_task2 + shim3 + derive_spec3` 抓 image/blob/spec。

### 10.2 29 个 shape 的布局总表

表列：quantInfo channels、ACU `.rodata` 字节数、ACU `.text` 字节数、VPU 模板区
（min..max）字节数、VPU 命令块大小序列、VPU 模板序列（A/B/C/D 定义见 §10.6）、
低区 class（相对于原 mm64 低区的逐字节差异；L0=相同，L1=差 34322B，L2=差
33230B，L3=差 4434B，L4=K=640/768（彼此相同，与 mm64 差 23639B））。

| kernel | M,N,K | ch | `.rodata` | `.text` | vpu_text | vpu_cmds | tmpl | low |
|---|---|---:|---:|---:|---:|---|---|---|
| `mm32` | 32,32,32 | 32 | 29184 | 10896 | 1392 | 240,240,256,256 | AACC | L3 |
| `mm64` | 64,64,64 | 64 | 17408 | 11200 | 1392 | 240,240,256,256 | AACC | L0 |
| `mm128` | 128,128,128 | 128 | 2048 | 7904 | 656 | 272,272,272,272 | BBBB | L3 |
| `m128` | 128,64,64 | 64 | 17408 | 9408 | 2160 | 240,272,256 | ABC | L0 |
| `n128` | 64,128,64 | 128 | 18432 | 9392 | 2160 | 240,272,256 | ABC | L0 |
| `k128` | 64,64,128 | 64 | 1024 | 6928 | 656 | 272,272 | BB | L0 |
| `M32_N64_K64` | 32,64,64 | 64 | 41984 | 11056 | 1392 | 240,240,256,256 | AACC | L0 |
| `M48_N64_K64` | 48,64,64 | 64 | 37888 | 10800 | 1392 | 240,240,256,256 | AACC | L0 |
| `M96_N64_K64` | 96,64,64 | 64 | 25600 | 11200 | 1392 | 240,240,256,256 | AACC | L0 |
| `M256_N64_K64` | 256,64,64 | 64 | 17408 | 10016 | 2160 | 240,272,272,256 | ABBC | L0 |
| `M64_N32_K64` | 64,32,64 | 32 | 41472 | 10912 | 1392 | 240,240,256,256 | AACC | L0 |
| `M64_N48_K64` | 64,48,64 | 48 | 37632 | 12064 | 1392 | 240,240,256,256 | AACC | L0 |
| `M64_N96_K64` | 64,96,64 | 96 | 26112 | 11200 | 1392 | 240,240,256,256 | AACC | L0 |
| `M64_N256_K64` | 64,256,64 | 256 | 20480 | 10272 | 2160 | 240,272,272,256 | ABBC | L0 |
| `M64_N64_K32` | 64,64,32 | 64 | 25600 | 11200 | 1392 | 240,240,256,256 | AACC | L0 |
| `M64_N64_K48` | 64,64,48 | 64 | 21504 | 11776 | 1392 | 240,240,256,256 | AACC | L0 |
| `M64_N64_K96` | 64,64,96 | 64 | 9216 | 11200 | 1392 | 240,240,256,256 | AACC | L0 |
| `M64_N64_K256` | 64,64,256 | 64 | 1024 | 7040 | 656 | 272,272,272,272 | BBBB | L0 |
| `M64_N64_K192` | 64,64,192 | 64 | 17408 | 8368 | 2160 | 240,240,272,272,256,256 | AABBCC | L1 |
| `M64_N64_K384` | 64,64,384 | 64 | 1024 | 7040 | 1856 | 336,336,336,336 | DDDD | L1 |
| `M64_N64_K512` | 64,64,512 | 64 | 1024 | 7040 | 1856 | 336,336,336,336 | DDDD | L1 |
| `M64_N64_K640` | 64,64,640 | 64 | 1024 | 7040 | 1856 | 336,336,336,336 | DDDD | L4 |
| `M64_N64_K768` | 64,64,768 | 64 | 1024 | 7040 | 1856 | 336,336,336,336 | DDDD | L4 |
| `M128_N64_K128` | 128,64,128 | 64 | 1024 | 6976 | 656 | 272,272,272 | BBB | L2 |
| `M64_N128_K128` | 64,128,128 | 128 | 2048 | 6960 | 656 | 272,272,272 | BBB | L2 |
| `M128_N128_K64` | 128,128,64 | 128 | 2048 | 7792 | 656 | 272,272 | BB | L2 |
| `M128_N128_K256` | 128,128,256 | 128 | 2048 | 7904 | 1856 | 336,336,336,336 | DDDD | L2 |
| `M256_N128_K128` | 256,128,128 | 128 | 2048 | 7904 | 2624 | 272,272,336,336 | BBDD | L2 |
| `M128_N256_K128` | 128,256,128 | 256 | 4096 | 9984 | 2704 | 336,336,272,272 | DDBB | L2 |

### 10.3 ACU 指令流结构（本轮补充）

每条 ACU 指令 8B `(imm32, op32)`。主循环（TAE 程序）由若干 **8 条指令的配置组**
构成：第一条必为 `op32 & 0x0fffffff == 0x04000003`，最后一条的 op 低 28 位通常
是 `0x05100000/0x05100010/0x0510xxxx`（其 imm 是命令字/数据）。按 op32 高 4 位
（engine 选择）可分为：

- `0/1/7/8`：4 个 TAE engine（taeKrnl=4），同一个 TAE 配置连续发 4 份，只有
  f1/f4 地址（以及少数指针）不同。**shape 字段就是这 4 份里的常量部分**。
- `4/12`（0x4/0xC）和 `5/13`（0x5/0xD）：setup/同步组，op 序列为
  `0x0013/0x0017, 0x01000000, 0x01400000, 0x01100000, 0x012000xx, 0x01300000,
  0x0180000x`，f5 常见 `0x1200ff/0x1201ff/...`（随 K 变），f7=2/4/5/6。
- `2/3/10`（0x2/0x3/0xA）：pointer/event 组，f7 的 imm 为 `0x00070001/3/7/0f`，
  f6 是一个本地 SRAM 地址指针，具体见 §10.5。

TAE 配置组（4 engine 那一类）的字段槽位：

| 槽位 | 常见 op 低 28 位 | 含义 |
|---|---|---|
| 0 | `?04000003` | 组开始，imm 恒为 `0x00010000` |
| 1 | `?0110000/?0130000/?0150000/?0170000` | 第一个本地 SRAM 地址（A/B 操作数/目标） |
| 2 | `?0200000f/?020001f/?0200000/?020003f` | 打包的 shape/tile 描述（高16/低16） |
| 3 | `?03000000/?03000001` | 打包的 shape/tile 描述 |
| 4 | `?0510000/?0530000/?0550000/?0570000` | 第二个本地 SRAM 地址（与槽位 1 配对） |
| 5 | `?0700000/?0700001` | 打包的 shape/tile 描述 |
| 6 | `?08000000` | 0；LOAD 组为 `0x00010001`；pointer 组为本地地址 |
| 7 | `?05100000/10/20/21/30/110/...` | 命令字/结束字（含操作码和标志） |

因此 **真正与 shape 相关的主要是槽位 2/3/5**（以及命令字里少量操作码选择），
槽位 1/4/6 是本地 SRAM 基址/指针或调度偏移，不能直接当维度字段。槽位 1/4 的
op 低 28 位有 4 种变体（`0011/0013/0015/0017` 与 `0051/0053/0055/0057`），
`0x0013/0x0017` 选择还影响 setup 组，可能编码操作数布局/数据类型，尚未完全
拆分。

### 10.4 已解出的 shape 字段规则

以下规则都在 `shape_model.py --self-test` 里对 29 个 shape 做了校验
（169 项检查，0 错）。

#### 10.4.1 quantInfo / `.rodata`

- quantInfo 的 `channels` **精确等于 N**（M 或 K 改变都不变；如 M32_N64_K64 仍是
  64，M64_N32_K64 是 32，M64_N96_K64 是 96，M64_N256_K64 是 256）。
- `q = [0, s*s, 1.0, 0]`，`s=0.01` 时为 `1e-4`；scale 不进 ACU text。
- `.rodata` = 0/1/2 段全 `1.0f` 常量 + quantInfo；上表可看到顺序：
  - 原 3 个 shape（mm32/mm64/mm128）以及多数单变量 shape：quantInfo 在起始，
    后面 `const_post`（0 或 16/24/28KB）；
  - 部分矩形/非 64 倍数 shape：quantInfo 前面还有一段 `const_pre`（如
    M32_N64_K64 的 pre=24576B、post=16384B；M64_N64_K32 pre=24576B、post=0）。
  常量段的总大小和前后位置仍不是简单公式（与 layout 有关），目前从
  `shape_table.json` 取观测值；`extract_ir.py` 已能自动识别三段。

#### 10.4.2 最终 MAC 组（end=0x12400003）

一个 MAC 组是 4 个 engine，字段 `(f2, f3, f5)`。观测到：

- **f3 只由 N 决定**：
  | N | f3 | f5 |
  |---:|---|---|
  | 32 | `0x00010000` | `0x00010010`（M=32）或 `0x00010020`（M=64） |
  | 48 | `0x00020001` | `0x00030001` |
  | 64 | `0x00020001` | `0x00040001` |
  | 96 | `0x00030001` | `0x00060001` |
  | 128 | `0x00040000` | `0x00080001` |
  | 256 | `0x00080001` | `0x00100001` |
  即 `f3_hi = ceil(N/32)`；`f5_hi = N/16`（N≥48），N=32 是特例；f3/f5 的低 16
  位是小标志/计数（尚未完全拆开）。
- **f2 由 (M,N) 的输出分块决定**：高 16 位大致是 `M_tile-1`，低 16 位是 tile
  模式/数量。观测表见 `MACS_BY_MN` / `shape_model.py`，例如
  `(64,64)→0x003f0003`、`(128,64)→0x007f0003`、`(64,128)→0x00ff0001`、
  `(128,128)→0x00ff0001`、`(64,256)→0x007f0003`、`(256,128)→0x01ff0001`。
  注意该分块**不对称**（256×128 与 128×256 的 f2/组数都不同），是 hbdk tiling
  选择的结果。
- **最终 MAC 组数**（`mac_pairs`）也不是 `ceil(M*N/8192)`：
  | (M,N) | pairs | (M,N) | pairs |
  |---|---|---|---|
  | (64,64)/(128,64)/(64,128)/(32,64)… | 1 | (128,128)/(256,64)/(64,256)/(256,128) | 2 |
  | (128,256) | 4 | | |
  完整表见 `shape_model.MAC_PAIRS_BY_MN`。
- **K 相位产生的 partial MAC**：K=48/96/192 除了最终 MAC 外，还有一个额外的
  `end=0x12400003` 组（f2=0x00170001/0x002f0001/0x005f0001，f3=0x00010000，
  f5=0x00010003/0x00010006/0x0001000c），它在 pointer 组之前；最终 MAC 组仍在
  最后。不要把这两个都算成输出 tile 数（`shape_table.json` 把它们分到
  `mac_partial_fields` / `tail_mac_fields`）。

#### 10.4.3 K 相位（M=N=64，K 为 128 的倍数且 ≥128）

K=128/256/384/512/640/768 的 TAE **组序列**相同（每组 4 engine，pointer 组 1–3 个
engine）：

```
end=0x01500003 → end=0x30400003 → end=0x00400003 → end=0x00600003
→ pointer(eng 2,3,10) → end=0x00600003 → end=0x12400003
```

其中前四个 K 组的字段（记 `k8=K/8, k4=K/4, k64=K/64`）：

| 组 end | f2 | f3 | f5 |
|---|---|---|---|
| `0x01500003` | `0x00070000 \| (k8-1)` | `(k8<<16) \| 1` | `1` |
| `0x30400003` | `((k4-1)<<16) \| 3` | `0x00010000 \| k4` | `0x00010000 \| k8` |
| `0x00400003` | 见下表 | `0x00010000 \| k64` | 见下表（低16 = K/128） |
| `0x00600003` | `((k8-1)<<16) \| 7` | `0x00010000` | `0x00010000 \| k64` |

`0x00400003` 的 f2/f5 仍是分段/位域值，观测如下（K=128..768）：

| K | f2 | f3 | f5 |
|---:|---|---|---|
| 128 | `0x0007000f` | `0x00010002` | `0x00000001` |
| 256 | `0x000f000f` | `0x00010004` | `0x00010002` |
| 384 | `0x0017000f` | `0x00010006` | `0x00010003` |
| 512 | `0x0007003f` | `0x00010008` | `0x00000004` |
| 640 | `0x0027000f` | `0x0001000a` | `0x00010005` |
| 768 | `0x002f000f` | `0x0001000c` | `0x00010006` |

（f3 低16 = `2*(K/128)`；f5 低16 = `K/128`；f5 高16 与 f2 的高/低 16 位仍呈
分段/位域值，目前用上表覆盖 K=128..768。）

K 相位后面的 **pre-MAC + MAC 尾**（M=N=64 时）对所有 K 都相同：
pre-MAC `end=0x00600003` 的 `f2=0x0007001f, f3=0x00040001, f5=0x00000001`；
MAC `end=0x12400003` 的 `f2=0x003f0003, f3=0x00020001, f5=0x00040001`。

特例：**K=192**（不是 128 的倍数但仍是 64 的倍数）使用不同 schedule：先一个
`end=0x00011000`（`L31fS3`, f2=0x007f0000,f3=0x00080000,f5=0x00020000），再
`015 → 304 → 006 → 124(partial) → pointer → 006 → 124`，没有 `004` 组。K=48/96
也各自有 partial MAC。也就是说 K 的 schedule 按 `K mod 128`（以及 K 的大小）
分段，不能简单对所有 K 用同一个序列。

#### 10.4.4 其它可识别的字段

- K 相位 pointer 组（eng 2/3/10，end=0x00070001/3/7/0f）的 f6 是本地地址，
  f2=0x00070001/3/7，f3/f5=0。以 M=N=64 为例：
  | K | f6 (eng 2,3,10) |
  |---:|---|
  | 128 | `0x000f0040, 0x000f0060, 0x000f0070` |
  | 192 | `0x001700c8, 0x001700f8, 0x00170110` |
  | 256 | `0x001f0100, 0x001f0140, 0x001f0160` |
  | 384 | `0x002f0000, 0x002f0060, 0x002f0090` |
  | 512 | `0x003f0000, 0x003f0080, 0x003f00c0` |
  高 16 位是 `k8-1`，低 16 位是内存规划给的一个偏移；偏移不是简单线性式，需要
  继续解（或直接按 SRAM allocator 模型算）。
- LOAD/变换组（end=0x00011000）有 4 个常见 op 签名：`L71fS7`
  （0017/0020001f/0057/00700001）、`L71fS3`（0011/0020001f/0051/00700001）、
  `L31fS3`（0013/0020001f/0053/00700001）、`L50fS5`（0015/0020000f/0055/00700000）
  等。它们的 `f2` 高 16 位常见 `2*T-1` 形态（T=32→0x3f, 48→0x5f, 64→0x7f,
  80→0x9f, 96→0xbf），`f6` 通常为 0x00010001，`f3/f5` 是配套的 T/stride 描述。
  这类组的**数量和顺序**随 shape 变（mm64 有 40 个 `L71fS7`，m128 只有 20 个；
  n128/m128 还有 `L50fS5` 等），目前没有闭式规则；它们似乎对应 hbdk 对输入做
  的分块/转置/填充。
- 中段 `006/010/005/015/304` 等组在不同 shape 下会换用 `0011/0015/0013/0017`
  签名以及不同 f2/f3/f5；这些组的序列结构是当前参数化的主要难点。

### 10.5 本地 SRAM 地址/调度偏移（非 shape 字段）

以下字段在同一个 shape 的不同 engine 间递增，或在不同 shape 的调度下变化，
但它们编码的是**本地 SRAM 基址/偏移/指针**，不是维度：

- `f1`（槽位 1）与 `f4`（槽位 4）是成对的本地 buffer 地址。例：
  - mm64 最终 MAC 的 f1：`0x001fff80, 0x001fffa0, 0x001fffc0, 0x001fffe0`
    （每 engine +0x20）；f4：`0x001ffea0, 0x001ffec0, 0x001ffee0, 0x001fff00`
    （+0x20）。
  - m128 最终 MAC f1 每 engine +0x40；n128 的 f1 每 engine +1、mm128 的 f4 每
    engine +2；mm32 的 f1 +8、f4 +4。
  - 这些步长与 tile 大小/布局有关，但地址值是 allocator 的输出；不同 shape 的
    同一逻辑位置地址不可简单由 M/N/K 算出。
- `f6`（pointer 组）是本地地址指针（见 §10.4.4）。
- ACU 中还有大量 `fc000000` 写寄存器序列（同步/事件/标志）和 `f8c1xxxx`/`f8c2xxxx`
  VPU 调用序列；K=128 有 2 次 VPU 调用（866 条 ACU 指令），K=256 有 4 次
  （880 条），K=384/512 仍是 880 条但 VPU 模板换成 D（命令/调用段又不同）。
  这些控制码也含 K 相关的数值（例如 setup 组的 `0x1200ff`/`0x1201ff`/`0x1203ff`
  = `0x1200 | (2K-1)`），但调用次数/插入位置随 shape 变。

### 10.6 VPU / blob / 低区

#### VPU

- 4 种模板（字节数 / command 块大小 / md5 前 8 位）：
  | 模板 | 字节数 | cmd 块 | md5 | 形状相关参数 |
  |---|---:|---:|---|---|
  | A | 528 | 240 | `856006b1` | 无（固定寄存器值） |
  | B | 656 | 272 | `0c82a088` | 无 |
  | C | 624 | 256 | `0aa4c946` | 无 |
  | D | 1856 | 336 | `eb6e4610` | 无（合并模板，字段待逐项录入） |
- 每个 command 块的寄存器值 `f0016004..f0016038` **只由模板决定**（同模板在
  所有 shape 上逐字段相同）；与 shape 相关的只有：
  1. 模板指针 `f0003048`/`f000401c`（决定模板 A/B/C/D 及其放置地址）；
  2. `f00167f8`/`f00167fc`（两个 buffer 地址/长度，随 shape 的内存规划变）；
  3. 命令块数量与序列（见 10.2 表的 `vpu_cmds`/`tmpl` 列）：常见 `AACC`
     （240,240,256,256）、`ABC`（240,272,256）、`BB`、`BBBB`、`ABBC`、
     `AABBCC`、`CCC`、`DDDD`、`BBDD`、`DDBB` 等。
- 观察到的模板选择与 shape 的关系（非严格公式）：
  - 小/矩形 shape 常用 A/C（`AACC`）；
  - 含 M=128 或 N=128/256 或大 K 时出现 B（`BB`/`BBB`/`BBBB`/`ABBC` 等）；
  - K≥384 或大 128/256 输出时出现 D（1856B）；K=256 仍用 `BBBB`，K=192 用
    `AABBCC`（6 个命令块）。

#### blob

- 29 个 shape 的 blob 长度都是 **1288B**，patch 都是 26 项；patch 偏移布局在
  shape 间有差异（如第二个 image 指针可能在 0x188 而非 0x130）。
- canonical blob（把 26 个 patch 清零后）在 shape 间只有 8 个左右字段不同：
  - `0x0e0` **= buf0 字节大小**（29 个 shape 全部验证；buf0 是 spec 里第一个
    buffer，可能是 A 也可能是 B，取决于编译器对操作数的放置）。
  - `0x138` / `0x190`：这两个槽位是 image 里两段数据的字节大小，**具体哪一段
    取决于 shape 的内存规划，并不总是 rodata**。旧结论“0x138 = rodata”只适用于
    部分 shape（如 mm32/mm64/mm128）；反例：`k128` 的
    `0x138=0x8000(buf0), 0x190=0x400(rodata)`，`K=256` 的
    `0x138=0x10000(buf0), 0x190=0x400(rodata)`。对 M=N=64、K≥384 家族，
    `0xe0 = 0x138 = K*256`（buf0 字节数），`0x190 = 0x400`（ACU rodata 大小），
    `0x1e8 = 0x4000`、`0x260 = 0x1b80`。
  - `0x260` **= ACU `.text`（funcCall）字节大小**（29 个 shape 全部验证）。
  - `0x190` / `0x1e8`：与某个输入/中间 buffer 大小相关（例如 M32_N64_K64 是
    `0x2000`，M48 是 `0x3000`，M96 是 `0x6000`，M256 是 `0x10000`；但 K=128/large
    时会出现 `0x400`/`0x800` 等，尚未完全归结到具体 buffer）。
  - `0x0a8`：16 位左右的值，**同一 shape 两次不同图名编译相同**（mm64 与 test64
    都是 0x2dae），所以是 shape/编译相关但**不是图名哈希**；具体来源未定（看起来
    来自 outer ELF 的 `.horizon.hbm_info` 元数据）。板上把 `0xa8`、`0x3bc`、
    `0x3c8..0x3cf` 同时置 0 后，K=384 的输出仍与未修改的 oracle **逐位相同**，
    说明这些字段对 TAE 运行时数值没有影响，可在 byte-diff 时排除。
  - `0x3bc` / `0x3c8`：图名/构建相关，**不是 shape 字段**。同一 shape（mm64）
    用不同图名（base64 vs test64）重新编译时 ACU text、VPU text、0xa8 都不变，
    但 0x3c8 从 `0x21e9bdc0` 变成 `0xc9463377`（0x3bc 也变）。因此做 shape 差分
    时必须排除这两个字段；若做完整 image 的 byte-diff，需要固定图名或接受这
    两个字段不匹配。
- 操作数在 buf0/buf1 中的放置也会变：例如 n128（N=128,K=64）把 A 放 buf0、
  B 放 buf1 且 kernel 是 `buf0@buf1`；而 k128 等大多数 shape 是 A/buf1 与
  B/buf0。生成/调用 kernel 时不能假设固定顺序。

#### 低区 class

- 低区 `[0x7000,0xa0000)`（以及 head）并不是全局共享：29 个 shape 分成 5 类：
  - **L0**：与 mm64 低区逐字节相同；包括 mm64、m128、n128、k128、M32_N64_K64、
    M48、M96、M256_N64、M64_N32/48/96/256、K32/48/96/256、K128 的若干单变量等。
  - **L1**：K=192/384/512（与 mm64 差 34322B；这三者彼此相同）。差异包括
    `0x4000..0xbfff` 的 1.0/fp16 常量/表、以及 `0x10000/0x20000/...` 处嵌入的
    元数据（看起来是 blob 的 32-bit 字节序拷贝）。
  - **L2**：6 个大 shape（M128_N64_K128、M64_N128_K128、M128_N128_K64、
    M128_N128_K256、M256_N128_K128、M128_N256_K128），彼此相同（差 33230B）。
  - **L3**：mm32 与 mm128（两者相同，差 4434B；主要是 0x10000/0x20000/... 的
    元数据不同）。
  - **L4**：K=640 与 K=768（两者相同，与 mm64 差 23639B，与 L1 也不同）。它说明
    低区并不只由 VPU 模板 class 决定；K=640/768 虽与 K=384/512 同用模板 D 和
    同样的 7040B ACU，但嵌入的元数据/表不同。
- 这说明低区并非纯“共享 VPU 常量”，而是随 codegen class 变；新 class 的 kernel
  必须带对应的 low 模板/补丁。当前 `shared_low.lz4` 是 L0（且与 raw capture 在
  0x10000 等元数据处还有既有 canonical 差异，见 §10.7）。
- **Round 3 补充（M=N=64 K 家族）**：K=896、K=1024、K=1152 又各自形成了与
  L0/L1/L4 都不同的低区（两两 diff 约 5 万–15 万字节），并不是只缺 L1/L4 两个
  模板。但用 `shared_low.lz4`（L0）生成的 K=896/1024/1152 完整 image 在板上
  数值均正确；其中 K=896 用 L0 low 与用 oracle low 的输出**逐位相同**。因此至少
  对 M=N=64、K≥384 这一家族，L0 low 在实测 shape 上可作为通用低区；其它家族是否
  也能直接复用 L0 需另行验证。

### 10.7 参数化进展、验证与剩余限制

**已完成：**

1. `kernels/tae/extract_ir.py` 现在会在 `.rodata` 里扫描 quantInfo 记录串，自动
   处理 `const_pre`/`const0` 的顺序和大小；新格式 IR 用
   `const_pre 0xADDR count=N value=1` 表示 quantInfo 之前的全 1.0f 段。
2. `kernels/tae/gen_tae.py` 支持 `const_pre`，并在 `--check-image` 里分别比较
   `const_pre/quant/const0/acu_text/vpu_cmd/vpu_text`。IR 里新增可选的
   `shape M N K SCALE` 行：有它时生成器从 shape 推导 quantInfo
   （`channels=N`、`q=[0,SCALE^2,1,0]`）并校验 IR 中的值；现有 3 份 IR 已加
   `shape` 行，生成的 `src/tae/tae_data.c` 与之前逐字节相同（md5 不变）。
   用更新后的流程对 M32_N64_K64 生成 IR + image 做 byte-diff：
   `const_pre 0x0a0d00..0x0a6d00: 0 mismatch`、`quant: 0`、`const0: 0`、
   `acu_text: 0`、4 个 `vpu_cmd` 均 0、`vpu_text: 0`；`low_common` 有 4430B
   mismatch（仓库里的 `shared_low.lz4` 与 raw capture 的嵌入元数据不同，是既有
   canonical low 的已知差异；ACU/VPU 功能段全匹配）。另抽测 `M64_N64_K640`、
   `M64_N48_K64`、`M128_N256_K128`：所有存在/列出的
   const_pre/quant/const0/acu_text/vpu_cmd/vpu_text 段均为 0 mismatch；只有
   `low_common` 因 low class 不同而不同（`M64_N48_K64` 属 L0，剩 4430B 的既有 canonical 差异）。原 3 个 IR
   （mm32/mm64/mm128）加 `shape` 行后仍能生成与之前逐字节相同的 `tae_data.c`。
3. 新增 `kernels/tae/shape_table.json`（29 shape 的结构化元数据，无 capture 字节）
   和 `kernels/tae/shape_model.py`：把 quantInfo、K 相位四组字段、最终 MAC
   (f2,f3,f5)、mac_pairs 写成可执行规则。`shape_model.py --self-test` 对 29 个
   shape 做 169 项检查，全部通过；`--report M N K` 可查看预测值。

**尚未完成 / 下一步：**

> **Round 3 更新**：M=N=64、K=128*n（n≥3）这一受限家族已经可以直接由
> `kernels/tae/mm64k.py` 生成完整功能 image/blob（见 §10.9）；下面列的是更一般
> (M,N,K) 以及该家族之外 shape 的剩余问题。

1. **完整 (M,N,K)→image 的合成还没有打通**（受限家族除外，见 §10.9）。主要缺三块：
   - hbdk 的 **schedule/tiling 选择**：不同 shape 的 TAE 组序列（LOAD 数量与顺序、
     中段 006/010/005/015/304 的组合、是否出现 partial MAC）不是简单公式；K 相位
     只在 M=N=64 且 K 为 128 倍数时有清晰规则。
   - **本地 SRAM / DDR 内存规划**：f1/f4/f6、VPU 67f8/67fc、VPU 命令块地址都是
     allocator 输出；目前只能按 shape 记录，未复现分配算法。
   - **低区 class 与 VPU 模板 D**：需要额外存 L1/L2/L3/L4 low 模板（以及 D 的字段
     表）才能生成对应 class 的完整 image；目前只支持 L0/template A/B/C 的既有
     IR 路径。
   因此 `gen_tae.py` 仍然是“每 shape 一份 IR”的最终合成器；`shape_model.py`
   是字段级参数化，不是完整 image 生成器。下一步建议在受限家族（例如
   M=N=64、K 为 128 的倍数且 ≥256）先补齐：ACU 控制骨架参数化、VPU 调用/模板
   序列、f1/f4/f6 与 VPU 地址的 allocator 模型、L1 low 模板，先让 K=384/512
   （以及新的 K=640 等）实现 byte-diff + 板上数值；再把 M/N 的单变量规则并进去。
2. **`0x3c8`/`0x3bc` 图哈希与 `0xa8`**：完整 image byte-diff 需要固定图名或逆向
   哈希算法；目前通过结构化 IR 里的值规避。Round 3 已实测这三个字段（连同
   `0x3cc`）对运行时数值无影响，可在差分时排除。
3. **K=640/768（已验证）**：两 shape 的 015/304/006 三组字段都精确符合上述
   K 公式，004 的 f3/f5 低16 也符合（f2/f5 高位按表）；尾部/pre-MAC 仍与
   M=N=64 常量一致。它们已加入 `shape_table.json`（low_class=L4），
   `shape_model.py --self-test` 169 项全过。这说明 K 字段公式本身在 M=N=64
   上是可靠的，真正阻碍完整 image 合成的是 schedule/控制码/地址/低区。

### 10.8 新 shape 的板上数值抽测

用 `mk_run3` 直接跑 capture 的 image/blob/spec（开发期工具，不进仓），抽测 4 个
新 shape。输入取 `q*0.01`（q 为 [-100,100] 随机整数），期望值为整数点积
`(qA@qB)*1e-4`；这样避免随机小数落在 qcast 的 0.5 量化边界时由舍入方向造成
的逐元素差异。

| shape | 输出元素 | max abs | rel L2 |
|---|---:|---:|---:|
| `M64_N64_K384` | 4096 | 4.31e-4 | 9.80e-6 |
| `M64_N64_K512` | 4096 | 4.60e-4 | 9.71e-6 |
| `M64_N64_K640` | 4096 | 4.41e-4 | 9.52e-6 |
| `M128_N128_K256` | 16384 | 4.60e-4 | 9.41e-6 |

说明：这里验证的是 **capture 的 image/blob** 在这些新 shape 上数值正确、且
量化为 `q=round(x/0.01)`、输出为 `(qA@qB)*1e-4`；**不是**参数化生成器合成的
新 image（后者仍受 §10.7 的限制）。

### 10.9 Round 3：M=N=64、K=128*n（n≥3）家族完整功能 image 参数化

`kernels/tae/mm64k.py` + `kernels/tae/mm64k_model.json` 现在可以直接从 K 生成
完整功能 image/blob（不再需要每 shape 一份 capture IR）。`gen_tae.py` 增加入口：

```bash
python3 kernels/tae/gen_tae.py --mm64k 896 \
    --out-image /tmp/k896.bin --out-blob /tmp/k896.blob --out-spec /tmp/k896.spec \
    --mm64k-oracle-image /path/to/oracle_i.bin
python3 kernels/tae/mm64k.py --self-test
```

**覆盖范围**：M=N=64，K=256（固定特例）以及 K=128*n，n≥3（K≥384）。

- **K=256（n=2）**：使用 VPU 模板 B / `BBBB`（command 块 4×272B、模板 656B），
  其 880 条 ACU 与 VPU 模板作为固定特例存入 `mm64k_model.json` 的 `k256` 段；
  image 布局地址不变，blob 同样满足 `0xe0=0x138=K*256`，spec/patch 表与 K≥384
  相同。离线对 oracle image 的 `rodata`、`acu_text`、4 个 `vpu_cmd`、`vpu_text`
  均 0 mismatch，spec 逐字符相同。
- **normal 分支**（n 不是 2 的幂）：880 条 ACU 的 op 和 imm 全部写成 n 的仿射式
  `base + slope*(n-3)`；slope 只有少数非零（12 个 op、133 个 imm）。模型由
  n=3/5/6（K=384/640/768）训练，在 hold-out **n=7（K=896）和 n=9（K=1152）**
  上 880 条 op/imm 全部逐字相等。
- **pow2 分支**（n=4/8，即 K=512/1024）：在 normal 模型上叠加 24 个 op 变体
  （常量），以及 4 个 `00400003` 组的 f1/f2/f4/f5 特殊编码：
  `f1_hi=(125n)//2-1`、`f1_lo=K+8+e*(n//2)`、`f2=((2n-1)<<16)|0x3f`、
  `f4_hi=f1_hi+3*(n//4)`、`f4_lo=e*(n//4)`、`f5=((n//8)<<16)|n`（n=4,8 已核
  对；n≥16 的 pow2 尚未 capture 验证）。
- **VPU**：4 个 336B command 块共用同一 base 模板，仅 3 个寄存器随 n 变：
  `f00167fc = [K*256, K*256+0x2000*(n//2), 0, 0x2000*(n//2)]`、
  `f00167f8 = [0, 0x8000*(n//2), 0xa000*n, 0xe000*n-(0x4000 if n&1 else 0)]`、
  `f00167f4 = 2*((n+1)//2)`。VPU 模板 D（1856B）在 K=384..1152 上不变。
- **rodata / blob / patches**：rodata 为 64 通道 quantInfo；blob 模板 1288B，
  仅 `0xe0 = 0x138 = K*256`；patch 表/spec 字段在家族内恒定（26 项）。
- 生成器统一使用 `shared_low.lz4`（L0）低区，前 `0x7000` 清零。

**验证结果**：

- 离线 byte-diff（对 oracle image）：K=384/512/640/768/896/1024/1152 的
  `rodata`、`acu_text`、4 个 `vpu_cmd`、`vpu_text` **全部 0 mismatch**；
  spec 与 oracle **逐字符相同**；canonical blob 仅 `0xa8/0xa9`、
  `0x3bc/0x3bd`、`0x3c8..0x3cd` 等元数据/哈希字段不同（见 §10.6）。
- 板上数值（用生成器产出的 image/blob/spec，配合 `shared_low` L0 低区，
  输入仍取 `q*0.01` 整数点积）：

| shape | 分支 | 输出元素 | max abs | rel L2 |
|---|---|---:|---:|---:|
| `M64_N64_K896` | normal hold-out (n=7) | 4096 | 6.71e-4 | 9.51e-6 |
| `M64_N64_K1024` | pow2 (n=8) | 4096 | 7.59e-4 | 9.59e-6 |
| `M64_N64_K1152` | normal hold-out (n=9) | 4096 | 7.90e-4 | 9.65e-6 |

  其中 K=896 用 L0 low 与用 oracle K=896 low 的输出**逐位相同**。

**仍未覆盖**：

- K=128（n=1）用另一套 866 条 ACU，也不在 `mm64k` 范围。
- n≥16 的 2 的幂（K≥2048）尚未做 capture 验证；当前 f5 的 `(n//8)<<16|n`
  是外推假设。
- 生成器不重建 ELF/hbm 元数据（与既有 IR 路径一致，相关区域留 0）；低区用
  L0 且未对任意 n 证明，但 K=896/1024/1152 已实测通过。

## 11. Qwen3 ACU-only int8 kernels（P1）

### 11.1 图与产物差异

开发期 oracle 图由 `kernels/tae/hb_mm_i8.py` 生成：两个输入是 **si8**
（不是 f32），`qnt.scast` 到 `!qnt.uniform<si8: f32, 1.0>` 后做
`hbir.matmul`，输出 f32。与 f32 输入图相比：

- outer hbm ELF 只有 `.horizon.acu_elf`，**没有** `.horizon.vpu_elf`；
  因此 IR 里没有 `block` / VPU text，`vpu_cmd` 为空。
- 没有 VPU quantize/dequantize；内核直接计算 `A_int8 @ B_int8`，
  输出 f32（scale 1.0）。用 int8 identity/随机输入验证过：
  `out = inputs[1] @ inputs[0]`，其中
  `buf0 = B (K×N int8)`、`buf1 = A (M×K int8)`、`buf2 = out (M×N f32)`。
- 所有 12 个形状都是 3 个 buffer、26 个 patch、blob 1288B；ACU `.rodata`
  是 `channels=N` 的 quantInfo 记录 `[0,1,1,0]`（16B/条），ACU `.text`
  是 8B 指令流。
- 低区 `[0,0xa0000)` 未被引用。fresh capture 里观察到两类 low 内容
  （`i8_m1_k1024_n1024` / `i8_m16_k1024_n1024` / `i8_m16_k2048_n1024`
  的 md5 前缀 `14a6f65e`，其余 `157e3952`），但把 oracle image 的 low
  全置零后输出与全图逐位一致；`gen_tae_i8.py` 生成的 12 个 image 也全部
  使用全零 low 并在板上数值通过。因此 ACU-only Qwen kernel **不需要**
  `shared_low.lz4`；IR 里的 `low_region shared_low.lz4` 仅为格式占位。

### 11.2 12 个形状的布局

`rodata`/`acu_text` 是 image 绝对偏移；`bufs` 是 `B/A/out` 字节数；
`high LZ4` 是生成器压缩后的大小（rodata 已改为 init 时填充）。

| M | K | N | image_len | rodata @ addr / size | acu_text @ addr / ins | bufs B/A/out | high LZ4 |
|---|---|---|---|---|---|---|---|
| 1 | 1024 | 1024 | 0x150000 | 0xa0bc0 / 0x4000 | 0xa4bc0 / 1632 | 1048576/1024/4096 | 6867 |
| 1 | 1024 | 2048 | 0x150000 | 0xa0bc0 / 0x8000 | 0xa8bc0 / 1818 | 2097152/1024/8192 | 8369 |
| 1 | 1024 | 3072 | 0x160000 | 0xa0bc0 / 0xc000 | 0xacbc0 / 4048 | 3145728/1024/12288 | 8125 |
| 1 | 1024 | 151936 | 0x3d0000 | 0xa0c00 / 0x251800 | 0x2f2400 / 25426 | 155582464/1024/607744 | 31738 |
| 1 | 2048 | 1024 | 0x150000 | 0xa0bc0 / 0x4000 | 0xa4bc0 / 1664 | 2097152/2048/4096 | 6931 |
| 1 | 3072 | 1024 | 0x150000 | 0xa0bc0 / 0x4000 | 0xa4bc0 / 1664 | 3145728/3072/4096 | 6942 |
| 16 | 1024 | 1024 | 0x150000 | 0xa0bc0 / 0x4000 | 0xa4bc0 / 1880 | 1048576/16384/65536 | 7727 |
| 16 | 1024 | 2048 | 0x150000 | 0xa0c00 / 0x8000 | 0xa8c00 / 1880 | 2097152/16384/131072 | 8589 |
| 16 | 1024 | 3072 | 0x160000 | 0xa0c00 / 0xc000 | 0xacc00 / 4536 | 3145728/16384/196608 | 9129 |
| 16 | 1024 | 151936 | 0x3d0000 | 0xa0c00 / 0x251800 | 0x2f2400 / 25452 | 155582464/16384/9723904 | 31295 |
| 16 | 2048 | 1024 | 0x150000 | 0xa0c00 / 0x4000 | 0xa4c00 / 1996 | 2097152/32768/65536 | 8039 |
| 16 | 3072 | 1024 | 0x150000 | 0xa0c00 / 0x4000 | 0xa4c00 / 1996 | 3145728/49152/65536 | 8067 |

要点：

- `channels = N`；lm_head 的 rodata 是 151936×16B = `0x251800`，
  ACU text 约 2.5 万条。`extract_ir.py` 原实现对 rodata 的 quantInfo 扫描是
  O(channels²)，在 151936 上会挂死；现已改为单遍收集 + 连续段统计，并在
  读取 spec 时使用真实 `img_size`（不再硬编码 0x150000），同时支持无
  `.horizon.vpu_elf` 的 ACU-only capture。
- 12 个 kernel 的生成数据合计：静态 image BSS 20.9MB（每 kernel 1.3–4.0MB），
  高区 LZ4 合计 138.5KB；`src/tae/tae_i8_mm_data.c` 约 1.0MB。
- 生成流程：

```bash
python3 kernels/tae/extract_ir.py tae_i8_m1_k1024_n1024 \
    shapes/i8_m1_k1024_n1024_i.bin shapes/i8_m1_k1024_n1024_before.bin \
    shapes/i8_m1_k1024_n1024_s3.txt kernels/tae/ir_qwen/i8_m1_k1024_n1024.ir
python3 kernels/tae/gen_tae_i8.py      # -> src/tae/tae_i8_mm_data.c
```

  Qwen IR 不写 `shape` 行（使用 capture 的 `rodata q`），因此
  `gen_tae_i8.py` 按文件名 `i8_m{M}_k{K}_n{N}.ir` 得到 shape；运行时由
  `tae_mm_f16.c` 的 shape 表选择。
- 板上数值与耗时汇总见 `docs/tae.md` §6.4；测试程序
  `tests/test_tae_mm_f16.c`。
