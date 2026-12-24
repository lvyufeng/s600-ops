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
- `[0x007000, 0x0a0000)` 在三组 capture 间**逐字节相同**，是 VPU 模板共享的
  常量/查表区。f32 I/O 的 TAE 图带 VPU quantize/dequantize 模板，会读这片区域，
  所以 f32 kernel **必须**带它；不是“残留垃圾”。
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

观察：

- `.rodata` 的 quantInfo 通道数 = M 或 N 相关维度（32/64/128），f32 输出图还有
  一段 `1.0f` 常量缓冲，其大小也是 shape 相关的（mm32 7168、mm64 4096、mm128 0）。
  生成器已按 `channels / const0 / count` 参数生成，不再写死 0x4400。
- ACU text 长度和内容随 shape 变（代码特化）；VPU task command 数量固定为 4
  但块 stride 和模板数量会变（mm128 是 4 个 272B 命令块 + 1 个 656B 模板）。
- blob 的 patch 偏移布局也不同（mm128 的第二个 image 指针在 0x188 而非 0x130，
  等等），这些直接记录在各自 IR 的 `spec` 段里，runtime 只按 kind/offset 执行。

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

`.rodata` 0x4400 字节完全由参数生成：

- `0xa0cc0` 起 64 个 16B 记录：`[bias=0, sumin_scale, output_scale=1.0, 0]`
  - mm64_8：`sumin_scale = 1e-4`（即输入量化 scale 0.01 的平方），输出 f32。
  - 研究仓 p9（scale=0.01）同型；p15（int8 输出）这里是 `[0, 0.01, 1, 0]`。
- `0xa10c0` 起 4096 个 `1.0f`（constant_0，矩阵乘的初始化/偏置占位）。

生成器从 IR 的 `rodata` 行（`channels/q/const0/count/value`）现场拼出，不存字节。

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

- `0xf0003048`：`0x10000000 | (VPU_PC >> 4)`，指向 VPU 模板入口
  （block 0/1 → `0xa8e00`，block 2/3 → `0xa9100`）。
- `0xf000401c`：`0x01000000 | (VPU_PC >> 8)`，同上模板入口的另一种编码。
- `0xf0016000..0xf0016038`、`0xf00167f4..0xf00167fc`：VPU 模板的 shape/stride/
  buffer 偏移等参数。**语义未逐个解出**；目前作为 IR 常量保留。注意它们不是
  运行期 buffer 指针（buffer 指针由 ACU 在运行期通过 blob patched 的值写寄存器）。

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

blob 里还有两个词（0x3b8/0x3c8）在不同分配之间会变（疑似校验/随机），但
**不影响执行**（p15 一直用旧值也能跑）；生成器保留捕获到的常量。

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
image_len 0x150000
outer_elf 0xa0000            # 仅记录，生成器忽略
low_region shared_low.lz4 0x0
rodata 0xa0cc0 channels=64 q=0,1e-4,1,0 const0=0xa10c0 count=4096 value=1
                             # mm128 没有 const0 字段；mm32 是 channels=32 count=7168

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

1. **shape 仍是每 shape 一份 IR**：已有 mm32/mm64/mm128 三份并验证通过，但
   M/N/K 的字段公式尚未解出；下一步对 fresh 的 mm32/mm64/mm128 以及 p7 的
   m128/n128/k128 单变量变体做 ACU text 对齐/约束求解。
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
