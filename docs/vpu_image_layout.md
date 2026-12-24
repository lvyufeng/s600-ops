# VPU kernel image / blob 逆向布局（自研生成器参考）

本文记录 S600 VPU 静态 kernel 的 **image 与任务 blob 布局**，以及
`kernels/vpu/gen_vpu_self.py` 自研生成器（无 hbdk/hbm、无 capture 数据参与构建）
的发射规则。逆向过程中用于比对的 capture 文件只作为测试 oracle
（`oracle_check.py`），库和生成器都不读取它们。

约定：除特别说明外偏移均为 blob/image 内字节偏移；整数小端。

## 1. 总体结构

一个 VPU kernel 由三部分组成，运行时通过 `s600_kernel_t` 描述：

1. **image**：设备侧 ACU 程序 + ACU 只读数据 + VPU 命令表 + VPU 模板；
2. **blob**：包含 TaskHeader、TaskBasicInfo（memspace/地址描述）、
   TaskDetail（funccall / GPR 描述）和 footer 的任务包；
3. **patch 表**：运行时按它改写 blob 中的地址字段（buffer host/dev、
   image base + delta、core）。

`libbpu` 解析 blob，把 image 搬进设备内存并按 memspace 顺序建立映射；固件从
TaskBasicInfo 的 memspace 表取得各段地址，从 TaskDetail 取 funccall 与 GPR
描述来启动 ACU 调度程序，ACU 再以命令表配置 VPU 并执行 VPU 模板。

## 2. image 内的四块

| 块 | 1x1024 f32 binary 自研布局 | 大小 | capture 布局（仅作对照） |
|---|---|---|---|
| ACU text（调度程序） | `0x1000` | `0x15a0` | `0xa3b40` |
| VPU cmd（寄存器初始化） | `0x3000` | `0x100` | `0xa5c00` |
| VPU template（指令流） | `0x3100` | `0x2a0` | `0xa5d00` |
| ACU rodata | `0x4000` | `0x3000` | `0xa0b40` |
| 整个 image | `0x7000` | | `0xb0000`（0xa0000 共享低区 + 0x10000） |

自研布局把低区留空（binary 1x1024 不依赖共享低区，见 §5）。各地址由问题
补丁表传给固件，不写死在指令里；image 内唯一的地址立即数是 ACU text 里
调用 VPU 的 cmd PC，由 `build_acu_text()` 按实际 cmd 偏移重定位。

### 2.1 VPU template（672B = 84 条 × 8B）

- 模板由 `vpu_tables.TPL_672`（84 对 `(imm, opword)`）生成；
- 4 个 ALU 槽位 `ALU_SLOTS = (55, 58, 60, 62)`，op nibble 在
  `opword[8:12]`：`add=0x0, max=0x4, min=0x6, mul=0x8, sub=0xC`；
- 其余字段为 shape/dtype 固定值。与 capture oracle 逐字节 diff = 0
  （5 个 op 都比对）。

### 2.2 VPU cmd（256B = 32 对 `(reg, value)`）

- 表由 `vpu_tables.CMD_BIN1024` 给出；
- 两处寄存器写入 template 地址，由 `build_cmd(tpl_off)` 重定位：
  - `reg 0xF0003048 = 0x10000000 | (tpl_off >> 4)`
  - `reg 0xF000401C = 0x01000000 | (tpl_off >> 8)`
- 其余寄存器为 shape 类固定值，与 oracle 逐字节一致。

### 2.3 ACU text（shape 类固定调度程序）

- 1x1024 f32 binary 为 692 条 8B 指令（`0x15a0` 字节），**op 无关**
  （mul/div 的 ACU ELF 相同，exp/neg 相同）；它是一段按 shape 类（shape /
  dtype / 缓冲数）固定的逆向指令表 `vpu_tables.ACU_BIN1024`，不是从 capture
  复制的原始 image；
- 唯一 image 相对立即数在指令 482（`opword = 0xF8C10001`）：
  `imm = 0x10000000 | (cmd_off >> 4)`，`build_acu_text()` 做重定位；
- 不同 shape 类（unary 560/528、736、f16、其他长度）是不同的 ACU 程序，
  需分别提取指令表。

### 2.4 ACU rodata

- 1x1024 binary 为 `0x3000` 字节常量，全部是 `float 1.0f (0x3f800000)`，
  自研生成器直接生成；
- unary/f16 家族的 rodata（0x7000 / 0x7f80 等）内容尚未分析。

### 2.5 共享低区 `[0, 0xa0000)`

- capture image 的 `[0, 0xa0000)` 是共享数据区；**560B unary 可能引用其中
  常量，清零后曾挂死**，不要动；
- binary 1x1024 只用 rodata，低区全零（自研 image）已实测可跑；
- 后续扩展 unary 时需要把用到的低区常量一起纳入生成器。

## 3. blob 容器

以 3-buffer（`nbuf=3`）1x1024 binary 为例，blob 总长 `0x508`：

```
0x000  u64  0x80                      ; TaskHeader 段长度（固定）
0x008  TaskHeader flatbuffer (0x80 B)
0x088  TaskBasicInfo flatbuffer (0x230 B)
0x2b8  "BASICEND" (8 B)
0x2c0  TaskDetail flatbuffer (0x230 B)
0x4f0  footer: u32 0xF83978A7, u32 0x000C0024, u64 total(=0x508)
0x500  "HBFW_END" (8 B)
```

布局要点：

- 段起点/长度由 TaskHeader 的两张 **TableInfo** 描述；
- TaskBasicInfo 段长 `TI1.f1` 包含尾部 8B "BASICEND"（`0x88+0x238=0x2c0`）；
- TaskDetail 段长 `TI2.f1` 从 "BASICEND" 起算到 "HBFW_END" 前（`0x2b8+0x248=0x500`）；
- 整个 blob 总长必须 **8 字节对齐**（footer 的 u64 位于 `total-0x10`）。

### 3.1 TaskHeader（固定 0x00..0x88）

| 偏移 | 内容 |
|---|---|
| `0x00` | `u32 0x80, u32 0`（word0 是首段长度，必须保留 0x80） |
| `0x08` | root uoffset `0x14` → root 表 `0x1c` |
| `0x0c` | root vtable：`(vsize=16, osize=30, [4,8,0,20,12,16])` |
| `0x1c` | root 表：f0→TI1 `@0x70`，f1→TI2 `@0x48`，f2 可省略(12B struct)，f3 u64 = total，f4 u32 = footer magic 偏移 (`total-0x18`)，f5 u32 = footer base 偏移 (`total-0x20`) |
| `0x3a` / `0x48` | TI2 vtable `(14,26,[8,16,0,0,4])` / 表：f0 u64 段起点偏移，f1 u64 段长，f4 u32 段内容长度 |
| `0x62` / `0x70` | TI1 vtable `(14,24,[8,16,0,0,4])` / 表：同上；f0 `@0x78` 恒为 `0x80`，f1 `@0x80` 起始 8 字节与 TaskBasicInfo 数据重叠（设计如此） |

**TableInfo 语义（关键）**：

- `f0`：段起始偏移，**相对 `blob+8`**（TI1: `0x80` → `0x88`；TI2: `0x2b8` → `0x2c0`，指向 "BASICEND" 后 8 字节）；
- `f1`：段长（TI1 到下一段起点；TI2 到 "HBFW_END" 前）；
- `f4`：**段内容 flatbuffer 长度**：
  - TI1.f4 = TI1.f1 − 8（不含 "BASICEND"）；
  - TI2.f4 = TI2.f1 − 0x18（去掉 8B "BASICEND" + 16B footer）；等价于 `total - secb_prefix - 0x20`；
  - f4 写错（实测 0/过大/过小）会导致挂死或静默输出全 0。

### 3.2 TaskBasicInfo（section A）

- root vtable `(14,28,[8,0,12,7,24])`（3 buffer；2 buffer 为 `(14,24,[8,0,12,7,20])`）：
  - f0 → `vector<RelocatableMemoryDesc>`（memspace 表）
  - f2 u64 = `0xdab`
  - f3 u8 = `1`
  - f4 u32 core index（capture 原为 `0xffffffff`，运行时补丁写 0；自研直接写 0）
- memspace 表 vtable `(18,44,[8,16,0,4,0,24,32])`：
  - f0 u64 addr @+8；f1 u64 size @+16；
  - f3 uoffset @+4 → `vector<DeviceAddr>`（2 项）；
  - f5 u64 dev @+24；f6 u64 host @+32；
  - f2/f4 字段在 capture 中均省略（可空）。
- DeviceAddr 子表：
  - `sub0`：`(8,12,[0,4])`，f1 u64 dev @+4（f0 省略）；
  - `sub1`：`(8,20,[4,8])`，f0 u32 `4` @+4，f1 u64 host @+8。
- **memspace 顺序**：`[ACU text, buf[n-1] .. buf[1], ACU rodata, buf0]`，
  即 `ms0=text`，`ms1=buf2`，`ms2=buf1`，`ms3=rodata`，`ms4=buf0`（3-buffer）；
  2-buffer 为 `[text, buf1, rodata, buf0]`。
- 各字段由补丁表填写（§4），自研生成器在 `build_blob()` 里记录精确偏移。

### 3.3 TaskDetail（section B）

固件解析该段；实测 **对布局/顺序敏感**：把语义完全等价的表重排后，固件会
静默不执行（全 0）甚至挂死。因此自研生成器不重排，而是把逆向出的固定
wire 布局作为表放进 `vpu_tables.DETAIL_B`（3/2 buffer 各一份），生成时按表
发射并用 `DETAIL_B_GPR` 写入 GPR 寄存器/类型/值（节点信息子树已整体清零）。

表结构（3-buffer，2-buffer 仅少一组 GPR）：

- root `(12,20,[7,8,12,16])`：f0 u8 = 1，f1 → B1，f2 → 字符串 `","`，
  f3 → 表 { f0 → `vector<u32>[0x16,0,0,0,0,0]` }；
- B1：`(6,8,[4])`，f0 → `vector<funccall>`（长度 1）；
- FUNCCALL `(18,28,[8,7,12,0,16,20,24])`：
  f0 → `vector<GprDesc>`，f1 u8 = 1，f2 → empty 表，f4 u32 = `0x10`，
  f5 u32 = `8`，f6 → empty 表；
- GprDesc `(10,14,[6,5,8])`：f0 u16 reg @+6，f1 u8 type @+5，f2 → GprVal
  `(6,8,[4])` { f0 u32 value @+4 }；
- GPR 顺序与取值（按 memspace 顺序）：
  - `nbuf=3`：regs `[6,5,4,2,3]`，type `[1,1,1,1,2]`，value `[1,2,3,4,0xffff]`；
  - `nbuf=2`：regs `[5,4,2,3]`，type `[1,1,1,2]`，value `[1,2,3,0xffff]`；
  - value 1..m−1 对应 memspace 序号，`0xffff` 为特殊值（image/最后一项）。
- 实测不可达的节点信息子树（`node_name` / `estimated_time` / `tid` 等）
  已清零，不影响执行；节点名等字段本身改了也不影响。

### 3.4 footer 与对齐坑

- footer 16B：`u32 magic = 0xF83978A7`（字节序 `a7 78 39 f8`）、
  `u32 0x000C0024`（3-buffer）/`0x000A0000`（2-buffer）、`u64 total`；
  magic 前的 8 字节是 empty table 的 vtable+table（`04 00 04 00 04 00 00 00`），
  TaskHeader.f5 指向它。
- **total 必须 8 字节对齐**，否则 footer 的 u64 在 `total-0x10` 非对齐：
  在板上表现为 `rc=0` 但输出全 0，或执行挂死（`timeout`）。这是自研 blob
  最初静默全 0 的根因，`gen_vpu_self.py` 里用 `assert total % 8 == 0` 保证。
- **total 必须同时写入** TaskHeader.f3、footer 的 u64、TI2.f1/f4 等所有
  依赖长度的字段；只改一处会静默全 0（padding 实验证实）。
- magic 必须是 `0xF83978A7`（注意小端字节序不是 `0xA77839F8`）。

## 4. 补丁表（spec 格式）

```
img_size <len>          # image 总长
n <elements>            # 元素数（1024）
nbuf <N>
buf <idx> <size> <usage> # usage: 1=输入/读写 2=输出
core <off>              # 写 0（TaskBasicInfo.f4）
addr <off> <buf>        # 写 buffer 的 host 虚拟地址
dev <off> <buf>         # 写 buffer 的 device IOVA
host <off> <buf>        # 写 buffer 的 host IOVA
imgaddr <off> <delta>   # 写 image host 虚拟地址 + delta
imgdev <off> <delta>    # 写 image device IOVA + delta
imghost <off> <delta>   # 写 image host IOVA + delta
```

- 每个 memspace 5 处补丁：`addr`、f5、f6、sub0(f1)、sub1(f1)；
  image 的两个 memspace 用 `img*` 版本。共 `2 + nbuf` 个 memspace × 5 处
  （3-buffer = 25 处，2-buffer = 20 处）。
- 偏移：memspace 表 `t` 的 f0=`t+8`、f5=`t+24`、f6=`t+32`；
  `sub0` 的 f1=`p+4`；`sub1` 的 f1=`p+8`。
- `s600ops` runtime 新增 `S600_PATCH_IMGADDR = 6`（写 image 的 host 虚拟
  地址 + delta）；旧 `mk_run` 不认该行（按未知键消费两个 token 忽略），
  实测 image memspace 的 f0 写 0 也能跑（固件主要用 dev/host 字段），但
  自研 spec 仍输出该行以兼容 runtime。
- 补丁表由 `gen_vpu_self.build_spec()` 输出，`s600ops` 的 C 内核描述符与
  该表一一对应。

## 5. 自研 vs capture 对照

| 项 | capture（hbdk 产物，仅 oracle） | 自研 `gen_vpu_self.py` |
|---|---|---|
| image 布局 | `0xa0000` 低区 + `0xa3b40/0xa5c00/0xa5d00/0xa0b40` | `0x1000/0x3000/0x3100/0x4000`，总长 `0x7000` |
| 低区 `[0,0xa0000)` | 共享数据，部分 family 依赖 | 全零 |
| VPU 模板/cmd | 从 capture 提取 | 由 `vpu_tables.py` 的逆向表生成，逐字节 = oracle |
| ACU text/rodata | capture 提取 | 逆向指令表生成 / 1.0f 常量生成，逐字节 = oracle |
| blob 头部/section A | hbdk flatbuffer | 自研前向 flatbuffer writer（vtable/table/vector/string） |
| blob section B | hbdk flatbuffer | 固定 wire layout 表 + 自写 GPR 字段 |
| footer/total/补丁表 | hbdk 值 | 自算（对齐检查 + 自动填所有长度字段） |

## 6. 验证与已知边界

- `python3 kernels/vpu/oracle_check.py`：5 个 binary op 的模板、cmd、ACU text、
  ACU rodata 与 capture 逐字节 diff = 0（PASS）。
- 自研 kernel 上板：`gen_vpu_self.py --op add|mul` 生成 image/blob/spec，
  板端 add/mul 与 fp32 参考 **逐位一致**（bit-diff = 0，`mk_run` 与带
  `imgaddr` 的 runner 各验证一次）。
- **当前自研生成器只覆盖 1x1024 f32 binary（add/max/min/mul/sub）**。
  2-buffer unary（560/528）、736 混合、f16 仍使用 capture 派生的 image
  片段；`DETAIL_B[2]` 模板已提取，但还需从对应 capture 提取 `TPL_*`、cmd、
  ACU 指令表/rodata 与可能的低区常量后才能切换到自研生成。
- 其他 shape 类（不同长度/布局/更多缓冲）需要各自的：
  模板表、cmd 表、ACU 指令表、rodata、memspace 顺序与 GPR 表；
  `DETAIL_B` 也需按 shape 类扩展（固件对该段布局敏感）。
- 固件对 TaskDetail 布局敏感的具体校验/读取方式尚未从固件反汇编确认；
  当前以“固定布局表”规避，后续若要泛化其它 family 需带模板一起提取。
