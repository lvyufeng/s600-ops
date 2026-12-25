# ACU 指令集（s600 TAE 控制单元）逆向规范

> 状态：**v1（结构层完整，语义层部分确定）**
> 对应工具：`tools/acu_disasm.py`（`--self-test` 对仓内 19 个 `.ir`、
> 90194 条指令全部通过；字节覆盖 100%）。
> 关联文档：`docs/tae_acu_ir.md`（image/blob/IR/字段规则的既有结论）、
> `docs/vpu.md`、`kernels/tae/shape_model.py`、`kernels/tae/shape_table.json`。
> 本文只写 `tools/acu*` 与 `docs/acu_isa.md` 范围内的新结论，不改既有模块。

---

## 0. 一句话结论

- ACU 程序 = 一条**顺序直号**的 8 字节指令流（无分支/跳转/ACU 级循环；
  循环都在 TAE 引擎或 VPU 模板内部）。
- 每条指令 `(imm32, op32)`，`op32 = engine:4 | reg:8 | sub:4 | arg:16`。
- 指令按 `engine` 分 5 类：**TAE**(4 个)、**setup**(2)、**ptr**(3)、**fin**(2)、
  **CTL**(1)。每类有固定的“配置组”模板（slot 由 `(reg,sub)` 决定）。
- **ACU 调用 VPU 的机制完全解出**：每段 VPU = 4 条 `reg=0x8c` 指令
  （size / ptr / go / commit），`imm` 上给 `@VCMD4` 指针与块大小；VPU 模板
  是在 VPU task-command 块里用 `@VTEXT4/@VTEXT8` 指定的。
- 一个 task 内 **可任意串联多个 TAE 段与多个 VPU 段**（f32 I/O 的
  `mm32/64/128` 就是 hbdk 自己这么做的：VPU quantize → TAE matmul →
  VPU dequantize，同一 ACU 程序、同一个 task）。Qwen i8 的 12 个 kernel 是
  ACU-only（无 VPU）。
- 仍待板测确认的只有两处：**事件位/屏障的精确硬件语义**、以及
  **非 MAC 类 TAE 组的 DIM 字段**（见 §9/§11）。

---

## 1. 指令编码

### 1.1 8 字节对

image 里 `.text` 按每 8 字节一条顺序存放（小端）：

```
+0  imm32     值 / 数据 / 地址 / 命令字
+4  op32      目标引擎 + 寄存器 + 子字段 + 参数
```

与 VPU 指令（同样 8B 对，`imm32, op32`）同构，但字段含义不同。

### 1.2 op32 位域

```
 31        28 27        20 19   16 15              0
+-----------+------------+-------+-----------------+
|  engine   |    reg     |  sub  |       arg       |
|   (4)     |    (8)     |  (4)  |      (16)       |
+-----------+------------+-------+-----------------+
```

| 字段 | 位 | 位宽 | 含义 |
|---|---|---|---|
| `engine` | 31:28 | 4 | 目标单元 / 队列 id（见 §2） |
| `reg`    | 27:20 | 8 | 单元内寄存器（字段）号；**bit7=0x80 是 bank 位**（同一寄存器组的第二份副本） |
| `sub`    | 19:16 | 4 | 子字段 / 地址模式（TAE 的地址寄存器用它选地址空间；VPU 用它选通道） |
| `arg`    | 15:0  | 16 | 参数：标志 / 计数 / 选择子 |

`imm32` 是独立的 32 位值：写入 `reg` 的数据、本地地址、或命令字。

### 1.3 与旧命名（`docs/tae_acu_ir.md`）的对应

旧文档把 `op32` 当“28 位操作码 + 高 4 位 engine”，于是写成
`op32 & 0x0fffffff == 0x04000003` 是“组开始”、`0x05100000` 是“命令字”、
`0x0017/0x0057` 是地址槽等。在本规范下它们一一对应：

| 旧写法 | 本规范 | 说明 |
|---|---|---|
| `op32 & 0x0fffffff == 0x00400003`（旧文档笔误为 `0x04000003`） | `reg=0x04, sub=0, arg=3` | 任何 engine 上的“组开始” |
| `0x0011/0x0013/0x0015/0x0017` | `reg=0x01, sub=1/3/5/7` | 地址槽 A（f1） |
| `0x0020xxxx` | `reg=0x02` | DIM0（f2） |
| `0x0030xxxx` | `reg=0x03` | DIM1（f3） |
| `0x0051/0x0053/0x0055/0x0057` | `reg=0x05, sub=1/3/5/7` | 地址槽 B（f4） |
| `0x0070xxxx` | `reg=0x07` | DIM2（f5） |
| `0x0080xxxx` | `reg=0x08` | FLAG（f6） |
| `0x05100000` | `reg=0x51, sub=0` | CMD（f7） |
| `0xfc000000` | engine `0xf`, `reg=0xc0`, `arg=0` | 事件位写 |
| `0xf8c1xxxx` / `0xf8c2xxxx` | engine `0xf`, `reg=0x8c`, `sub=1/2` | VPU 调用 |
| `op & 0x0fffffff` 的 engine 半 | `engine`(4) | `0/1/7/8`=TAE、`4/c`=setup、`2/3/a`=ptr、`5/d`=fin、`f`=CTL |

旧文档给 TAE 组的槽位名 `f1..f7` 在本规范里仍是 **TAE 组 slot 1..7 的别名**
（`ADDR_A=f1, DIM0=f2, DIM1=f3, ADDR_B=f4, DIM2=f5, FLAG=f6, CMD=f7`），
`tools/acu_disasm.py` 同时打印两者。

### 1.4 解码示例（`mm64_8` 第 39 条）

```
imm=0x00010000 op=0x40400003 -> engine=4(CFG0) reg=0x04 sub=0 arg=3  -> 组开始
imm=0x001f0100 op=0x40170000 -> engine=4(CFG0) reg=0x01 sub=7 arg=0  -> 本地地址
imm=0x007f0000 op=0x0020001f -> engine=0(TAE0) reg=0x02 sub=0 arg=0x1f -> DIM0
imm=0x00011000 op=0x05100000 -> engine=0(TAE0) reg=0x51 sub=0 arg=0  -> CMD
imm=0x00000001 op=0xf8300000 -> engine=15(CTL) reg=0x83 sub=0 arg=0  -> START
imm=0x0001000f op=0xf8c10000 -> engine=15(CTL) reg=0x8c sub=1 arg=0  -> VPU_SIZE(240B)
```

---

## 2. 引擎（engine）表

| engine | 类 | 名字 | 个数 | 作用（观测） |
|---:|---|---|---:|---|
| 0,1,7,8 | `tae` | TAE0..TAE3 | 4 | 4 个 TAE 矩阵引擎，按 **0,1,7,8** 的顺序各发一份配置组 |
| 4,12(0xc) | `setup` | CFG0,CFG1 | 2 | 配置/上下文引擎：写大量 TAE 参数寄存器 + 每组一个 10/20 条 setup |
| 2,3,10(0xa) | `ptr` | PTR0..PTR2 | 3 | 指针/搬运类组（含两个地址 + 两组 DIM + 指针），每 shape 数量随 K 变 |
| 5,13(0xd) | `fin` | FIN0,FIN1 | 2 | 收尾组（18 条），程序末尾出现 |
| 15(0xf) | `ctl` | CTL | 1 | 控制：START、事件位 FLAG、屏障 SYNC、VPU 调用 |

> engine 的 4-bit 值不是简单的“引擎序号”：TAE 用 0,1,7,8 是因为 ACU 的
> 分发表按这 4 个 id 映射到 4 个 TAE 实例（顺序就是程序里的发射顺序）。
> 目前只观测到上表 11 个值；`reg` 的 bit7 是同寄存器的第二 bank。
> 这一层不影响使用时序：对任意 engine，只需按 §4 的组模板拼即可。

每个 TAE / setup / ptr / fin 引擎在使用前有一段 **寄存器 init**（见 §4.2/4.3），
把一批寄存器写成默认值（`0`、`0x10000`、`0x3ff`、`0x2200`、`0x030c30c3`、
`0x78787880`、`0x1ffff`、`0x103ff` 等常量），然后再发配置组。

---

## 3. 指令类别总览

| 类别 (`cls`) | 触发条件 | 条数/组 | 作用 |
|---|---|---:|---|
| `tae` 组 | `reg=0x04 sub=0 arg=3` 且 engine∈{0,1,7,8} | 8 | 一次 TAE 运算的描述（地址/DIM/CMD） |
| `tae` init | 其它 TAE 指令 | 13 | TAE 引擎寄存器复位/默认值 |
| `setup` 组 | `reg=0x04 sub=0 arg=3` 且 engine∈{4,c} | 10 或 20 | 配置上下文（地址 + 一组 TAE 参数 + 命令） |
| `setup` init | 其它 setup 指令 | 38/48 | 写 CFG 寄存器表（含 `0x27/0x28` bank） |
| `ptr` 组 | `reg=0x04 sub=0 arg=3` 且 engine∈{2,3,a} | 14 或 28 | 指针/搬运组 |
| `fin` 组 | `reg=0x04 sub=0 arg=3` 且 engine∈{5,d} | 9（+bank1 9） | 收尾组 |
| `ctl` START | `op=0xf8300000` | 1 | 程序开始/获取（可选，有的 kernel 没有） |
| `ctl` FLAG | `op=0xfc000000` | 4/组 | 写事件位 `imm`（单 bit） |
| `ctl` SYNC | `op=0xfc0000{01,02,10,20}` | — | 屏障候选（arg=1/2/0x10/0x20） |
| `ctl` SYNC_REQ / SYNC_WAIT | `op=0xf840001d` / `0xf840201d` / `0xf8f00008` | — | 屏障候选（见 §6） |
| `ctl` VPU_* | `reg=0x8c, sub∈{1,2}` | 4/次 | VPU 段调度（见 §5） |

---

## 4. 组模板（逐字段）

组头统一是 `reg=0x04 sub=0 arg=3`，并且 `imm=0x00010000`。

### 4.1 TAE 组（8 条）

固定 `(reg,sub)` 序列（`sub` 只在地址槽 1/4 变化，取 `{1,3,5,7}`）：

| slot | reg.sub | 名字 | 旧名 | 语义（已确认的程度） |
|---:|---|---|---|---|
| 0 | `04.0` (`arg=3`) | `START` | — | 组开始，`imm=0x00010000` |
| 1 | `01.{1,3,5,7}` | `ADDR_A` | `f1` | 本地 SRAM 地址 A；`sub` 选地址空间/模式（见 §8） |
| 2 | `02.0` | `DIM0` | `f2` | 打包 shape/tile 字段 |
| 3 | `03.0` | `DIM1` | `f3` | 打包 shape/tile 字段 |
| 4 | `05.{1,3,5,7}` | `ADDR_B` | `f4` | 本地 SRAM 地址 B；`sub` 选地址空间/模式 |
| 5 | `07.0` | `DIM2` | `f5` | 打包 shape/tile 字段 |
| 6 | `08.0` | `FLAG` | `f6` | 标志/模式（常见 0、`0x00010001`） |
| 7 | `51.0` | `CMD` | `f7` | 组命令字（决定这组做什么；见附录 A） |

观测到的 `(sub_A, sub_B)` 组合：`(7,7) (5,5) (3,3) (1,1) (1,5) (5,1)`。
`cmd` 值域见附录 A。

**寄存器 init（13 条）**：`reg = 01..08, 11, 12, 3c, 3e, 3f`，`sub=0`；
典型值 `11=0x00010000`、`3e=0x000003ff`、其余 0。`reg 0x51`（CMD）不在 init 里。

### 4.2 setup 组（10 条；bank0+bank1 的 20 条变体）

| slot | reg.sub | 名字 | 语义 |
|---:|---|---|---|
| 0 | `04.0 arg=3` | START | 组开始 |
| 1 | `01.{5,7}` | ADDR | 本地地址 |
| 2 | `10.0` | F0 | `imm` 常为 `0x1f`/`0x7`（维度相关） |
| 3 | `14.0` | F1 | 常 0 |
| 4 | `11.0` | F2 | 常 1 |
| 5 | `12.0` | F3 | `arg` 常 `0x7f`/`0x1f`/`0x0f` |
| 6 | `13.0` | F4 | 常 0 |
| 7 | `18.0` | F5 | `arg` 常 2/4/5/6 |
| 8 | `21.0` | F6 | 常 0 |
| 9 | `55.0` | CMD | `arg` 常 `0x22`（`0x55.4` 出现在 fin 组） |

`20 条`变体 = 再重复一遍，全部 `reg |= 0x80`：
`84.0 81.{5,7} 90.0 94.0 91.0 92.0 93.0 98.0 a1.0 d5.0`（`0x55→0xd5`）。

**CFG 寄存器 init（38/48 条）**：按 `reg=01..1b, 1f, 20..26, 27.4, 28.8,
2b..30, 3c, 3d, 3e, 3f` 写默认值。几个有信息的常量：

| reg.sub | 值 | 备注 |
|---|---|---|
| `1f.0` | `0x00002200` | 常量 |
| `27.4` | `0x030c30c3` | 常量（位模式） |
| `28.8` (`arg=0x7878`) | `0x78787880` | 常量 |
| `3d.0` | `0x0001ffff` | 掩码 |
| `3e.0` | `0x000103ff` | 掩码 |
| `15.0` | `arg=0x8000` | 标志 |

### 4.3 ptr 组（14 条；bank1 再 14 条）

`(reg,sub)` 序列：
`04.0 01.7 02.0 03.0 08.0 11.0 05.5 06.0 07.0 14.4 18.0 0c.0 1c.0 50.4`
以及 bank1：`84.0 81.7 82.0 83.0 88.0 91.0 85.5 86.0 87.0 94.4 98.0 8c.0 9c.0 d0.4`。

字段名（语义待定，按位置命名）：
`START, ADDR_A(01.7), DIM0(02), DIM1(03), F4(08), F5(11), ADDR_B(05.5),
DIM2(06), DIM3(07), R14(14.4, arg=0x8001), R18(18), R0c(0c), R1c(1c),
CMD(50.4)`。

典型值：`05.5` 的 `imm` 是 `0x007f0000` 这类打包维度；`14.4` 的 `arg=0x8001`、
`imm=0x0100xxxx`；`50.4` 的 `imm` 形如 `0xf…1282`（低 16 位 `0x1282` 固定，高
16 位随 shape）。para 数量随 K 变（`mm64` 有 4 组 × 4 engine，`mm128` 2 组）。

### 4.4 fin 组（9 条；跟 bank1 时 18 条）

基础 9 槽：`04.0 05.5 10.0 14.0 11.0 12.0 13.0 18.0 55.4`；
若紧跟一份 bank1（`reg|0x80`，即 `84.0 85.5 90.0 94.0 91.0 92.0 93.0 98.0 d5.4`）
则是 18 条（`ir_qwen/*` 用 18 条；`mm64` 的 bank1 中间夹了 init run，
所以只有 9 条组 + 后续 init）。`CMD=0x55.4`（`arg` 常见 `0x4022`/`0x2`）。

### 4.5 CTL：START / FLAG / SYNC

- `START`：`op=0xf8300000`, `imm=1`。出现在程序第 0 条（`mm32/mm64/mm128`、
  `ir_bmm/*`、`ir_qwen/i8_m1_*`），但 `ir_qwen/i8_m16_k1024_n1024` 等没有
  → **可选**。
- `FLAG`：`op=0xfc000000`, `imm=<单 bit>`，即写事件寄存器 `c0` 的第
  `bit` 位。观测到 16 个 bit：
  `0x1,0x4,0x10,0x20,0x40,0x100,0x200,0x400,0x800,0x4000,0x10000,
   0x100000,0x1000000,0x2000000,0x4000000,0x8000000`
  总以 4 连发出现，常见 4 组：
  - `S1 = {0x1, 0x4, 0x4000, 0x10000}`
  - `S2 = {0x100, 0x200, 0x1000000, 0x2000000}`
  - `S3 = {0x10, 0x20, 0x40, 0x100000}`
  - `S4 = {0x400, 0x800, 0x4000000, 0x8000000}`

  位置规律（见 §6.2）：S1 夹在 TAE 批次之间；S2 在 VPU 调用前后；S3 在
  ptr/中间段；S4 在程序末尾。
- `SYNC` 候选（`reg=0xc0` 的 `arg!=0` 形式）：
  `fc000001 imm=0x20000000`(arg=1) / `fc000002 imm=0x20000000`(arg=2) /
  `fc000010 imm=0x40000000`(arg=0x10) / `fc000020 imm=0x40000000`(arg=0x20)。
- `SYNC_REQ` / `SYNC_REQ_B` / `SYNC_WAIT`：
  `f840001d imm=<seq>` → `f840201d imm=<seq>` → `f8f00008 imm=0`。
  通常与上面的 `SYNC` 连成三/六条一组的 barrier 序列（§6.3）。

### 4.6 CTL：VPU 调用（详见 §5）

`reg=0x8c`，`sub=1` 或 `2`（**VPU 通道**），`arg` 编
`base(0x00/0x10) | op`：

| arg | 名字 | imm |
|---:|---|---|
| `0x00` / `0x10` | `VPU_SIZE` | `0x00010000 \| (块字节数/16)` |
| `0x01` / `0x11` | `VPU_PTR` | `0x10000000 \| (块地址>>4)` = `@VCMD4(addr)` |
| `0x03` / `0x13` | `VPU_GO` | `1` |
| `0x40` / `0x41` | `VPU_COMMIT` | `1` |

（`arg=0x40/0x41` 即 `commit`，其低 4 位是 `slot`；`0x10` 是第二 slot。）

---

## 5. ACU → VPU 调用机制（**hybrid 的关键**）

### 5.1 四条指令

一个 VPU 段 = 连续 4 条 `reg=0x8c` 指令（同一 `sub`/通道、同一 `base`/slot）：

```
00010011 f8c10000      # VPU_SIZE     imm = 0x10000 | (272/16=0x11) = 0x10011
@VCMD4(0xa4100) f8c10001   # VPU_PTR  imm = 0x10000000|(0xa4100>>4) = 0x1000a410
00000001 f8c10003      # VPU_GO       imm = 1
00000001 f8c10040      # VPU_COMMIT   imm = 1
```

第二条（`VPU_PTR`）就是 IR 里记作 `@VCMD4(a)` 的符号，`a` 是
**VPU task-command 块的 image 地址**。`VPU_SIZE` 的 imm 低 16 位 =
**块字节数 / 16**（已对 240 → `0xf`、256 → `0x10`、272 → `0x11` 全部验证；
`tools/acu_disasm.py --self-test` 会把它和 IR 中该 `block` 的 size 逐一对齐）。

### 5.2 通道与槽

- **通道** = `sub`：`f8c1xxxx`（sub=1）与 `f8c2xxxx`（sub=2）。`mm64/mm32`
  只用通道 1；`mm128` 用 1 和 2：一次调用对（slot0 的 ch1+ch2，再 slot1 的
  ch1+ch2）。可理解为同一 task 里两个 VPU 上下文/接口。
- **槽** = `arg` 的 bit4：`0x0x` slot0 与 `0x1x` slot1（commit 则写
  `0x40`/`0x41`）。`mm64` 的 4 次调用就是 slot `0,1,0,1` 交替。

### 5.3 VPU task-command 块（`vpu_cmd`）

块是 8B 槽的数组，每槽 `(offset, reg32, val32)`：

```
block 0xa8a00 240
  00 0001001b 00000000     # 头部：0x1b = 条目数相关计数（见下）
  10 f0003048 @VTEXT4(0xa8e00)  # VPU PC = 0x10000000|(0xa8e00>>4)
  18 f0003010 00010000
  20 f000401c @VTEXT8(0xa8e00)  # VPU PC 另一编码 = 0x01000000|(0xa8e00>>8)
  28 f0004018 00000001
  30 f00167fc 007f8000      # buffer 地址/长度（随 shape）
  38 f00167f8 00000000
  40 f00167f4 00000002
  48 f0016000 00000000      # 模板固定参数（由模板类型决定）
  ...
  a8 f0003000 00000006
  ...
```

- **模板选择在块里**：`f0003048`（`@VTEXT4`）与 `f000401c`（`@VTEXT8`）两个
  寄存器指向 VPU 代码（模板 A/B/C/D 的起始地址）。ACU 只负责“块在哪、
  多大、开始”。**要换模板/改参数，改块即可**；ACU 端只需重算
  `@VCMD4` 与 `VPU_SIZE`。
- 块内 `f0016000..f0016038` 是模板固定参数（同模板在各 shape 逐字段相同）；
  shape 相关的只有 `f00167f8/f00167fc`（两个 buffer 地址/长度）。
- 头部槽的 `0x000100xx`：`mm64` 240B 块 = `0x1b`、256B 块 = `0x1e`；
  `mm32` 同；`mm128` 272B（尚未核对该字段，先记观测值）。它与
  `VPU_SIZE` 的“块/16”不是同一个数（240/16=0xf，而头部是 0x1b），
  含义待定，**照抄块模板**即可。

### 5.4 一次 task 内的 VPU 调用清单（实测）

| kernel | 调用数 | 块大小(B) | 通道/槽 | 块地址 |
|---|---:|---|---|---|
| `mm64_8` | 4 | 240,240,256,256 | ch1: s0,s1,s0,s1 | `0xa8a00 0xa8b00 0xa8c00 0xa8d00` |
| `mm32_8` | 4 | 240,240,256,256 | ch1: s0,s1,s0,s1 | `0xab700 0xab800 0xab900 0xaba00` |
| `mm128_8` | 4 | 272×4 | s0: ch1,ch2; s1: ch1,ch2 | `0xa4100 0xa4300 0xa4500 0xa4700` |

`mm64` 的 4 个 `@VCMD4` 在 ACU text 内偏移 `0xb70 / 0x1200 / 0x1598 / 0x1930`
（对应 image 地址 `0xa5c30/0xa62c0/0xa6658/0xa69f0`），与 `rela.dyn` 的 4 条
type-9 重定位位点一致（`+0x1000`：`0x1b70/0x2200/0x2598/0x29f0`）。

### 5.5 加一段 VPU 的配方

1. 在 image 里放一个 `vpu_cmd` 块（拷贝同模板的模板 + 改
   `f00167f8/f00167fc`），并用 `vpu_text` 放模板代码（`@VTEXT4/@VTEXT8`
   指向它）。
2. ACU 里插 4 条（不可拆开，必须连续）：
   `VPU_SIZE = 0x10000 | (len(block)//16)`、
   `VPU_PTR = 0x10000000 | (block_addr>>4)`、
   `VPU_GO = 1`、`VPU_COMMIT = 1`，`sub=1`，`arg` = `base|{0,1,3,0x40}`。
3. 注意同步：照抄 §6.3 的 barrier 序列（当前未解出精确语义）。

---

## 6. 多段执行、同步与 hybrid super-task

### 6.1 结论：一个 task 内可以多段混排

- `mm32/64/128` 的 ACU 程序里，**同一个 task 的 ACU 程序顺序发射**了：
  setup 组 → TAE 批 → VPU 调用 → setup/TAE 批 → … → ptr 组 → TAE 批 →
  fin 组 → 末尾 S4 事件位。VPU 的 4 次调用夹在 TAE 批之间。
- 因此 **TAE 矩阵段 + VPU 逐元素段在同一 task 内串联是既成事实**，
  不需要新机制；要做的只是按 §5.5 生成新的 ACU 序列与 VPU 块。
- Qwen i8 的 12 个 kernel 是 ACU-only（没有 `vpu_cmd`、没有 `f8c1`），所以
  目前的 Qwen 路径是“只有 TAE 段”；要 hybrid 就把 VPU 段按 §5.5 插进去。

### 6.2 `FLAG` 组的位置规律（`mm64` 实例）

`mm64_8` 的 ACU 程序（1400 条）按顺序大致是：

```
[0] START
[1..192]   CFG0/CFG1 init + setup 组（两个 CFG 引擎各一遍，bank0+bank1）
[193..196] FLAGS[S2]
[197..280] TAE 段（4 engine 各 1 组 + 引擎 init）
[281..320] setup 组
[321..328] FLAGS[S1, S2]
[329..360] TAE 段
[361..364] FLAGS[S1]
[365..368] VPU 调用 #0 (240B, slot0, @VCMD4(0xa8a00))
[369..408] setup 组
[409..412] FLAGS[S2]
[413..452] setup 组
[453..456] FLAGS[S2]
[457..488] TAE 段
[489..498] setup 组
[499..503] FLAGS[S2 的 0x100, S1]
[504..535] TAE 段
[536..539] FLAGS[S1]
[540..542] SYNC(1)/SYNC_REQ(1)/SYNC_WAIT
[543..574] TAE 段
[575..578] VPU 调用 #1 (240B, slot1, @VCMD4(0xa8b00))
[579..582] FLAGS[S1]
...
[690..697] VPU 调用 #2 (256B, slot0, @VCMD4(0xa8c00)) + FLAGS[S1]
...
[805..812] VPU 调用 #3 (256B, slot1, @VCMD4(0xa8d00)) + FLAGS[S1]
...
[996..1155] PTR 段（e=2,3,a）
[1156..1159] FLAGS[S3]
[1160..1227] TAE 段（含最终 MAC）
[1228..1231] FLAGS[S1]
[1232..1395] FIN 段（e=5,d）
[1396..1399] FLAGS[S4]
```

规律：**S1 在 TAE 批前后；S2 在 VPU 调用前后；S3 在 ptr 段之后；S4 在最后**。
`Qwen i8`（无 VPU）里是 S2/S1/S3/S4 交替，没有 `f8c1`、`f840001d`、
`f8f00008`。

### 6.3 屏障三连（**待板测确认**）

`mm64` 四次：
```
fc000001 imm=0x20000000     # SYNC arg=1
f840001d imm=1              # SYNC_REQ  seq=1
f8f00008 imm=0              # SYNC_WAIT
```
`mm128` 更多一组（`arg=0x10`）：
```
fc000001 imm=0x20000000 ; f840001d imm=1 ; f8f00008
fc000010 imm=0x40000000 ; f840201d imm=1 ; f8f00008
（后面还有 seq=2 的同型两组：fc000002 / fc000020）
```
观察：
- `SYNC` 的 `arg`（1/2/0x10/0x20）与 `SYNC_REQ` 的 `imm`（seq=1/2）配对；
  `f840201d` 是 `f840001d` 的 bit13 置位变体；`SYNC_WAIT` 恒随其后。
- `SYNC` 的 imm 是 bit29（`0x20000000`）或 bit30（`0x40000000`）；而
  `FLAG` 的 imm 覆盖 bit0..27。看起来像 **同一 32 位事件/状态字的另外两个
  位，用于“等待/确认”**。
- **推测**：这三条是“发门铃 + 等待应答”的完成屏障（分别对应两类单元/两条
  通道）。但“哪条是 wait、哪条是 signal、对应哪个单元”没有板上实验确认。
- **使用建议**：hybrid 时先 **原样照抄** `mm64` 的调用 + barrier 序列（只改
  块地址/尺寸/块内参数），不要自己发明事件位组合。

### 6.4 事件 bit 的已知观测（未解语义）

- 每次 `FLAG` 写一个单 bit；4 连发的 4 个 bit 一起出现。
- 同一组的 4 个 bit 分布在不同 bit 区间（如 S1 = bit0,2,14,16；S2 = bit8,9,24,25），
  提示事件寄存器是 “4 个通道 × 若干状态位” 的排布。
- 4 个 TAE engine 数量也正好是 4 —— 但位的位置不连续，暂不能断言
  “每 bit 对应一个 engine”。
- **未解**：每个 bit 的准确语义（是“启动/释放”还是“等待完成”的掩码）。

---

## 7. 控制流 / 循环 / 结束

- **没有分支/跳转/循环指令**：19 个 IR、90194 条指令里，所有“地址样”的
  imm 只出现在地址槽（TAE 的 `01/05`、ptr 的 `01/05/14/50`、setup 的 `01`、
  fin 的 `05`）以及 `@VCMD4`（VPU 块地址），没有引导向 ACU text 内部 PC 的
  指令字段；engine 类与组模板也覆盖了全部指令。
  → **ACU 程序是顺序直号执行**；“循环”在 TAE 引擎组（`DIM*` 里的 count
  字段、`CMD` 选择运算）和 VPU 模板内部。
- **多段**：直接顺序写多段即可（多组 TAE 批 + 多次 VPU 调用）。
- **结束**：末尾 `FLAGS[S4]`（`0x400,0x800,0x4000000,0x8000000`）四连发。
- **开始**：`START`（`0xf8300000, imm=1`）可选（`mm64` 有、部分 Qwen 无）。

---

## 8. 内存模型：本地 SRAM 地址

ACU 指令里的“大数” imm 是**本地 SRAM（TAE/VPU 可见）地址**，不是 DDR 地址
（DDR 地址走 blob 的 patch 表，与 ACU 无关）。按 `sub`（地址模式）分组：

| `sub` | 出现的 imm 区间（样本） | 旧称 |
|---:|---|---|
| 7 | `0x001f0000 … 0x001fffff`（`0x1f0000 + 0x20*k`） | 本地 buffer 区 A |
| 5 | `0x01ff0000 … 0x01ffxxxx` / `0x04ffxxxx` | 本地 buffer 区 B |
| 1 | `0x04ff0000…`、`0x073ff800…`（`0x073f…`） | 本地 buffer 区 C |
| 3 | 只在少数大 shape 出现 | 本地 buffer 区 D（待定） |

- 同一批次内 4 个 TAE engine 的 `ADDR_A` 步长 = tile 大小：`mm32 +8`、
  `mm64 +0x20`、`mm128 +0x40`（`ADDR_B` 随 shape 变化：`mm32 +4`、
  `mm64 +0x20`、`mm128 +2`，见 `docs/tae_acu_ir.md §10.5`）。
- 这些地址由 hbdk 的局部 SRAM allocator 给出；**没有闭式公式**。自己发射时
  只要自己分配（不重叠、按 tile 步长对齐）即可，不必复现 hbdk 的分配。
- 复现 hbdk 字节级输出时才需要 allocator 模型（`tae` 的
  `qwen_i8_model.json` 已经把 Qwen 家族的地址做成表/仿射）。

---

## 9. 字段归因：已闭式 vs 仍依赖模板

### 9.1 已闭式（可直接用于新 shape；`shape_model.py --self-test` 169 项 0 错）

- **quantInfo（`.rodata`）**：`channels = N`；`q = [0, s², 1.0, 0]`。
  scale 不进 ACU text。
- **最终 MAC 组**（`CMD=0x12400003`）的 `(DIM0,DIM1,DIM2)` = 旧 `(f2,f3,f5)`：
  - `DIM1`（f3）由 N 决定：`DIM1_hi = ceil(N/32)`；
  - `DIM2`（f5）由 N 决定：`DIM2_hi = N/16`（N≥48），N=32 特例；
  - `DIM0`（f2）由 (M,N) 输出分块决定（`shape_model.MAC_F2_BY_MN`）。
  - 我已用反汇编在 `mm32/mm64/mm128` 上复核：
    `mm32→(0x001f0001,0x00010000,0x00010010)`，
    `mm64→(0x003f0003,0x00020001,0x00040001)`，
    `mm128→(0x00ff0001,0x00040000,0x00080001)`，与 `shape_model` 一致。
- **K 相位（M=N=64，K 为 128 倍数）**：4 个组的 `(DIM0,DIM1,DIM2)` 是
  `k8=K/8, k4=K/4, k64=K/64` 的闭式（`shape_model.k_phase_fields`），
  `00400003`/`00500003` 等组的分段表也已在 `shape_model` 中。
- **`mac_pairs`（MAC 组数）**与和 `M,N` 的关系：`shape_model.MAC_PAIRS_BY_MN`。
- **VPU 段**：`VPU_SIZE = 0x10000|(块/16)`、`VPU_PTR = @VCMD4`，闭式。
- **Qwen i8 K/N 家族**：`tae` 的 `kernels/tae/emit/acu_emit.py` 已做到对 12 个
  Qwen shape 逐字节复现（含 ACU text 与 blob），说明该家族的 ACU 文本是
  (K,N) 的仿射函数 —— 该家族本身已闭式（见 §10）。

### 9.2 仍依赖模板 / 未解

1. **事件位与屏障语义**（§6）：哪些 bit 管什么、`SYNC/SYNC_REQ/SYNC_WAIT`
   谁等谁 → 只按观测序列照抄。
2. **非 MAC 类 TAE 组的 DIM 字段**：`CMD=0x00011000`（LOAD/变换）、
   `0x00400003/0x00500003/0x00600003/0x01500003/0x30400003/0x02000003/
   0x02400003/0x01000003/0x01400003` 的 `(DIM0,DIM1,DIM2)` 是 shape 特化的
   分段/位域值（附录 A 有全样本），只有 MAC 与 K 相位已闭式。
3. **组序列（schedule/tiling）**：每种 shape 发多少 TAE 批、批的种类与顺序、
   `(sub_A,sub_B)` 选哪个、`mac_pairs`、`ptr` 组数量 —— 不是简单公式；
   hbdk 的 tiler 选择。
4. **本地 SRAM allocator**（§8）：`ADDR_A/ADDR_B`、ptr 组的偏移、
   VPU 块的 `f00167f8/f00167fc` 都是 allocator 输出；没有闭式。
5. **setup 组字段**（F0..F6）含义、`sub`（地址模式）的选择规则。
6. **VPU 块头部 `0x000100xx`**（`0x1b/0x1e` 等）与模板 D 的字段表。
7. **低区 class**：L0 可复用（已板上实测，含 K=896/1024/1152），其它 class
   已按 shape 记录。

### 9.3 生成新 shape 的最少未知项清单

按“**自己选 schedule**（不要求与 hbdk 逐字节相同，只要板端数值正确）”的
目标，最少还需要：

| # | 需要的能力 | 现状 |
|---:|---|---|
| 1 | 事件/屏障协议（TAE↔TAE、ACU↔VPU 的先后/完成） | **必须**，未解；可先照抄 mm64 模板验证 |
| 2 | 每种 TAE `CMD` 的 `DIM0/DIM1/DIM2` 语义（尤其 `00011000` 装载、`00600003` 预 MAC、`015/304` K 相位、`124` 最终 MAC） | MAC/ K 相位已闭式；其余按样本表 |
| 3 | TAE 组序列与 `(sub_A,sub_B)` 选择 | 可自选（但要会拼） |
| 4 | 本地 SRAM 分配（我们自己分配：窗口边界、tile 对齐） | 窗口区间已观测；分配规则自定 |
| 5 | 4 个 TAE engine 的并行拆分（每 engine 的 `ADDR` 步长/tile） | 步长已观测（`mm32/64/128`） |
| 6 | VPU 段：复用模板 A/B/C（+D），改块内 `f00167f8/fc` 与 `@VCMD4` | 机制已解；模板 D 字段待录入 |
| 7 | blob 的 size 字段（`0xe0/0x138/0x190/0x1e8/0x260`）与 patch 表 | `tae` 已解大半（`acu_emit.py` 自测通过） |

对 **Qwen 的 K/N**：`acu_emit.py` 已有仿射模型，属已闭式家族；新 shape 走
该仿射模型即可。对 **M=64/128/256**：表内 29-shape 扫描（`shape_table.json`）
给了 MAC 字段与 `mac_pairs`；主要缺口是上表 1/2/3。

---

## 10. 工具：`tools/acu_disasm.py`

```bash
# 列表（可读指令流）
python3 tools/acu_disasm.py --ir kernels/tae/ir/mm64_8.ir
python3 tools/acu_disasm.py --ir FILE --limit 80
# 高层结构（把 TAE 组 / 组 / 事件 / VPU 调用折叠成几行，便于看程序骨架）
python3 tools/acu_disasm.py --ir kernels/tae/ir/mm64_8.ir --outline
# 统计
python3 tools/acu_disasm.py --ir FILE --stats
# JSON（给 emitter 用）
python3 tools/acu_disasm.py --ir FILE --json
# 裸 8B 指令流（喂自己 emit 的 acu_text 段）
python3 tools/acu_disasm.py --raw acu_text.bin --base 0xa50c0
# 自检：19 个 IR 全解析、结构不变量（VPU size/ptr/块一致性、slot 模板）
python3 tools/acu_disasm.py --self-test
```

- 每行输出：`idx offset addr imm op engine name [reg.sub.arg] 字段注释`。
- 解析器接受 IR 的符号 token：`@VCMD4(a)`、`@VTEXT4(a)`、`@VTEXT8(a)`；
  同时把 ACU 里的 `@VCMD4` 反显成符号。
- `--self-test` 的检查项（全部通过）：
  1. 19 个 IR（ir 3 + ir_bmm 4 + ir_qwen 12），共 90194 条指令，0 未知 engine；
  2. `pack_op(split_op(op))==op` 往返；
  3. 每条 `VPU_SIZE` 后面的 4 条必须是 `SIZE/PTR/GO/COMMIT`；
  4. `VPU_SIZE` 的 `(imm&0xffff)*16` == 指向的 `vpu_cmd` 块 `size`
     （240/256/272 全部吻合）；
  5. 每个 `vpu_cmd` 块都被某次 `VPU_PTR` 引用（无未引用块）；
  6. 每个 TAE/setup/ptr/fin 组的 `(reg,sub)` 必须严格匹配模板（由反汇编
     的组匹配逻辑保证，不匹配的会退化成 INIT 并被统计核对）。
- 输出结构（`--json`）字段：`idx offset addr imm(hex) imm_sym op(hex) engine
  engine_name eng_class reg sub arg cls name fields comment group slot
  slot_name slot_field`。

---

## 11. 待解项与建议的板端实验

1. **事件/屏障语义**（最高优先，影响 hybrid 正确性）
   - 实验：把 `mm64` 的某个 `SYNC*` 三连去掉/换位/改 arg，看输出是否错、
     是否挂死；把 `f840001d` 的 seq 改错；分别只保留 `fc000001`、
     `f840001d`、`f8f00008` 看哪条是 wait。
   - 目标：给出每个 `FLAG` bit、每个 `SYNC arg` 的“等待/释放哪个单元”。
2. **TAE `CMD` 语义**：对每种 CMD（附录 A）挑一个最小 shape，
   冻结其它字段、单变量改 `(DIM0,DIM1,DIM2)`，看输出变化 → 定出
   tile/loop 字段。
3. **VPU 通道/槽**：`sub=2` 的作用（让 `mm128` 的 ch2 调用换成 ch1 是否仍
   正确/更慢）。
4. **`sub`（地址模式）**：把 TAE 组的 `(sub_A,sub_B)` 换成别的组合，看是否
   仍能跑（判断它是否只影响地址空间解码）。
5. **VPU 块头 `0x000100xx`**：改小/改大看是否报错，确定它是不是条目数/长度。
6. **模板 D**：把 1856B 模板的字段表录入（`docs/tae_acu_ir.md §10.6` 待补）。

---

## 附录 A：TAE `CMD` 值域与 DIM 样本（全 19 IR 统计）

| `CMD` | 出现次数 | 说明 / 样本 `(DIM0,DIM1,DIM2)` |
|---|---:|---|
| `0x00011000` | 924 | 装载/变换组。样本：`mm32 (0x3f0000,0x10000,0x10000)`、`mm64 (0x7f0000,0x20000,0x20000)`、`(0x3f0002,0x10020,0x10020)`（`sub_A=sub_B=3`）、`(0xff0000,0x10000,0x10000)` |
| `0x00400003` | 256 | K 相位/整流组。样本：`mm128 (0x7001f,0x10002,0x1)`、`bmm48 (0x7000f,0x10002,0x1)`、`(0x70000,0x10000,0)` |
| `0x00500003` | 900 | 样本：`mm128 (0x7001f,0x200001,0x1)`、`qwen m16 (0xf00ff,0x1000001,0x4000001)` |
| `0x00600003` | 1084 | 预 MAC/中间组。样本：`mm128 (0xf000f,0x10010,0x10002)`、`mm128 (0x7003f,0x80001,0x1)`、`mm64 (0x7001f,0x40001,0x1)` |
| `0x01000003` | 12 | `mm64 (0x70000,0x10000,0x10000)`、`bmm48 (0x10000,0x10000,0x10000)` |
| `0x01400003` | 4 | `i8_m1_k1024_n151936 (0x1f0000,0x10000,0x10000)` |
| `0x01500003` | 52 | 样本：`mm64 (0x70007,0x80001,0x1)` |
| `0x02000003` | 4 | `mm32 (0,0,0)` |
| `0x02400003` | 8 | `mm32 (0x70001,0x10000,0x1)` / `(…,0x2)`（partial MAC） |
| `0x12400003` | 960 | **最终 MAC**。样本见 §9.1 |
| `0x30400003` | 4 | `mm64 (0xf0003,0x10010,0x10008)` |

（`CMD` 的 `sub=0`、`arg=0`；除前两列外 `reg=0x51`。）

## 附录 B：`mm64_8` 程序概貌（`--outline` 摘录）

```
    0      START     arg=0x0 imm=0x1
    1..38  INIT CFG0 x38
   39..48  GROUP CFG0 setup slots=10
   49..96  INIT CFG0 x48
   97..134 INIT CFG1 x38
  135..144 GROUP CFG1 setup slots=10
  145..192 INIT CFG1 x48
  193..196 FLAGS[S2] {100,200,1000000,2000000}
  197..209 INIT TAE0 x13
  210..217 TAE_GROUP TAE0  (ADDR_A=1f0000 ADDR_B=1f0100 DIM0=7f0000 DIM1=20000 DIM2=20000 FLAG=10001 CMD=11000)
  ...       TAE1/TAE2/TAE3 同型，ADDR 步长 +0x20
  281..300 GROUP CFG0 setup slots=20
  301..320 GROUP CFG1 setup slots=20
  321..328 FLAGS[S1] {1,4,4000,10000} + FLAGS[S2]
  329..360 4×TAE_GROUP (CMD=11000)
  361..364 FLAGS[S1]
  365..368 VPU_CALL size=240B @VCMD4(0xa8a00) slot=0
  369..388 GROUP CFG0 setup slots=20
  389..408 GROUP CFG1 setup slots=20
  409..412 FLAGS[S2]
  ...
  536..539 FLAGS[S1]; 540 SYNC arg=1; 541 SYNC_REQ seq=1; 542 SYNC_WAIT
  543..574 4×TAE_GROUP
  575..582 VPU_CALL size=240B @VCMD4(0xa8b00) slot=1 + FLAGS[S1]
  ...
  683..689 VPU_CALL/FLAGS 附近进入 256B 模板（@VCMD4(0xa8c00)，slot=0）
  ...
  996..1155 PTR 段（e=2,3,a；各 14 槽组 + init）
 1156..1159 FLAGS[S3]
 1160..1227 TAE 段（含最终 MAC CMD=12400003）
 1228..1231 FLAGS[S1]
 1232..1395 FIN 段（e=5,d）
 1396..1399 FLAGS[S4]
```
