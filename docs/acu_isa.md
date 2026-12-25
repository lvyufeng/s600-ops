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
- **板测已定（§1.5/§6.3）**：`FLAG`(0xfc000000)=等某类引擎完成（S1=TAE、
  S2=setup、S3=ptr、S4=fin）；VPU call 可连发、S1 必须插在有依赖处；
  `SYNC` 三元组只是 VPU 槽等待、可省；**ACU text 必须 16B 对齐**
  （否则慢 23.7 ms，且 `%4==1` 时全错）。
- 仍待解：**非 MAC 类 TAE 组的 DIM 字段**（§9.2/§11）及组内 bit↔实例映射。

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

### 1.5 ACU `.text` 长度必须 16 字节对齐（**板测硬约束**）

**结论**：`blob 0x260`（ACU text 字节数）必须是 **16 的倍数**（偶数条指令）。
奇数长度 → 每次 run 固定 **~23.7 ms**（疑取指越界触发硬件超时/恢复），
且 `len % 4 == 1` 时**输出全错**（`len % 4 == 3` 只是慢、数据仍对）。

证据（`mm64_si8` 变体，基线 1400 条 = 0.164 ms；`tools/acu_probe.py`）：

| 变体 | 指令数 | 结果 |
|---|---:|---|
| base | 1400 偶 | 0.164–0.178 ms PASS |
| nop1_end（S4 前插 1×FLAG(0)） | 1401 奇 | **23.69 ms，4096/4096 错** |
| nop2_end | 1402 偶 | 0.199 ms PASS |
| nop3_end | 1403 奇 | 23.93 ms PASS（慢但数据对） |
| nop4_end | 1404 偶 | 0.202 ms PASS |
| vpu2_flag1（2 call 夹 1×FLAG） | 1409 奇 | 23.68 ms，**全错** |
| vpu2_sync1（2 call 夹 SYNC 三连） | 1411 奇 | 23.69 ms PASS |
| vpu2_sync1_pad1（同 + 1 个 FLAG(0) 补偶） | 1412 偶 | **0.197 ms PASS** |
| nop1_patch（奇数长度，把 text 后一个 8B 字换成 FLAG(0)） | 1401 奇 | 23.67 ms，全错 |

⇒ 不是“多执行一个字”（patch 无效），而是长度本身要 16B 对齐。
**发射器必须把 ACU text 补齐到 16B（建议 32B）并同步 `blob 0x260`。**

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
| 7 | `18.0` | F5 | **GPR 号（memspace 基址选择）**：A=2、B=4、rodata=5、C=6，见 §8.1 |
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

- fin 组同样带 **`18.0`（F5）= GPR 号**，在全部 19 个 IR 里恒为 `6`（= C 的写回；
  见 §8.1）。`05.5` 的 `imm` 是本地 SRAM 地址（= 被写回的那块 C 本地 buffer）。
- `CMD` 的 `arg`：setup 用 `0x22`（`55.0`），fin 用 `0x4022`（`55.4`，bit14 置位）。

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
3. **同步**：VPU call 之后在依赖它的下一步之前放 `S1`（4 条 `FLAG`：
   `0x1,0x4,0x4000,0x10000`）；无依赖的连续 VPU call 可以连发（§6.3）。

**多 memspace**：容器/固件原生支持 >5 个 memspace：VPU 6-memspace 的 `pow/mod`
kernel 用 `regs=[7,6,5,4,2,3]`（多一个 reg7，顺序=memspace 顺序）。ACU 侧消费
这些 GPR 的字段是 setup/FIN 的 `F5`（§8.1）；ACU 段与 VPU 段共用同一套 memspace
表/GPR 绑定，因此一个 hybrid task 的 memspace 数 = 所有段用到的 buffer 并集。
   `SYNC` 三元组可省。
4. **ACU text 补到 16B 对齐**（偶条指令；`blob 0x260 = len(text)`）——
   否则奇长度每次 run 慢 ~23.7 ms，`%4==1` 时输出全错（§1.5）。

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

### 6.3 同步原语的真实语义（**板测定稿**，证据见 §6.6）

**`FLAG`（`op=0xfc000000, imm=单 bit`）= 阻塞等待“某类引擎完成”**。
每 4 个 bit 一组，恰好对应 §2 的 4 类 engine：

| 组 | bits | 出现位置规律 | 等待对象 |
|---|---|---|---|
| `S1` | `{0x1, 0x4, 0x4000, 0x10000}` | 紧跟每个 TAE 批（也见 VPU call 后/前） | **TAE 引擎**（0,1,7,8） |
| `S2` | `{0x100, 0x200, 0x1000000, 0x2000000}` | 紧跟每个 setup(CFG) 组 | **setup 引擎**（4,0xc）；单 bit `0x100` 也单独出现 |
| `S3` | `{0x10, 0x20, 0x40, 0x100000}` | 紧跟 PTR 段之后 | **ptr 引擎**（2,3,0xa） |
| `S4` | `{0x400, 0x800, 0x4000000, 0x8000000}` | 程序末尾（FIN 之后） | **fin 引擎**（5,0xd） |

证据（都保持偶数长度，排除 §1.5 奇偶伪影）：
- 删 S1（紧跟 TAE 批之后的那些）：`nos1_615` / `nos1_694` / `nos1_579`
  → **输出错**（2297~2300/4096，且时间正常）⇒ **S1 是真 wait，不可省**。
- 把 579 处的 S1 换成 `S2`/`S3`/`S4`/4×`FLAG(0)` → **全错** ⇒ 4 组**不可互换**，
  bit 值是关键（不是“随便 4 条指令”）。
- 把 579 处的 S1 换成 **单个 bit**（`0x1` 或 `0x4`，配 1 个 `FLAG(0)` 补偶）
  → **PASS** ⇒ 等其中 1 个 bit 就够（4 bit 可能是 4 个并行完成标志）；
  保守做法仍写满 4 条。
- 删 S4（末尾）/ 删 1228 的 S1（FIN 前的 TAE wait）→ PASS（结果无人用）。
- 删 S2（`nos2_193` / `nos2_409`）或 S3（`nos3_1156`）→ **挂死**（rc=137）
  ⇒ S2/S3 同样是**真 wait**（删掉后后续消费者读到未就绪状态而卡死）。
- 删 536 的 S1（其后紧跟 SYNC 三元组）→ PASS；且把 575..582 的
  `[VPU call#1][S1]` 交换成 `[S1][VPU call#1]` → **PASS** ⇒
  **579 的 S1 等的是它前面的 TAE 批（543..574），不是 VPU call**。

**`SYNC` 三元组 = VPU 槽等待（不必需；被“VPU call 阻塞”覆盖）**

```
fc0000XX imm=0x20000000 / 0x40000000   # XX 选 VPU 通道/槽
f840001d imm=seq                       # seq = 1,2,…（mm64: 1,2）
f8f00008 imm=0                         # wait
```
- `XX∈{1,2}` → imm=`0x20000000`；`XX∈{0x10,0x20}` → imm=`0x40000000`。
  `mm64`（仅 ch1、slot0/1）出现 `XX=1,2`；`mm128`（ch1/ch2 × slot0/1）出现
  `1,2,0x10,0x20` ⇒ **XX 选 VPU 通道/槽**（ch1 用 bit29、ch2 用 bit30）。
- **它是真 wait**：把三元组插到程序最前面（`sync_early`，无任何 VPU 调用，
  偶长度）→ **挂死（15 s 后被 timeout 杀掉，rc=137）**。⇒ 它在等一个
  **VPU 完成事件**；没有 VPU 工作可等就永久阻塞。
- 删 `mm64` 540 的三元组（补 1 条 `FLAG(0)` 保持偶长度）→ **PASS**；
  插在两个 VPU call 之间（偶长度）→ **0.179 ms PASS**（不慢）。
  ⇒ 在“前面已经发过 VPU 调用”的位置它是**已满足**的等待，因此既不必需也不耗时。
- 结论：**VPU call 是同步的**（`VPU_COMMIT` 阻塞到该段完成），所以这个
  VPU-wait 永远立刻返回；删掉不影响正确性。此前 23.7 ms 是奇长度伪影。

**VPU call**：4 条 `f8c1xxxx`，**可背靠背连发**（同/异 slot、同/异 block、
ch1/ch2 均 PASS），**不需要**它们之间的分隔；但**与后续 TAE 有依赖时要 S1**
（TAE 的 wait，参见上面 nos1_579）。等价地说：把 S1 放在 VPU call 之前或之后
都可以（它等的是 TAE）。

### 6.4 事件 bit 的已知观测

- 每次 `FLAG` 写一个单 bit；4 连发为一组。16 个 bit 全表：
  `0x1,0x4,0x10,0x20,0x40,0x100,0x200,0x400,0x800,0x4000,0x10000,0x100000,0x1000000,0x2000000,0x4000000,0x8000000`。
- 4 组 × 4 bit 恰好映射 4 类 engine（§6.3）；但**组内哪 bit 对应哪个实例**
  未解（单 bit 可顶 4 bit，说明至少存在冗余/并行完成标志）。
- `imm=0` 的 `FLAG` 行为：与普通 `FLAG` 一样占一条指令（**不是 nop 语义的证据**：
  4×`FLAG(0)` 在偶数长度下 PASS，但单条 `FLAG(0)` 在奇数长度下 23.7 ms+错）。

### 6.5 推荐的 hybrid 多段模板（板测 PASS 的写法）

```
[TAE 批] -> S1 -> [VPU call] -> S1 -> [TAE 批] -> ... -> S1 -> [VPU call] -> S1 -> ... -> [FIN] -> S4
（ACU text 末尾补齐到 16B；有依赖的 VPU→TAE / TAE→TAE 之间必须有 S1）
```
- 无依赖的两个 VPU call 可以连发（不需要中间 S1，实测 0.165 ms）。
- 需要“第二段读第一段结果”时，中间加 S1（成本 ~0，实测 0.185 ms vs 0.181 ms）。
- `SYNC` 三元组可省略（或照抄）；`S4` 可省略。

### 6.6 板端探针矩阵（`tools/acu_probe.py`，全部 `mm64_si8` 变体）

板端命令：`~/bpu_lock.sh timeout -k 2 20 <probe> /tmp/llc_acu_probe/<v> 20`
（probe = `tests/test_tae_emit_probe`，需 `relocs[>=64]`；见注）。

| 变体 | 内容 | insns | 结果 |
|---|---|---:|---|
| `base` | 原样 | 1400 | 0.164–0.178 PASS |
| `vpu1` | S4 前 +1 VPU call(slot0, blk3 拷贝) | 1404 | 0.181 PASS |
| `vpu2_none` | +2 call 连发（slot0,slot1） | 1408 | 0.165 PASS（100 it） |
| `vpu2_none_same_slot` | 2 call 都 slot0 | 1408 | 0.199 PASS |
| `vpu2_none_same_block` | 2 call 指向同一 block | 1408 | 0.197 PASS |
| `vpu2_s1` | 2 call 夹 S1 | 1412 | 0.185 PASS |
| `vpu2_s2/s3/s4` | 2 call 夹 S2/S3/S4 | 1412 | 0.177/0.195/0.178 PASS |
| `vpu2_nop4` | 2 call 夹 4×FLAG(0) | 1408 | 0.197 PASS |
| `vpu2_flag1_pad3` | 2 call 夹 1×FLAG + 尾 3 pad | 1412 | 0.200 PASS |
| `vpu2_s1_sync1` | 2 call 夹 S1+SYNC | 1415 奇 | 23.68 PASS |
| `vpu2_sync1` / `vpu2_sync1_pad1` | SYNC 三连 / +1 pad | 1411 / 1412 | 23.69 / **0.197** PASS |
| `vpu2_flag1_b0` / `_b1` / `flag0` | 2 call 夹单条 FLAG | 1409 奇 | 23.7 **FAIL 全错** |
| `nop1_end`…`nop4_end` | S4 前 +1/2/3/4 FLAG(0) | 1401..1404 | 23.69 FAIL / 0.199 PASS / 23.93 PASS / 0.202 PASS |
| `nop1_patch` | 奇数 + 把 text 后一字换成 FLAG(0) | 1401 奇 | 23.67 FAIL |
| `nos4` | 删末尾 S4 | 1396 | 0.196 PASS |
| `nos1_579` | 删 VPU#1 后的 S1 | 1396 | 0.163 **FAIL 2297/4096** |
| `nos1_615` | 删 TAE 批前的 S1 | 1396 | 0.181 **FAIL 2300/4096** |
| `nos1_694` | 删 VPU#2 后的 S1 | 1396 | 0.174 **FAIL 2215/4096** |
| `nos1_1228` | 删 FIN 前的 S1 | 1396 | 0.180 PASS |
| `nos1_536` | 删 SYNC 前的 S1 | 1396 | 0.165 PASS |
| `swap_vpu1_s1` | [VPU#1][S1]→[S1][VPU#1] | 1400 | 0.175 PASS |
| `rep579_s2/s3/s4` | 把 S1@579 换 S2/S3/S4 | 1400 | **FAIL**（~2400-2600/4096 错） |
| `rep579_nop4` | 换 4×FLAG(0) | 1400 | **FAIL** 2623/4096 |
| `rep579_b1` / `_b4` | 只留 S1 的 1 个 bit + pad | 1398 | 0.180 / 0.177 **PASS** |
| `nosync_540_pad1` | 删 SYNC@540，补 1 FLAG(0) | 1398 | 0.177 PASS |
| `nosync_540_nop3` | SYNC@540 换成 3×FLAG(0) | 1400 | 0.177 PASS |
| `sync_early` | 程序开头插 1 个 SYNC 三连（+pad，无 VPU 调用） | 1404 | **挂死 rc=137** |
| `nos2_193` | 删 S2@193（首个 TAE 批之前） | 1396 | **挂死 rc=137** |
| `nos2_409` | 删 S2@409 | 1396 | **挂死 rc=137** |
| `nos3_1156` | 删 S3@1156（PTR 段之后） | 1396 | **挂死 rc=137** |

> 注：`tests/test_tae_emit_probe.c` 里的 `s600_reloc_t relocs[16]` 会截断
> reloc 数 ≥17 的变体（导致新 block 的 `@VTEXT` 重定位丢失 → 挂起/超时）——
> 这是此前 `plus2` “挂起”的真正原因（tae 已修成 `relocs[64]`）。新版 probe：
> `~/tae_emit_work/bin/tests/test_tae_emit_probe`。**≥17 relocs 的变体请用新版**。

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

### 8.1 DDR 基址：**setup/FIN 的 `F5`（reg 0x18, sub=0 的 `arg`）= GPR 号**

ACU text 里的“大数” imm 全是**本地 SRAM** 地址；DDR 基址不进 ACU text，而是经
blob 的 memspace 表 → 固件写 GPR → **setup 组（CFG 引擎 `4`/`0xc`）和 fin 组
（引擎 `5`/`0xd`）里的 `18.0` 字段**带进每条 DMA 传输：

- setup：`op = 0x41800000 | gpr`（eng4）/ `0xc1800000 | gpr`（eng `0xc`），`imm=0`；
- fin  ：`op = 0x51800000 | gpr`（eng5）/ `0xd1800000 | gpr`（eng `0xd`），`imm=0`；
- 即 `arg`（低 16 位）= **GPR 寄存器号**，不是 memspace 序号。

**memspace → GPR 映射**（blob `TaskDetail.funccall.GprDesc`，`regs=[6,5,4,2,3] ←
values=[1,2,3,4,0xffff]`，qwen i8；memspace 顺序 `[text, C, rodata, B, A]`）：

| GPR | memspace | 谁用（`F5`） | 证据 |
|---:|---|---|---|
| 2 | A（`buf1`） | setup `F5=2` | setup ADDR `0x1f0080` == TAE `00400003` 的 ADDR_B；`0x41800002` |
| 4 | B（`buf0`） | setup `F5=4` | setup ADDR `0x1fff800` == TAE `00011000` 的 ADDR_B；`0x41800004` |
| 5 | rodata | setup `F5=5` | `0x41800005`（读 `.rodata`/quantInfo） |
| 6 | C（`buf2`） | **fin `F5=6`** | fin ADDR `0x1fff00/0x1fff80` == TAE `12400003` 的 ADDR_A/B；`0x51800006` |
| 3 | image（`0xffff`） | 未见 ACU 消费 | GprDesc 末项 `(3, 2, 0xffff)` |

- **19 个 IR 统计**（`ir_qwen/*` ×12、`ir_bmm/*` ×4、`ir_mm{32,64,128}_8`）：
  setup `F5 ∈ {2,4,5}`，fin `F5` **恒 6**。F5 不是 memspace 序号（A/B/rodata/C 的
  ms 序号是 4/3/2/1，对不上 2/4/5/6）⇒ 只能是 GPR 号。
- **`sub ∈ {1,3,5,7}` 不是 GPR 选择位**：它是本地地址的**模式/类型位**（TAE 用
  `(1,5)`；setup/ptr 用 `{5,7}`；同 sub 跨 buffer 混用，只随 K/N 排布变；
  `m1↔m16` 无变化）。`151936` 里的 `0x3ff37f00` 是本地 SRAM allocator 输出。
- **ptr 组（引擎 2/3/0xa）没有 GPR 选择**：其 `18.0`(F5) 的 `arg` 恒 0；字段是
  本地地址/常量游标。`sub` 同理。
- **ACU 无写 GPR 指令**：ACU 里所有“写寄存器”都是各引擎自己的寄存器（INIT 等，
  `reg` 编号到 `0xbf`）；GPR 只被 `F5` 读。⇒ 一个 task 内**不能重载** DDR 基址；
  换基址只能换/加 **memspace + GprDesc**。
- **能同 task 用多个基址**：`F5` 是每个描述符自带的（ACU 自己写引擎寄存器
  `0x18`），所以同一 task 的不同段可以让各自 setup/fin 指向不同 GPR —— 前提是
  那些 GPR 在 blob 里被绑定到不同 memspace。
- **GPR 数量**：n 个 memspace 时 hbdk 用 **2..n+1**（n=4→`[2..5]`（2-buffer
  `[5,4,2,3]`）、n=5→`[2..6]`、n=6→`[2..7]`（VPU 6-memspace `pow/mod` 用
  `regs=[7,6,5,4,2,3]`）），但 **GprDesc 的 `reg` 可绑定任意号**：板测 GPR 7..31
  可用、0/1 结果错、3 保留（image）；F5.arg 是 16-bit。多 GPR 需模板原地 patch
  （见 §8.1.1 第 5、6 条）。
- **没有 DDR 偏移字段**：多 tile 描述符（如 `n151936` 的 150 个 B-setup）除本地
  `ADDR` 外字段完全相同（F0/F3/F4 是 shape/tile 描述）⇒ DDR 读指针由 DMA
  自增/硬件维护，不能靠改字段做“同基址+偏移”的两段。

#### 8.1.1 板测（`tools/acu_gprprobe.py`；模板 blob 原地 patch，F5 双 bank）

**实测表**（qwen i8 探针，`test_tae_emit_probe`，每个变体单独进程 + `timeout -k 2 20`）：

| 变体 | 改动 | 结果 |
|---|---|---|
| `base` | 无 | PASS 0.236ms |
| `swap_ab` | A/B 的 GprDesc `reg` 2↔4 + setup F5 2↔4（双 bank） | **PASS** ⇒ F5 值=GPR 号、`reg` 被固件采用 |
| `gprdesc_only` | 只改 A 的 GprDesc `reg` 2→7（F5 仍 2） | FAIL 全错不挂（GPR2 不再是 A 基址） |
| `f5_6` | F5 2→6（双 bank） | FAIL 全错不挂（F5 是真选择器） |
| `gpr7`（m16） | GprDesc reg 2→7 + F5 2→7 双 bank | **PASS 0.284ms**（16384/16384） |
| `m1_qwentpl_gpr7` | m1：同改 | **PASS 0.283ms** |
| `gpr8` / `gpr9`（m16） | GprDesc reg 2→8/9 + F5 2→8/9 双 bank | **PASS 0.281 / 0.282ms** |
| `m1_gpr8` / `m1_gpr9` | m1：reg 2→8/9 + F5 2→8/9 双 bank | **PASS 0.279ms** |
| `neg_f5_7` | F5 2→7 但无 GprDesc reg7 | 挂死 |
| `f5_3` | F5 2→3（image，保留） | 挂死 |

**结论：**

1. **F5 两个 bank 都要改**：bank0 `reg 0x18` 与 bank1 `reg 0x98`（`reg|0x80`）。
   只改 bank0 → 正好一半输出错（8192/16384）；只改 bank0 的 kernel 在板上
   会挂死（superlayer 旧版 `_rewrite_args` 即如此，`test_tae_super` timeout）——
   **此前“7/8/9 挂死”的主因就是只改了一个 bank + 在挂死探针后连跑**。
2. **F5 = GPR 号，GprDesc 的 `reg` 决定目标 GPR**（swap_ab PASS / gprdesc_only FAIL /
   f5_6 FAIL 三条互证）。
3. **GPR 号不是上限 6**：模板 patch 上 7/8/9 全部 PASS；superlayer 的 relabel 扫描
   （m1）给 GPR **7,8,9,10,11,12,15,16,20,31 全 PASS**（~0.283ms）；0/1 结果错；
   **3 保留**（=image / `0xffff`）且 F5=3 挂死。
4. **挂死会污染后续探针（必须单独进程 + 外层 timeout）**：`neg_f5_7`/`f5_3` 这类
   非法 GPR 会挂；**一个探针挂死（被 timeout `-k 2 N` 杀）后，同一 session 紧接着
   跑的任何探针也会挂**（我早先的 gpr7/8/9 误判即由此而来）。⇒ **每个 F5/GPR 变体
   必须独立进程 + 外层 timeout**，前一个挂死后该批不要再跑；重测前先确认板上没有
   残留进程、重新拿锁。
5. **多 GPR / 多 memspace 走“捕获模板原地 patch”**，不要重建 secA：
   - ≤6 GPR：qwen 的 detail 模板（560B，5 GPR）原地 patch `reg/type/value` 槽位；
   - >6 GPR：VPU pow 6-GPR 模板（592B）+ 在 detail 尾部追加新 GPR 向量
     （`u32 count` + count 个 `u32 uoffset→GprDesc`；GprDesc = `i32 soffset→原
     GprDesc vtable` + `u8 type@+5` + `u16 reg@+6` + `u32 uoffset@+8→GprVal`；
     GprVal = `i32 soffset→原 GprVal vtable` + `u32 value@+4`），再把 funccall f0
     uoffset 指到新向量；section A/header/footer 按捕获布局重建并与之对齐。
   - `super_emit.build_blob()` 早期“从零重建 secA”的 5-memspace 版本（1288→1360B，
     footer 第二字 0x9e402948→0x000c0024、多 aux 表）在板上**直接挂死**
     （`ms5_rebuilt`）——不要用重建 secA 的路径。
   - **追加条数无上限**：superlayer 实测到 **28 个 GPR 条目**
     （`layer`: 23 buffer + 4 ro + special = 28；`layer2`: 24+4+special = 29）均板测
     PASS，`sandwich` 12 条 PASS；只要 `reg` 不冲突、uoffset 前向即可。
6. **同 task 两段不同 A/B/C 已板测 PASS**（superlayer `super_two`）：8 GPR
   （A0=2, B0=4, C0=6, ro=5, A1=7, B1=8, C1=9），两段 TAE bit-exact 0.198ms。
   ⇒ 一个 task 内用 GprDesc 绑定 7/8/9 给第二段的 A/B/C 可行。

#### 8.1.2 多段 ACU text 拼接（superlayer 板测）

- **多段 ACU text（TAE 段 + own VPU 段）直接逐字拼接、每段 16B 对齐、段间无需
  S1/S2**：每段自带 `START`/`FIN`+`S4`（§6.3）。`TAE→VPU→TAE` 三段与 10 段混合
  （`layer`/`layer2`，28/29 GPR）都板测 PASS。
- VPU 段：`f8c10001`（`VPU_PTR`）的 imm 重写为该段 cmd 地址（reloc kind 0），
  并重定位 cmd 块里的 `f0003048`/`f000401c`（`@VTEXT4`/`@VTEXT8`，kind 0/1）。
- 板测复现：`python3 kernels/tae/emit/build_super_model.py --case layer2 --out DIR`
  （299008B image / 5424B blob / 140+ patches / 9 reloc）→ 板上
  `~/bpu_lock.sh timeout -k 2 40 stdbuf -oL ~/test_tae_super DIR 10`；`super_two` 用
  `--case two`。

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

### 9.4 Qwen i8 家族的结构观察（给 `acu-shape` 的 M/N tiling）

从 12 个 `ir_qwen/*.ir` 抽的 TAE0（每 engine 同型）组序列：统一是
2 个 preamble 组（`00400003`, `00600003`；m1_n151936 多一个 `01400003`）
+ N 个 body（每 body 4 组：`00011000`, `00500003`, `00600003`, `12400003`）。

| shape | 组数 (TAE0) | body 数 | 备注 |
|---|---:|---:|---|
| m1/m16_k1024_n1024 | 18 | 4 | 4 body 字段完全相同，只有 ADDR 在走 |
| m1/m16_k1024_n2048 | 18 | 4 | 前 4 body 同型，**后 3 组是特殊尾**（`00600003 DIM0=0x4f`→`0x0f`、`12400003 DIM0=0x00030009`→`0x00030001`）⇒ 不是 n1024 的倍数复制 |
| m1/m16_k1024_n3072 | 50 | 12 | **= 3 × n1024 的 body 序列**（字段/ADDR 模式按 1024 重复）⇒ 3 个 N-block |
| m1/m16_k1024_n151936 | 303/302 | 75 | body 字段与 n1024 不同（见下表） |
| m1/m16_k2048_n1024 | 18 | 4 | preamble 的 DIM0 随 K 变 |
| m1/m16_k3072_n1024 | 18/20 | 4 | m16 的 preamble 重复两遍 |

**K 方向已能拟合的闭式（m1，N=1024，K=1024/2048/3072）**：
- `00011000`: `DIM1 = (K/256) << 24`；`DIM2 = 0x00010000`；`FLAG=0x10001`；`sub=(1,5)`。
- `00500003`: `DIM1 = (K/4)<<16 | 1`；`DIM2 = (K<<16) | 1`；`DIM0 = (X<<16) | 0xff`。
- `00400003`(preamble, m1): `DIM0_hi = K/64 - 1`（0xf/0x1f/0x2f）。

**N/M 方向（body 字段，`X`/`Y` 待判）**：

| M,N | 00011000 DIM0 | 00500003 DIM0 | 00600003 DIM0 / DIM1 | 12400003 DIM0 / DIM1 |
|---|---|---|---|---|
| 1,1024 | 000f0000 | 000f00ff | 0000001f / 00100001 | 00030003 / 00080001 |
| 1,2048 | 00270000 | 002700ff | 0000004f / 00280001 | 00030009 / 00140001 |
| 1,151936 | 001f0000 | 001f03ff | 000000ff / 00800001 | 0003001f / 00400001 |
| 16,1024 | 000f0000 | 000f00ff | 0007001f / 00100001 | 000f000f / 00080001 |
| 16,2048 | 00270000 | 002700ff | 0007004f / 00280001 | 000f0027 / 00140001 |
| 16,151936 | 001f0000 | 001f03ff | 000700ff / 00800001 | 000f007f / 00400001 |

- `151936` 的 `00500003 DIM0` 低位是 `0x03ff`（不是 `0xff`）⇒ 低 16 位疑为
  N-tile 掩码/计数（1024→0xff、151936→0x3ff 不是简单公式）。
- M=16 时 `00600003 DIM0` 的 hi 变成 `0x0007`、`12400003 DIM0` 的 hi 变成
  `0x000f`（M=1 时分别是 0 和 3）⇒ **M 改变分块系数**，是 M=64/128/256 外推的关键未知。

### 9.5 M 方向（M>16 单 kernel）：M=1 vs M=16 的**精确**字段差 + 板测否定结果

数据只有 M=1（GEMV 特化）与 M=16（GEMM 路径）。两者同 (K,N)=(1024,1024) 的差异如下
（`M=16` 的 GEMM 路径才是 M=64/128/256 的模板）：

| 项 | M=1 | M=16 |
|---|---|---|
| insns | 1632 | 1880 (+248) |
| CFG setup 组数（引擎 4/0xc） | 1（只有 CFG0） | 2（CFG0+CFG1） |
| FIN 组数（引擎 5/0xd） | 4 | 8 |
| `00400003` DIM0/DIM1/DIM2 | `000f0000 / 00010000 / 00010000` | `003f0003 / 00010010 / 00010008` |
| `00600003`(preamble) | `001f0000 / 00010000 / 00010000` | `001f0007 / 00010000 / 00010010` |
| body `00600003` DIM0/DIM1/DIM2 | `0000001f / 00000001 / 00000001` | `0007001f / 00100001 / 00000001` |
| body `12400003` DIM0/DIM1/DIM2 | `00030003 / 00000001 / 00000001` | `000f000f / 00080001 / 00100001` |
| `00011000` / `00500003` | 与 M=16 **完全相同**（只随 K,N） | 同左 |
| 本地地址（0x1f0000/0x4fff000/0x73ff800…） | 与 M=16 相同 | — |

**M=16 字段的闭式解读**（tile 宽 `T`=N_tile=256，`N_tile=256` 时）：
- `12400003`：`DIM0=(M-1)<<16 | (T/16-1)`、`DIM1=(T/32)<<16|1`、`DIM2=(T/16)<<16|1`
  （与 mm 家族 29 shape 的 MAC 字段模型一致：`f2=(R-1,C-1)`、`f3_hi=ceil(N/32)`、`f5_hi=N/16`；
  mm 小 shape 都满足 `R=M, C=N/16`）。
- body `00600003`：`DIM0=((M/2-1)<<16) | (T/8-1)`；`DIM1=(M<<16)|1`；`DIM2=1`。
- preamble `00400003`（K_blk=1024）：`DIM0=((K/64)*(M/4)-1)<<16 | (M/4-1)`；`DIM1=0x00010000|K/64`；
  `DIM2=0x00010000|K/128`。
- preamble `00600003`：`DIM0=((2*K/64-1)<<16) | (M/2-1)`；`DIM2=0x00010000|M`；`DIM1=0x00010000`。
- 三个 M 相关常数都指向 **4/2 分组**：preamble 里有 M/4、M/2、M；body 里有 M/2、M、M-1。
  同时 M=1→16 时 CFG setup 1→2、FIN 4→8，提示 M 在 header 里是 **8 行一分组**
  （`ceil(M/8)` 组：M=1→1, M=16→2 个 CFG；FIN 4→8）而不是单纯一个 DIM。

**板测（否定）**：把 M=16 的 image 按上面闭式改写成 M=32 / M=64（`tools/acu_mprobe.py`，
buf1/buf2 字节数、blob 0x0e0/0x1e8、meta M 同步改），探针结果：
- `m32_single`: rc=0, 0.241 ms, `bad=32736/32768` **FAIL**
- `m64_single`: rc=0, 0.238 ms, `bad=65400/65536` **FAIL**
⇒ **单 kernel 的 M>16 不是“把 DIM 里的 M 数列改大”**：M 还改变了 header 结构
（CFG/FIN 组数 8 行分组、A-load 段），而这两处正是 m1→m16 时结构变化的地方。
本地地址布局与 M 无关（m1=m16），所以问题只在 header，而不在地址重排。

**结论（给 acu-shape/tae）**：
- 目前**唯一板测通过**的 M>16 方案就是 `shape_tiling.chain_plan()` 的多 launch 组合
  （M=32/64/128/256 均 relL2=0）。单 kernel M>16 还需要 header 结构（8 行分组的
  CFG/FIN 生成规则、A-load 段）——在没有 M=32 以上 oracle 的前提下没解出来，
  已把“哪些字段随 M 变/哪些不变”和失败结果留在这里，避免重复踩。
- 若以后要试：先固定 M=32 只改 CFG/FIN 组数（1→?、4→?），再动 DIM；别一次全改。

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

另有板测探针构建器 `tools/acu_probe.py`（配合 `kernels/tae/emit/hybrid_emit.py`
产出 §6.6 的 `mm64` 变体；`--list` / `--variant NAME --out DIR` /
`--all OUTROOT`）——可直接当 emitter 的 golden/回归工具：
`--variant base` 应等于参考 image，其余变体在板端用
`~/bpu_lock.sh timeout -k 2 20 tests/test_tae_emit_probe <dir> 20` 跑。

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

## 11. 待解项（更新版）

已定（见 §1.5 / §6.3–§6.6）：
1. **ACU text 16B 对齐**（奇长度 → 23.7 ms + `%4==1` 时全错）——**已定，必须遵守**。
2. **`FLAG` = 等引擎完成**；`S1`=TAE、`S2`=setup、`S3`=ptr、`S4`=fin；删 S1 会错，
   4 组不可互换，单 bit 可顶 4 bit——**已定**（组内 bit↔实例映射未细分）。
3. **VPU call 可连发**（不需分隔）；与后续 TAE 依赖时仍需 S1——**已定**。
4. **`SYNC` 三元组 = VPU 槽等待**（真阻塞等待）：程序开头无 VPU 调用时
   **挂死**；紧随 VPU call 后则已满足（~0.179 ms），删掉也不影响结果
   ⇒ VPU call 本身是同步的——**已定（可省；照抄也无害）**。

仍待做：
1. **TAE `CMD` 语义**（§9.2 第 2 条）：对每种 CMD（附录 A）挑最小 shape，
   单变量冻结其它字段改 `(DIM0,DIM1,DIM2)`，看输出变化 → 定出 tile/loop 字段。
   （`acu-shape` 的 M=64/128/256、N tiling 需要这个。）
2. **组内 bit↔engine 实例**：`0x1/0x4/0x4000/0x10000` 分别对应 TAE0..3 吗？
   （需 4 个 engine 各自单独跑再逐 bit 等。）
3. **VPU 通道/槽**：`sub=2` 是否只是第二通道（`mm128` 用了）；与 SYNC 的 XX 映射。
4. **`sub`（地址模式）**：TAE 组 `(sub_A,sub_B)` 是否只影响地址空间/步长。
5. **VPU 块头 `0x000100xx`**（`0x1b/0x1e` 等）是条目数还是长度。
6. **模板 D** 字段表（1856B）。
7. **非 MAC CMD 的 DIM 闭式**（与 1 同一项）。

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
