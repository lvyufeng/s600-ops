# VPU kernel image / blob 逆向布局（自研生成器参考）

本文记录 S600 VPU 静态 kernel 的 **image 与任务 blob 布局**，以及
`kernels/vpu/gen_vpu_self.py` 自研生成器（无 hbdk/hbm、无 capture 数据参与
构建/运行）的发射规则。逆向过程中用于比对的 capture 文件只作为测试 oracle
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

旧的 6 个 family × 全部形状桶使用同一个紧凑布局（总长 `0xC000`）；
elementwise 复合 op 使用打包 capture 的布局（最长 `0x28000`，见 §8）。
`S600_VPU_IMAGE_LEN` 已统一为 `0x28000`，覆盖两种布局：

| 块 | 偏移 | 大小 | 说明 |
|---|---|---|---|
| ACU text（调度程序） | `0x1000` | 每桶 `0xbe0`–`0x15a0` | 按 shape 类的逆向指令表 |
| VPU cmd（寄存器初始化） | `0x3000` | `0x100` | 32 对 `(reg,value)`，PC 重定位 |
| VPU template（指令流） | `0x3100` | 528/560/672/736 | 按槽位打 op 补丁 |
| ACU rodata | `0x4000` | ≤`0x8000` | 填充字 + 尾部零组 |
| 整个 image（旧 family） | — | `0xC000` | 旧紧凑布局 |

capture 里的 `[0,0xa0000)` 共享低区在自研布局中**完全不需要**（我们只用
四块自包含区域；6 个 family × 全部桶已在板上验证）。各段地址由补丁表传给
固件，不写死在指令里；image 内唯一的地址立即数是 ACU text 里调用 VPU 的
cmd PC，由 `build_acu_text()` 按实际 cmd 偏移重定位。

### 2.1 VPU template

| family | 大小 | 生成方式 |
|---|---|---|
| f32 binary / f16 binary | 672B | `TPL_672`（84 对 `(imm,opword)`）逐条生成；op nibble 在 `opword[8:12]`（add=0x0 max=0x4 min=0x6 mul=0x8 sub=0xC），4 个 ALU 槽位为指令 55/58/60/62；f16 另把 4 个 imm 的 bit29 置 1 |
| f32 unary 560B | 560B | base 表 `TPL_560` + 4 槽位各 2 个 selector word（偏移 `0x118,0x11c,0x128,0x12c,0x138,0x13c,0x158,0x15c`），值取自 `U560_OPS` |
| f32 unary 528B | 528B | base 表 `TPL_528` + 4 个 op word（`0x12c,0x144,0x154,0x164`）的 bits[11:8]，值取自 `U528_OPS` |
| f32 736B | 736B | base 表 `TPL_736` + 4 对 pair word（`0x198,0x1b0,0x1d8,0x200`，+4 处 bits[27:24]=unary enum）与 bin word（`0x1cc,0x1fc,0x21c,0x234`，bits[11:8]=bin nibble） |
| f16 unary 560B | 560B | base 表 `TPL_F16_560` + 同 560 的 selector 偏移；imm.byte1=param、op.byte1、op.byte3 取自 `F16U_OPS`（byte0 槽位号保留） |

模板本身与形状 N 无关（同一 family 的不同 N 只用同一个模板），只有 op
selector word 随 `ops[4]`/`unys[4]` 变化。base 表是逆向出的指令字表；
`TPL_672` 由 84 条指令表结构化生成。

### 2.2 VPU cmd（256B = 32 对 `(reg, value)`）

- 每个 shape 桶在 `vpu_tables.SHAPES` 里保存一份 cmd 表（其中形状相关字段
  已按 capture 录入，op 无关：同 shape 的 mul/div 或 exp/neg cmd 相同）；
- 两处寄存器写入 template 地址，由 `build_cmd(shape_cmd, tpl_off)` 重定位：
  - `reg 0xF0003048 = 0x10000000 | (tpl_off >> 4)`
  - `reg 0xF000401C = 0x01000000 | (tpl_off >> 8)`
- 其余寄存器与 capture 逐字节一致。

### 2.3 ACU text（shape 类固定调度程序）

- ACU text **只依赖 shape 类**（缓冲数 + 字数的 shape 程序），**op 无关**：
  同 shape 的 mul/div、exp/neg、f16-exp 等 capture 的 ACU text 逐字节相同；
- 形状桶分 3 类，共 24 个桶：
  - `bin`：3 缓冲，N f32 槽，N ∈ {8,16,32,64,128,256,512,1024}；binary 672、
    736、f16 binary 共用（f16 binary 的 2N 个 f16 占同样的字节数）；
  - `un`：2 缓冲，N f32，N ∈ {8..1024}（560B/528B unary）；
  - `f16un`：2 缓冲，N f16，N ∈ {8..1024}（f16 unary 560）。它独立于 `un`
    同类字数（例如 f16un64 用 32 个 32-bit 字，但 ACU text 与 un32 不同）。
- 每桶的 ACU text/cmd 由开发期 hbdk capture 逆向收录进
  `vpu_tables.SHAPES`（8 字节指令字表，op 无关）；生成器只做一件事：
  把 text 中 `opword==0xF8C10001` 的 imm 重定位为
  `0x10000000 | (cmd_off >> 4)`（恰好 1 处），并写进 image。
- ACU text 开头含常量池（double 常量等），不同 shape 的代码长度和常量都
  不同；这些字节都原样来自逆向表。

### 2.4 ACU rodata

rodata 不是逐字节表，而是由两条规则生成（已与所有 capture 逐字节核对）：

- 令 `base = 4096`（bin）或 `8192`（un / f16un），`W = N`（bin/un 的 f32 数）
  或 `N/2`（f16un 的 32-bit 字数），填充字 `fill = 0x3f800000`（f32 1.0）
  或 `0x3c003c00`（f16x2 1.0+1.0）；
- 若 `W >= 32`：`ro_words = base - W`，全部填 `fill`；
- 若 `W < 32`（当前为 bin/un 的 N=8/16 与 f16un 的 N=8/16/32）：
  `ro_words = base`，先全填 `fill`，再把 `W/4` 个 4 字组清零，第 k 组位于
  `[ro_words - 32*k - 4 .. +3]`（N=8 → 2 组，N=16 → 4 组，f16un N=32 →
  2 组等）。
- 实现见 `gen_vpu_self.build_rodata()`；C 侧按 `ro_words`/`ro_fill`/
  `ro_zero_groups` 在加载期填充（`vpu_kernels.c: build_image`）。

### 2.5 共享低区不再使用

capture image 的 `[0,0xa0000)` 共享数据区在自研布局中不存在；`0x0000`–
`0x0fff` 留空（全零）。6 个 family 的 image 在板上全部验证通过，说明当前
模板/ACU 不依赖该低区。若未来扩展到依赖低区常量的新模板，需要把常量一并
收入生成器。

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

| 项 | capture（hbdk 产物，仅 oracle） | 自研 |
|---|---|---|
| image 总长 | `0xb0000`（`0xa0000` 低区 + 高区） | `0xC000` |
| 四块地址 | 随 shape 变化（如 `0xa3b40/0xa5c00/0xa5d00/0xa0b40`） | 固定 `0x1000/0x3000/0x3100/0x4000` |
| 低区 `[0,0xa0000)` | 共享数据/模板库 | 全零、不用 |
| VPU 模板 | capture 提取 | `TPL_672` 生成，其余 base 表 + selector 打补丁 |
| cmd | capture 提取 | 每桶 cmd 表 + 两处 PC 重定位 |
| ACU text | capture 提取 | 每 shape 类指令表 + cmd 地址重定位 |
| ACU rodata | capture 提取 | `fill/ro_words/ro_zero_groups` 规则生成 |
| blob 头部/section A | hbdk flatbuffer | 自写前向 flatbuffer writer |
| blob section B | hbdk flatbuffer | 固定 wire layout 表 + 自写 GPR 字段 |
| footer/长度字段/补丁表 | hbdk 值 | 自算（8 字节对齐 + 所有长度字段同步） |
| 库内数据 | `vpu_data.c` 内嵌压缩 capture image + blob | `vpu_tables.py` 逆向表 → `gen_vpu_self.py --emit-c` 生成 text/cmd/blob/模板/op 表；旧 `gen_vpu.py`、`*.lz4`、`blob_*.bin`、`spec_*.txt`、`vpu_lz4.c`、`vpu_offsets.h` 已删除 |
| capture 依赖 | 运行期/构建期都要 | 仅 `oracle_check.py`（可选测试）读取 |

## 6. 验证与已知边界

- `python3 kernels/vpu/oracle_check.py`：research repo 的 7 个基准 capture
  （bin1024/bin64/bin256、un1024 的 560 与 528、div 736、f16un64）＋开发期
  收录的 19 个额外 shape JSON，逐项比对 ACU text、VPU cmd、VPU template、
  ACU rodata，**26 组全部 diff=0（PASS）**。
- 板上测试（`/tmp/so-vpu2`，BPU 2.2.15）：
  - `bin/tests/test_vpu_f32`、`test_vpu_f16` 全 PASS（默认形状，各 op 精度
    见 `docs/vpu.md` §3）；
  - `bin/tests/test_vpu_shapes` PASS：6 个 family × 8 个桶全部通过，含
    binary 混合槽位（逐位对 CPU）、560/528/736 各 op、f16 binary 逐位对默认
    kernel、f16 unary ≤64 逐位 + 全部元素对 f32 exp（max_abs 2.34e-3）、
    非桶请求 n=10/65/1000；耗时 155–172 µs/iter。
- 已确认的 shape/chunk 行为（板上实测）：
  - f32 binary/unary/736：N=8/32/64 单 chunk；**N=16 为 2 个 8 元素 chunk**；
    N≥128 为 64 元素 chunk 轮转 `chunk % 4`。
  - f16 unary：按 32-bit 字数同理（N=32 → 2×8 字；N=16/64/128 单 chunk；
    N≥256 → 64 字 = 128 f16 chunk 轮转）。
  - 小形状缓冲最小 256B；输出前 n 个元素有效。
- 已知边界 / 未解项：
  1. **上限 N**：f32 ≤1024、f16 binary ≤2048、f16 unary ≤1024；没有更多
     ACU shape 类表，超出即 -1/0。
  2. ACU 指令语义未反汇编；shape 类调度程序以逆向字表形式收录（每类每桶
     2–5.5KB text + 256B cmd）。
  3. N=16 的 2×8 拆分等小形状行为来自实测，未从 ACU 语义推导；
  4. 528/736 的小桶未单独抓 capture，沿用与 560/672 相同的 shape 类表；
     已验证板上全桶正确。
  5. 固件对 section B 布局敏感的具体原因未从固件反汇编确认，以固定布局表
     规避。


## 8. Elementwise 复合 op（打包程序，最长 `0x28000`）

`log sigmoid rsqrt abs tanh pow mod swish/silu leaky_relu elu gelu softplus
erf sinh cosh sign reciprocal ceil floor round tan`（共 21 个）是 hbdk
编译出的多 call ACU 程序，不是单模板 op。`kernels/vpu/build_progs.py` 把
板端 capture 规范到我们自己的布局后写入 `kernels/vpu/vpu_progs.py`；
`gen_vpu_self.py` 再把它发射成 `vpu_data.c` 中的 LZ4 流 + blob/patch/buf 表。
构建/运行不再需要 capture 文件。

### 8.1 打包布局与规则

- **布局**：text 固定在 `0x1000`（长度 = 捕获的 text 段）；随后按 0x100
  对齐依次放 rodata、去重后的模板、去重后的命令；整体按 0x1000 对齐，
  逻辑长度 `img_len ≤ 0x25000`，运行时 `image_len` 统一用
  `S600_VPU_IMAGE_LEN = 0x28000`。
- **调用重定位**：ACU text 中所有 `opword ∈ {0xF8C10001, 0xF8C10011,
  0xF8C20001, 0xF8C20011}` 且 `imm>>28 == 1` 的 8B 指令都是 cmd 指针，
  `new_imm = 0x10000000 | (new_cmd_off >> 4)`。只处理 `0xF8C10001` 会挂死。
  小桶（如 `mod_8`）里存在 `imm=0x12400003` 之类的高位 1 常量，必须同时
  按 opword 过滤，不能只看 imm。
- **cmd 拷贝长度**：cmd 首 4 字节是长度头，实测映射为
  `0x10017→0xD0`、`0x1001a→0xE0`、`0x1001b→0xF0`、`0x1001d→0x100`、
  `0x10027→0x150`、`0x1002c→0x170`（不能统一拷 0x100/0x180/0x200：
  会截断 46-pair 命令或读进下一条命令/模板导致挂死或污染去重）。
- **模板大小**：所有模板以 `(0xc0000000, 0x8c000000)` 结尾；扫描该 8B
  指令即可得到精确大小。复合 op 会用到不在旧 40-op 列表里的新尺寸：
  `0x178 (376)`、`0x218 (536)`、`0x5e0 (1504)`、`0x7c8 (1992)`，以及
  `0x210/0x230/0x250/0x2a0/0x2e0`。模板与命令都必须 0x100 对齐
  （`F000401C = 0x01000000 | (tpl>>8)` 会丢掉低 8 位）。
- **模板/命令 PC 重定位**：模板里 `0xF0003048` 的 value 改为
  `0x10000000 | (tpl_off >> 4)`；`0xF000401C` 改为
  `0x01000000 | (tpl_off >> 8)`。
- **镜像 delta 补丁**：每个 capture 只有 2 个 image delta（text 与 rodata）；
  `imgdev/imghost/imgaddr` 补丁中等于旧 text/rodata delta 的改为新偏移。
  其余 `patch`（core/addr/dev/host）原样保留；buffer 描述（含 usage=4
  workspace，例如 log 32KB、pow/gelu 64KB）也保留。
- **binary 输入顺序归一化**：`mod` 的 n=8/16 小桶里 hbdk 把两个输入
  memspace 顺序写反了（最低地址的 `addr` 补丁指向 buffer 1）。打包时按
  「最低偏移 `addr` 补丁 = 第一个语义输入（被除数/底数）」把这两个输入
  buffer 的 idx 互换回 0/1，于是 API 始终是 `inputs[0]=a, inputs[1]=b`；
  `pow` 的输入 memspace 是 idx 0 和 2（idx 1 是 workspace），不需要交换。
- **小桶的向量宽度**：hbdk 对复合 op 把小请求（8/16/32）也编译成 64 元素
  向量（spec 的 `n=64`、buffer 256B），但三个小桶的 mask/程序并不相同，
  所以 API 仍保留 8/16/32/64 四个桶；`s600_vpu_bucket_n` 返回请求桶
  （8/16/32/...），buffer 大小取自实际 capture（8..64 都是 256B，
  128→512B，256→1024B，512→2048B，1024→4096B）。
- **压缩**：每个 op 的 8 个桶镜像（未填充逻辑镜像）顺序拼接后做一次
  LZ4 block 压缩，存 `img_lz4` 与每桶 `(off, img_len)`。静态 kernel 的
  默认镜像（1024 桶）在 `__attribute__((constructor))` 里解压到 BSS 的
  `s600__prog_img_<op>[S600_VPU_IMAGE_LEN]`；`_make_n` 解压整条流到临时
  缓冲后拷贝所选桶并清零其余字节。1.x MB 压缩数据以 uint64 数组发射，
  显著缩小 C 源文件。
- **运行期参数**：`leaky_relu` 的负斜率在命令的 `reg 0xF0016024` 常数槽
  （默认 `0x3c23d70a` = 0.01）；打包记录该槽的镜像偏移，`s600_vpu_
  leaky_relu_make_n_slope()` 解压后直接写 float。板上实测 slope=0.2 正确。
- **不支持/限制**：
  - 每个 op 每个桶是固定程序，不能像旧 family 那样按槽位混编；
  - 不支持 N>1024（没有更大桶的 capture）；f16 版本未收录；
  - `gelu` 固定在 `approximate='none'`（erf 形式），`softplus` 固定
    beta=1/threshold=20，`elu` alpha 固定 1.0，`mod` 为 floor-mod
    （结果与除数同号，等价 Python `%`，不是 C `fmod`）；
  - 新增 op 需要重新抓对应桶并重跑 `build_progs.py`（见脚本 docstring）；
    目前已收录全部 21 个 op × 8 桶（168 个程序，压缩载荷约 2.1MB）。
