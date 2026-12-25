# REPORT_SUPER — 整层 hybrid super-task（TAE + VPU 单 task）

**作者**: superlayer（lead 下）
**范围**: `kernels/tae/emit/super_emit.py`、`kernels/tae/emit/build_super_model.py`、
`kernels/tae/emit/super_detail_templates.json`、`tests/test_tae_super.c`、本报告。
不修改 `acu_emit.py` / `hybrid_emit.py` / `kernels/own`。

## 1. 要解决的问题

Qwen3-0.6B decode 的一层需要很多小算子（QKV mm、qknorm+rope、attn、O mm、
add_rmsnorm、gate/up、silu、down、add_rmsnorm）。每个算子单独一个 task
（image+blob 的 load 固定开销 ~0.17–0.18 ms）。目标：把**一层的 TAE 矩阵乘段和
VPU 向量段拼进同一个 task**（一份 image + 一份 blob），使 28 层 decode 的
固定开销只付一次（目标 ~0.5–0.7 ms/层）。

super_emit.py 的 `SuperEmitter.emit(segs)` 就是做这件事的 composer：

- 每个 TAE 段：用 `AcuEmitter.emit(M,K,N,scales,compact=True)` 拿 compact
  packet（qwen_i8 kernel 的 ops/imms/rodata），拼进统一 ACU text（每段 16B 对齐，
  段间**直接逐字拼接**，每段自带 START/FIN+S4，无需额外 S1/S2）。
- 每个 VPU 段：把 own VPU kernel（`kernels/own` 的模板/自己的 VPU call）的
  ACU text（4 条 `f8c10001` call）+ 它的 `0x3000` cmd block + 模板 + rodata
  拼进同一 image；`f8c10001` 的 imm 改为该段 cmd 块地址（>>4），并写入
  reloc kind 0/1。
- 统一 blob：header/footer + section A（memspace 表）= FB 重建；
  **TaskDetail（section B）= 从捕获 kernel 取模板原地 patch**（见 §2）。

## 2. blob / flatbuffer 机制（解出的关键）

### 2.1 捕获 blob 的 wire layout

qwen_i8（3 buffer）blob = 1288 B，VPU pow（4 buffer）blob = 1512 B。
两者 section B（`BASICEND` 之后）的 TaskDetail 是**固定 wire layout**：

- `root` table（4 个字段：f0 内联数据、f1 → `B1` table、f2 → 空 table、f3 → data）
- `B1` f0 → vector[1] → `funccall`（含 f0 GPR 向量 uoffset、f1/f2 等）
- `funccall` f0 → vector[N] → 每个元素是 `GprDesc` = { f0: u16 reg,
  f1: u8 type, f2: uoffset → `GprVal`(f0: u32 value) }
- footer：空 table(8B) + `0xF83978A7` magic + total + `HBFW_END`，total 8B 对齐。

**自建 flatbuffer（自己拼 vtable/uoffset）会被固件静默挂死**（detail 解析按固定
layout 走，不像标准 flatbuffer 那样按 vtable 解释）。所以 super_emit 用
`super_detail_templates.json` 里保存的两个捕获 detail：

- `"5"`：560 B，5 个 GPR（qwen_i8 的 detail）
- `"6"`：592 B，6 个 GPR（VPU pow 的 detail）

### 2.2 patch / extend GPR 描述符

- `patch_detail_gprs(detail, gprs)`：同数量 GPR 时**原地**改 GprDesc 的
  (reg u16, type u8@+5, value u32) —— 单词长不变，直接可用。
- `extend_detail_gprs(detail, gprs)`：GPR 数 > 模板数量时，在 detail 末尾追加
  新的 GPR 向量（u32 count + count 个 u32 uoffset）、对**每一个** GPR 追加新的
  `GprDesc`/`GprVal`（uoffset 前向指向），最后把 `funccall` 的 f0 uoffset 指向
  新向量。旧向量保留不管。5 GPR→8/12/15 GPR 都板测通过。

### 2.3 section A（memspace 表）+ patch 表

memspace 每项 = (size/delta 或 size/buf) 与捕获布局一致的 5 处占位（build_blob
按 memspace 位置生成 `patch` 列表；`kind=0` 写 4 字节 0；其余 8 字节 = buf base
+ delta）。buffer 表（`buf idx size usage`）由 segments 里引用的 buffer 重建，
usage: 输入=1，输出=2（若无生产该 buf 则为 1）。

### 2.4 GPR 号

`reg=0x18/0x98` 的 F5 = GPR 号（setup/FIN 描述符，见 llc-isa 的 ISA 结论）。
两个 bank **必须同时改**（0x98 = 0x18|0x80）；只改 bank0 会恰好一半输出错
（llc 的 8192/16384 现象）。实测（单段 relabel A 的 F5，其它不动）：

| GPR 号 | 结果 |
|---|---|
| 2,4,5,6（qwen 原绑定）| PASS |
| **7,8,9,10,11,12,15,16,20,31** | **全部 PASS bit-exact**（~0.28ms）|
| 0,1 | 输出错（1 也会挂 fin）|
| 3 | 挂死（special image 0xffff，不能当传输基址）|

`super_two` 用 8 个 GPR（A0=2,B0=4,C0=6,ro=5,A1=7,B1=8,C1=9）两段都 PASS；
`sandwich` 用 15 个 GPR（含 VPU 段 4 个）也 PASS。⇒ **llc-isa 早期“GPR 上限 6”
的结论不成立**（其探针多半只改了 bank0 或用了重建的坏 blob）；GPR 7..31 可用。

### 2.5 段间拼接

- ACU text 逐字拼接，每段 16B 对齐（`%16==0`，`acu_disasm --check-image` 自检）。
- 段间不需要 S1/S2：每段自带 START 与 FIN+S4，硬件顺序执行；三段（TAE→VPU→TAE）
  板测全 PASS 即证。
- VPU 段：text 里的 `f8c10001` 是 VPU call，imm 改成 `0x10000000|(cmd_off>>4)`
  并加 reloc(kind 0, off=该指令)；cmd 块里 `f0003048`(→tpl) / `f000401c`(→ro)
  改写为相对地址并 reloc kind 0/1；tpl 放在 image 0x4000 之后、ro 随后。
  VPU 段用自己的一组 buffer（4 个 GPR：b0,b1,b2,ro；ro 的 GPR 与 TAE 的 ro GPR
  必须不同，因为 GPR=绑定）。

## 3. 已板测的结果

板端：`ssh sunrise@192.168.100.167`，`~/bpu_lock.sh timeout -k 2 N ...`。
测试程序 `tests/test_tae_super.c`（读 meta.txt/image.bin/blob.bin/segs.txt）。

| case | 内容 | image/blob | 板测 |
|---|---|---|---|
| base | 单 TAE 1x1024x1024 | 36864/1520 | PASS bit-exact |
| two | 2 段 TAE（各自 A/B/C） | 49152/2144 | **PASS，0.198 ms/task**（2 个独立 task 0.183×2=0.366 → 省 0.168 ms）|
| relabel | 单段改 GPR 号 | — | 7..31 PASS（见 §2.4）|
| vpuadd | 单个 own VPU f32 add | 24576/1520 | PASS，0.181 ms |
| sandwich | TAE mm → own VPU f32 add → TAE mm | 69632/2768 | **PASS，0.202 ms/task** |
| layer | 7 个 TAE mm + silu + rmsnorm（VPU）在 1 task | 282,624/5,264 | **PASS 0.471 ms** |
| layer2 | layer + quant（VPU f16→i8）→ gate/up | 299,008/5,424 | **PASS 0.502 ms** |

板测命令（clean 副本可复现）：

```bash
python3 kernels/tae/emit/build_super_model.py --case two --out /tmp/super/two
# 拷 /tmp/super/two 到板 ~/super/two；板端：
gcc -O2 -Iinclude -o ~/test_tae_super tests/test_tae_super.c libs600ops.a \
    -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread
~/bpu_lock.sh timeout -k 2 20 stdbuf -oL ~/test_tae_super ~/super/two 20
```

`segs.txt` 格式（每段一行，`nseg` 行只读数不强制）：
```
tae  <M> <K> <N> <a> <b> <c>
vadd <N> <a> <b> <c>
silu <N> <a> <b> <c>
rms  <N> <x> <w> <y>
```

## 4. decode 单层 super-task 骨架（已板测）

`build_super_model.py --case layer` 把 Qwen3-0.6B decode 一层排进 **1 个 task**：
7 个 TAE int8 mm（qwen_i8 compact 段）+ 2 个 own VPU 段（`silu_mul` bin512、
f32-math rmsnorm bin512），共 9 段、23 个 buffer、27 个 GPR（+special reg3）、
image 282,624 B（text 143,120 B）、blob 5,264 B、6 个 reloc。
`--case layer_no_vpu` 是只有 7 个 TAE 段的对照（18 buffer、image 237,568 B）。

| buffer | size | 角色 | buffer | size | 角色 |
|---|---|---|---|---|---|
| 0 | 1024 | A_h（int8 hidden）| 12 | 4096 | K f32 (1x1024) |
| 1 | 1024*2048 | Wq int8 | 13 | 4096 | V f32 |
| 2 | 1024*1024 | Wk int8 | 14 | 4096 | O f32 |
| 3 | 1024*1024 | Wv int8 | 15 | 12288 | gate f32 (1x3072) |
| 4 | 1024 | A_attn int8（占位）| 16 | 12288 | up f32 |
| 5 | 1024*2048 | Wo int8 | 17 | 4096 | down f32 |
| 6 | 1024 | A_h2 int8（占位）| 18 | 2048 | gate16 f16 (1024) |
| 7 | 1024*3072 | Wg int8 | 19 | 2048 | up16 f16 |
| 8 | 1024*3072 | Wu int8 | 20 | 2048 | act16 f16 |
| 9 | 3072 | A_act int8（占位）| 21 | 2048 | w16 f16 |
| 10 | 3072*1024 | Wd int8 | 22 | 2048 | y16 f16 (rmsnorm out) |
| 11 | 8192 | Q f32 (1x2048) | | | |

GPR 分配：buffer i → reg `7+i`（7..29）；TAE rodata 按 N 共享：N=1024→2、
N=2048→4、N=3072→5（同一 N 的 per-channel scale 记录相同，可共用一段 rodata 与
GPR）；VPU bin512 ro→6；special reg3。

段顺序：`Q(1x1024x2048) → K(1x1024x1024) → V(1x1024x1024) → O(1x2048x1024)
→ gate(1x1024x3072) → up(1x1024x3072) → down(1x3072x1024) → silu(VPU) →
rmsnorm(VPU)`。

**板测（10 iters）**：

| case | 段数 | avg ms/task | 结果 |
|---|---|---|---|
| layer | 9（7 TAE + 2 VPU）| **0.471 ms** | 7 个 TAE 全部 relL2=0 bit-exact；silu relL2=2.94e-4；rms relL2=1.12e-4；全 PASS |
| layer_no_vpu | 7 TAE | 0.394 ms | 7 个 TAE 全 PASS |
| **layer2** | 10（7 TAE + silu + rms + **quant**）| **0.502 ms** | 全 PASS，见下 |

### 4.1 layer2：VPU→quant→TAE 连通链（同 task）

`--case layer2` 把 own VPU 的 `f16→dense int8` 量化段（`own_quant.build_body(1024,1,2048,fixed=True)`
模板 + bin512 shape）接进 layer，并把 gate/up 的 A 直接指向量化输出：

```
Q(0,1→11) K(0,2→12) V(0,3→13) O(4,5→14)      # TAE int8 mm（独立占位 A）
silu(18,19→20) -> rmsnorm(20,21→22)            # VPU f16 链（前段输出喂后段）
quant(22 -> buf6): f16 -> dense int8 (1024B)+guard，fixed scale=0.01
gate(6,7→15) up(6,8→16)                        # TAE int8 mm，A = quant 输出
down(9,10→17)
```

- 24 buffer、GPR：buffer i→`7+i`（7..30），ro 2/4/5/6，special 3；image 299,008 B
  （text 148,656 B，3 个 VPU call）、blob 5,424 B、9 个 reloc。
- 板测：**0.502 ms/task，10 段全 PASS**；`quant` 段输出 int8 与 CPU 参考
  **逐字节 diff=0**（`bad=0/1024`）；`silu` relL2=2.94e-4、`rms` relL2=1.12e-4；
  7 个 TAE 段 relL2=0。量化输出 buffer 6 的 2048B = 1024B dense int8 + guard；
  gate/up 用同一 buffer 的前 1024B 作 int8 A，**VPU→TAE 同 task 数据依赖成立**。

**外推**：layer2 0.502 ms × 28 = **14.1 ms**（< 19 ms）。剩下的链路
（attention + 其余激活的量化 / f32→f16 转换）按每 VPU 段 ~0.04–0.06 ms 估，
再加 ~4–6 段 ≈ 0.2–0.3 ms/层 → ~0.7–0.8 ms/层，28 层 ~20–22 ms；要继续压缩
需要把 attention 与 f32→f16 转换做轻（或让 TAE 直接出 f16 / 让 VPU 段吃 f32）。

**剩余简化点（接完整层还需要）**：
1. **attention** 未接：`A_attn`（O 的 A）仍占位；Q/K/V（f32）→ qknorm/rope（f16）
   → QK（bmm）→ softmax → PV（bmm）→ O 尚未串起来。需要：f32→f16 转换段
   （或 qknorm/rope 改成 f32 输入）；bmm 模板（`bmm_tiling.py` 的 bmm48/bmm24）
   或 decode 专用小 GEMV；`own_softmax` 的 param 布局。
2. **f32→f16**：TAE 输出 f32，own VPU 段（rmsnorm/silu/qknorm/quant）是 f16
   输入；目前 layer/layer2 里 silu 的输入 18/19 是独立 f16 buffer（占位），
   而 quant 的输入来自 rmsnorm 输出（f16）——真实链还需要 f32→f16 cast 段。
3. `own_quant` 只接了 K=1024/r=1/fixed-scale；K=2048/3072（down 的 A=3072 int8，
   gate/up 的输入 1024、O 的输入 1024）需要对应模板（`build_body(K, r, bucket,
   fixed)` 已支持 K=2048/3072，但 shape 要选 packed bucket）。
4. 每层 add_rmsnorm 的 residual add：可用 own VPU add 段（`sandwich` 已证
   f32 add 段可插入；f16 add 用 own_add f16 模板），尚未接进 layer2。

## 5. 限制与未决

- GPR 号：7..31 可用（2..6 是原绑定，0/1/3 不可用）。注意 GPR 是 memspace 身份：
  同一 GPR 只能绑同一个 (buf 或 ro)。
- 同一 buffer 可被多段共用（不同 GPR 都指向它）；一个 buffer 若被两段写会覆盖。
- blob 的 memspace 表 + patch 用 FB 重建已验证；detail 必须模板 patch。
- 程序运行中途能否在硬件上重载 GPR 值未验证（目前靠多 GPR 绑定）。
- VPU 段目前是“整段文本 + cmd 块重定位”，不能把一个 own kernel 内部的多次
  VPU call 分拆到不同段（整段拼即可）。
- 只验证了 M=1 int8 TAE 段（qwen_i8 的 1xKxN 形状）。
