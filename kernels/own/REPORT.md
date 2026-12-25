# S600 自逆向融合 VPU kernel（own toolchain）阶段报告

日期: 2026-12-25 ｜ 作者: agent `isa` ｜ 工作树: `s600-ops`（HEAD `1322fd2`，只新增文件）

## 0. 一句话结论

- **已交付并板上闭环验证**：`silu_mul_f16`（`out = silu(gate) * up`，f16 三缓冲，
  **单 VPU task**，覆盖 n=512…49152 全形状桶；n=3072 decode、n=49152 prefill
  各一个 task），误差 max≈0.008–0.016 / mean≈2.3e-4（f16 1–2 ulp），
  task 时长 ~0.17–0.20 ms（热路径）。接口：`include/s600own.h` +
  `src/own/own_kernels.c`（自动编进 `libs600ops.a`）+ Python 生成器
  `kernels/own/own_kernels.py`。
- **已系统解出并验证可用的指令/模板原语**（全部来自自研发射器与板上实测，
  无 hbdk/box64/x86）：f16x2/f32 二元 ALU、f16/f32 一元 ALU（含延迟调度）、
  LD/ST、寄存器 MOV、f16→f32 CVT、SHUFFLE 下移（含块结构/上限/单位）、
  模板 body 扩缩与双分支重定位、打包基础像（多 call）替换模板。
- **未完成（诚实 blocker）**：RMSNorm / QK-Norm / RoPE / add_rmsnorm 的单核融合
  都卡在同一个缺失原语：**把一个标量（行内归约结果）广播到寄存器所有 lane**。
  已证明用现可用的 clamp 型 shuffle 无法构造广播（见 §5 数学说明），
  且已排除 MOV bank/ureg/const 池等路径。VPU 的“广播/上移/index-shuffle”
  编码尚未定位。详见 §5–§7。

## 1. 交付文件

| 文件 | 说明 |
|---|---|
| `kernels/own/own_asm.py` | 自研发射器：指令编码（ALU/unary/LD/ST/MOV/NOP）、`Skeleton` 模板生成（bin/unary 骨架，body 可扩缩、尾部和两处 BR 自动重定位）、自产 image/blob/patches/reloc、LZ4 解码、打包基础像 builder |
| `kernels/own/own_kernels.py` | 融合核定义 + C 代码生成器（`--emit-c`）；当前：`silu_mul_f16` 5 个形状桶（512/1024/2048/4096/49152，中间 n 向上取桶） |
| `kernels/own/own_run.c` | 开发用板端 runner：读 OWNK pack（image/blob/patches/reloc/bufs），支持 `--batch` |
| `kernels/own/probe*.py` | 逆向探针（保留作证据：延迟/调度、CVT、shuffle、MOV、const 池等） |
| `include/s600own.h` | 新 C API（不改现有头） |
| `src/own/own_kernels.c` | 由 `own_kernels.py` 生成的静态表 + `s600_own_silu_mul_*` |
| `tests/test_own_silu_mul.c` | 板端自测：全部桶 vs 双精度参考，打印 task_us |
| `kernels/own/REPORT.md` | 本文件 |

Makefile 的 `$(wildcard src/*/*.c)` 会自动把 `src/own/own_kernels.c` 编进
`libs600ops.a`；无需改动任何现有文件。

### C API（见 `include/s600own.h`）

```c
size_t s600_own_silu_mul_bufsize(int n);              /* 桶内每缓冲字节数 */
int s600_own_silu_mul_make_n(int n, s600_kernel_t *out, uint8_t *img);
int s600_own_silu_mul_make(s600_kernel_t *out, uint8_t *img);   /* n=3072 */
```
- 调用方提供 `img`（`S600_VPU_IMAGE_LEN` 字节，见 `s600vpu.h`），返回的
  `s600_kernel_t` 的 blob/patches/reloc/bufs 指向静态表，image 指向 `img`；
  `img` 需在 kernel 缓存/运行期间存活。
- buffers 顺序 `[gate, up, out]`，各 `bufsize(n)` 字节（f16，256B 对齐，
  out 不能 alias 输入；`n<=bufsize/2`，尾部 padding 也会被写）。
- **reloc 非 NULL**（多核并发走 arena 路径已验证）；patches 非 NULL。
- 同用户名/形状桶缓存一次即可；`s600_run()` 直接使用。

## 2. 板上验证结果（`silu_mul_f16`）

板子 `sunrise@192.168.100.167`，全部经 `/tmp/bpu_lock.sh` + `timeout`。
`own_run`（probe15/16）逐包结果：

| n (f16) | 桶 / 基础程序 | buffer | 实测 task_us | maxerr vs f32 ref | meanerr |
|---:|---|---:|---:|---:|---:|
| 512 | 自产 bin256 (1 call) | 1024 B | 482.69* | 0.0078125 | 2.07e-4 |
| 1024 | 自产 bin512 (1 call) | 2048 B | 171.60 | 0.0078125 | 2.34e-4 |
| 2048 | 自产 bin1024 (1 call) | 4096 B | 178.06 | 0.0078125 | 2.30e-4 |
| 3072 | 打包 binary.mul#2048 (1 call) | 8192 B | 484.78* | 0.0078125 | 2.28e-4 |
| 49152 | 打包 binary.mul#24576 (2 call) | 98304 B | 196.43 | 0.015625 | 2.30e-4 |

`*` 为进程内第一个 kernel（含首次 open/绑定 ~3.8s wall 中的 task 计时也不稳），
热路径看 171–196 µs。对照：现有路径 `f16.silu`(1 task) + `binary.mul`(1 task)
= 2 tasks → 现在 1 task。

`tests/test_own_silu_mul.c` 板上全量回归（2026-12-25 14:31，f16 随机
`gate/up ∈ [-4,4]`，参考用 f64 算 `x/(1+exp(-x))*y`，`ALL OK`）：

```
OK   n=  512 buf=  1024 task_us= 483.51 maxerr=0.00974
OK   n= 1024 buf=  2048 task_us= 184.30 maxerr=0.01108
OK   n= 2048 buf=  4096 task_us= 171.28 maxerr=0.01085
OK   n= 3072 buf=  8192 task_us= 180.00 maxerr=0.01174
OK   n= 4096 buf=  8192 task_us= 173.38 maxerr=0.01255
OK   n= 8192 buf= 98304 task_us= 178.31 maxerr=0.01428
OK   n=49152 buf= 98304 task_us= 171.55 maxerr=0.01473
ALL OK
```
（maxerr 为与 f64 参考的绝对误差，量级≈f16 1–2 ulp；任务时长分辨率受
`/tmp/bpu_lock.sh` 与调度影响约 ±10µs。）

## 3. 自研指令集知识（可复用资产）

> 所有结论均有板端探针证据（probe1–16）；编码都在 `own_asm.py`。

### 3.1 二元 ALU（f16x2 / f32）
- `imm = (f16?0x20000000:0) | (Rb<<11) | Ra`（Ra/Rb: 6-bit 寄存器号，
  f16x2 时 Ra/Rb 低位 lane 对），`op = (slot_byte<<16) | ((0x80|nib)<<8) | dst`
  - nib: add=0, max=4, min=6, mul=8, sub=0xC；slot_byte: slot0..3 = 0x02/0x04/0x06/0x08。
- 二元 ALU 延迟≈1（背靠背依赖可工作，probe1 逐位验证 f16x2 精确）。

### 3.2 一元 ALU（f16x2 / f32）
- f16: `imm = 0xA0113800 | src`（exp；其余 op 见 `own_asm.U16`），
  `op = (slot_byte<<16) | 0x00028800 | dst`。f32: `imm = 0x80130000 | src`。
- **有长延迟**：`UN` 后面紧跟 `ST`/消费会读到旧值（表现为“恒等”）。
  实测留 8 条指令间隔（例如 4 LD + 4 NOP + 4 UN + 4 NOP + 4 ST）稳定；
  `ST` 到寄存器写回之间要 ~7 条以上。按此调度后 f16 `exp` 误差 1e-3、`rec` 正常。
- 之前“unary 在 bin shape 不生效/挂核”的根因是**延迟**与**错误地混用 f16un
  config cmd**；用 bin shape 自带 cmd/config + 延迟调度后 unary 在 bin 族完全可用
  （`silu_mul` 就用了 exp+rec）。

### 3.3 访存 / 控制
- LD: `imm=(word_off<<16)|addr_reg`，`op=(slot_byte<<24)|0x004400|dst`
  （word_off 为 32-bit 字偏移，8-bit 有符号范围）。
- ST: `imm=(word_off<<16)|src_reg`，`op=0x00004600|addr_reg`。
- 模板：`text@0x1000`（ACU，固定）、`cmd@0x3000`、`template@0x3100`、
  `rodata@0x4000`；bin 骨架 84 条（prologue 0..46, body 48..63, tail 65..83），
  body 扩/缩 k 条时同步移动 tail 并重定位两处 BR（`build_image` 自动算）。
- 普通 f16x2 ALU 在 bin config 下工作正常；**不要**把 f16un 的 cmd config 塞进
  bin shape（会挂核）。

### 3.4 SHUFFLE（`SHUFFLE_D16_dn_imm`）——阶段二在 core0+锁下重新标定
- 编码：`imm = (0x10<<24) | (delta_field<<8) | src`，`op = 0x3a000e00 | dst`。
  注意 imm 的 b3（0x00/0x11/0x20/0x80…）和 op 的 b2 都不影响行为；op b3=0x3b
  与 0x3a 等价（bit0 忽略）。op b1=0x0e 是 D16 dn；b1=0x2e/0x6e 为半移位
  （delta=0x40 时移 8 个 f16 而不是 16 个）；b1=0x4e/0xce 是另一条指令（结果
  为字节级乱值，不是 shuffle）；其余 b1 值是无效/恒等。
- **精确语义（板上 iota 输入逐字验证）**：寄存器按 **32-bit 字**处理，一个
  128-f16 寄存器 = 64 个字 = **两个 32 字的半区**（半区=64 f16=128B）。
  `out_word[j] = in_word[block + min(j + shift_words, 31)]`；`block=0`（b2 偶）
  或 `block=32`（b2 奇，即 b2 的 bit0 是源半区选择位）；`shift_words` 由
  `delta_field` 的位 [3:?] 给出，实测只支持 {0,1,2,3,4,8,16} 个字（+32 由 b2 奇
  提供，最大 48 字），`delta_field` 低 3 位非零时是字内移位（输出为位级乱值）。
  即：delta=0x40 → shift_words=8 → 64-f16 半区内下移 16 个 f16 并 clamp 到
  半区末尾；delta=0x100 → shift_words=32 且 n/a；0xFFxx 不是负数（高字节被
  忽略/截断），**不存在“负 delta = 上移”的行为**。
- 因此 **dn shuffle 无法广播**：clamp 永远在半区末尾（31/63），不能把 lane0
  复制到全体。做**行内归约**仍然可行：半区内依次 shift+add（32,16,8,4,2 个
  f16 = 16,8,4,2,1 个字）+ 用 32-word clamp 收尾，lane0 得到精确总和；但其它
  lane 是“带 clamp 重复的后缀加权”，不能当广播用。

### 3.5 CVT / MOV / 其它
- `CVT_FP16_FP32_RNI`: `imm=0x32800000|src`, `op=0x00000200|dst` →
  把 256B 寄存器低 64 个 f16 转成 64 个 f32（板上验证：输出=a[0..63]）。
  高半需另行 LD 到低半再转。
- `CVT_FP32_FP16_RNI`: `imm=0x2b000000|src`, `op=0x00000200|dst`（未板上验证）。
- `MOV reg←reg`：`imm=0x15400000|src`, `op=0x200|dst`（已用，probe10）。
- `MOV imm→ureg` / `ureg→reg`：编码存在（probe 验证 imm 路径未改变值，
  不能作为标量广播通道）；`VADD` 的 const 池操作数（imm bit21）读出恒 0。
- 向量→ureg 的写回（`op=0x2e0`）会出错（probe11），不可用。
- f16x2 常量 1.0：`exp(v6)`（v6 是骨架自带的 0 寄存器，probe1 已验证 v6=0）
  稳定得到全 1.0，比依赖 rodata const 池可靠。

## 4. 小形状快路径 vs 打包基础像

- n ≤ 2048 f16：直接用逆向出的 shape 类（bin256/512/1024）**全新构造**
  image（text/cmd/template/rodata 全自产），无捕获数据依赖。
- n > 2048：自产打包器的 ACU text/cmd 是按 shape 捕获固化的（多 call / 循环
  次数/DMA 配置随 N 变），重新生成 ACU text 不在当前范围内。做法：
  `build_packed_kernel(base_bucket, template)`：
  1. LZ4 解码 `vpu_progs.py` 里 `binary.mul` 桶的打包像（f32 3 缓冲程序，
     与 f16 binary 共用 bin shape 类/模板 672）；
  2. 从 cmd 的 `f0016000` 位置反推所有 cmd 块（`f00167f0` 等参数不动）；
  3. 在像内空区（0x100 对齐）放新模板，改写每个 cmd 的 `PC` 两处寄存器；
  4. 沿用捕获的 blob/patches/reloc/bufs（reloc 仍是 cmd PC 偏移，原地替换后
     重定位语义不变）。
  这套机制已验证 n=3072（1 call）和 n=49152（2 calls，桶 24576）。
- 注意：`f16.binary.mul` 的大桶是用 hbdk4 直接编的，image 布局与我们不同
  （找不到 config/模板）；`binary.mul` 才是我们解析的布局。中间桶
  （3072/4096/6144/8192/12288/16384/32768）未逐桶验证，暂未启用。
- 当前支持的 class：512 / 1024 / 2048 / 4096 / 49152；n 落在中间时向上取。
- 排错记录：调试期间 `tests/test_own_silu_mul.c` 的 f16→f64 参考函数对
  `e<15` 用了 `1u<<(e-15)`（负移位 UB），在板上得到巨大值后 `dexp` 的
  `while(k>0)` 循环几乎无限，表现为“测试进程挂住、日志停在 s600_run 之后”。
  这不是 BPU 挂核：s600_run 本身 rc=0；修正参考函数后 7 个 n 全部通过
  （见 §2），已知-good 的 own_run 也一直正常。

## 5. RMSNorm / QK-Norm / RoPE 的 blocker：标量广播

RMSNorm 需要：行内 sum(x²) → rsqrt(mean+eps) → 把**该标量乘回行内每个
元素**（再乘 weight）。前两步可做（shuffle 归约 + unary sqrt/rec，或用
CVT 转 f32 累加），但最后一步要求“第 0 lane 的值 → 所有 lane”。

已排除的路径：
1. **clamp 型 shuffle 线性组合**：可证的：对任意由“下移 d 且末元素 clamp”
   生成的非负/线性组合，末尾 lane 的系数对最后一个元素有特殊依赖，
   不可能得到全 1 矩阵（更形式化：任何乘积/线性组合在尾部的权重向量
   无法均匀）；实验也确认只有 lane0 是精确总和。
2. **SHUFFLE 上移 / index / xor**：枚举了 op `b3`、`b1`（0x00..0x3f 稀疏采样）、
   `imm` 高低字节，只找到 `0x0e`/`0x2e` 两种 down-shift；未找到 up/idx 编码。
   `vpu_shuffle_up_*`/`vpu_shuffle_xor_*` 在 mnemonic 表里存在，说明硬件有
   对应指令，只是编码未落入已捕获模板。
3. **MOV/ureg/const 池**：向量→ureg 不通；const 池操作数恒 0；
   MOV bank3 不是广播；L1 ST/LD 只能整 256B，做不出 64 份拷贝（偏移单位是
   word=4B，且 LD 无 broadcast 模式）。
4. **CVT**：可做 f16↔f32，但解决不了跨 lane 广播。

因此本题**单核 RMSNorm 只差广播原语**；一旦找到 up-shift/index-shuffle 或
“标量广播”编码，现有发射器 + 归约 + rsqrt + scale 就能直接拼出一个 kernel。
备选工程方案（按代价）：(a) 2-task：task1 行归约出 `rows` 个 rsqrt 值；
task2 若 host 能把行标量展开成 rows×D 再乘（多一个展开 task 或 host 预展开，
仅适合权重类常量，不适合动态 rstd）；(b) 继续在捕获模板里反推
`SHUFFLE_D16_up`/`idx` 或 f32 归约+广播的 head 模板（`p2_layernorm_f16.hbm`
里有 1832B 的 f16 layer-norm head 模板，其 epilogue 后半段就是归约/反广播
模式，值得下一步专门攻）。

## 6. 剩余融合清单（1893 → ~300 tasks/token）

按 Qwen3-0.6B 单 token（decode）粗估（现有 7-op 级）：
- 113× RMSNorm（7 op→1）= ~790 → 113 task：需要 §5 广播。
- 28× SiLU+Mul（当前 silu task + mul task = 2→1）：**已解决**（本交付）。
- 28× RoPE：`q*cos + rot(q)*sin`：需要半区交换/符号（常数 mask 可由 rodata
  给出；交换同样卡广播/上移；若允许 host 预展开 cos/sin 且把 q 的 lo/hi
  分别放两个输入流，可用两个 3-buffer kernel 完成，但仍是 2 task）。
- 28× qk_norm（D=128 RMSNorm）：同 §5。
- 28× add_rmsnorm：同 §5。
- 剩余大项是 attention/softmax/KV：不在 VPU 点/行内算子范围（TAE/其它人）。
- 结论：在广播原语到手前，能做到的是**所有逐元素融合**（silu_mul 已做；
  其它 elementwise 链可用同一 `Skeleton`/打包基座生成），行归约类融合
  （rmsnorm/qk_norm/add_rmsnorm/rope 的旋转）都等 §5。

## 7. Triton / LLVM 路线评估（简述）

- hbdk4 是闭源后端；Triton 到 VPU 需要自写 LLVM target（指令选择/寄存器
  分配/ACU 调度器/打包 flatbuffer 输出），工作量和维护成本远高于当前
  表驱动发射器；本次已证明 **只要知道指令编码，用 200 行 Python 就能发
  任意模板并替换到打包程序里**，且可精确控制 NOP 延迟。
- 我们真正缺的不是编译器框架，而是**少数缺失指令的编码**（广播/上移/
  index shuffle，可能还有 CVT 高半）。建议继续“捕获模板 → 差分/探针 →
  编码入库”的路线；若后续要支持任意新 op，再考虑把 `own_asm` 的
  Skeleton/调度器抽象成小型 IR + 线性扫描调度（延迟表已知）。
- 当前 `own_asm` 已把指令编码、模板扩缩、分支重定位、打包基像替换做成
  可复用层；新逐元素核（如 silu 变体、cast、add）基本只写 body。

## 8. flow / 复现

Host 生成：
```bash
python3 kernels/own/own_kernels.py --emit-c src/own/own_kernels.c
```
板上测试（板端需有 `~/s600-ops` 预构建）：
```bash
gcc -O2 -I$HOME/s600-ops/include -I. -o test_own_silu_mul \
    test_own_silu_mul.c own_kernels.c $HOME/s600-ops/libs600ops.a \
    -L/usr/hobot/lib -lbpu -lm -pthread -Wl,-rpath,/usr/hobot/lib
timeout 120 /tmp/bpu_lock.sh ./test_own_silu_mul        # 全桶
timeout 40  /tmp/bpu_lock.sh ./test_own_silu_mul 3072   # 单 n
```
> 板上注意：始终用 `timeout N /tmp/bpu_lock.sh ...`，不要 `kill -9`；
> 若 timeout 杀掉进程后锁目录残留（trap 未执行），先确认无 BPU 进程再
> `rmdir /tmp/bpu.lock`（团队已遇到并处理）。


## 9. 阶段二：标量广播原语追查（2026-12-25 下午，未找到，附精确结论与下一步）

目标：找 `SHUFFLE_D16_up` / `idx` / `xor` 或任何“把 lane0 复制到全 128 lane”的原语。

### 9.1 板端标定方法纠正（重要）
- **只能在 `/tmp/bpu_lock.sh` + core0 上采数据**。在 core1/2/3 上跑（尤其与 core0 上
  其他任务并发时）结果不稳定：同一个 pack 有时输出 = 输入（kernel 实际加载了旧
  内容/未真正执行），导致早期 sweep 出现大量假“identity”。core0+锁下重跑后结果
  完全可复现。后续探针请统一用 core0+锁（`own_run_core` 的 `BPU_CORE` 仅作对照）。
- 探针运行时间：`own_run_core --batch` 单进程内一包一次 `s600_run`，可一次跑几十个
  pack（~4s open + ~0.3ms/pack）；比每 pack 起一个进程快 100 倍。

### 9.2 已排除的空间（全部 core0+锁验证）
| 方向 | 尝试 | 结果 |
|---|---|---|
| `SHUFFLE` op b1 | 0x06,0x07,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f,0x1a,0x1d,0x1e,0x1f,0x2a,0x2d,0x2e,0x2f,0x3a,0x3d,0x3f,0x4e,0x6e,0x7e,0x8e,0x9e,0xae,0xbe,0xce,0xde,0xfe | 仅 0x0e/0x8e=dn；0x2e/0x6e=半移位；0x4e/0xce=字节乱值；其余无效/恒等 |
| `SHUFFLE` op b3 | 0x38,0x39,0x3a,0x3b,0x3c,0x3d,0x3e,0x3f,0x0a,0x1a,0x2a,0x32 | 0x3a/0x3b=dn；0x3e=另一条不同指令（乱值）；其余无效/恒等；**未找到 up/idx/xor** |
| `SHUFFLE` op b2 | 0,1,2,3,4,6,8,0x0a,0x0e,0x10,0x20,0x40,0x80 | b2 bit0=源半区选择（相当于 +32 字），其余位无影响 |
| `SHUFFLE` imm b3 | 0x00,0x01,0x02,0x04,0x08,0x11,0x12,0x14,0x18,0x20,0x30,0x40,0x50,0x80,0x90 | 全部无影响（等同 dn） |
| “负 delta / 大 delta” | 0xFF00,0xFF04,0xFF10,0xFF20,0xFF40,0xFF80,0xFFC0,0xFFF0,0xFFF8,0xFFFC,0xFFFE,0xFFFF,0x8000,0x7FFF,0xFE00,0xF000,0xF800 | 无上移语义：高字节被忽略，只按上述字段取 shift；低 3 位非零→字内移位乱值；某些组合读出 0 |
| imm src 高 2 位 | src\|0x40, \|0x80, \|0xc0 | 变成别的寄存器/无效（乱值），不是方向位 |
| LD op 变体 | b1=0x40..0x4f（槽 0/1），imm word_off=0 | 只有 0x44 是正常 L1 256B 读；0x40 实测同样 256B 读（probe5）；其余是无效/其它搬运，**无 broadcast 读** |
| `0x30022c00/0x30002c01`（layernorm 的 8 对指令） | 单独/成对作用于 4 个输入寄存器，观察 v0/v1/输入 | 在我们的最小环境里无可见效果（v0/v1=0，输入不变）；应依赖更早建立的 mask/状态/其它寄存器，不能用“孤立指令”解释 |

### 9.3 从 llc（x86，主机直接可跑）能拿到什么
- `data/fp16/p3_work/llc` 在**主机上可直接执行**（不用 box64）。
- 找到 shuffle intrinsic 的合法签名：`llvm.vpu.shuffle.{up,down,xor}.v2i16(<2 x i16>, i32)`
  （down/up/xor.i32 类似；v4i16/v2i32 签名不同/未配）。
- 但 **ISel 没有这些 intrinsic 的 pattern**：`Cannot select: intrinsic %llvm.vpu.shuffle.up.v2i16`
  （b30g/b30p/v100 及 +vpu100/+ext_acc 全部一样）。普通 LLVM `shufflevector`
  会被降成 MOV/PRMT/ST，不会产生 SHUFFLE_*。
- `llc` 里有 `SHUFFLE_D16_up_imm` 等 MC 名字字符串，但没有内建汇编器入口：
  inline asm 不会被汇编（`-filetype=obj` 下乱写 mnemonic 也不报错），
  `hbrt4-disas` 只解析 HBM 模型信息不反汇编 VPU ISA，hbdk4 包里也没有 llvm-mc。
  ⇒ **无法从 llc 直接套出 up/idx 的二进制编码**。

### 9.4 关键观察，指向真正的答案
把 32 个捕获 hbm 的全部 VPU 模板做指令族统计，**没有出现任何 up/xor/idx
shuffle**（b3=0x3a 只有 b1=0x0e 的 dn）。也就是说 **hbdk4 自己编译 layernorm /
softmax 时也不用 up/idx shuffle 做广播**；其 broadcast 一定由已出现的下面这些
指令族之一完成（目前未解码，是下一步最高优先级）：
- `op b3=0x40` 且 `b1 ∈ {0x00, 0x04, 0x10, 0x14, 0x42, 0x44, 0x4a, 0x4c, 0x4e}`
  （layernorm/softmax 模板里出现最多的数学指令；形如 `imm=0x002fa0xx`，高位像
  立即数/类型码 —— **很可能是带立即数/标量寄存器的 ALU，标量操作数天然广播**）；
- `op b3=0x30` 的 `b1=0x00`（如 `imm=0x02402804 op=0x3000000b`）与 `b1=0x2c`
  （pair 指令；b3=0x30 是 VSELECT/VPRMT 家族，b1=0x28/0x08 已知是 VSELECT
  f16/f32 —— **很可能 b1=0x00/0x2c 是 PRMT/SELECT 的立即数/掩码变体，可做
  lane0 广播**）；
- `op b3=0x43`（`b1=0x04/0x06`）/ `b3=0x42`（`b1=0x88`）/`b3=0x41`：f32/f16
  一元或带舍入的运算；
- `b3=0x80/0x84/0x8c`：模板内的循环/跳转控制（layernorm 模板有嵌套循环，不能
  只做直线指令解读）；
- MOV 的 slot 变体（op b3=0x02/0x04/0x06/0x08, b1=0x02, imm b3=0x15/0x17/0x31…）。

### 9.5 建议的下一步（按性价比）
1. **逐族探针解码 0x4x 立即数/标量 ALU 与 0x30/0x2c 的 select/permute**：用
   core0+锁、`--batch`、iota/随机输入、给足 NOP 间隔（未知指令延迟可能 >8，
   垃圾结果先怀疑延迟再判定无效），每个族 1~2 个 pack 即可看出语义。
2. 若 0x4x 族是“ALU + immediate/ureg 操作数”：检查它是否接受 **ureg** 作为
   标量操作数（模板开头把 ureg 0xfc..0xff 用 MOV 读入 v0..v6；ureg 可由 ACU/
   `MOV imm→ureg` 写入）——若是，标量广播=把归约值写 ureg 再做 ALU，RMSNorm 的
   最后一步就直接成立。
3. 若 0x30/0x2c 是带掩码/立即数的 PRMT/SELECT：构造“所有 lane 选 lane0”的掩码
   即可广播（VSELECT 本来就是逐 lane 选 a/b）。
4. 在 9.4 的族里找到广播后，RMSNorm 单核 = 归约（dn shuffle + 加法，已知可行）
   + rsqrt（f32 CVT+sqrt/rec 或 f16 近似）+ 广播乘 + weight 乘（同族）→ 单 task。

### 9.6 本轮残留文件（未提交）
- `kernels/own/own_run_core.c`：`own_run` + `BPU_CORE` 环境变量（core 选择）。
- `kernels/own/gen_shuf_sweep.py`、`gen_shuf_delta.py`、`gen_pair_probe.py`：
  上述标定/探针生成器（纯 Python，无 numpy 依赖）。
- 板上 `~/isa_work/build/{sweep_shuf*,sweep_delta,sweep_enc,pair_probe*}` 为探针输出，
  可删。

## 2026-12 session 2: rope, add, prefill buckets, hardware scratch quirk

### rope (`src/own/own_rope.c`, `own_rope.py`, `rope_gen.py`, `tests/test_own_rope.c`)
- Two variants, 3 buckets each (rows=4/8/16 on bin256/512/1024, 1024B/2048B/4096B):
  - default `s600_own_rope_*`: **f16 elementwise ops** `f16(f16(x*cos)+f16(rot*sin))`
    → bit-identical to ATen f16 eager (0/512..2048 mismatches in simulation test).
    buf1 = per 4-row block (1024B): `[cos[0..127] f16 (256B) | sin[0..127] f16 (256B) | 512B pad]`.
  - `s600_own_rope_f32_*`: all f32 math, one f16 rounding (maxulp=0.50 vs f64 ref).
    buf1 = per 4-row block: `[cos_even[64] f32 | cos_odd[64] | sin_even[64] | sin_odd[64]]`.
- rotate_half via high-L1 scratch swap: ST X at W, ST X at W+0x40, gap16, LD at W+0x20
  (= [x2|x1]), XOR sign mask (0x80008000 in low 32 words for f16 / 0x80000000 for f32).
  Half mask: from v1 bit7 (`(v1>>7)&1`) so it is invariant to the call base 0x400*call.
- task_us ~168-190 (steady), 0.17 ms for 16 rows.

### add (`src/own/own_add.c`, `own_add.py`, `tests/test_own_add.c`)
- `s600_own_add_bufsize()=2048`, `s600_own_add_make()`: h = x + residual (f16 add,
  bit_mismatch=0 vs correctly rounded f16 add), shape bin512 = 2 calls,
  buffers: buf0=x (2048B), buf1=residual (2048B), buf2=out h (2048B). ~0.17 ms.
- Fused add+rmsnorm was attempted and ABANDONED: cross-call L1 scratch handoff
  (ST in call k, LD in call k+1 inside one 4-call task) is unreliable in the large
  fused body: the receiver saw word 0..62 of the stored vector correct but word63
  stale; a second handoff failed entirely; moving the scratch region/addresses and
  adding nop padding did not fix it, while the same pattern works in isolated probes
  and a 2-slot handoff (P partial sums at 0x2800/0x2700) DID work. Root cause unknown
  (suspect interaction with the template's per-call state / L1 usage). Do not rely
  on multi-word cross-call L1 scratch in big bodies. Recommended: add kernel → rmsnorm
  kernel (2 tasks, ~0.34 ms total vs ~5 ms residual elementwise).

### rmsnorm D=1024 rows=2 bucket
- `s600_own_rmsnorm_rows_bufsize(1024,2)=4096`, `make_rows(1024,2)`:
  x = [row0|row1] (4096B), w = [w|w] (4096B), out = [y0|y1] (4096B).
  Same body as D=1024 rows=1 with odd-call mask: call1 = row0, call3 = row1,
  even calls copy x through. maxulp=0.50 vs f64 ref. One task for 2 rows.

### Shape limit (prefill rows)
- Available shapes in vpu_tables.SHAPES: bin16..bin1024 (n=16..1024) = 1..4 ACU
  calls × 1024 B = max 4096 B per s600_run. No larger shape exists; the ACU text
  (scheduler) is fixed per captured bucket (bin512 vs bin1024 text differ only in a
  count word at text offset 320: 3 vs 7). So max rows per task: D=128 → 16 rows,
  D=1024 → 2 rows. Larger rows buckets would require new ACU scheduler text.

### Fused q_norm/k_norm + rope (`src/own/own_qknorm.c`, `own_qknorm.py`, `tests/test_own_qknorm.c`)
- `s600_own_qknorm_bufsize(rows)` = rows*256 B; `s600_own_qknorm_make_rows(rows,&k,img)`,
  rows in {4,8,16} (4 rows per ACU call, 1/2/4 calls).
  buf0 = x (f16 rows×128); buf1 = per 4-row 1024B block: [w(128 f16,256B) |
  cos(128 f16,256B) | sin(128 f16,256B) | 256B pad]; buf2 = out (f16 rows×128).
- Numerics: f32 rmsnorm (eps=1e-6, one f16 rounding = s600_own_rmsnorm_*) followed by
  f16-op rope (= s600_own_rope_* default).  Board: rows=4/8 maxulp=0.00, rows=16 one
  near-zero element maxerr=3.8e-5 (inherent 1-ulp f16 rounding of the norm step);
  task_us ~170-180 (steady). Saves one task per norm+rope call (decode: 4.8-9.5ms/step;
  prefill: q 16 rows/token -> 1 task/token instead of 2).
- No cross-call scratch; rotate via within-call scratch swap at 0x3C00; sign mask
  0x80008000 in low 32 words from v1 bit7 (call-invariant).

### bin2048 / 8-call shape experiment (negative result)
- Idea: bin512 vs bin1024 ACU scheduler text differs only at image text offset 320
  (`0x00000300` -> `0x00000700`) and 328 (`0x00000003` -> `0x00000007`), i.e. a count
  field = (#512 B chunks - 1): 3 for 2048 B (4 chunks), 7 for 4096 B (8 chunks).
  Patched bin1024's text to 0xF00 / 0xF, n=2048, buf_size=8192, same rodata (0x8000).
- Result: **the kernel hangs** (own_run_core times out, no output) — 8 ACU calls are
  not supported by merely bumping that count (the ACU text is a fixed scheduler /
  ring program with other per-call state; no synthesis tool exists in the repo).
- Consequence (final): max 4 ACU calls × 1024 B = 4096 B per s600_run. Max rows/task:
  D=128 rmsnorm/rope/qknorm → 16 rows; D=1024 rmsnorm → 2 rows. Do not retry the
  count-patch approach unless the ACU ISA is understood properly.
