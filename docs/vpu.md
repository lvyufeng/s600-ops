# VPU 向量运算内核

`s600-ops` 的 VPU 内核把静态模板（image + blob + 补丁表）下发给板端 `libbpu`
执行，**构建期与运行期都不依赖 hbdk / hbm / hbrt4**。旧 6 个 family 的
image/blob 由 `kernels/vpu/gen_vpu_self.py` 从**逆向表** `vpu_tables.py`
自研生成；新增的 elementwise 复合 op 是固定的多 call 程序，由
`kernels/vpu/build_progs.py` 从板端 capture 规范化、压缩存入
`kernels/vpu/vpu_progs.py`，再由 `gen_vpu_self.py --emit-c` 发射到
`src/vpu/vpu_data.c`（`vpu_kernels_gen.h`、`include/s600vpu_kernels.inc`）。
构建/运行均不读取 capture/hbdk 文件。逆向布局、对齐坑与补丁表格式见
[vpu_image_layout.md](vpu_image_layout.md)。

## 1. 支持的 kernel 与形状桶

所有类别都实现了「自研 image + 自研 blob + 自研补丁表」：

| 类别 | 运算 | 形状桶（按元素数） | 每缓冲字节 | 默认静态 kernel 形状 |
|---|---|---|---|---|
| f32 binary (672B) | add max min mul sub | 8 16 32 64 128 256 512 1024 f32 | 256…4096（≥256） | 1024 f32, 3×4096B |
| f32 unary 560B | exp sin cos sqrt rec exp2 sinpi cospi | 8 16 32 64 128 256 512 1024 f32 | 256…4096 | 1024 f32, 2×4096B |
| f32 unary 528B | id relu min0 zero neg | 8 16 32 64 128 256 512 1024 f32 | 256…4096 | 1024 f32, 2×4096B |
| f32 736B | a (bin) u(b)，含 div=mul+rec | 8 16 32 64 128 256 512 1024 f32 | 256…4096 | 1024 f32, 3×4096B |
| f16x2 binary (672B) | add max min mul sub | 16 32 64 128 256 512 1024 2048 **f16** | 256…4096 | 2048 f16, 3×4096B |
| f16x2 unary 560B | exp sin cos exp2 sinpi cospi sqrt rec | 8 16 32 64 128 256 512 1024 **f16** | 256…2048 | 64 f16, 2×256B |
| elementwise f32（打包程序） | log sigmoid rsqrt abs tanh pow mod swish/silu leaky_relu elu gelu softplus erf sinh cosh sign reciprocal ceil floor round tan | 8 16 32 64 128 256 512 1024 f32 | 256…4096 | 1024 f32；单输入 2 缓冲，pow/mod 3 缓冲（+内部 workspace） |

形状规则：

- **任意 N 按桶向上取整**：`n` 个元素会选同类中 `>= n` 的最小桶（例如
  n=10 → 16，n=96 → 128，n=500 → 512）；输出前 `n` 个元素有效，桶内其余
  元素是 padding。`s600_vpu_bucket_n(kind, n)` 返回选中桶的元素数，
  `s600_vpu_buffer_size(kind, n)` 返回缓冲字节数（小形状最小 256B）。
- **上限**：f32 类 N ≤ 1024，f16 binary N ≤ 2048（= 1024 个 f32 槽），
  f16 unary N ≤ 1024；超过返回 -1/0。这是由逆向出的 ACU 调度 shape 类
  决定的（见 §6）。
- **chunk → 槽位（`ops[4]`）映射**（板上实测）：f32 binary/unary/736 在
  N=8/32/64 时是单 chunk（op0）；**N=16 是 2 个 8 元素 chunk（op0、op1）**；
  N≥128 时按 64 元素 chunk 轮转 `chunk_index % 4`（N=128 → op0/op1；
  N=256 → op0..op3；N=512/1024 回绕）。f16 unary 按 32-bit 字数同理：
  N=16（8 字）单 chunk，N=32（16 字）2×8 字，N=64（32 字）单 chunk，
  N=128（64 字）单 chunk，N≥256 按 64 字（=128 个 f16）轮转。
- **f16 binary 与 f32 binary 共用 shape 类**（同一 ACU 程序/命令/rodata，
  模板 imm 置 f16x2 位），所以 f16 binary 的桶是 2N 个 f16。
- f16 unary 是独立的 shape 类（ACU 文本/cmd 与 f32 unary 不同），有自己的
  8 个桶。
- `S600_VPU_IMAGE_LEN = 0x28000`（160KB）：旧 family 仍用紧凑布局
  （text@0x1000、cmd@0x3000、template@0x3100、rodata@0x4000，共 0xC000）；
  elementwise 复合 op 用打包布局（text@0x1000，随后 0x100 对齐的
  rodata/去重模板/去重命令，最长约 0x25000）；与 capture 的 0xb0000 无关。
- **elementwise op 的小桶**：hbdk 把 8/16/32 元素也编译成 64 元素向量
  （buffer 256B），但三个小桶程序不同，故仍保留 8/16/32/64 四个桶；
  buffer 大小 8..64→256B、128→512B、256→1024B、512→2048B、1024→4096B。

## 2. 用法

### 2.1 静态 kernel（默认形状）

```c
#include "s600ops.h"
#include "s600vpu.h"

s600_ctx *ctx = s600_open();
float a[1024], b[1024], c[1024];
const void *in[2] = { a, b };
double us;

s600_run(ctx, &s600_kernel_vpu_mul, in, 2, c, sizeof(c), &us);
s600_bench(ctx, &s600_kernel_vpu_exp, in, 1, c, sizeof(c), 200, &us);
s600_close(ctx);
```

输入按 buffer idx 升序传入；`nbuf=3` 时 2 个输入（buf0、buf1）+ 输出（buf2），
`nbuf=2` 时 1 个输入 + 输出。`s600_run_ext()` 可用已分配的 BPU buffer。
完整示例：`tests/test_vpu_f32.c`、`tests/test_vpu_f16.c`。

### 2.2 按 N 构造（多形状）

```c
uint8_t *img = malloc(S600_VPU_IMAGE_LEN);
s600_kernel_t k;
const char *ops[4] = { "add", "mul", "add", "mul" };
int n = 100;                      /* -> bucket 128 */
size_t bs = s600_vpu_buffer_size("binary", n);   /* 512 B */
float *a = calloc(1, bs), *b = calloc(1, bs), *c = calloc(1, bs);

s600_vpu_binary_make_n(ops, n, &k, img);   /* 只保证前 n 个元素 */
s600_run(ctx, &k, in, 2, c, bs, &us);
s600_reset(ctx);                           /* 若下次复用同一 img 缓冲 */
free(a); free(b); free(c); free(img);
```

**缓冲大小**：调用方提供的每个输入/输出缓冲必须至少有
`s600_vpu_buffer_size(kind, n)` 字节（小形状会向上取整到 256B）。kernel 的
`bufs[i].size` 即该桶大小，`s600_run` 会按它拷贝/校验。

### 2.3 elementwise op（log/sigmoid/... 等）

每个 op 暴露静态 kernel（默认 1024 f32）和按 N 构造的 builder：

```c
/* 静态 kernel：log 1x1024 f32，2 个缓冲（in/out） */
const void *in1[1] = { a };
s600_run(ctx, &s600_kernel_vpu_log, in1, 1, out, sizeof(out), &us);

/* 按 N 构造（N=100 -> bucket 128，buffer 512B） */
uint8_t *img = malloc(S600_VPU_IMAGE_LEN);
s600_kernel_t k;
s600_vpu_sigmoid_make_n(100, &k, img);
s600_run(ctx, &k, in1, 1, out, s600_vpu_buffer_size("sigmoid", 100), &us);

/* binary op：pow / mod，inputs 顺序为 (a, b)（mod 为 floor-mod，与除数同号） */
const void *in2[2] = { a, b };
s600_vpu_pow_make_n(128, &k, img);
s600_run(ctx, &k, in2, 2, out, s600_vpu_buffer_size("pow", 128), &us);
s600_reset(ctx);

/* 通用入口 / 别名 / leaky_relu 斜率 */
s600_vpu_op_make_n("gelu", 64, &k, img);
s600_vpu_op_make_n("silu", 64, &k, img);          /* silu == swish */
s600_vpu_leaky_relu_make_n_slope(0.2f, 100, &k, img);
```

- 单输入 op 的 buffer 表是 `[in, out]`（部分复合程序内部还有 usage=4 的
  workspace，`s600_run` 自动分配，调用方无需关心）；`pow/mod` 是
  `[lhs, rhs, out]`（`pow` 的 workspace 位于 idx 1，输入按 idx 升序仍是
  `inputs[0]=a, inputs[1]=b`）。
- 可用 API：`s600_vpu_<op>_make[_n]([n,] out, img)`（21 个 op，含
  `silu`）、`s600_vpu_op_make[_n](op, [n,] out, img)`、
  `s600_vpu_leaky_relu_make_n_slope(slope, n, out, img)`；静态 kernel 为
  `s600_kernel_vpu_<op>`（含 `s600_kernel_vpu_silu`）。
- `s600_vpu_bucket_n("log", 100)` → 128；`s600_vpu_buffer_size("log", 100)`
  → 512。`s600_vpu_kernel_make_n()` 也接受 elementwise op 名（`ops/unys`
  被忽略），`s600_vpu_kernel_make()` 对 op 名默认 1024。

**缓存注意**：`s600_run` 以 `(blob, image, bufs, patches)` 指针为 key 缓存
task。生成器为每个 family 生成了独立的 patches 表，因此切换 family 会失效
缓存；但在**同一 family 内修改同一 `img` 缓冲**（换 op 或换形状后重写）
必须调用 `s600_reset(ctx)`（与 `s600ops.h` 的契约一致）。

可用构造函数（`include/s600vpu.h`）——`*_make` 用默认形状，`*_make_n` 带 n：

| 函数 | 说明 |
|---|---|
| `s600_vpu_binary_make[_n](ops, [n,] out, img)` | f32 binary |
| `s600_vpu_unary560_make[_n](ops, [n,] out, img)` | f32 unary 560 |
| `s600_vpu_unary528_make[_n](ops, [n,] out, img)` | f32 unary 528 |
| `s600_vpu_736_make[_n](bins, unys, [n,] out, img)` | f32 736：`a (bin) u(b)`；div = `bins=mul, unys=rec` |
| `s600_vpu_f16_binary_make[_n](ops, [n,] out, img)` | f16 binary（n 为 f16 元素数） |
| `s600_vpu_f16_unary_make[_n](ops, [n,] out, img)` | f16 unary（n 为 f16 元素数） |
| `s600_vpu_kernel_make[_n](kind, [n,] ops, unys, out, img)` | 通用入口；kind 见上表或 elementwise op 名 |
| `s600_vpu_op_make[_n](op, [n,] out, img)` | elementwise op 通用入口 |
| `s600_vpu_<op>_make[_n]([n,] out, img)` | 21 个 elementwise op（静态 kernel 同名 `s600_kernel_vpu_<op>`） |
| `s600_vpu_leaky_relu_make_n_slope(slope, n, out, img)` | leaky_relu 运行时负斜率（默认 0.01） |
| `s600_vpu_bucket_n(kind, n)` | 选中的桶元素数（按 kind 自身单位）或 -1 |
| `s600_vpu_buffer_size(kind, n)` | 选中桶的每缓冲字节数或 0 |

`ops[4]` 对应 4 个 VPU 槽位（chunk 轮转，见 §1），`NULL` 保留默认槽位 op。

## 3. 数值与性能（板上实测）

板卡：S600（BPU 2.2.15）。`s600_bench` 的 `hb_bpu_core_process` 均值；首次
调用约 470-480µs（含首包/设备初始化）。

### 3.1 默认形状精度（`tests/test_vpu_f32`、`tests/test_vpu_f16`）

| kernel | 精度（对 fp32/fp16 参考） |
|---|---|
| f32 add/sub/mul/max/min | 逐位精确（max_abs = 0） |
| f32 id/relu/min0/zero/neg | 逐位精确 |
| f32 exp | max_abs 1.1e-5，max_rel 2.4e-7 |
| f32 sin / cos | max_abs ≤ 4.5e-7 |
| f32 sqrt / rec / exp2 | max_abs ≤ 9.5e-7 |
| f32 sinpi / cospi | max_abs ≤ 3.8e-7 |
| f32 div / 736 mix（如 a+exp2(b)） | max_abs ≤ 9.5e-7（a+exp2(b) 248/256 精确） |
| f16 add/sub/mul/max/min | 逐位精确（2048/2048） |
| f16 unary560 | f16 精度：max_abs ≤ 3.9e-3 |

### 3.1.1 elementwise op 精度（`tests/test_vpu_ops`，21 op × 8 桶 = 168/168 PASS）

板上实测（`max_abs`/`max_rel` 对上面参考；`pow` 的 max_abs 大是因为值到
~1e4，相对误差 2.2e-4；容差 `1e-3 + 2e-3*|ref|`）：

| op | max_abs | max_rel | 耗时 µs（1024 桶，单次） |
|---|---:|---:|---:|
| log | 8.58e-5 | 2.25e-4 | 250 |
| sigmoid | 9.76e-8 | 2.73e-7 | 174 |
| rsqrt | 8.14e-8 | 1.22e-7 | 173 |
| abs / mod / sign / floor / round | 0 | 0 | 175–200 |
| tanh | 1.96e-7 | 1.02e-5 | 185 |
| pow | 1.54 | 2.21e-4 | 255 |
| swish / silu | 4.55e-7 | 3.05e-7 | 173 |
| leaky_relu | 2.68e-9 | 7.93e-8 | 174 |
| elu | 5.70e-8 | 2.63e-6 | 186 |
| gelu (erf) | 4.24e-7 | 7.09e-4 | 272 |
| softplus | 1.78e-4 | 1.17e-3 | 277 |
| erf | 4.03e-7 | 2.16e-5 | 272 |
| sinh | 6.04e-6 | 2.54e-6 | 178 |
| cosh | 5.95e-6 | 2.51e-7 | 180 |
| sign | 0 | 0 | 202 |
| reciprocal | 2.54e-6 | 8.06e-8 | 176 |
| ceil / floor / round | 0 | 0 | 175–195 |
| tan | 1.54e-2 | 7.09e-5 | 175 |

（`test_vpu_ops` 逐桶检查 8..1024 共 168 个 op/桶组合；上表是 1024 桶代表
值。`tan` 的 max_abs 出现在接近 ±π/2 的大值处，相对误差 7e-5；容差按
相对+绝对判断 `1e-3 + 2e-3*|ref|`。）`leaky_relu` slope=0.2、`silu` 别名
（n=100）与通用入口 `log`（n=65→128）也通过；旧的 `test_vpu_f32`、
`test_vpu_f16`、`test_vpu_shapes` 回归全部 PASS。

### 3.2 全形状桶（`tests/test_vpu_shapes`，PASS，failures=0）

覆盖所有 6 个 family × 8 个桶：binary（add/mul/混合槽位，逐位对 CPU 参考）、
560（8 个 op，对默认 kernel）、528（5 个 op，逐位对 CPU）、736（div + add:exp2，
对默认 kernel）、f16 binary（add/mul，对默认 kernel 逐位）、f16 unary
（exp；≤64 前缀对默认 f16 kernel 逐位，全部元素对 f32 exp 在 f16 容差内，
max_abs 2.34e-3）。另有非桶请求 n=10/65/1000 的正确性检查。

每桶耗时（`s600_bench` 20 次均值，µs/iter；小形状不会更快，固定调度开销主导）：

| 桶 n | bin_mul | un_exp | div | f16_bin_mul | f16_un_exp |
|---:|---:|---:|---:|---:|---:|
| 8 | 159.2 | 157.1 | 158.4 | 159.7 | 157.1 |
| 16 | 158.1 | 157.0 | 159.2 | 159.9 | 157.2 |
| 32 | 160.2 | 158.4 | 171.2 | 159.2 | 156.7 |
| 64 | 160.0 | 156.9 | 159.0 | 159.0 | 157.3 |
| 128 | 159.6 | 155.9 | 157.7 | 158.6 | 156.2 |
| 256 | 172.1 | 156.0 | 158.5 | 158.7 | 157.3 |
| 512 | 158.7 | 156.2 | 158.1 | 159.7 | 157.9 |
| 1024 | 159.4 | 157.5 | 162.4 | 171.6 | 155.8 |

## 4. 测试与 oracle

```sh
# 板端（仓库根目录）
make bin/tests/test_vpu_f32 bin/tests/test_vpu_f16 bin/tests/test_vpu_shapes \
     bin/tests/test_vpu_ops
./bin/tests/test_vpu_f32
./bin/tests/test_vpu_f16
./bin/tests/test_vpu_shapes
./bin/tests/test_vpu_ops

# 本地（可选）：与 research capture 逐字节比对
python3 kernels/vpu/oracle_check.py --extra-shapes <board shapes JSON 目录>
```

- `tests/gen_vpu_ref.py` 生成 `tests/vpu_ref_data.inc`（纯 Python 参考值）。
- `kernels/vpu/oracle_check.py` 是**唯一**读取 capture 的脚本：对 research
  repo 的 7 个基准 capture 以及可选的额外 shape JSON，逐字节核对我们的
  ACU text、VPU cmd、VPU template、ACU rodata。当前结果：**26 组全部
  diff=0（PASS）**。
- `kernels/vpu/vpu_tables.py` 里的 `SHAPES`/`TPL_*` 是开发期从 capture 逆向
  出的指令/布局表（已提交为数据）；`vpu_progs.py` 是 elementwise op 的
  打包数据（由 `build_progs.py` 从板端 capture 生成，已提交）；库和生成器
  不读取任何 capture/hbdk 文件。

## 5. 生成器与数据流

```sh
python3 kernels/vpu/gen_vpu_self.py --kind binary --op mul --out /tmp/vpu_self
python3 kernels/vpu/gen_vpu_self.py --kind unary560 --op exp --n 64 --out /tmp/vpu_e64
python3 kernels/vpu/gen_vpu_self.py --kind 736 --n 128 --out /tmp/vpu_div128
python3 kernels/vpu/gen_vpu_self.py --kind f16.binary --op add --n 2048 --out /tmp/vpu_f16a
python3 kernels/vpu/gen_vpu_self.py --kind log --n 100 --out /tmp/vpu_log100
python3 kernels/vpu/gen_vpu_self.py --list
python3 kernels/vpu/gen_vpu_self.py --emit-c     # 重新生成 src/vpu 数据
# 仅开发期：从板端 capture 重新打包 elementwise op 表
python3 kernels/vpu/build_progs.py --caps <capture dir>
```

- 旧 family 输出 `image.bin`(0xC000)、`blob.bin`、`spec.txt`、
  `vpu_template.bin`、`vpu_cmd.bin`；elementwise op 输出填充到
  `0x28000` 的 `image.bin`、`blob.bin`、`spec.txt`，都可直接喂 `mk_run`
  或 `s600ops` runtime。
- `src/vpu/vpu_kernels.c` 在运行期/加载期用 `vpu_data.c` 的分量表拼出
  image（text 重定位 cmd 地址、cmd 重定位 PC、模板按槽位打 op、rodata 填充），
  blob 与补丁表由生成器直接产出。
- 旧的 capture 派生文件（`kernels/vpu/gen_vpu.py`、`*.lz4`、`blob_*.bin`、
  `spec_*.txt`、`src/vpu/vpu_lz4.c`、`src/vpu/vpu_offsets.h`）已删除；库不再
  内嵌任何 hbdk 原始 image/blob。

## 6. 逆向依据与限制

- **ACU 调度程序按 shape 类作为逆向指令字表**：ACU text/cmd/rodata 只依赖
  于 shape 类（缓冲数 + 字数），与 op 无关（例如同 shape 的 mul/div 或
  exp/neg capture 的 ACU text/rodata/cmd 逐字节相同）。开发期用板上
  hbdk4 编译了 add/exp/f16-exp 的 N=8..1024 形状，把各 shape 类的 ACU
  text/cmd 收录进 `vpu_tables.SHAPES`（24 个桶 × 3 类），生成器只读这些表。
  **这是当前 N 上限的来源**：没有 N>1024 的 ACU shape 类表，因此不支持。
- **VPU 指令流 / cmd / rodata 自研发射**：672 模板由 84 条指令表 `TPL_672`
  逐条生成；560/528/736/f16-560 模板为 base 表 + 每槽位 selector word
  打补丁（偏移与 op 编码表见 `vpu_tables.py`）；cmd 由 shape 的 32 对寄存器
  表重定位 PC；rodata 按「填充字 + 尾部 4 字零组」规则生成（复现 capture
  的 ro 内容，包括小形状的零组）。
- **blob**：section A 用自写 flatbuffer writer；section B 固件对布局敏感，
  用逆向出的固定 wire 布局表 `DETAIL_B`/`DETAIL_B_GPR`；footer 总长 8 字节
  对齐、`TableInfo2.f4` 为 TaskDetail 内容长度（详见 image_layout 文档）。
- **elementwise 复合 op**：来自板端 hbdk 预编译 oplib 的固定程序（per op
  per bucket），打包规则见 [vpu_image_layout.md §8](vpu_image_layout.md)：
  多 call 指令按 opword+imm 重定位 cmd、按长度头拷贝 cmd、按 epilogue 扫描
  模板大小、binary 输入顺序归一化；镜像按 op 拼成一条 LZ4 流，static 默认
  镜像由 constructor 解压到 BSS，`_make_n` 解压后拷贝所选桶。`leaky_relu`
  斜率通过命令常数槽支持运行时修改；`gelu` 固定 erf 形式、`softplus`
  固定 beta=1/threshold=20、`elu` alpha 固定 1.0、`mod` 为 floor-mod。
- 未解/限制项：
  1. N > 1024（f16 binary > 2048）无 ACU shape 类，不可用；
  2. 更深 chunk 行为（如 N=16 的 2×8 拆分）是板上实测规律，未从 ACU 指令
     语义完全推导；分槽混编在 N=16 时按 8 元素分块；
  3. 528/736 的小桶形状沿用同一 shape 类（与 560/672 相同的 ACU 形态），
     已通过全桶测试，但未单独为 528/736 抓 N=8..512 的独立 capture；
  4. f16 unary 是独立 shape 类，其 ACU 文本与同字数的 f32 unary 不同；目前
     只收入了 N=8..1024 的 f16 桶；
  5. elementwise op 不能按槽位混编（每个 op/桶固定程序），没有 f16 版本；
     21 个 op 的 8 桶均已收入，新增 op 需补抓 8 桶并重跑 `build_progs.py`。

## 7. 文件清单

- `include/s600vpu.h`、`include/s600vpu_kernels.inc`：对外 API 与静态
  kernel 声明。
- `src/vpu/vpu_kernels.c`：运行期/加载期拼 image、op 打补丁、形状选择。
- `src/vpu/vpu_internal.h`：内部布局与 shape 描述符。
- `src/vpu/vpu_data.c`、`src/vpu/vpu_kernels_gen.h`：`gen_vpu_self.py
  --emit-c` 生成的数据/表（text/cmd/blob/base 模板/op 表/静态 kernel）。
- `kernels/vpu/gen_vpu_self.py`：自研生成器（CLI + `--emit-c`）。
- `kernels/vpu/vpu_tables.py`：逆向表（模板、selector、shape 表）。
- `kernels/vpu/vpu_progs.py`、`build_progs.py`：elementwise op 打包数据与
  开发期生成脚本。
- `src/vpu/vpu_lz4.c`：20 行 LZ4 block 解码器（解压程序镜像流）。
- `kernels/vpu/oracle_check.py`：capture oracle 逐字节核对（仅测试用）。
- `tests/test_vpu_f32.c`、`tests/test_vpu_f16.c`、`tests/test_vpu_shapes.c`、
  `tests/test_vpu_ops.c`、`tests/gen_vpu_ref.py`、`tests/vpu_ref_data.inc`。
