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

| 类别 | 运算 | 小桶（旧 compact 布局） | 大桶（打包程序，n > 小桶上限） | 每缓冲字节 | 默认静态 kernel |
|---|---|---|---|---|---|
| f32 binary (672B) | add max min mul sub（bmm 另扩 mul 65536/131072） | 8 16 32 64 128 256 512 1024 f32 | 2048 3072 4096 6144 8192 12288 16384 24576 32768 49152 f32；binary.mul 另有 65536 131072 f32 | 小桶 256…4096；大桶 n×4 | 1024 f32, 3×4096B |
| f32 unary 560B | exp sin cos sqrt rec（大桶）；exp2 sinpi cospi（仅小桶） | 8 16 32 64 128 256 512 1024 f32 | 2048 3072 4096 6144 8192 12288 16384 24576 32768 49152 f32 | 小桶 256…4096；大桶 n×4 | 1024 f32, 2×4096B |
| f32 unary 528B | neg（大桶）；id relu min0 zero（仅小桶） | 8 16 32 64 128 256 512 1024 f32 | 2048 … 49152 f32（仅 neg） | 小桶 256…4096；大桶 n×4 | 1024 f32, 2×4096B |
| f32 736B | a (bin) u(b)；div=mul+rec（大桶仅 div） | 8 16 32 64 128 256 512 1024 f32 | 2048 … 49152 f32（仅 mul+rec） | 小桶 256…4096；大桶 n×4 | 1024 f32, 3×4096B |
| f16x2 binary (672B) | add max min mul sub | 16 32 64 128 256 512 1024 2048 **f16** | 3072 8192 16384 32768 49152 **f16** | n×2 | 2048 f16, 3×4096B |
| f16x2 unary 560B | exp sin cos sqrt rec（大桶）；exp2 sinpi cospi（仅小桶） | 8 16 32 64 128 256 512 1024 **f16** | 2048 16384 49152 **f16** | n×2 | 64 f16, 2×256B |
| f16 silu（融合 VPU 程序） | silu(x)=x/(1+exp(-x)) | — | 16 32 64 128 256 512 1024 2048 3072 4096 6144 8192 12288 16384 24576 32768 49152 **f16** | n×2 | 1024 f16, 2×2048B |
| elementwise f32（打包程序） | log sigmoid rsqrt abs tanh pow mod swish/silu leaky_relu elu gelu softplus erf sinh cosh sign reciprocal ceil floor round tan | 8 16 32 64 128 256 512 1024 f32（全部 21 op） | 仅 rsqrt pow swish：2048 3072 4096 6144 8192 12288 16384 24576 32768 49152（10 桶）；其余 18 op 仅小桶 | 小桶 256…4096；大桶 n×4 | 1024 f32；单输入 2 缓冲，pow/mod 3 缓冲（+内部 workspace） |

形状规则：

- **任意 N 按桶向上取整**：`n` 个元素会选同类中 `>= n` 的最小桶（例如
  n=10 → 16，n=96 → 128，n=500 → 512，n=5000 → 6144，n=20000 → 24576）；
  输出前 `n` 个元素有效，桶内其余元素是 padding。
  `s600_vpu_bucket_n(kind, n)` 返回选中桶的元素数，
  `s600_vpu_buffer_size(kind, n)` 返回缓冲字节数（小形状最小 256B，
  大桶为 n×4 或 n×2）。
- **两段式实现**：
  - **小桶（旧上限以内）**：f32 binary/736/unary560/unary528 ≤1024、f16
    binary ≤2048、f16 unary ≤1024 继续使用 `vpu_tables.SHAPES` 的逆向
    ACU shape 类 + 自研紧凑布局（`text@0x1000`、`cmd@0x3000`、
    `template@0x3100`、`rodata@0x4000`，总长 `0xC000`），支持 `ops[4]`
    按槽位混编，旧 API/旧桶行为不变。
  - **大桶（Qwen3 尺寸）**：N 超过小桶上限后，改用打包的多 call 程序
    （`vpu_progs.py` / `vpu_data.c` 中的 LZ4 镜像流 + blob/patch/buf 表，
    布局见 [vpu_image_layout.md](vpu_image_layout.md) §9）。大 N 的 ACU
    text/cmd 与旧 shape 类不同（例如 16384 是 2 个 call、49152 是 10 个
    call），模板尺寸也会变（528/560/592/672/736 以及 1440…2464 字节），
    因此按 `(family, op, bucket)` 固化完整程序，而不是扩 `SHAPES`。
- **大桶的 ops[4] 限制**：打包程序是固定 op 的程序，大桶（n 超过旧小桶
  上限）要求 4 个槽位请求同一个 op（`ops[4]` 填 `NULL` 时用该 family 的
  默认 op：binary=`mul`、unary560=`exp`、unary528=`neg`、736=`mul/rec`、
  f16.binary=`mul`、f16.unary560=`exp`）。大桶下混编槽位会返回 -1；
  n 落在小桶范围内时混编仍按旧行为工作。736 的大桶只支持
  `bins=mul, unys=rec`（即 `div`）。
- **大桶的稀疏覆盖**：只扩展 Qwen3 真正用到的 op 族：
  - f32：binary 的 add/sub/mul/max/min、736 的 div、unary560 的
    exp/sin/cos/sqrt/rec、unary528 的 neg（以上各 10 个新桶）；新 21 op 里
    只扩展 Qwen3 用到的 rsqrt/pow/swish（各 10 个新桶）；其余 18 个
    elementwise op 仅保留小桶 8..1024；
  - f16：binary 的 add/sub/mul/max/min @ {3072,8192,16384,32768,49152}
    （`neg`/`relu` 仍由 `f16.binary` 的 sub/max 组合得到，见 §2）；
    unary560 的 exp/sin/cos/sqrt/rec @ {2048,16384,49152}；融合的
    `f16.silu`（`silu`/`swish`）@ 16…49152 共 17 桶。
  - 未扩展的组合（如 f32 `relu`/`id`/`min0`/`zero`、`exp2`/`sinpi`/
    `cospi`、非 `div` 的 736 组合、f16 `exp2`/`sinpi`/`cospi`、f16 binary
    的 4096/6144/12288/24576、f16 unary 的其余大桶、f32 swish 以外的
    18 个 elementwise op 大桶）返回 -1/0；小桶仍可用。
- **上限**：大桶最大到 N=49152（f32 为 49152 元素 = 196608B/缓冲；f16
  为 49152 元素 = 98304B/缓冲）。N>49152 或 N 落在未收录桶时返回 -1/0。
- **chunk → 槽位（`ops[4]`）映射**（旧小桶，板上实测）：f32 binary/unary/736 在
  N=8/32/64 时是单 chunk（op0）；**N=16 是 2 个 8 元素 chunk（op0、op1）**；
  N≥128 时按 64 元素 chunk 轮转 `chunk_index % 4`（N=128 → op0/op1；
  N=256 → op0..op3；N=512/1024 回绕）。f16 unary 按 32-bit 字数同理：
  N=16（8 字）单 chunk，N=32（16 字）2×8 字，N=64（32 字）单 chunk，
  N=128（64 字）单 chunk，N≥256 按 64 字（=128 个 f16）轮转。大桶是
  独立的多 call 程序，不适用该槽位轮转。
- **f16 binary 与 f32 binary 共用小桶 shape 类**（同一 ACU 程序/命令/rodata，
  模板 imm 置 f16x2 位），所以小桶 f16 binary 的桶是 2N 个 f16；大桶则
  按 hbdk 对 f16 的实际编译结果（3072 起，部分为 ACU-only 程序）单独打包。
- **f16 unary 小桶**是独立的 shape 类（ACU 文本/cmd 与 f32 unary 不同），
  有自己的 8 个桶；大桶同样是独立的打包程序（与 f32 unary 大桶不同的
  text/cmd/rodata）。
- **`f16.silu`**：hbdk 对 f16 的 `hbir.swish` / `sigmoid*mul` 会回退 CPU
  （hbm 里带 `cpu_segment`，板端不可用）；用 `silu(x) = x / (1 + exp(-x))`
  的图（1 个 f32 常量 cast 成 f16）可以让 hbdk 走 VPU（3 个 VPU call，
  模板 528/560/736，单输入/单输出 2 缓冲，内部常量/中间表在 image 的
  rodata 段），再打包成 `f16.silu` 程序。它支持 16…49152 共 17 个桶，
  默认静态 kernel 为 1024 f16。可通过
  `s600_vpu_f16_silu_make[_n]`、`s600_vpu_op_make_n("f16.silu", ...)`、
  `s600_vpu_kernel_make_n("f16.silu"/"f16.swish", ...)`，或
  `s600_vpu_kernel_make_n("f16.unary560", ops={"silu",...})` 调用（后一种
  对任意 n 都直接走融合程序，无需改 dispatcher 的 f16 unary 调用路径）。
- `S600_VPU_IMAGE_LEN = 0x28000`（160KB）：旧 family 仍用紧凑布局
  （`0xC000`）；所有打包程序（大桶/f16 silu/21 个 elementwise）用打包
  布局（text@0x1000，随后 0x100 对齐的 rodata/去重模板/去重命令，实际
  每桶 `img_len` 记录在表里，运行期按 `img_len` 分配/拷贝，最长见 §3/§7）。
  与 capture 的 0xb0000 无关。
- **elementwise op 的小桶**：hbdk 把 8/16/32 元素也编译成 64 元素向量
  （buffer 256B），但三个小桶程序不同，故仍保留 8/16/32/64 四个桶；
  buffer 大小 8..64→256B、128→512B、256→1024B、512→2048B、1024→4096B。
- **行归约 / 融合 softmax / 大桶 mul 程序**：在 375 个旧程序之外，
  当前表还有 61 个 `red.{sum,mean,max}.<rows>x<cols>`（f32 行归约）、
  5 个 `sm.<R>x64`（融合行 softmax，R∈{1,8,16,128,256}）和
  `binary.mul` 的 65536/131072 两个大桶，共 **443 程序 / 110 op 名**；
  `s600_vpu_reduce_f32` / `s600_vpu_row_softmax_f32` / `s600_vpu_bmm_f32`
  在其上组合，见 §2.4、§3.4 和 [vpu_image_layout.md §10](vpu_image_layout.md)。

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

/* 大 N（Qwen3 形状）：同一套 API，n 超过小桶上限后自动走打包程序 */
const void *in2big[2] = { a_big, b_big };
s600_vpu_op_make_n("rsqrt", 16384, &k, img);      /* 16384 桶 */
s600_vpu_pow_make_n(49152, &k, img);              /* 49152 桶 */
s600_vpu_binary_make_n(ops_mul, 32768, &k, img);  /* f32 binary 大桶要求 uniform */
s600_reset(ctx);

/* f16 silu：Qwen3 MLP 激活，n 为 f16 元素数 */
s600_vpu_f16_silu_make_n(3072, &k, img);          /* (1,1,3072) */
s600_vpu_f16_silu_make_n(16384, &k, img);         /* 16384 桶 */
/* 也可以走通用入口 / 老 f16 unary 路径（dispatcher 不用改调用方式） */
s600_vpu_kernel_make_n("f16.unary560",
                       (const char *[4]){ "silu", "silu", "silu", "silu" },
                       NULL, 49152, &k, img);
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
| `s600_vpu_f16_unary_make[_n](ops, [n,] out, img)` | f16 unary（n 为 f16 元素数）；`ops` 为 `silu`/`swish` 时走融合 `f16.silu` 程序 |
| `s600_vpu_f16_silu_make[_n]([n,] out, img)` | f16 silu（n 为 f16 元素数；advertised 支持 16…49152 的 17 个桶） |
| `s600_vpu_kernel_make[_n](kind, [n,] ops, unys, out, img)` | 通用入口；kind 见上表或 elementwise op 名 |
| `s600_vpu_op_make[_n](op, [n,] out, img)` | elementwise op 通用入口 |
| `s600_vpu_<op>_make[_n]([n,] out, img)` | 21 个 elementwise op（静态 kernel 同名 `s600_kernel_vpu_<op>`） |
| `s600_vpu_leaky_relu_make_n_slope(slope, n, out, img)` | leaky_relu 运行时负斜率（默认 0.01） |
| `s600_vpu_bucket_n(kind, n)` | 选中的桶元素数（按 kind 自身单位）或 -1 |
| `s600_vpu_buffer_size(kind, n)` | 选中桶的每缓冲字节数或 0 |

`ops[4]` 对应 4 个 VPU 槽位（chunk 轮转，见 §1），`NULL` 保留默认槽位 op。
小桶（旧上限内）允许混编；大桶是固定 op 的打包程序，要求 4 个槽位一致，
否则返回 -1。f16 `neg`/`relu` 没有独立大桶：`neg` 用 `f16.binary` 的
`sub(0,x)`，`relu` 用 `f16.binary` 的 `max(x,0)`（与旧集成一致）。


### 2.4 行归约 / 行 softmax / bmm（f32 组合 API）

这三个 API 封装在 `src/vpu/vpu_reduce.c`，对外只做**组合/调度**：归约用
打包的 `red.{sum,mean,max}.<rows>x<cols>` VPU 程序；softmax 对
`cols<=64` 优先用单个融合程序 `sm.<R>x64`（无融合程序时回退到行
max/sum 归约 + 现有 f32 sub/exp/div 的 5-dispatch 链），对
`65<=cols<=2048` **只使用现有 443 个静态程序/桶、不新增 kernel**：按大
tile 组合 `red.{max,sum}` 与 `binary.sub/mul`、`unary560.exp` 大桶，并把
同一 kernel 的多个 tile 用 `s600_run_async` 批量排队（同一 image 连续在飞，
摊薄单次 dispatch 开销）；bmm 用展开后的 f32 `mul`（大桶 65536/131072）+
行 sum 归约；浮点计算全部在 VPU 上完成，host 只做输入/中间缓冲的搬运、
padding、行广播和转置。host 缓冲按需增长并复用；长列 x/y 用 bulk `memcpy`
配合 NEON `-inf` 扫描/替换，因此输入/输出放在 flag-0 设备内存时语义一致
（设备内存因额外拷贝比 host 指针慢，见 §3.4.1）。bmm 的零拷贝 device
staging 缓冲（`g_bmm_dev[4]`）按需增长：扩容时 `dev_grow()` 先调用
`s600_purge_bindings(ctx)`（排空 in-flight 任务并清掉本 ctx 的 EXT
binding；失败则不改状态）再切换到新分配；**旧块不 `hb_bpu_mem_free()`，
而是 retire 保留映射**，使可能被本/其他 ctx 缓存引用的 CPU VA/IOVA 保持
有效，从源头消除 stale binding（不依赖 runtime 的 IOVA 校验兜底）。扩容
只在遇到更大 bmm 形状时发生，保留量有界。

```c
/* kind: "sum" | "mean" | "max"；x (rows,cols) row-major，y 接收 rows 个 f32 */
int s600_vpu_reduce_f32(s600_ctx *ctx, const char *kind, int rows, int cols,
                        const float *x, float *y);

/* 行 softmax：1 <= cols <= 2048，rows 任意；x/y (rows,cols) row-major。
 * cols<=64：sm.<R>x64 融合 1 dispatch（按最多 256 行分块）；
 * 65..2048：只用现有静态桶，按 128/1024 列大块 + 行容量 16/128/256
 * 组合（同 kernel 多 tile 走 async 批量），详见 §2.4 与 §3.4.1。
 * 整行 -inf 在 safe=0/1 下都得到 NaN（与 torch.softmax 一致）。 */
int s600_vpu_row_softmax_f32(s600_ctx *ctx, int rows, int cols,
                             const float *x, float *y, int safe);

/* 批量矩阵乘：a (B,M,K)、b (B,K,N)、c (B,M,N)，均为 f32 row-major 连续。 */
int s600_vpu_bmm_f32(s600_ctx *ctx, int B, int M, int K, int N,
                     const float *a, const float *b, float *c);
```

返回值统一：`0` 成功，`-1` 形状/参数不支持，`-2` 设备/运行失败。

**支持的形状（最终构建）**

- `s600_vpu_reduce_f32`：
  - `sum`/`mean`/`max` 三套共有：cols ∈ {64,128,1024} × rows ∈
    {1,8,16,128,256}（45 个组合）；
  - 仅 `sum`：`256x16`、`2048x16`、`2048x64`、`2048x128`、`17x128`、
    `16x17`、`128x17`，以及 bmm 合并路径新增的 `272x128`、`512x128`、
    `2048x17`、`4096x128`、`32768x16`；
  - 仅 `mean`/`max`：`256x16`、`16x17`；
  - 未收录的 (kind, rows, cols) 返回 -1（不会静默算错）。
  - `cols=17` 的 hbdk 输入 memspace 实际按 32 float 行对齐；API 内部按
    捕获的 input buffer 大小自动推导行 stride 并做 padding，调用方仍按紧凑
    `(rows, cols)` 传参。
  - 实现：按程序名缓存 image+kernel（不重复 LZ4 解包/拼图），输入/输出
    scratch 复用；`stride==cols` 时输入一次整块 memcpy；kernel 输出缓冲
    不大于 `rows*4` 时直接写调用方 `y`。
- `s600_vpu_row_softmax_f32`：
  - `cols` 1..64 全部支持（内部按 64 列 pad，-inf 用 -1e30f 替代，整行
    -inf 的行在 host 侧标记并在结果行写 NaN）；`cols` 65..2048 也已支持，
    见下方“长列 softmax”；
  - `rows` 任意正整数：`cols<=64` 按每块最多 256 行分块，块内上取到
    `{1,8,16,128,256}` 行容量；
  - 每个容量 R 都有捕获的融合程序 `sm.<R>x64`（hbdk 整图：
    `reduce_max → sub → exp → reduce_sum → div`，单 VPU 程序），因此
    典型路径是 **1 dispatch/块**；若某 R 的融合程序缺失则自动回退到
    5-dispatch 链（red.max → sub → exp → red.sum → 736 div）。
  - **长列 softmax（cols 65..2048，只用现有静态桶、无新 kernel、无 hbdk）**：
    row tile `R` 按剩余行取 `{16,128,256}`（>256 循环；不能放下时 pad），
    host 只做 pad/搬运/行标量广播/合并，所有算术在 VPU 上：
    - **cols 65..512**（且非 `R=16 && cols>128`）：列切成
      `K=ceil(cols/128)` 个 128 列块（K=1..4），每块 `R×128`：
      `red.max.<R>x128` → `binary.sub`(n=R*128) → `unary560.exp`(n=R*128)
      → `red.sum.<R>x128` → `binary.mul`(n=R*128)。5 个 phase，每个 phase
      的 K 个块是同一 kernel image，用 `s600_run_async` 批量提交后
      `s600_stream_sync`（K=1 时同步单次）。K 块 max/sum 在 host 合并并
      广播；`R*128` 取 2048/16384/32768 桶。`R=16 && cols>128` 时改走下面
      的 1024 列路径（2048 元素的 tile 太小，async 固定开销反而更大）。
    - **cols 513..2048**（以及 `R=16, cols>128`）：取 `G=1`（≤1024 列）或
      `G=2`（1025..2048 列）个 1024 列组；每组 `R×1024`：
      `red.max.<R>x1024`（n=16384/131072/262144）→
      `binary.sub` / `unary560.exp` 按行块拆分（R=256 时 6 块 ×48 行 =
      n=49152 最大 f32 桶；R=128 时 3 块，rows padded 到 144；R=16 时
      1 块 n=16384）→ `red.sum.<R>x1024` → `binary.mul`（R≥128 时
      n=131072=128 行，R=16 时 n=16384）。G=2 时两组 max/sum 由 host 合并；
      各 phase 内所有块同一 kernel image，async 批量提交。
    - **实现细节**：`C==cols` 且无 padding 的精确 tile（如 256×128、
      256×1024）直接把 kernel 输出写入调用方 `y`；`-inf`/padding 映射为
      `-1e30f`（exp→0），整行 -inf 行在 host 标记后结果行写 NaN
      （safe=0/1 均如此）；host scratch `g_sm_l_*` 进程级按需增长复用，
      无逐调用 malloc/泄漏；device（flag-0）指针通过 bulk memcpy staging
      与输出，语义与 host 完全一致（结果 max_abs=0，但耗时比 host 高，
      见 §3.4.1）。
    - **为什么不用 online 64 列分块**：现有 `sm.<R>x64` 只输出归一化概率、
      不暴露块 max/sum；若用 `red.{max,sum}.<R>x64` 逐 64 列块 online 化，
      2048 列需 32 块、每块至少 2 个 reduce dispatch，仅调度就 ≥15ms，
      远慢于本实现 ~7.4ms。当前实现把长列做成大 tile + async 批量，已把
      原 16 行小块 80/112 次 dispatch 降到 5–32 个异步任务。
- `s600_vpu_bmm_f32`：**优先走跨 batch 合并路径**——把所有 batch 的
  `B*M*N` 行展开成 `(rows, Kp)`（`Kp` 为归约程序的物理列宽），用分块 f32
  `mul`（每块最大 131072 元素，对应新增的 `binary.mul` 65536/131072 桶）
  + **1 次** `red.sum.<R>x<Kc>` 得到所有结果行；`R` 取 ≥ `B*M*N` 的最小
  已捕获行桶。Qwen3 四个形状：
  - `(16,16,128)×(16,128,16)` → `red.sum.4096x128`，展开 524288 元素
    → 4 次 mul + 1 次 reduce = **5 dispatches**
  - `(16,16,16)×(16,16,128)` → `red.sum.32768x16`，同样 **5 dispatches**
  - `(16,1,128)×(16,128,17)` → `red.sum.272x128`（精确行数），展开 34816
    元素 → 1 次 mul + 1 次 reduce = **2 dispatches**
  - `(16,1,17)×(16,17,128)` → `red.sum.2048x17`（K=17 物理 stride 32），
    展开 65536 元素 → 2 次 mul + 1 次 reduce = **3 dispatches**
  - 当归约行容量 `R == B*M*N` 时（Qwen3 四个形状都满足）走**零拷贝 ext
    路径**：展开后的 A/B 直接写入 cacheable 的 BPU 设备 staging 缓冲
    （`hb_bpu_mem_alloc(..., BPU_CACHEABLE)`），CLEAN 一次后各 chunk 的
    `mul` 用 `s600_run_ext_ex` 直接写设备上的中间 `prod`，最后的 `reduce`
    也以 `s600_run_ext_ex` 直接读设备 `prod`，只把最终结果 INVALIDATE 后
    拷贝回 `c`；host 侧不再做每 chunk 的 upload/copyout。
  - 输入 `a`/`b` 先用**整块 memcpy** 拷进 host 可缓存缓冲（torch_fl 的设备
    内存是 flag-0 非 cacheable，逐元素标量读 ~160ns/次，必须批量 memcpy；
    dev→host memcpy 实测 ~1.5 GB/s），host 只做展开/转置，浮点计算全部在
    VPU；输出 `c` 一次 memcpy 写回。
  - 不满足 `R == B*M*N` 的形状走 host-staged 合并路径；合并条件不满足时
    回退到 per-batch 路径（每 batch 1 次 mul + 1 次 reduce_sum，合计
    `2*B` 次 dispatch；通用规则 `1 ≤ K ≤ 1024`，`M*N` 能放进某个
    `red.sum.<R>x<Kc>`，否则返回 -1）。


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


### 3.3 大桶与 f16 silu（`tests/test_vpu_large`，217 cases / 0 failures，PASS）

覆盖：f32 旧族（binary add/sub/mul/max/min、736 div、unary560
exp/sin/cos/sqrt/rec、unary528 neg）各 10 个新桶；新 op rsqrt/pow/swish
各 10 个新桶；f16 binary 5 op × {3072,8192,16384,32768,49152}；f16
neg/relu（由 f16.binary sub/max 组合）@ {3072,16384,49152}；f16 unary560
5 op × {2048,16384,49152}；f16 silu 17 桶 + 4 条入口路径（`f16.silu`
builder、`f16.unary560`+`silu`、`f16.silu`/`f16.swish` 通用名）。
f16 binary、f32 binary max/min、f32 neg 逐位精确；f32 add/sub/mul 在
大桶约有 1 ulp 舍入差（≤2.4e-7）。其余最大误差：

| 组 | max_abs（对 CPU fp64/f16 参考） |
|---|---:|
| f32 binary add/sub/mul（2048..49152） | 2.4e-7（≤1 ulp） |
| f32 736 div | 2.8e-7 |
| f32 unary560 exp/sin/cos/sqrt/rec | 1.1e-6 |
| f32 rsqrt / pow / swish | 2.3e-7 / 5.4e-5 / 2.1e-7 |
| f16 binary add/sub/mul/max/min | 0（逐位） |
| f16 unary560 sqrt/rec/exp/sin/cos | 9.8e-4 / 2.0e-3 / 7.8e-3 / 3.5e-3 / 3.8e-3 |
| f16 silu（17 桶，输入 [-6,6]） | 3.9e-3 |

大桶单次 `s600_run` 耗时（`test_vpu_large` 的 `BENCH` 行；含 ~150–170µs
设备分配/拷贝/调度固定开销，所以不同 N 差别不大；仅列代表桶，完整 104 行
见板上 `test_large.log`）：

| 算子 | 2048 | 8192 | 16384 | 32768 | 49152 |
|---|---:|---:|---:|---:|---:|
| f32 binary.mul | 172.3 | 166.3 | 174.2 | 167.9 | 174.9 |
| f32 unary560.exp | 168.1 | 164.8 | 170.1 | 172.1 | 171.7 |
| f32 736.div | 166.8 | 167.0 | 167.0 | 173.6 | 173.8 |
| f32 rsqrt | 173.2 | 169.0 | 171.2 | 169.1 | 176.4 |
| f32 pow | 253.3 | 223.8 | 245.7 | 285.7 | 330.8 |
| f32 swish | 172.6 | 173.8 | 177.8 | 175.0 | 175.3 |
| f16 binary.mul | 175.8 | 172.2 | 171.4 | 171.8 | 171.7 |
| f16 silu | 171.9 | 172.7 | 171.4 | 174.3 | 415.7 |

（`f16.silu` 在 49152 桶的 415.7µs 是 3-call 融合程序 + 114688B image 的
单次端到端首包/搬运；其余桶基本被调度固定开销盖住。`s600_bench` 多次
迭代的内核均值仍接近 160µs 级别。）


### 3.4 reduce / softmax / bmm 板上实测（`tests/test_vpu_reduce.c`）

最终表仍为 **443 程序 / 110 op 名**（375 个旧程序 + 61 个 `red.*` + 5 个
`sm.<R>x64` + `binary.mul` 65536/131072 两桶）；本轮**未新增/未重生成任何
程序、未调用 hbdk**（`vpu_progs.py`/`vpu_data.c` 与 HEAD 完全一致，长列
softmax 只使用上述静态桶）。测试在锁窗口内一次运行，**100 cases 全部
PASS**：

| 测试 | 结果 |
|---|---|
| reduce | **PASS，55 形状**：sum/mean/max 网格 45 + sum 额外（含新增 272x128、512x128）+ 不支持形状检查；`max_abs=3.25e-5`、`max_rel=4.39e-4` |
| softmax 短列 | **PASS**（16×17 / 256×16 / 1×64 / 8×33 / 128×64 / 300×17 + safe 全 -inf 行，累计打印 62 cases）；`max_abs=5.58e-8` |
| softmax long（16 行） | **PASS**（16 行 × cols 64/65/128/129/256/1024/1025/2048 + 17×65 + 全 -inf safe=0/1，共 11 个 case；累计打印 73 cases）；`max relL2=1.93e-7`（阈值 1e-5）、`max_abs=1.41e-8` |
| softmax long rows=256 | **PASS，13 cases**（256 行 × cols 64/65/128/129/256/257/512/513/1024/1025/2048 + 300×129 + 17×129，覆盖 K=1..4 128 列分块、G=1/2 1024 列分组、R=16/128/256、padding、行/列非 2 次幂）；`max relL2=1.74e-7`、`max_abs=2.59e-8` |
| softmax devmem | **PASS，5 cases**：256×16、16×17、**256×128、256×129、256×256**（flag-0 x/y，结果与 host 路径 `max_abs=0`）；另用板端探针验证了 256×1024/2048 devmem 结果同样 `max_abs=0`（耗时见 §3.4.1） |
| bmm | Qwen3 四形状 host 指针 4/4 + flag-0 设备内存 a/b/c 4/4 + 通用形状 `(2,3,5)x(2,5,7)` 1/1 全部 PASS；relL2 2.0e-7 / 8.1e-8 / 1.9e-7 / 8.3e-8（阈值 1e-4，设备内存 2.1e-7 / 8.1e-8 / 1.9e-7 / 8.1e-8） |
| 旧回归 | `test_vpu_large` 217/217、`test_vpu_ops`、`test_vpu_shapes`、`test_vpu_f32`、`test_vpu_f16` 全部 PASS |

**测试/数据安全**：`dev_grow()` 在切换 `g_bmm_dev[4]` 前先调用
`s600_purge_bindings(ctx)` 并检查返回值（排空 in-flight 任务、清掉 EXT
sessions），失败则保留旧缓冲并返回错误；旧设备块改为 retire 保留映射、
不释放，避免任何 ctx 已缓存的 EXT binding 变 stale；不依赖 runtime 的
IOVA 自动校验兜底。

新旧耗时对比（20 次均值；bmm 同时给 host 指针与 flag-0 设备内存 a/b/c）：

| 调用 | 本轮前（3fe1f56/lead 实测） | 本轮后 host 指针 | 本轮后设备内存 a/b/c |
|---|---:|---:|---:|
| reduce mean 1x1024 | 0.27 ms | **0.159 ms** | – |
| reduce mean 16x1024 | 0.27 ms | **0.173 ms** | – |
| reduce mean 16x128 | 0.27 ms | **0.161 ms** | – |
| reduce mean 256x128 | 0.27 ms | **0.179 ms** | – |
| reduce sum 2048x16 | – | **0.199 ms** | – |
| softmax 16x17 | 1.23 ms（5 dispatch） | **0.174 ms**（1 dispatch） | **0.174 ms** |
| softmax 256x16 | 1.23 ms（5 dispatch） | **0.237 ms**（1 dispatch） | **0.246 ms** |
| softmax 300x17 | – | **0.446 ms**（2 块 × 1 dispatch） | – |
| bmm prefill QKᵀ `(16,16,128)x(16,128,16)` | 5.38 ms | **1.229 ms**（5 dispatch） | **1.372 ms** |
| bmm prefill PV `(16,16,16)x(16,16,128)` | 5.35 ms | **1.250 ms**（5 dispatch） | **1.311 ms** |
| bmm decode QKᵀ `(16,1,128)x(16,128,17)` | 1.05 ms | **0.399 ms**（2 dispatch） | **0.486 ms** |
| bmm decode PV `(16,1,17)x(16,17,128)` | 1.25 ms | **0.502 ms**（3 dispatch） | **0.580 ms** |

要点：
- 单个 VPU dispatch 固定 ~160µs；本轮把 prefill 从 12 dispatch 降到 5
  （新 `binary.mul` 131072 大桶），把 decode QKᵀ 从 3 降到 2（精确
  `red.sum.272x128`），decode PV 从 4 降到 3（`red.sum.2048x17`）；
  零拷贝 ext 路径消除了 chunked mul 的 host 往返拷贝；softmax 融合为
  1 个 VPU 程序。bmm 在设备内存输入/输出下仍满足所有目标（decode
  ≤0.5/0.7ms，prefill ≤2.5ms）。
- Qwen3 56 次 bmm/forward：prefill 约 56×1.37≈77ms（原 300ms），
  decode 约 28×0.486 + 28×0.580≈30ms（原 71ms）。
- softmax 采用 `-1e30f` padding、host 标记整行 -inf 写 NaN；safe=0 行为与
  torch/numpy 普通 softmax 对整行 -inf 的结果一致（NaN）。

### 3.4.1 长列 softmax 性能（只用现有静态桶，rows=256，Qwen3 prefill）

测试条件：板端 `tests/test_vpu_reduce.c` 10 次均值（host 指针 x/y）；
“旧路径”为 16 行分块 × 5/7 dispatch 的组合实现。目标列按 lead 最新要求：
128 ≤1.5ms、256 ≤2.5ms、1024 ≤4ms（2048 目标 ≤6ms，**未达**，见下）。

| 形状 rows×cols | 旧路径（16 行块 × 5/7 dispatch） | 本轮（现有桶 + async 批量） | 加速 | 目标 |
|---|---:|---:|---:|---:|
| 256×64 | 0.260 ms（`sm.256x64`） | **0.253 ms** | 1.0× | – |
| 256×128 | 13.38 ms（80 dispatch） | **1.13–1.17 ms** | **~11.7×** | ≤1.5 ms ✅ |
| 256×256 | 16.10 ms（80 dispatch） | **1.75–1.79 ms** | **~9.1×** | ≤2.5 ms ✅ |
| 256×512 | ~15.9 ms（旧 129..1024 同路径推算） | **3.03 ms** | **~5.3×** | – |
| 256×1024 | 16.36 ms（80 dispatch） | **3.90–3.99 ms** | **~4.2×** | ≤4.0 ms ✅（余量小） |
| 256×2048 | 24.41 ms（112 dispatch） | **7.29–7.40 ms** | **~3.3×** | ≤6.0 ms ❌ |

devmem（flag-0 x/y，结果 `max_abs=0`）：256×128=1.22ms、256×129=1.91ms、
256×256=2.00ms、256×1024=4.52ms、256×2048=8.56ms（host 指针路径的额外
拷贝来自 flag0 内存的 bulk staging/copyout，语义不变）。

其他行数（现有桶 + async，host 指针）：rows=16：16×128≈0.82ms、
16×256≈0.98ms、16×1024≈0.98ms、16×2048≈1.56ms（相对旧 0.84/1.00/1.02/
1.53ms 基本持平或略优；`R=16 && cols>128` 走 1024 列单组路径）。

**为何 2048 未达 6ms（瓶颈明确）**：现有捕获表中 f32 逐元素
`binary.sub`/`unary560.exp` 最大桶只有 **49152**（48 行×1024），
`binary.mul` 最大桶 131072（本实现已用于归一化）。rows=256×cols=2048
共 524288 元素：sub 和 exp 各至少需要 12 个 49152 桶任务（2 组 ×6 块），
归一化 4 个 131072 桶任务，再加 2 个 red.max.256x1024 + 2 个
red.sum.256x1024。async 批量下这些任务实测约 185µs/个（sub/exp）/
436µs/个（mul 131072）/170µs/个（red），纯 VPU 任务约 6.6ms，加上
staging/广播/拷贝后为 ~7.4ms，已接近现有桶的任务数下界；如需 ≤6ms，
需要新的更大逐元素 sub/exp 桶（本轮禁止 hbdk，且不引入自研发射器，故
按约定如实记录并接受 ~7.4ms；rows=256×2048 仅长上下文尾部偶发使用）。
1024 档 3.9–4.0ms 也接近该下界（6 个 49152 sub + 6 个 exp + 2 个 mul
131072 + 2 个 red + staging）。

**async 批量收益（实测同 kernel 任务）**：`binary.sub` n=49152 同步
~320µs/任务、6 块 async ~191µs/任务；`unary560.exp` n=49152 同步
~306µs、6 块 async ~184µs；`red.max.256x128` 2 块同步 327µs、async
271µs；`binary.mul` n=131072 2 块同步 1201µs、async 969µs。这是把
80/112 次同步 16 行小块 dispatch 压到 5–32 个异步大块任务的关键。

## 4. 测试与 oracle

```sh
# 板端（仓库根目录）
make bin/tests/test_vpu_f32 bin/tests/test_vpu_f16 bin/tests/test_vpu_shapes \
     bin/tests/test_vpu_ops bin/tests/test_vpu_large bin/tests/test_vpu_reduce
./bin/tests/test_vpu_f32
./bin/tests/test_vpu_f16
./bin/tests/test_vpu_shapes
./bin/tests/test_vpu_ops        # 21 op x 8 小桶 = 168, PASS
./bin/tests/test_vpu_large      # 大桶/f16 silu = 217 cases, PASS
./bin/tests/test_vpu_reduce     # 100 cases (reduce 55 / softmax 7+11+13 / devmem 5 / bmm 9), PASS

# 本地（可选）：与 research capture 逐字节比对
python3 kernels/vpu/oracle_check.py --extra-shapes <board shapes JSON 目录>
# 开发期：大桶/f16 打包表 vs 板端 capture 的逐桶字节 diff（只读 oracle）
python3 kernels/vpu/oracle_check_large.py --caps <board capture dir>
```

- `tests/gen_vpu_ref.py` 生成 `tests/vpu_ref_data.inc`（纯 Python 参考值）。
- `kernels/vpu/oracle_check.py` 对 research repo 的 7 个基准 capture 以及
  可选的额外 shape JSON，逐字节核对我们的 ACU text、VPU cmd、VPU
  template、ACU rodata。当前结果：**26 组全部 diff=0（PASS）**。
- `kernels/vpu/oracle_check_large.py` 对 `vpu_progs.py` 的每个
  `(op, bucket)` 与 board capture 做独立逐桶字节 diff（text 除 call
  立即数外逐字节相同、call 目标 cmd 归一化 PC 后相同、模板/rodata/blob/
  buf/patch 相同）。当前结果：**443/443 程序 byte-identical**（375 个旧
  程序 + 61 个 `red.*` + 5 个 `sm.<R>x64` + 2 个 `binary.mul` 新桶）；
  与 3fe1f56 的 434 个程序逐一比较，**434/434 逐字节不变**，仅新增 9 个
  程序。
- `kernels/vpu/vpu_tables.py` 里的 `SHAPES`/`TPL_*` 是小桶的逆向指令/布局
  表（已提交为数据）；`vpu_progs.py` 是打包程序数据（21 个小桶 op + 大桶
  legacy/new/f16 + f16 silu，共 44 个 op 名、375 个程序，由
  `build_progs.py` 从板端 capture 生成，已提交）；库和生成器不读取任何
  capture/hbdk 文件。

## 5. 生成器与数据流

```sh
python3 kernels/vpu/gen_vpu_self.py --kind binary --op mul --out /tmp/vpu_self
python3 kernels/vpu/gen_vpu_self.py --kind unary560 --op exp --n 64 --out /tmp/vpu_e64
python3 kernels/vpu/gen_vpu_self.py --kind 736 --n 128 --out /tmp/vpu_div128
python3 kernels/vpu/gen_vpu_self.py --kind f16.binary --op add --n 2048 --out /tmp/vpu_f16a
python3 kernels/vpu/gen_vpu_self.py --kind log --n 100 --out /tmp/vpu_log100
python3 kernels/vpu/gen_vpu_self.py --list
python3 kernels/vpu/gen_vpu_self.py --emit-c     # 重新生成 src/vpu 数据
# 仅开发期：从板端 capture 重新打包全部打包程序（小桶 21 op + 大桶 + f16）
python3 kernels/vpu/build_progs.py --caps <capture dir>
```

- 旧 family 输出 `image.bin`(0xC000)、`blob.bin`、`spec.txt`、
  `vpu_template.bin`、`vpu_cmd.bin`；打包程序输出按 `img_len` 对齐的
  `image.bin`、`blob.bin`、`spec.txt`（`img_len ≤ 0x28000`），都可直接喂
  `mk_run` 或 `s600ops` runtime。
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
  **这是小桶 N 上限的来源**：N>1024（f16 binary >2048、f16 unary >1024）
  不再扩 `SHAPES`，改走 §9 的打包程序（hbdk 对大 N 生成的是多 call/
  大模板/不同 blob 布局的独立程序，且同 N 下 ACU text 仍 op 无关但模板
  随 op 变化）。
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
  1. 大桶 N 上限：一般 op 为 49152（Qwen3 最大），本轮为 bmm 合并新增
     `binary.mul` 的 65536/131072 两个桶；N 超过对应上限或未收录的稀疏
     组合返回 -1/0。大桶是固定 op 的打包程序，**不支持 ops[4] 混编**
     （小桶仍支持）；
  2. 更深 chunk 行为（如 N=16 的 2×8 拆分）是板上实测规律，未从 ACU 指令
     语义完全推导；分槽混编在 N=16 时按 8 元素分块；
  3. 528/736 的小桶形状沿用同一 shape 类（与 560/672 相同的 ACU 形态），
     已通过全桶测试，但未单独为 528/736 抓 N=8..512 的独立 capture；
  4. f16 unary 小桶是独立 shape 类（与同字数 f32 unary 不同）；大桶只抓到
     {2048,16384,49152}；f16 binary 大桶抓到 {3072,8192,16384,32768,49152}；
     f32 unary528 大桶只覆盖 neg（f32 relu 大桶未扩）；f32 736 大桶只覆盖 div；
  5. elementwise op 小桶 21 个全收（8..1024）；大桶只扩 Qwen3 用到的
     rsqrt/pow/swish 三个（其余 18 个仅小桶）；f16 silu 单独覆盖 17 桶
     （16..49152）。大桶不支持槽位混编；新增 op/桶需补抓并重跑
     `build_progs.py`；
  6. f16 silu 由 `x/(1+exp(-x))` 图（3 个 VPU call）得到；hbdk 的
     `hbir.swish`/`sigmoid*mul` f16 会回退 CPU（`cpu_segment`），不可用；
  7. reduce/softmax/bmm 是**组合/调度层 API**：
     - reduce 只覆盖已捕获的 (kind,rows,cols) 网格（见 §2.4），
       其余返回 -1；`min` 未收录进最终表（当前构建只有 sum/mean/max）；
     - softmax 仅 f32、cols≤2048：cols≤64 用融合 `sm.<R>x64`
       （R∈{1,8,16,128,256}，缺失时回退 5-dispatch 链）；65..2048 **只用
       现有 443 静态桶**，按 128 列分块（65..512）或 1024 列分组
       （>512）组合 `red`/`binary`/`unary560`，同 kernel 多块走 async
       批量；无新 kernel/无 hbdk；cols>2048 返回 -1；2048 档受现有
       f32 sub/exp 49152 桶限制约 7.4ms（见 §3.4.1）；
     - bmm 覆盖 Qwen3 四个形状和 `M*N` 可放进已捕获行桶的形状。Qwen3：
       prefill 5 dispatch、decode QKᵀ 2、decode PV 3；只有
       `R == B*M*N` 且运行时提供 `hb_bpu_mem.h` 时走零拷贝 ext 路径，
       其余走 host-staged 合并路径或 per-batch (`2*B`) 回退；非连续/
       带 stride 输入由调用方先连续化；device staging 缓冲按进程常驻
       （4 块，按需增长；扩容时 `dev_grow()` 先 `s600_purge_bindings(ctx)`
       排空 in-flight 并清本 ctx EXT binding，旧块 retire 不释放，避免
       stale binding）；
     - 组合使用静态 image/kernel 缓存（每个程序一块，进程内只增不减）；
       在新 runtime 的共享 image 机制下，**不要复用同一 image 指针写不同
       kernel 的 image**（否则共享 image 会因指针/长度相同而跳过拷贝）；
  8. argmax / max.dim 评估（采样链）：hbdk4 的 `hbir.reduce_argmax`
     （i64 输出）能编出 hbm，但带 `cpu_segment`（CPU 回退），严格无回退
     路径不能直接用；`max.dim` 的 **values** 部分可直接用 `red.max`
     行归约，**indices** 需要比较/mask 组合（研究记录里 greater/less/equal
     单独编译不可用），留待后续；当前未提供 argmax/max.dim API。

## 7. 文件清单

- `include/s600vpu.h`、`include/s600vpu_kernels.inc`：对外 API 与静态
  kernel 声明。
- `src/vpu/vpu_kernels.c`：运行期/加载期拼 image、op 打补丁、形状选择。
- `src/vpu/vpu_reduce.c`：高阶行归约 / 行 softmax / bmm 组合 API。
- `src/vpu/vpu_internal.h`：内部布局与 shape 描述符。
- `src/vpu/vpu_data.c`、`src/vpu/vpu_kernels_gen.h`：`gen_vpu_self.py
  --emit-c` 生成的数据/表（text/cmd/blob/base 模板/op 表/静态 kernel）。
- `kernels/vpu/gen_vpu_self.py`：自研生成器（CLI + `--emit-c`）。
- `kernels/vpu/vpu_tables.py`：逆向表（模板、selector、shape 表）。
- `kernels/vpu/vpu_progs.py`、`build_progs.py`：打包程序数据（小桶 21 op、
  大桶旧族/新 op、f16 binary/unary/silu）与开发期生成脚本（支持无 rodata
  桶、新 cmd 长度头、LZ4 重叠匹配、稀疏桶/命名空间 op）。
- `src/vpu/vpu_lz4.c`：LZ4 block 解码器（支持重叠 match，解压程序镜像流）。
- `kernels/vpu/oracle_check.py`：小桶 capture oracle 逐字节核对（仅测试用）。
- `kernels/vpu/oracle_check_large.py`：大桶/f16 打包表逐桶字节 diff（仅测试用）。
- `tests/test_vpu_f32.c`、`tests/test_vpu_f16.c`、`tests/test_vpu_shapes.c`、
  `tests/test_vpu_ops.c`、`tests/test_vpu_large.c`、
  `tests/test_vpu_reduce.c`、`tests/gen_vpu_ref.py`、`tests/vpu_ref_data.inc`。
