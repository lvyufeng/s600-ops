# VPU 向量运算内核

`s600-ops` 的 VPU 内核把一个**静态模板**（image + blob + 补丁表）下发给板端
`libbpu` 执行，**构建期与运行期都不依赖 hbdk / hbm / hbrt4**。生成器在
`kernels/vpu/` 下；image/blob 的逆向布局、对齐坑与补丁表格式见
[vpu_image_layout.md](vpu_image_layout.md)。

## 1. 现有 kernel

| 类别 | 导出的静态 kernel | 运算 | 形状/缓冲 | 状态 |
|---|---|---|---|---|
| f32 binary (672B) | `s600_kernel_vpu_{add,max,min,mul,sub}` | a op b | 1024 f32，3×4096B | ✅ 逐位精确 |
| f32 unary 560B | `s600_kernel_vpu_{exp,sin,cos,sqrt,rec,exp2,sinpi,cospi}` | f(a) | 1024 f32，2×4096B | ✅ 误差见 §3 |
| f32 unary 528B | `s600_kernel_vpu_{id,relu,min0,zero,neg}` | f(a) | 1024 f32，2×4096B | ✅ 逐位精确 |
| f32 736B | `s600_kernel_vpu_div` | a / b | 1024 f32，3×4096B | ✅ max_abs 4.8e-7 |
| f16 binary (672B) | `s600_kernel_vpu_f16_{add,max,min,mul,sub}` | a op b | 2048 f16，3×4096B | ✅ 逐位精确 |
| f16 unary 560B | `s600_kernel_vpu_f16_{exp,sin,cos,exp2,sinpi,cospi,sqrt,rec}` | f(a) | 64 f16（用前 128B），2×256B | ✅ f16 精度内 |

说明：

- `S600_VPU_IMAGE_LEN = 0xb0000`：静态 kernel 的 image 在这里解压/内嵌
  （0xa0000 共享数据区 + 0x10000 wrapper ELF/templates）。**该常量/数据是
  当前 capture 派生实现的尺寸**；自研 1x1024 f32 binary 只需 `0x7000`
  （见 §5）。
- 所有 kernel 的 blob/image 只依赖 `libs600ops` 与 `libbpu`；`s600_open()` /
  `s600_run()` 等 runtime 接口见 [runtime.md](runtime.md) 与 `include/s600ops.h`。
- f16 unary 的 buffer 只需 256B（只用前 128B = 64 个 fp16），其余元素不参与。

## 2. 用法

### 2.1 静态 kernel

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

- 输入按 buffer idx 升序传入；`nbuf=3` 时 2 个输入（buf0、buf1），输出为
  最后一个 buffer（buf2）；`nbuf=2` 时 1 个输入。
- `s600_run_ext()` 可直接使用已分配/注册的 BPU buffer（零拷贝）。
- 完整可运行示例见 `tests/test_vpu_f32.c`、`tests/test_vpu_f16.c`。

### 2.2 参数化构造（按槽位混编）

`ops[4]` 对应 VPU 的 4 个 ALU 槽位（chunk 序号 mod 4：槽 2/4/6/8），
`NULL` 表示保留该槽位的基础模板运算。`img` 必须是长度 `S600_VPU_IMAGE_LEN`
的可写缓冲区，并在 `out` 使用期间保持有效。

```c
uint8_t *img = malloc(S600_VPU_IMAGE_LEN);
s600_kernel_t k;
const char *ops[4] = { "add", "mul", "add", "mul" };
s600_vpu_binary_make(ops, &k, img);      // 混编：chunk mod4 决定用 add/mul
s600_run(ctx, &k, in, 2, out, sizeof(out), &us);
free(img);
```

可用构造函数（`include/s600vpu.h`）：

| 函数 | 说明 |
|---|---|
| `s600_vpu_binary_make(ops, out, img)` | f32 binary：`add/max/min/mul/sub` |
| `s600_vpu_unary560_make(ops, out, img)` | f32 unary560：`exp/sin/cos/sqrt/rec/exp2/sinpi/cospi` |
| `s600_vpu_unary528_make(ops, out, img)` | f32 unary528：`id/relu/min0/zero/neg` |
| `s600_vpu_736_make(bins, unys, out, img)` | f32 736B：`a (bin) u(b)`，`div` 即 `bins=mul, unys=rec` |
| `s600_vpu_f16_binary_make(ops, out, img)` | f16 binary |
| `s600_vpu_f16_unary_make(ops, out, img)` | f16 unary560 |
| `s600_vpu_kernel_make(kind, ops, unys, out, img)` | 通用入口：`"binary" / "unary560" / "unary528" / "736" / "f16.binary" / "f16.unary560"` |

限制：同一 kernel 内 4 个槽位必须属于同一个 kernel 类别（不同类别的
指令流/模板/ACU 程序不同）；跨类别混编不在当前范围。

## 3. 数值与性能（板上实测）

板卡：S600（BPU 2.2.15）。时间为 `s600_bench` 的 `hb_bpu_core_process`
均值，首次调用约 480µs（含首包开销），之后：

| kernel | 精度（对 fp32/fp16 参考） | 耗时 |
|---|---|---|
| f32 add/sub/mul/max/min | 逐位精确（max_abs = 0） | ~170–190 µs |
| f32 id/relu/min0/zero/neg | 逐位精确 | ~166–175 µs |
| f32 exp | max_abs 1.1e-5，max_rel 2.4e-7 | ~177 µs |
| f32 sin / cos | max_abs 4.5e-7 / 4.0e-7 | ~170 µs |
| f32 sqrt / rec / exp2 | max_abs ≤ 9.5e-7 | ~169–173 µs |
| f32 sinpi / cospi | max_abs ≤ 3.8e-7 | ~165–167 µs |
| f32 div | max_abs 4.8e-7 | ~176 µs |
| f32 736 mix（add*mul 等） | max_abs ≤ 9.5e-7 | ~177 µs |
| f16 add/sub/mul/max/min | 逐位精确（2048/2048） | ~169–185 µs |
| f16 unary560 | f16 精度：max_abs ≤ 3.9e-3 | ~171–180 µs |

`bench` 示例（`test_vpu_f32`，200 次均值）：mul ≈ 161 µs、exp ≈ 158 µs、
div ≈ 162 µs。注意 kernel 执行是**按 1024 元素固定模板**的，小 shape 不会更快。

## 4. 测试

```sh
# 板端（在仓库根目录）
make bin/tests/test_vpu_f32 bin/tests/test_vpu_f16
./bin/tests/test_vpu_f32     # f32 全部 kernel
./bin/tests/test_vpu_f16     # f16 全部 kernel
```

测试参考值由 `tests/gen_vpu_ref.py` 在 host 生成到
`tests/vpu_ref_data.inc`（纯 Python，无 numpy/libm 依赖）；测试二进制不链接
`libm`。

## 5. 自研生成路径与现状（重要）

`kernels/vpu/gen_vpu_self.py` 是**零 capture、零 hbdk** 的自研生成器：从 op
直接生成 VPU 指令流、cmd、ACU 调度指令（`vpu_tables.py` 的逆向指令表）、
rodata 与自己的 flatbuffer blob，并输出 `image.bin / blob.bin / spec.txt`
（含 `addr/dev/host/imgdev/imghost/imgaddr` 补丁表）。`oracle_check.py`
只把 capture 当测试 oracle，逐字节核对模板、cmd、ACU text、rodata（PASS）。

```sh
python3 kernels/vpu/gen_vpu_self.py --op mul --out /tmp/vpu_self_mul
python3 kernels/vpu/oracle_check.py            # 逐字节 diff = 0
```

自研路径已在板上验证 **1x1024 f32 binary**：add/mul 与 fp32 参考逐位一致
（image 自拼、blob 自生成、spec 自生成；`mk_run` 与带 `imgaddr` 的 runtime
路径各验证一次）。见 `docs/vpu_image_layout.md` §5/§6。

**当前状态与限制**：

1. 库内静态 kernel 与参数化构造器目前仍使用 `gen_vpu.py` 从 capture 提取的
   image 片段和 blob（`kernels/vpu/*.lz4`、`blob_*.bin`）。自研生成器只覆盖
   1x1024 f32 binary；尚未接入库，也尚未覆盖 unary 560/528、736、f16 与
   其它 shape 类。
2. 其它 family 需要从对应 capture 提取：VPU 模板表、cmd 表、ACU 调度指令表
   （按 shape 类固定、op 无关）、rodata 内容，以及 560B unary 可能引用的
   共享低区常量（**不可直接清零**）。
3. 固件对 TaskDetail（section B）的布局/顺序敏感；自研版用逆向出的固定
   wire 布局表 `DETAIL_B` 规避，新增 shape 类需要扩充该表。
4. 所有 kernel 都是固定 shape 模板：1x1024 f32 / 2048 f16（binary）或 64 f16
   （unary）；不同长度/通道数需要各自提取或逆向对应的 shape 类。

## 6. 文件清单

- `include/s600vpu.h`、`include/s600vpu_kernels.inc`：对外 API 与静态
  kernel 声明。
- `src/vpu/`：静态 kernel 表、参数化构造、image LZ4 解压。
- `kernels/vpu/gen_vpu.py`：当前库的生成器（capture 派生数据）。
- `kernels/vpu/gen_vpu_self.py`：自研生成器（1x1024 f32 binary）。
- `kernels/vpu/vpu_tables.py`：逆向指令表（VPU/ACU/cmd/section B 布局）。
- `kernels/vpu/oracle_check.py`：与 capture 的逐字节 oracle 核对。
- `tests/gen_vpu_ref.py`、`tests/vpu_ref_data.inc`、`tests/test_vpu_f32.c`、
  `tests/test_vpu_f16.c`：参考数据与板上测试。
