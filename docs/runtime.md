# s600-ops 运行期（runtime）与 Python 绑定

## 1. 概览

`s600ops` 的 runtime 负责把「静态内嵌的 task blob + image + 补丁表」在内存里拼装成一个可下发的 BPU 任务：

- **板端原生**：只在 aarch64 板子上用 `gcc` 编译，链接 `/usr/hobot/lib/libbpu`；
- **不走 hbdk / hbm / hbrt4**，也不经过 x86 交叉编译；
- **库本身不读任何文件**（`libs600ops` 里没有 `fopen`）：blob / image / buffer 表 / 补丁表都由调用方以内存指针传入；今后 kernel 字节由自研生成器产出，hbdk capture 只当测试 oracle；
- 提供 C API（`include/s600ops.h`）和 Python ctypes 绑定（`python/s600ops/__init__.py`）；
- 除了拷贝版 `s600_run`，还提供**调用方提供缓冲区指针的零拷贝接口 `s600_run_ext`**（给 torch_fl 的 host-mapped tensor 用），并在 `s600_ctx` 里缓存 BPU core 与上一次准备好的 task/buffer，避免每次重复 `hb_bpu_core_open` 和建 task。

核心流程与上级研究仓的 `tools/mk_run.cpp` 一一对应（见第 6 节）。

## 2. 构建

在板子上（`/tmp/so-runtime` 是本次开发用的板端目录）：

```bash
make                              # -> libs600ops.a + libs600ops.so
make bin/tests/test_runtime       # 拷贝版 + mk_run oracle 对比
make bin/tests/test_runtime_ext   # 零拷贝 ext + 复用/缓存测试
make bin/examples/runtime_demo    # C demo
```

> 如果仓库里其他子代理的 `src/vpu` / `src/tae` 还在写、`make` 全量失败，可以只编 runtime：
> `make SRCS=src/runtime.c libs600ops.a libs600ops.so bin/tests/test_runtime bin/tests/test_runtime_ext`。

从主机同步（示例）：

```bash
SSH="sshpass -p sunrise ssh -o StrictHostKeyChecking=no \
     -o UserKnownHostsFile=/dev/null sunrise@192.168.100.167"
tar czf - -C /home/lvyufeng/Project/s600/s600-ops . \
  | $SSH 'rm -rf /tmp/so-runtime && mkdir -p /tmp/so-runtime && tar xzf - -C /tmp/so-runtime'
$SSH 'cd /tmp/so-runtime && make'
```

编译依赖：板端 `gcc`（13.3）、`/usr/include/hb_bpu.h`、`/usr/include/hb_bpu_mem.h`、`-L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib`。
`Makefile` 用 `wildcard` 收集 `src/*.c` 与 `src/*/*.c`，目标文件统一加 `-fPIC`，因此同一批 `.o` 同时生成静态库和共享库。Python 侧默认在仓库根目录找 `libs600ops.so`，也可用环境变量 `S600OPS_LIB` 指定。

> 板端 BPU 必须串行使用：本次所有 BPU 命令都套在 `/tmp/bpu_lock.sh` 里。

## 3. 数据结构与语义

### 3.1 `s600_kernel_t`

一个 kernel 模板全部是字节和描述表：

| 字段 | 含义 |
|---|---|
| `name` | 仅用于日志/调试 |
| `blob` / `blob_len` | task blob 模板（如 mul_1x1024 为 1288 B） |
| `image` / `image_len` | BPU image（如 1376256 B） |
| `bufs` / `nbufs` | buffer 描述表：`idx`、`size`、`usage` |
| `patches` / `npatches` | blob 补丁表 |

runtime 在首次构建 session 时对 blob 做**深拷贝**再回填，调用方的模板不会被修改；kernels 的指针只需在调用期间有效。buffer 的 `idx` 允许稀疏，回填按 `idx` 索引。

### 3.2 buffer 与输入输出（`s600_run` / `s600_bench`）

- 每个 `bufs[i]` 调 `hb_bpu_mem_alloc(size ? size : 4096, 0)`（与 `mk_run` 的 4096 下限一致）。
- 每次 `s600_run`/`s600_bench` 调用前，所有 buffer 先清零；`usage=S600_USAGE_IN` 的 buffer 按 `idx` 升序依次从 `inputs[0..]` 拷贝 `size` 字节（`inputs[k]` 为 `NULL` 表示保持全零；`ninputs` 必须不少于 IN buffer 个数）。
- `usage=S600_USAGE_OUT`：取 **`idx` 最小的那个 OUT buffer** 作为输出；`output_size` 必须不小于它的 `size`，运行后拷贝其完整 `size` 字节到 `output`。
- `usage=S600_USAGE_WORKSPACE`：正常分配、清零并参与地址回填，但 v0.1 不对外返回其内容（`mk_run` 会额外 dump 到 `.wsN.bin`）。
- 每个 buffer 写入后执行 `hb_bpu_mem_cache_flush(..., BPU_MEM_CLEAN)`；读出输出前执行 `BPU_MEM_INVALIDATE`。

### 3.3 image

image 用 `hb_bpu_mem_alloc(image_len ? image_len : 4096, 513)` 分配（`513 = BPU_SHARED | BPU_CACHEABLE`，与 `mk_run` 一致），`memcpy` 后 `CLEAN`。`image_len==0` 时分配 4096 B 零页兜底。image 在 session 构建时复制一次，后续复用。

### 3.4 补丁表（`s600_patch_t`）

| `kind` | 写入宽度 | 写入值 |
|---|---|---|
| `S600_PATCH_CORE` (0) | 4 B | `0` |
| `S600_PATCH_ADDR` (1) | 8 B | buffer 的主机虚拟地址（`s600_run` 用自己分配的 `hb_bpu_mem_alloc` 返回值；`s600_run_ext` 用调用方给的指针） |
| `S600_PATCH_DEV` (2) | 8 B | buffer 的 `hb_bpu_mem_device_iova(ptr, 0)` |
| `S600_PATCH_HOST` (3) | 8 B | buffer 的 `hb_bpu_mem_host_iova(ptr, 0)` |
| `S600_PATCH_IMGDEV` (4) | 8 B | `image_dev_iova + delta` |
| `S600_PATCH_IMGHOST` (5) | 8 B | `image_host_iova + delta` |

用 `memcpy` 按小端写入（不依赖偏移对齐）。所有 `off`、buffer 下标、`kind` 在分配 BPU 内存之前先校验，非法补丁会直接失败返回。

### 3.5 计时

- 计时用 `CLOCK_MONOTONIC`，只覆盖 `hb_bpu_core_process` 调用（不含分配/拷贝/回填/读回）。
- `s600_run`：`time_us` 为单次 `core_process` 耗时。
- `s600_bench`：同一 task 上连续 `core_process` `iters` 次（`iters >= 1`），`avg_us` 为**全部 iters 次**的平均值；输入只上传一次，输出在最后一次之后读回。
- `s600_run_ext`：`time_us` 为单次 `core_process` 耗时。
- 失败时向 `stderr` 打印原因并返回 `-1`（`s600_open` 失败返回 `NULL`）。

### 3.6 任务复用与 ctx 缓存

板端实测 `hb_bpu_core_open` 是最大的固定开销（会打开 `/dev/bpu_core0..3` 并等待 monitor，约 0.9–4 s，视板子/竞争状态而定），而一次 `core_process` 只需约 160 µs。因此 `s600_ctx` 缓存：

1. **BPU core 句柄**：首次 `s600_run`/`s600_run_ext`/`s600_bench` 时懒打开，之后一直复用，直到 `s600_close`。
2. **上一次准备好的 session**：包括深拷贝并回填好的 blob、BPU image、task，以及（拷贝版模式下）BPU 数据 buffer；`s600_run_ext` 模式下只缓存 task/image，数据 buffer 始终是调用方的指针。

命中条件是一组浅层 key 完全相同：`blob/blob_len/bufs/nbufs/patches/npatches` 的指针与长度、`image/image_len`（以及 ext 模式下的 `bufs[idx]` 指针数组）。**kernel 字节在缓存期间必须保持不变**；如果在原地址原地改了 blob/image/表，需调用 `s600_reset(ctx)` 丢弃缓存（保留 core），或传入新的 kernel 描述。

- 同一 kernel 的第 2 次 `s600_run` 只做输入拷贝/清零/CLEAN、`core_process`、INVALIDATE+输出拷贝。
- `s600_bench` 直接复用缓存的 task/buffer，循环只重复 `core_process`。
- `s600_run_ext` 在 kernel 与 buffer 指针不变时只做 CLEAN、`core_process`、INVALIDATE，不重建 task。
- `s600_reset(ctx)`：释放缓存的 task/image/数据 buffer，保留已打开的 core；下一次调用重建 session。
- `s600_close(ctx)`：释放 session 并 `hb_bpu_core_close`。

### 3.7 `s600_run_ext`（零拷贝，给 torch_fl）

```c
int s600_run_ext(s600_ctx *ctx, const s600_kernel_t *k,
                 void *const *bufs, size_t nbufs, double *time_us);
```

- `bufs` **按 buffer idx 索引**：对 `k->bufs` 里的每个描述符，`bufs[idx]` 必须是有效的 BPU 可访问指针；`nbufs` 必须 `>= max(idx)+1`。所有出现在 `k->bufs` 里的 buffer 都不能为 `NULL`（即使某个 buffer 没被 patch 引用）。
- 指针应来自 `hb_bpu_mem_alloc`（flag 0/1 均可）或已注册/映射、能被 `hb_bpu_mem_device_iova`/`hb_bpu_mem_host_iova` 解析的区域。`ADDR` 直接写该主机虚拟地址，`DEV`/`HOST` 写对应 iova（`core_index=0`）。
- 库**不分配、不清零、不拷贝、不释放**这些数据 buffer；只分配 image（来自 `k->image`）和 task。
- 每次调用对全部提供的 buffer 做 `BPU_MEM_CLEAN`，`core_process` 后对第一个 OUT buffer 做 `BPU_MEM_INVALIDATE`，随后返回；调用方直接从 `bufs[out_idx]` 读输出。
- 缓存与错误语义同 3.6：kernel 字段和 `bufs` 指针不变时复用 task；任一 buffer 指针变化会重建 task（core 保留）。`time_us` 仍只统计 `core_process`。

与 torch_fl 对接的典型用法：

```c
/* 进程启动时构建一次；tensor 的 BPU 地址在 forward 里由 hb_bpu_mem_alloc /
   host-mapped 区域给出，不拷贝。 */
s600_ctx *rt = s600_open();

/* per forward: x/y 是 torch_fl 张量的 BPU 地址 */
void *tensors[3] = { x_bpu, y_bpu, out_bpu };
double t_us = 0.0;
if (s600_run_ext(rt, &mul_kernel, tensors, 3, &t_us) != 0) { /* 错误已打印 */ }
/* 直接读 out_bpu（运行时已 INVALIDATE） */

/* 释放 */
s600_close(rt);
```

若同一 kernel 的 `k->bufs` 里存在没有被用到的 buffer，可以给 `bufs[idx]` 传任意有效的 BPU 指针（例如一个 dummy 4096B 分配），但不要传 `NULL`。

## 4. C 用法

完整示例见 `examples/runtime_demo.c`（自己读文件 + 解析 spec，再调用库）：

```c
#include "s600ops.h"

s600_ctx *ctx = s600_open();
s600_kernel_t k = {0};
k.name = "mul_1x1024";
k.blob = blob;         k.blob_len = blob_len;
k.image = img;         k.image_len = img_len;
k.bufs = bufs;         k.nbufs = nbufs;
k.patches = patches;   k.npatches = npatches;

const void *ins[2] = { a, b };
double t_us = 0.0;
if (s600_run(ctx, &k, ins, 2, out, out_size, &t_us) != 0) { /* 已打印原因 */ }

/* 零拷贝：tensor 直接放在 BPU 可访问内存里 */
void *tensors[3] = { x_bpu, y_bpu, out_bpu };
if (s600_run_ext(ctx, &k, tensors, 3, &t_us) != 0) { /* ... */ }

s600_reset(ctx);   /* 可选：丢弃缓存 task，保留 core */
s600_close(ctx);
```

测试程序：

- `tests/test_runtime.c` 读取板上的 mul 基准 capture（`/tmp/cap_before.bin`、`/tmp/cap_img.bin`、`/tmp/cap_spec.txt`），自行解析 spec 文件构造 kernel，并调用已知可用的 `/tmp/mk_run` 做逐字节对比；另外验证 CPU `a*b`、bench、32 次重复运行和错误路径。
- `tests/test_runtime_ext.c` 用 `hb_bpu_mem_alloc(..., BPU_CACHEABLE)` 分配 3 个 BPU buffer，走 `s600_run_ext`，与 CPU 结果对比；修改输入内容原地重跑验证零拷贝语义；验证第 2 次调用复用缓存（wall time 明显下降）、与拷贝版 `s600_run` 逐字节一致、bench 一致、`s600_reset` 后仍正确，以及 NULL/短数组等错误路径。

## 5. Python 用法

```python
import s600ops

k = s600ops.Kernel.from_files(
    "/tmp/cap_before.bin", "/tmp/cap_img.bin", "/tmp/cap_spec.txt")
with s600ops.open() as ctx:
    out, t_us = ctx.run(k, [in0_bytes, in1_bytes], out_size=k.output_size())
    out2, avg_us = ctx.bench(k, [in0_bytes, in1_bytes],
                             out_size=k.output_size(), iters=200)
    ctx.reset()                    # 可选：清缓存 session（保留 core）
    t_ext = ctx.run_ext(k, [bpu_addr0, bpu_addr1, bpu_addr2])  # 零拷贝
```

- `s600ops.open()` 返回 `Context` 并设为模块默认上下文；`Context` 支持 `with`。
- `s600ops.run(kernel, inputs, out_size) -> (bytes, time_us)`、`s600ops.bench(..., iters=100) -> (bytes, avg_us)`；也可在 `Context` 上调用。模块级还提供 `s600ops.reset()`。
- `Context.run_ext(kernel, bufs) -> time_us`：`bufs` 为按 idx 排列的 BPU 地址（int 或 ctypes 指针），需要调用方自己通过 libbpu/其他方式分配 BPU 内存。
- `Kernel` 可由 `(blob, image, bufs, patches)` 直接构造，或用 `Kernel.from_spec(blob, image, spec_text)` / `Kernel.from_files(...)`（只有这层会读文件）。
- `Kernel` 持有 ctypes 数组，保证 C 调用期间指针有效；结构体布局与 `include/s600ops.h` 一致（`BufDesc` 24 B、`PatchDesc` 24 B、`KernelStruct` 72 B）。
- 可运行 demo：`python3 examples/py_demo.py`（默认读 `/tmp/cap_*.bin`，会打印首跑/第二次运行的 wall time 对比）。

## 6. 与 `tools/mk_run.cpp` 的对应

| 步骤 | `tools/mk_run.cpp` | `src/runtime.c` |
|---|---|---|
| 分配 buffers | 每个 spec buf：`hb_bpu_mem_alloc(size ?: 4096, 0)` | `s600_run`/`s600_bench` 同；`s600_run_ext` 不分配（用调用方指针） |
| 填输入 | 全量 `memset` 0；usage=1 按序读文件 | `s600_run`/`s600_bench` 每次清零并按 `idx` 升序 `memcpy` 调用方输入（NULL 则保持 0）；`s600_run_ext` 不拷贝 |
| image | `hb_bpu_mem_alloc(img_size, 513)` + `memcpy` | 同（空 image 用 4096 兜底），在 session 构建时做一次 |
| flush | 每个 buffer + image：`BPU_MEM_CLEAN` | 同：拷贝版每次对数据 buffer，ext 版每次对调用方 buffer；image 在构建时 |
| 回填 | 遍历字段表写 core/addr/dev/host/imgdev/imghost | 同（写 deep-copy 的 blob，用 `memcpy`） |
| 建任务 | `task_alloc(TASK_TYPE_SYNC)` → `task_pt_config(blob)` | 同，在 session 构建时做一次并缓存 |
| 开核/执行 | `core_open(0xffffffff, CHOOSE_BY_CAP)` → `core_process` | core 在 ctx 里缓存；每次调用 `core_process` |
| 读输出 | 输出 buffer `BPU_MEM_INVALIDATE` 后写文件 | 首个 OUT buffer `INVALIDATE`；拷贝版再 `memcpy` 给调用方，ext 版由调用方直接读 |
| 释放 | 未显式释放（进程退出回收） | `s600_reset` 释放 session；`s600_close` 释放 session + `core_close`；所有错误路径清理部分构造的 session |

## 7. 资源管理

- `s600_ctx` 持有：懒打开的 BPU core、一个缓存的 session（task、blob 副本、BPU image、拷贝版数据 buffer 或 ext 模式的调用方指针快照）。
- session 构建失败时会在 `cleanup` 里释放已经分配的部分（`task_free` / `mem_free` / `free`），不会泄漏；旧 session 在新 session 构建前已释放，不会叠加占用 BPU 内存池。
- `s600_reset(ctx)`：只释放 session（含 task/image/拷贝版 buffer），保留已打开的 core；适合原地修改 kernel 后强制重建。
- `s600_close(ctx)`：释放 session 并关闭 core；**长期运行进程应确保退出前调用**（否则资源要等进程退出才回收）。
- `s600_run_ext` 的调用方 buffer 不归库管理：库只读地址用于 patch 和 cache flush，绝不 `free`/`hb_bpu_mem_free`；调用方需在 `s600_close`（或 `s600_reset`）之后才能释放这些内存。
- `s600_bench` 的一次调用内只构建/上传一次，循环只重复 `core_process`，循环结束读回输出并保持 session 缓存。
- 非线程安全；同一进程/多进程对 BPU 的并发访问需要外部串行（本仓库用 `/tmp/bpu_lock.sh`）。多个 `s600_ctx` 各自持有 core 句柄，会各自打开一次 core。

## 8. 板上验证记录

环境：S600 板、gcc 13.3、`/usr/hobot/lib/libbpu` 2.2.15；mul_1x1024 f32 capture（blob 1288 B，image 1376256 B，3 个 4096 B buffer，24 条 patch）；全部命令套 `/tmp/bpu_lock.sh`。

```
$ ./bin/tests/test_runtime
capture: blob=1288 B image=1376256 B spec: nbuf=3 n=1024 img_size=1376256 patches=24
buffers: in0=idx0/4096B in1=idx1/4096B out=idx2/4096B (floats 1024,1024 -> 1024)
[run] rc=0 time=487.3 us
[verify] libs600ops vs mk_run: IDENTICAL (4096 bytes)
[verify] vs CPU a*b: max_abs_err=2.31244e-07, outliers(>1e-4)=0/1024
[sample] out[0..3] = 7.1832 -0.194545 -2.80145 -1.67608  (lib)
[bench] rc=0 iters=200 avg=158.2 us
[repeat] 32 runs: failures/diffs=0, max_time=163.4 us
RESULT: PASS
```

```
$ ./bin/tests/test_runtime_ext
[ext] 1st: rc=0 wall=0.9 ms process=491.5 us
[ext] vs CPU a*b: max_abs_err=2.31244e-07
[ext] 2nd (cached): rc=0 wall=0.2 ms process=180.8 us
[ext] 3rd (new inputs): rc=0 wall=0.2 ms process=164.3 us
[ext] 3rd vs CPU a*b: max_abs_err=1.18999e-07
[run] copy API: rc=0 wall=1.1 ms process=176.2 us
[bench] rc=0 iters=500 avg=158.1 us
[ext] after reset: rc=0 wall=0.5 ms process=176.5 us
RESULT: PASS
```

```
$ python3 examples/py_demo.py
capture: blob=1288 B image=1376256 B  spec: nbuf=3 n=1024 img_size=1376256 patches=24
run   1st: wall=3854.5 ms process=478.6 us  out_size=4096
run   2nd: wall=0.3 ms process=184.9 us  same_out=True
verify vs CPU a*b: max_abs_err=5.12695e-07  out[0..3]=5.83635 0.077818 2.51412 3.47188
bench iters=500 avg=160.0 us  bench_out==run_out: True
```

结论：

- `libs600ops` 拷贝版输出与 `/tmp/mk_run` **逐字节完全一致**（4096/4096 B）。
- 与 CPU `a*b` 的最大绝对误差约 `2.3e-7`（在 f32 预期范围内）。
- 首次调用（`core_open`）wall time 波动较大（本次 0.9 ms–3.9 s，取决于板子/其他负载）；缓存命中后单次调用 wall time 约 0.2–0.3 ms，`core_process` 约 158–165 µs（bench 平均 158–162 µs）。
- `s600_run_ext`（3 个 `hb_bpu_mem_alloc(..., BPU_CACHEABLE)` buffer，零拷贝）与拷贝版输出逐字节一致。
- `s600_run_ext` 第 2 次与第 1 次 wall time 对比验证了 task/core 复用；`s600_reset` 后仍能正确重建。
- Python ctypes 绑定与 C 版结果一致（`bench_out == run_out`）。
- Python `Context.run_ext` + `s600_reset` 也已用 libbpu 直接分配的 BPU 地址验证：`time=490.5 us / process=196.1 us`，与 `ctx.run` 输出逐字节一致；reset 后重建 `time=182.3 us`，仍一致。
- 最终一次全量 `make -j4`（含当时仓库里已出现的 `src/vpu/*.c`）在板端通过，`libs600ops.a` / `libs600ops.so` 和上述测试/示例均重新构建并跑通。

## 9. 限制与后续

- v0.1 只支持一个输出（`idx` 最小的 OUT）；多输出 / workspace 读回暂未暴露（workspace 仍被分配和回填；ext 模式下需调用方在 `bufs` 里提供 workspace 地址）。
- 只支持 `TASK_TYPE_SYNC` 同步任务；未做异步/流水线/多核并行。
- 缓存 key 基于 kernel 字段指针/长度与 ext buffer 指针，不做内容哈希：缓存期间原地修改 kernel 字节需 `s600_reset`。
- `s600_run_ext` 会对全部调用方 buffer 做 CLEAN（未区分只读/只写），`s600_bench` 没有对应的 ext 版本；后续可按需增加 cache 策略参数/`s600_bench_ext`。
- 库只接受内存中的 blob/image/spec 结构，不解析 spec 文本、不读文件（解析放在测试/示例/Python 层）。
- `s600_bench` 的 `avg_us` 包含全部 iters（没有单独的 warmup 统计）；与 `mk_bench` 的 `first` 分开打印不同，但循环部分都是同一 task 重复 `core_process`。
- 错误码只区分成功（0）与失败（-1），原因打印到 stderr。
- 板级初始化（`bpu_lock.sh`、`setup_board.sh`、capture 文件）不在库内处理。
