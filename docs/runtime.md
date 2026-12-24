# s600-ops 运行期（runtime）与 Python 绑定

## 1. 概览

`s600ops` 的 runtime 负责把「静态内嵌的 task blob + image + 补丁表」在内存里拼装成一个可下发的 BPU 任务：

- **板端原生**：只在 aarch64 板子上用 `gcc` 编译，链接 `/usr/hobot/lib/libbpu`；
- **不走 hbdk / hbm / hbrt4**，也不经过 x86 交叉编译；
- **库本身不读任何文件**（`libs600ops` 里没有 `fopen`）：blob / image / buffer 表 / 补丁表都由调用方以内存指针传入；kernel 字节由自研生成器产出，hbdk capture 只当测试 oracle；
- 提供 C API（`include/s600ops.h`）和 Python ctypes 绑定（`python/s600ops/__init__.py`）；
- 除了拷贝版 `s600_run`，还提供**调用方提供缓冲区指针的零拷贝接口 `s600_run_ext` / `s600_run_ext_ex`**（给 TAE / torch_fl 的 host-mapped tensor 用）；
- `s600_ctx` 里缓存 BPU core、最多 256 个按 kernel 缓存的 session（LRU）、EXT 模式下每个 kernel 最多 640 个指针绑定（binding），以及一个 ctx 级 **task 预算（默认 900）**，避免重复 `hb_bpu_core_open`、`task_alloc` 和 `task_pt_config`；超出预算时按 LRU 重绑定/淘汰，task 数不会泄漏；
- **整个进程共享一个 BPU image 分配**（`S600_SHARED_IMAGE_SIZE`，默认 8 MiB）：BPU firmware/libbpu 实际上只认进程里第一个被配置 task 的 image 地址，后续 task 换 image 基址会执行错代码；因此所有 session 的补丁都指向同一个 image 地址，每次运行前把当前 kernel 的 image 字节拷进去并 CLEAN（详见 3.3 / 3.6 / 8.5）。
- **每个 binding 的 blob 副本也放在 BPU 内存里**（`hb_bpu_mem_alloc(..., BPU_CACHEABLE)`）：`hb_bpu_task_pt_config` 对 BPU-resident blob 直接引用，不再为每个 task 分配 4 个 per-core task-data buffer（那会消耗 4 个 fd + 4 个 IOMMU mapping/task，约 250–500 个 task 就把进程 fd/IOMMU 耗尽）；改后 900 个 task 实测可用（详见 3.6 / 8.6）。

核心流程与上级研究仓的 `tools/mk_run.cpp` 一一对应（见第 6 节）。

## 2. 构建

在板子上（`/tmp/so-runtime` 是本次开发用的板端目录）：

```bash
make                              # -> libs600ops.a + libs600ops.so
make bin/tests/test_runtime       # 拷贝版 + mk_run oracle 对比
make bin/tests/test_runtime_ext   # 零拷贝 ext + 多 session/绑定/掩码/多 OUT 测试
make bin/tests/test_runtime_capacity  # 容量/预算/LRU 淘汰/Qwen3 56-handle 模拟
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

缓存容量可在编译期覆盖（`include/s600ops.h`）：

```c
-DS600_MAX_SESSIONS=256  /* ctx 内 session 槽位数，默认 256（LRU 替换） */
-DS600_MAX_BINDINGS=640  /* 每个 EXT session 的 task/blob 绑定数，默认 640 */
-DS600_MAX_TASKS=900     /* ctx 内所有 session 的 task 总数上限，默认 900（低于实测 ~1010 的硬上限） */
-DS600_SHARED_IMAGE_SIZE=8388608  /* 进程级共享 image 字节数，默认 8 MiB（必须 >= 最大 kernel image） */
```

`s600_open` 会把进程的 `RLIMIT_NOFILE` 软限制提高到至少 `4 * S600_MAX_TASKS + 1024`（不超过硬限制；失败只告警）。默认 4624：每个 task 即使走非 BPU blob 路径也最多占 4 个 fd，另留 1024 给 BPU buffer/共享 image/普通文件；若需要更多 fd，调用方可在 `s600_open` 之前自行 `setrlimit`。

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

runtime 在构建 binding 时对 blob 做**深拷贝**再回填，调用方的模板不会被修改；kernels 的指针只需在调用期间有效。buffer 的 `idx` 允许稀疏，回填按 `idx` 索引。

### 3.2 buffer 与输入输出（`s600_run` / `s600_bench`）

- 每个 `bufs[i]` 调 `hb_bpu_mem_alloc(size ? size : 4096, 0)`（与 `mk_run` 的 4096 下限一致）。
- 每次 `s600_run`/`s600_bench` 调用前，所有 buffer 先清零；`usage=S600_USAGE_IN` 的 buffer 按 `idx` 升序依次从 `inputs[0..]` 拷贝 `size` 字节（`inputs[k]` 为 `NULL` 表示保持全零；`ninputs` 必须不少于 IN buffer 个数）。
- `usage=S600_USAGE_OUT`：取 **`idx` 最小的那个 OUT buffer** 作为输出；`output_size` 必须不小于它的 `size`，运行后拷贝其完整 `size` 字节到 `output`（拷贝版语义保持不变）。
- `usage=S600_USAGE_WORKSPACE`：正常分配、清零并参与地址回填，但 v0.1 不对外返回其内容。
- 每个 buffer 写入后执行 `hb_bpu_mem_cache_flush(..., BPU_MEM_CLEAN)`；读出输出前执行 `BPU_MEM_INVALIDATE`。

### 3.3 image

**整个进程只分配一块 image**：首次运行任何 kernel 时用 `hb_bpu_mem_alloc(S600_SHARED_IMAGE_SIZE, 513)` 分配（`513 = BPU_SHARED | BPU_CACHEABLE`，与 `mk_run` 一致；默认 8 MiB，当前树里最大 kernel image 为 3,997,696 B），之后直到进程退出都不释放，保证 image 的 device/host iova 和主机 VA 不变。所有 session 的 `IMGDEV` / `IMGHOST` / `IMGADDR` 补丁都写这块共享 image 的基址 + delta；每次 `s600_run` / `s600_run_ext` / `s600_run_ext_ex` 提交前调用 `shared_image_activate()`：若当前活动 kernel 的 `image` 指针/长度与上次不同，就把 `k->image` 的字节 `memcpy` 进共享 image 并 `CLEAN`。`image_len==0` 时按 4096 B 零页处理。

> 为什么不是每个 session 各自分配 image：实测（见 8.5）BPU 只会用进程里第一个 task 的 image 地址；第二个 task 即使 blob 里补了新的 image iova/host iova，仍会从第一个 image 的地址取指。让所有 task 指向同一 image 地址、只切换其内容，是当前 libbpu 2.2.15 上唯一可靠且能保留多 session/task 缓存的做法。

### 3.4 补丁表（`s600_patch_t`）

| `kind` | 写入宽度 | 写入值 |
|---|---|---|
| `S600_PATCH_CORE` (0) | 4 B | `0` |
| `S600_PATCH_ADDR` (1) | 8 B | buffer 的主机虚拟地址（拷贝版用自己分配的 `hb_bpu_mem_alloc` 返回值；ext 版用调用方给的指针） |
| `S600_PATCH_DEV` (2) | 8 B | buffer 的 `hb_bpu_mem_device_iova(ptr, 0)` |
| `S600_PATCH_HOST` (3) | 8 B | buffer 的 `hb_bpu_mem_host_iova(ptr, 0)` |
| `S600_PATCH_IMGDEV` (4) | 8 B | `image_dev_iova + delta` |
| `S600_PATCH_IMGHOST` (5) | 8 B | `image_host_iova + delta` |
| `S600_PATCH_IMGADDR` (6) | 8 B | image 主机虚拟地址 + delta |

用 `memcpy` 按小端写入（不依赖偏移对齐）。所有 `off`、buffer 下标、`kind` 在分配 BPU 内存之前先校验，非法补丁会直接失败返回。

### 3.5 计时

- 计时用 `CLOCK_MONOTONIC`，只覆盖 `hb_bpu_core_process` 调用（不含分配/拷贝/回填/读回/缓存维护）。
- `s600_run`：`time_us` 为单次 `core_process` 耗时。
- `s600_bench`：同一 task 上连续 `core_process` `iters` 次（`iters >= 1`），`avg_us` 为**全部 iters 次**的平均值；输入只上传一次，输出在最后一次之后读回。
- `s600_run_ext` / `s600_run_ext_ex`：`time_us` 为单次 `core_process` 耗时。
- 失败时向 `stderr` 打印原因并返回 `-1`（`s600_open` 失败返回 `NULL`）。

### 3.6 多 session 缓存、EXT 指针绑定与 task 预算

板端实测固定开销：`hb_bpu_core_open` 约 0.9–4 s（打开 `/dev/bpu_core0..3` 等），`hb_bpu_task_pt_config` 约 **0.35 ms**，一次 task 构建（含 blob 拷贝/回填/`task_alloc`/`pt_config`）约 **0.4–0.6 ms**，而一次 `core_process` 只需约 160 µs；切换一次 1.4MB 共享 image 的 `memcpy`+`CLEAN` 约 **0.09–0.13 ms**。因此 `s600_ctx` 做了三层缓存：

1. **BPU core 句柄**：首次调用时懒打开，之后一直复用，直到 `s600_close`。
2. **session LRU 缓存**（`S600_MAX_SESSIONS`，默认 256 槽）：key 为 `(mode, kernel identity)`，其中 `mode` 是 COPY/EXT，kernel identity 是 `blob/blob_len/image/image_len/bufs/nbufs/patches/npatches` 的指针与长度。每个 session 持有 buffer 元数据，以及：
   - COPY session：自己拥有的 BPU 数据 buffer + 1 个 binding；
   - EXT session：**不拥有**数据 buffer，可以有最多 `S600_MAX_BINDINGS`（默认 640）个 binding。
3. **binding**：`blob_copy`（已回填补丁，**BPU 内存**）+ `task` + 调用方指针快照 `ext_ptrs`。session 构建/查询顺序：
   - 先按 `(mode, kernel)` 查 session（命中计数 `hits`，未命中 `misses` 并新建）；
   - EXT 模式下按**完整 ext 指针集**查 binding：命中直接提交，**不做 `pt_config`**；
   - 未命中且 `nbindings < S600_MAX_BINDINGS` 且 `ctx->ntasks < S600_MAX_TASKS`：新建一个 binding（拷贝/回填 blob + `task_alloc` + `pt_config`，`binding_builds++`）；
   - 否则需要回收已有 task（`rebinds` / `task_evictions` 的计数规则见下）。

**全局 task 预算与淘汰策略**（`S600_MAX_TASKS`，默认 900）：

- `struct s600_ctx` 维护 `ntasks`（所有 session 的 live task 数）和 `clock`（单调 LRU 时间戳）。只有创建/释放 task 时改变 `ntasks`；重绑定复用 task 不改变；任何时刻 `ntasks <= S600_MAX_TASKS`。
- 当新 binding 会超过 `S600_MAX_BINDINGS`（本 session 满）时：选择本 session 的 LRU binding **原地重绑定**（re-patch + `pt_config`，失败则只重建 task，再失败就丢弃该 binding 重来）；`rebinds++`；若同时 `ntasks >= S600_MAX_TASKS`，`task_evictions++`。
- 当本 session 还有槽位但 `ntasks >= S600_MAX_TASKS`（全局预算满）时：在「本 session 的 LRU binding」和「其它 session 的全局 LRU binding」之间取 `last_used` 更旧者（**并列优先本 session**，先检查本 session）：
  - 若选本 session：原地重绑定，`rebinds++`、`task_evictions++`；
  - 若选其它 session：把该 binding 从原 session **摘除并移动**到当前 session，按当前 session 的 kernel 重新 patch blob（`blob_cap` 不足时重新 `hb_bpu_mem_alloc`；`pt_config` 失败则 free 旧 task 重建 task），`task_evictions++`（不计入 `rebinds`，因为跨 kernel）；如果原 session 因此失去最后一个 binding，则整个 session 从缓存移除（`evictions++`）；其 COPY 数据 buffer 一并释放。
  - 说明：严格「无条件先淘汰本 session」会让 Qwen3 的 M=16 新 session 在预算满后永远只有 1 个 binding、每次调用都重绑定（饥饿）；上面按 `last_used` 取全局最旧并在并列时优先本 session，既满足 LRU 语义又避免抖动。
- 若 `pt_config` 在已有 task 上失败：释放旧 task、重新 `task_alloc` 并再次 `pt_config`；若仍失败则释放该 binding（`ntasks` 正确回退），调用方看到失败或重试路径继续。
- task/blob 构建失败时也会尝试淘汰其它 session 后重试；所有错误路径都保证 `ntasks` 不泄漏。

**为什么 blob 副本也放在 BPU 内存**：`hb_bpu_task_pt_config` 对普通 host `malloc` 的 blob 会调用 `hbdk_task_parse` 为每个 core 分配一个 task-data buffer（S600 上 4 个/core，即每个 task 4 个 fd + 4 个 IOMMU mapping）。实测这会在约 250–500 个 task 时耗尽 fd/IOMMU（`hbdk task size is too large` / `Set BPU Core0 IOMMU MAP failed`）。把 `blob_copy` 改为 `hb_bpu_mem_alloc(blob_len, BPU_CACHEABLE)`（`memcpy` + 回填 + `CLEAN` 后传给 `pt_config`）后，`hbdk_task_parse` 直接引用该 BPU blob，**不再为每个 task 分配 task-data buffer**（900 个 task 只需每个 binding 1 个 BPU blob handle）；这是 900 task 预算可行的前提。`blob_copy` 在 binding 释放时 `hb_bpu_mem_free`；跨 kernel 重绑时若 `blob_len` 超过 `blob_cap` 则重新分配。

这套设计直接针对真实负载：

- **Qwen3 decode**：每层 7 个投影（5 个不同 shape）× 28 层交替 → 5–6 个 session 常驻，缓存命中率 100%；
- **Qwen3 TAE 权重**：6 个 TAE kernel、8/56 个权重 handle × 3 组 hi/lo 指针集（M=1 需 591 binding，M=16 再需 591）；默认 `S600_MAX_BINDINGS=640` 让每个 kernel 的 168 个集合全部常驻、`rebinds=0`；总 task 预算 900 让 M=1+M=16 同进程（1182>900）自动在 kernel 间按 LRU 淘汰，数值仍正确（见 8.6 的 Qwen3 模拟）；
- **TAE hi/lo 3-term**：同一个 kernel 的 3 个指针集常驻 binding，steady state 零重绑定。

**image 活动内容**：共享 image 只保存「最近一次被 `s600_run*` 使用的 kernel image」。在多个 kernel 间交替时（如 Qwen3 每层 7 个 shape），每次切换都会把对应 `k->image` 重新拷入并 CLEAN；同一 kernel 连续调用（TAE 一次 matmul 的 3 个 term、`s600_bench` 的 iters）只拷贝一次。

**不可变性约定**：缓存 key 是浅层指针/长度，不做内容哈希；kernel 的 blob/image/bufs/patches 在缓存期间必须保持不变。若原地修改，需调用 `s600_reset(ctx)`（清空全部 session，保留 core 和累计统计，并强制下次运行重新拷贝 image）。

`s600_get_cache_stats(ctx, &stats)` 可读取累计统计（自 `s600_open` 起，`s600_reset` 不清零）：

```c
typedef struct {
    uint64_t hits;           /* session 命中次数 */
    uint64_t misses;         /* session 未命中、新建次数 */
    uint64_t evictions;      /* 被移除的 session 数（session LRU 或失去全部 binding） */
    uint64_t builds;         /* 完整 session 构建次数（buffers + 首个 binding） */
    uint64_t binding_builds; /* 新建 binding 次数（blob+task，含首个） */
    uint64_t rebinds;        /* 同 session 内现有 binding 重绑定次数（re-patch + pt_config） */
    uint64_t task_evictions; /* 因 S600_MAX_TASKS 预算被回收/重用的 task 次数（含跨 session） */
    uint64_t ntasks;         /* 当前 ctx 内 live task 数（与 ctx->ntasks 一致） */
    uint32_t nsessions;      /* 当前缓存的 session 数 */
} s600_cache_stats_t;
```

### 3.7 `s600_run_ext` / `s600_run_ext_ex`（零拷贝）

```c
int s600_run_ext(s600_ctx *ctx, const s600_kernel_t *k,
                 void *const *bufs, size_t nbufs, double *time_us);

int s600_run_ext_ex(s600_ctx *ctx, const s600_kernel_t *k,
                    void *const *bufs, size_t nbufs,
                    uint64_t clean_mask, uint64_t invalidate_mask,
                    double *time_us);
```

- `bufs` **按 buffer idx 索引**：对 `k->bufs` 里的每个描述符，`bufs[idx]` 必须是有效的 BPU 可访问指针；`nbufs` 必须 `>= max(idx)+1`；`k->bufs` 中出现的每个 buffer 都不能为 `NULL`。
- 指针应来自 `hb_bpu_mem_alloc`（flag 0/1 均可）或已注册/映射、能被 `hb_bpu_mem_device_iova`/`hb_bpu_mem_host_iova` 解析的区域。`ADDR` 直接写该主机虚拟地址，`DEV`/`HOST` 写对应 iova（`core_index=0`）。
- 库**不分配、不清零、不拷贝、不释放**这些数据 buffer；只维护进程共享 image（首次调用分配一次）和 task（binding 级）。
- `s600_run_ext`（默认语义）：
  - 提交前对**所有 present buffer** 做 `BPU_MEM_CLEAN`；
  - 提交后对**所有 `S600_USAGE_OUT` buffer** 做 `BPU_MEM_INVALIDATE`（多输出 kernel 也正确）；
  - 调用方直接读 `bufs[out_idx]`。
- `s600_run_ext_ex`（可控缓存维护）：`clean_mask` 的 bit j=1 表示提交前 CLEAN buffer idx j；`invalidate_mask` 的 bit j=1 表示提交后 INVALIDATE buffer idx j。**超出 `nbufs`、不存在的 idx、或 `>=64` 的位一律忽略**（mask 是 64 位；idx>=64 的 buffer 不能被 mask 控制，需要全量 CLEAN/INVALIDATE 时用 `s600_run_ext`）。
- 调用方语义约定：
  - 若用 `clean_mask=0` 跳过某个输入（如常驻 BPU 的权重），调用方必须保证该内存在此之前已被 CLEAN 过、且之后 CPU 不再写它（直到下一次 CLEAN）；TAE 的 `weight_prepare` 正是这样：权重只在准备时 CLEAN 一次，之后每次 `run_ext_ex(..., clean_mask=0, invalidate_mask=1<<out)` 只 invalidate 输出；
  - 若 `invalidate_mask` 没有包含某个 CPU 要读的输出，调用方需要自己 `hb_bpu_mem_cache_flush(..., BPU_MEM_INVALIDATE)`；否则可能读到缓存里的旧值（板上已实测可观察到 stale）。
- 缓存/重绑定语义见 3.6；`s600_run_ext` 与 `s600_run_ext_ex` 共享同一套 session/binding 缓存。

与 TAE / torch_fl 对接的典型用法：

```c
s600_ctx *rt = s600_open();

/* 权重常驻 BPU：weight_prepare 里 CLEAN 一次；每个 term 的指针集固定，
   运行时自动缓存成独立 binding。 */
void *bufs[3] = { b_hi_bpu, a_hi_bpu, out_bpu };
double t_us = 0.0;
s600_run_ext_ex(rt, &kern, bufs, 3,
                0ull,           /* clean_mask=0：B/A 已由调用方 CLEAN */
                (1ull << 2),    /* invalidate_mask：只 invalidate 输出 */
                &t_us);

/* 若之后 buffer 指针变了（超过 S600_MAX_BINDINGS 个集合，或超过
   S600_MAX_TASKS 的 ctx 级 task 预算），库会自动按 LRU 重绑定/跨 session
   淘汰（不重建 image）；也可以 s600_reset(rt) 强制清空。 */
s600_close(rt);
```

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

/* 拷贝版 */
const void *ins[2] = { a, b };
double t_us = 0.0;
s600_run(ctx, &k, ins, 2, out, out_size, &t_us);

/* 零拷贝 + 显式缓存维护 */
void *tensors[3] = { x_bpu, y_bpu, out_bpu };
s600_run_ext_ex(ctx, &k, tensors, 3, 0ull, 1ull << 2, &t_us);

/* 可选：查看缓存统计 */
s600_cache_stats_t st;
s600_get_cache_stats(ctx, &st);

s600_reset(ctx);   /* 丢弃全部缓存 session，保留 core */
s600_close(ctx);
```

测试程序：

- `tests/test_runtime.c`：读取板上 mul 基准 capture，解析 spec 构造 kernel，与 `/tmp/mk_run` 逐字节对比；另验证 CPU `a*b`、bench、32 次重复和错误路径。
- `tests/test_runtime_ext.c`：覆盖 copy API、EXT 基线与 `hb_bpu_mem_alloc(..., BPU_CACHEABLE)` 零拷贝、A/B 指针绑定缓存、超出 binding 槽位的重绑定（验证数据正确与统计计数）、7 个 kernel × 28 层多 session 命中与「reset 每次」旧行为对比、`clean_mask=0`/越界掩码位、多 OUT buffer invalidate（含 stale cache 可观测性验证）和错误路径。

## 5. Python 用法

```python
import s600ops

k = s600ops.Kernel.from_files(
    "/tmp/cap_before.bin", "/tmp/cap_img.bin", "/tmp/cap_spec.txt")
with s600ops.open() as ctx:
    out, t_us = ctx.run(k, [in0_bytes, in1_bytes], out_size=k.output_size())
    out2, avg_us = ctx.bench(k, [in0_bytes, in1_bytes],
                             out_size=k.output_size(), iters=200)

    # 零拷贝（bufs 为按 idx 排列的 BPU 地址 int / ctypes 指针）
    t_ext = ctx.run_ext(k, [bpu_addr0, bpu_addr1, bpu_addr2])
    t_ext2 = ctx.run_ext_ex(k, [bpu_addr0, bpu_addr1, bpu_addr2],
                            clean_mask=0, invalidate_mask=1 << 2)
    print(ctx.cache_stats())   # dict: hits/misses/evictions/builds/binding_builds/rebinds/task_evictions/ntasks/nsessions
    ctx.reset()
```

- `s600ops.open()` 返回 `Context` 并设为模块默认上下文；`Context` 支持 `with`。
- 模块级提供 `run` / `bench` / `reset` / `close`；`Context` 上提供 `run` / `bench` / `run_ext` / `run_ext_ex` / `cache_stats` / `reset` / `close`。
- `Kernel` 可由 `(blob, image, bufs, patches)` 直接构造，或用 `Kernel.from_spec(blob, image, spec_text)` / `Kernel.from_files(...)`（只有这层会读文件）。
- `Kernel` 持有 ctypes 数组，保证 C 调用期间指针有效；结构体布局与 `include/s600ops.h` 一致（`BufDesc` 24 B、`PatchDesc` 24 B、`KernelStruct` 72 B、`CacheStats` 72 B）。
- 可运行 demo：`python3 examples/py_demo.py`。

## 6. 与 `tools/mk_run.cpp` 的对应

| 步骤 | `tools/mk_run.cpp` | `src/runtime.c` |
|---|---|---|
| 分配 buffers | 每个 spec buf：`hb_bpu_mem_alloc(size ?: 4096, 0)` | 拷贝版同；ext 版不分配（用调用方指针） |
| 填输入 | 全量 `memset` 0；usage=1 按序读文件 | 拷贝版每次清零并按 `idx` 升序 `memcpy` 调用方输入（NULL 则保持 0）；ext 版不拷贝 |
| image | `hb_bpu_mem_alloc(img_size, 513)` + `memcpy` | 进程级共享 image（`S600_SHARED_IMAGE_SIZE`，默认 8MiB）分配一次；每次切换活动 kernel 时 `memcpy` + CLEAN（同一 kernel 连续调用不重复拷贝） |
| flush | 每个 buffer + image：`BPU_MEM_CLEAN` | 拷贝版每次对数据 buffer；ext 默认对全部 buffer，`ext_ex` 按 `clean_mask`；image 在拷入共享 image 后 CLEAN（切换 kernel 时） |
| 回填 | 遍历字段表写 core/addr/dev/host/imgdev/imghost | 同（写 binding 的 BPU 内存 blob 副本，用 `memcpy` + CLEAN；支持 IMGADDR） |
| 建任务 | `task_alloc(TASK_TYPE_SYNC)` → `task_pt_config(blob)` | 每个 binding 一次并缓存；指针变化优先复用 binding；binding 槽满或超过 `S600_MAX_TASKS` 预算时按 LRU 重绑定/跨 session 淘汰 |
| 开核/执行 | `core_open(0xffffffff, CHOOSE_BY_CAP)` → `core_process` | core 在 ctx 里缓存；每次调用 `core_process` |
| 读输出 | 输出 buffer `BPU_MEM_INVALIDATE` 后写文件 | 拷贝版 invalidate 首个 OUT 并拷回；ext 默认 invalidate 全部 OUT，`ext_ex` 按 `invalidate_mask` |
| 释放 | 未显式释放（进程退出回收） | `s600_reset` 释放全部 session；`s600_close` 释放 session + `core_close`；所有错误路径清理部分构造对象 |

## 7. 资源管理

- `s600_ctx` 持有：懒打开的 BPU core、最多 `S600_MAX_SESSIONS`（默认 256）个 session（LRU 替换）、`ntasks`（当前 live task 数，上限 `S600_MAX_TASKS` 默认 900）、累计统计。
- 进程级：**一块共享 image**（`S600_SHARED_IMAGE_SIZE`，默认 8 MiB），首次运行分配，直到进程退出才释放（`s600_reset`/`s600_close` 都不释放，以保证 firmware 侧 image 地址不变）；所有 `s600_ctx` 共享它。
- 每个 session 持有：buffer 元数据；COPY session 还持有自己的 BPU 数据 buffer；每个 binding 持有 **BPU 内存 blob 副本** + task（+ EXT 指针快照）。因此默认配置下最多 900 个 task/blob 对（约 900 个 BPU blob handle，最小按页分配，约 3.6 MiB；加上 task 自身开销）。
- 构建失败时在内部释放已分配部分（含 `ntasks` 回退）；session 满时按 LRU 释放（释放其全部 binding/task）；binding 满或 task 预算满时按 LRU 重绑定/跨 session 淘汰（不触碰共享 image）；若原 session 因此失去最后一个 binding，则移除该 session；若构建/绑定创建因资源不足失败，会尝试淘汰其它 session 重试。
- `s600_reset(ctx)`：释放全部 session（全部 binding/task + COPY buffer），`ntasks` 归零，保留 core、共享 image 与统计；同时清空活动 image 标记，下次运行重新拷贝 kernel image。
- `s600_close(ctx)`：释放全部 session 并关闭 core；共享 image 保留到进程退出（若进程还会创建新 ctx，直接复用同一地址）。
- `s600_open` 会尝试把进程 `RLIMIT_NOFILE` 软限制提高到 `4 * S600_MAX_TASKS + 1024`（不超过硬限制）；若失败只打印告警。
- `s600_run_ext`/`s600_run_ext_ex` 的调用方 buffer 不归库管理：库只读写其地址，绝不 `free`/`hb_bpu_mem_free`；调用方需在 `s600_reset`/`s600_close` 之后才能释放这些内存（或使用 `s600_reset` 后再释放）。
- 内存/任务数上限：默认 256 session × 640 binding，同时受 ctx 级 `S600_MAX_TASKS=900` 约束（`ntasks` 永不超限、无泄漏）；若 BPU task/内存紧张可编译期调小 `S600_MAX_SESSIONS` / `S600_MAX_BINDINGS` / `S600_MAX_TASKS`（`S600_MAX_BINDINGS=1` 即退化为「每次指针变化原地重绑定」）。
- 非线程安全；并发访问需要外部串行（本仓库用 `/tmp/bpu_lock.sh`）。多个 `s600_ctx` 各自打开 core 和自己的 session 缓存，但共享同一进程级 image（所以跨 ctx 交替 kernel 也能正确工作）；因此同一进程里不要并行跑两个 ctx。
- 跨进程互不影响；每个进程首次运行都会分配自己的 8 MiB 共享 image。

## 8. 板上验证记录

环境：S600 板、gcc 13.3、`/usr/hobot/lib/libbpu` 2.2.15；全部命令套 `/tmp/bpu_lock.sh`。以下「改前/改后」使用**同一份 TAE 源码**（新 TAE 已使用 `s600_run_ext_ex`），仅替换 runtime：改前为旧 runtime（单 session，带一个 `s600_run_ext_ex` 兼容 shim，忽略 mask 并转调旧 `s600_run_ext`），改后为当前 runtime（多 session + binding 缓存 + 进程级共享 image）。

### 8.1 runtime 单元/集成测试

```
$ ./bin/tests/test_runtime          # 拷贝版（mk_run oracle）
[run] rc=0 time=494.0 us
[verify] libs600ops vs mk_run: IDENTICAL (4096 bytes)
[verify] vs CPU a*b: max_abs_err=2.31244e-07, outliers(>1e-4)=0/1024
[bench] rc=0 iters=200 avg=157.7 us
[repeat] 32 runs: failures/diffs=0, max_time=178.0 us
RESULT: PASS

$ ./bin/tests/test_runtime_ext      # 多 session / 绑定 / 重绑定 / 不同 image / 多 ctx / mask / 多 OUT
[ext] 1st: rc=0 wall=1.0 ms process=494.1 us
[ext] 2nd (cached): rc=0 wall=0.2 ms process=182.2 us
[ext] 3rd (new inputs): rc=0 process=163.4 us
[bind] A->B->A: hits+3 misses+0 builds+0 binding_builds+1 rebinds+0
[bind-time] same-ptr=158.57 us/call, A/B-cached-bindings=159.98 us/call
[rebind] 6 sets with 4 binding slots: builds+1 binding_builds+4 rebinds+2 evictions+0
[rebind-time] full-binding cycle (6 sets, 4 slots): 534.10 us/call; rebinds+100 builds+0 binding_builds+0
[multi] warmup 7 kernels: 2.62 ms, sessions=7 builds=11 misses=11
[multi] 7x28 after (cached): 31.38 ms (160.1 us/call); hits+196 misses+0 builds+0 evictions+0
[multi] 7x28 before (reset each call): 135.48 ms (691.2 us/call)
[multi] speedup=4.32x; session rebuild ~531.1 us/call; hit-rate after warmup=100% (196/196)
[vpu-multi] 5 distinct-image kernels x 28 rounds: 27.29 ms, all outputs numerically verified
[mask] clean_mask=0 (caller cleaned inputs): rc=0 process=179.9 us err=2.37055e-07
[mask] out-of-range bits ignored: rc=0 err=4.41933e-07
[multi-out] default run_ext: rc=0 out3 vs CPU err=4.6978e-07 (idx2 first OUT, idx3 written+OUT)
[multi-out] invalidate_mask=0: out3[0]=-0.623784 (old=-0.623784 new=0.15744) stale_observable=1
[multi-out] after manual invalidate: out3 vs CPU err=2.37579e-07
[multi-out] mask bit3 invalidate: out3 vs CPU err=2.37579e-07
RESULT: PASS
```

> 注：8.1 中 `[rebind] ... binding slots` 段落在编译期 `S600_MAX_BINDINGS <= 14` 时运行；默认 `S600_MAX_BINDINGS=640` 会跳过该段并打印 `[rebind] skipped`，相应的强制重绑/预算淘汰由 `test_runtime_capacity`（8.6）覆盖。以下为 8.1 在旧默认值下记录的输出，其余断言在默认值下同样通过。

要点：

- **不同 image 的多 session 数值验证**：新增 5 个同 shape（1024 f32）但 image 不同的 VPU kernel（add/sub/mul/max/min），ext 路径 28 轮与 copy 路径 3 轮逐次与 CPU 期望值比对；另做两个 `s600_ctx` 交替运行不同 kernel 的数值校验。这是 8.5 回归的回归测试。
- **session 构建/重建**：7 个独立 kernel 的 warmup 共 2.62 ms（约 0.37 ms/个，含 task 构建 + 首次 process；image 为共享 image，仅在首次/切 kernel 时拷贝）；「每次 reset 再调用」约 691 µs/call（含重新拷贝 1.4MB image + 重建 session + process）。
- **binding 命中**：A/B 两组指针交替（均已在 4 个 binding 槽内）平均 160.0 µs/call，与同一指针 158.6 µs/call 持平，没有可测的重绑定开销。
- **重绑定**：指针集数量超过 binding 槽位后每次调用触发 LRU 重绑定（re-patch + `pt_config`），534.1 µs/call；相对 binding 命中（~160 µs）额外约 374 µs/次，主要就是 `hb_bpu_task_pt_config`（约 0.34 ms）。
- **多 session 命中率**：7 kernel × 28 层 = 196 次调用，warmup 后 **196/196 hit（100%）**，0 miss / 0 rebuild / 0 eviction；受共享 image 切换拷贝影响，cached 从 165 µs/call 变为 160 µs/call（同 image 的 7 个合成 kernel 不触发拷贝）。
- **多 OUT invalidate**：构造 2 个 OUT（idx2 未写、idx3 被写）的 kernel；`stale_observable=1` 证明缓存旧值可观测，默认 `s600_run_ext` 会 invalidate 所有 OUT（idx3 读出正确新值），`invalidate_mask=0` 可复现 stale，`mask bit3` 精确恢复正确；`mask bit2`（未写的 OUT）不会误 invalidate idx3。
- **`clean_mask=0`**：输入由调用方预先 CLEAN 后，`run_ext_ex(..., clean_mask=0, invalidate_mask=1<<out)` 结果正确（误差 2.37e-7），验证了权重常驻不重复 flush 的路径。

### 8.2 TAE Qwen3 micro-bench：7 个投影 shape × 28 层（M=1，196 次 matmul = 588 次 kernel 提交）

`tests/test_tae_mm_f16_seq 1 28 0`，改前/改后同 TAE 源码：

| 模式 | runtime | wall | 每次 matmul | device 合计 |
|---|---|---|---|---|
| `S600_TAE_MM_MODE=ext` | 改前（旧 runtime） | 547.322 ms | 2.792 ms | 110.158 ms |
| `S600_TAE_MM_MODE=ext` | **改后（新 runtime）** | **126.032 ms** | **0.643 ms** | 102.934 ms |
| `S600_TAE_MM_MODE=auto`（投影走 copy） | 改前 | 397.348 ms | 2.027 ms | 104.813 ms |
| `S600_TAE_MM_MODE=auto`（投影走 copy） | **改后** | **259.738 ms** | **1.325 ms** | 103.673 ms |

- `ext` 模式提升 **4.34×**（547.3 → 126.0 ms）；相对修复 image 问题之前的 107.7 ms 多出的约 18 ms 是 196 次 shape 切换时共享 image 的 `memcpy`+CLEAN 开销（每次约 0.09 ms），device 时间基本不变（102.9 ms）。
- `auto` 模式（小 shape 走 copy）提升 **1.53×**：多 session 缓存消除了 5 个 shape 交替时的 session 重建（copy 路径本身语义未变），并叠加了共享 image 的切换拷贝。

含 lm_head 的整 token 版本（`1 28 1`，auto）：

| runtime | 7 投影 wall | lm_head first wall / dev | 合计 wall |
|---|---|---|---|
| 改前 | 403.029 ms | 16.208 ms / 4.534 ms | 419.237 ms |
| **改后** | **260.482 ms** | **5.283 ms / 4.492 ms** | **265.766 ms** |

lm_head 从 16.208 ms 降到 5.283 ms（约 3.1×），wall 贴合 device 时间；这同时体现了 ext binding 缓存（3 个 term 不再重建/重绑定）、共享 image 和 `clean_mask=0`（不再 flush 3×155MB 权重）。

### 8.3 单 shape 1024×1024 M=1：copy vs ext

`tests/test_tae_mm_f16 1 1024 1024 5`，同 TAE 源码、同板子状态：

| 模式 | 改前 wall | **改后 wall** | device |
|---|---|---|---|
| `copy`（`s600_run`） | 0.836 ms | **0.839 ms** | 0.501 ms |
| `ext`（`s600_run_ext_ex`） | 2.702 ms | **0.516 ms** | 0.486 ms |

改后 ext 比 copy 更快（0.516 ms vs 0.839 ms）；改前 ext 比 copy 慢约 3.2×（与 TAE 之前观测到的 3.15 ms vs 0.83 ms 一致）。

### 8.4 其它测试与 Python 绑定

```
$ ./bin/tests/test_tae_shapes      # mm32 / mm64 / mm128 顺序运行
tae_mm32_si8   n=32   493.7 us  vs sim 6.757e-06  vs fp64 1.428e-02
tae_mm64_si8   n=64   193.2 us  vs sim 6.653e-06  vs fp64 1.377e-02
tae_mm128_si8  n=128  193.6 us  vs sim 6.683e-06  vs fp64 1.424e-02
PASS

$ ./bin/tests/test_tae_hilo      -> PASS
$ ./bin/tests/test_tae_si8       -> PASS
$ ./bin/tests/test_vpu_f32       -> PASS
$ ./bin/tests/test_vpu_f16       -> PASS
$ ./bin/tests/test_vpu_ops       -> vpu ops: PASS (failures=0)
$ ./bin/tests/test_vpu_shapes    -> vpu shapes: PASS (failures=0)
$ ./bin/tests/test_vpu_large     -> 217 cases, 0 failures / LARGE_OK
$ ./bin/tests/test_tae_mm_f16    -> 全部 12 个 shape (M=1/16) 通过
```

Python 绑定（`Context.run_ext` / `run_ext_ex` / `cache_stats` / `reset`）在共享 image 改动后已在板上复测，结果与之前一致（`run_ext` 约 0.5 ms，`run_ext_ex(clean_mask=0)` 约 0.18 ms，stats 字段正确）。

### 8.5 回归修复：多 image 时第二个 kernel 输出错误

**现象**（严格数值验证 `tests/test_tae_shapes` 时发现）：mm32（第一个 kernel）正常，mm64（第二个）sim relL2 3.58，mm128（第三个）全 0；任何 kernel 作为同进程第二个新建 session 都会错（VPU kernel 也一样）；`ctx2` 里跑 mm64 也错。`-DS600_MAX_SESSIONS=1 -DS600_MAX_BINDINGS=1`、或创建新 session 前释放旧 session 的 image、或先占住第一个 image 让 kernel image 落在别的 iova 时又正常。

**定位过程**（板上 LD_PRELOAD + 反汇编 libbpu / 写包对比）：

- 第二个 task 的 blob 补丁、libbpu 内部为它分配的 BPU task data buffer（`hb_bpu_task_pt_config` 对非 BPU 内存会自动 `hb_bpu_mem_alloc` 一份并拷贝）都带有正确的新 image 地址；`hb_bpu_task_pt_config` 也成功解析了新 image 的 host vaddr。
- 把**第一个 image 的内存**覆盖成第二个 kernel 的 image 字节后，第二个 task 立刻输出正确；只释放旧 task 无效，释放旧 image 让新 image 复用旧 iova 有效。
- 排除项：task handle/句柄复用、`TASK_TYPE_SYNC` vs `TRIG_TASK`（加 `hb_bpu_task_wait`）、core mask（0x1 / 0xffffffff）、`hb_bpu_task_config` vs `pt_config`、image 分配 flag（0/1/512/513）均不能解决。
- 结论：**BPU firmware/libbpu 会锁存/只认本进程第一个被配置 task 的 image 地址**；后续 task 即使 blob 与 task data 里是新的 image 地址，仍然从第一个 image 的地址取指（数据 buffer 的地址补丁仍生效）。因此多 session 各自分配 image（不同 iova）必然出错；同一块大分配里给每个 session 不同 offset 也试过，同样失败（说明被锁存的不只是分配基址）。

**修复**：runtime 改为整个进程只使用**一块固定地址的共享 image**（`S600_SHARED_IMAGE_SIZE`，默认 8 MiB，`hb_bpu_mem_alloc(..., 513)` 一次，直到进程退出不释放，保证 iova/VA 不变）。所有 session 的 `IMG*` 补丁都指向这块共享 image 的基址 + delta；每次运行前 `shared_image_activate()` 在当前活动 kernel 的 `image` 指针/长度变化时把 `k->image` 拷进共享 image 并 CLEAN；`s600_reset` / `s600_close` 清空活动标记但不释放共享 image。这样所有 task 的 image 地址始终相同，同时保留多 session / binding 缓存与 ext 零拷贝。

**新增回归测试**：`tests/test_runtime_ext.c` 增加 5 个同 shape、不同 image 的 VPU kernel（add/sub/mul/max/min）28 轮数值校验、copy 路径数值校验、双 `s600_ctx` 交替不同 image 校验；`test_tae_shapes` 也纳入必跑测试。修复后 `test_tae_shapes`、`test_tae_mm_f16`、`test_tae_mm_f16_seq`、`test_runtime`、`test_runtime_ext`、`test_tae_hilo`、`test_tae_si8` 以及 `test_vpu_f32/f16/ops/shapes/large` 全部 PASS。

### 8.6 容量上限、task 预算与 Qwen3 56-handle 模拟

背景：真实 Qwen3 每层 7 个投影对应 6 个 TAE kernel；k/v 各 28 个权重、gate/up 各 28 个、q/o/down 各 28 个、lm_head 1 个，每个权重 3 组 hi/lo 指针集 → M=1 共 **591** 个 binding，M=16 再需 **591**，合计 1182 个 task，超过 `hb_bpu_task_alloc` 的同进程 ~1010 上限。默认 `S600_MAX_SESSIONS=256`、`S600_MAX_BINDINGS=640`、`S600_MAX_TASKS=900` 下的板测结果：

`./bin/tests/test_runtime_capacity`（默认编译选项）：

```
capacity config: S600_MAX_SESSIONS=256 S600_MAX_BINDINGS=640 S600_MAX_TASKS=900

== a) single kernel x 200 pointer sets ==
  [stats after-200       ] hits=199 misses=1 builds=1 binding_builds=200 rebinds=0 task_evictions=0 evictions=0 nsessions=1 ntasks=200
  [stats after-rerun-200 ] hits=399 misses=1 builds=1 binding_builds=200 rebinds=0 task_evictions=0 evictions=0 nsessions=1 ntasks=200
  [stats after-reset     ] hits=399 misses=1 builds=1 binding_builds=200 rebinds=0 task_evictions=0 evictions=0 nsessions=0 ntasks=0

== b1) single kernel x 1500 pointer sets ==
  [stats after-1500      ] hits=1499 misses=1 builds=1 binding_builds=640 rebinds=860 task_evictions=0 evictions=0 nsessions=1 ntasks=640

== b2) two kernels x 600 pointer sets (global task budget) ==
  [stats after-1200      ] hits=1198 misses=2 builds=2 binding_builds=900 rebinds=0 task_evictions=300 evictions=0 nsessions=2 ntasks=900

== c) Qwen3-like: 6 kernels x 591 sets, M=1 + M=16 ==
  [stats after-round0    ] hits=1170 misses=12 builds=12 binding_builds=900 rebinds=0 task_evictions=282 evictions=1 nsessions=11 ntasks=900
  [stats after-round1    ] hits=2340 misses=24 builds=24 binding_builds=900 rebinds=0 task_evictions=1464 evictions=13 nsessions=11 ntasks=900

== d) 100 distinct kernel sessions ==
  [stats after-100       ] hits=0 misses=100 builds=100 binding_builds=100 rebinds=0 task_evictions=0 evictions=0 nsessions=100 ntasks=100
  [stats after-200       ] hits=100 misses=100 builds=100 binding_builds=100 rebinds=0 task_evictions=0 evictions=0 nsessions=100 ntasks=100

PASS (failures=0)
```

要点：

- **a**：单 kernel 200 指针集全部常驻；重跑 200 次全是 session/binding 命中（`rebinds=0`、`ntasks=200`）。
- **b1**：单 session 1500 指针集超过每 session 上限 640 后，原地 LRU 重绑定 860 次（`task_evictions=0`，因为 640 < 900 task 预算），数值全对、`ntasks=640`、reset 归零。
- **b2**：两个 kernel 各 600 指针集（600<640，但合计 1200>900）→ 全局预算满后跨 session 淘汰 300 次，`ntasks=900`、`rebinds=0`、无 session 被清空、数值全对；`task_evictions=300`。
- **c**：按真实 Qwen3 的 6 kernel × (56/56/28/28/28/1) 权重 × 3 指针集、M=1(n=1024) 与 M=16(n=2048) 两组共 1182 个指针集交替两轮（2364 次调用），每次输出都与 CPU 参考比对；`ntasks` 恒 ≤900，两轮中预算满后发生 1464 次 task 回收/重用（`task_evictions`）、session 因失去最后一个 binding 被移除 13 次（`evictions`）、所有调用数值正确；`rebinds=0`。`hits+misses=2340+24=2364`，统计自洽；reset 后 `ntasks=0`、`nsessions=0`。
- **d**：100 个不同 kernel session（> 旧默认 64）全部缓存，`evictions=0`、`builds=100`；第二轮 100 次全部 session 命中。

**TAE prepare bench**（当前树 `f8ab819` + 本 runtime；`tests/test_tae_prepare_bench --mm-only`，`S600_TAE_MM_MODE=ext`，8 个权重 handle、flag-0 A/C）：

| 运行 | M=1 per-token wall / dev | M=16 per-token wall / dev | M=1 stats (before→after seq) | 说明 |
|---|---|---|---|---|
| 1 | **127.760 ms** / 106.657 ms | **208.164 ms** / 108.828 ms | hits 525→2298, misses 6, builds 6, binding_builds 45, rebinds 0, task_evictions 0, evictions 0, nsessions 6, ntasks 45 | 未改 bench 原生输出 |
| 2 | 129.189 ms / 108.159 ms | 210.945 ms / 111.223 ms | 同上 | 板端噪声约 ±1.5 ms |
| 3（临时打印新字段） | 128.397 ms / 107.220 ms | 209.465 ms / 109.230 ms | M=1: hits 525→2298, ntasks 45, task_evictions 0；M=16: hits 2817→4590, misses 12, builds 12, binding_builds 90, rebinds 0, task_evictions 0, evictions 0, nsessions 12, ntasks 90 | 在 board 上临时改 `print_cache_stats` 打印 `ntasks/task_evictions`；未改仓库 bench 文件 |

- bench 用 8 个权重 handle，每个 M 组 45 个 binding 集，所以 `ntasks` 只到 45/90、未触发 900 预算；真实 56-handle 的 591/组 ×2 情形由上面的 c 测试覆盖（`ntasks` 顶到 900、`task_evictions` 增长、数值全对）。
- 与 `S600_MAX_BINDINGS=4`（旧默认）相比：旧默认下每个 kernel 的 8 组指针集只能留 4 组，混合 28 层序列会产生大量 rebind；默认 640 下 `rebinds=0`，M=1 ext 从 ~273 ms 回到 ~128 ms、M=16 从 ~368 ms 回到 ~208–210 ms（目标 ~127 / ~210 ms，板端波动范围内）。

**回归结果**（当前树 + 本 runtime，全部套 `/tmp/bpu_lock.sh`）：

| 测试 | 结果 |
|---|---|
| `test_runtime`（需 `/tmp/mk_run`） | `RESULT: PASS` |
| `test_runtime_ext` | `RESULT: PASS`（默认配置下 `[rebind] skipped`，其余全过） |
| `test_runtime_capacity` | `PASS (failures=0)` |
| `test_tae_shapes` | `PASS`（mm32/mm64/mm128 顺序均正确） |
| `test_tae_mm_f16_seq 1 28 0`（M=1，默认 auto） | rc=0，projections wall **123.081 ms** / dev 103.052 ms |
| `test_vpu_ops` | `vpu ops: PASS (failures=0)` |
| `test_vpu_reduce` | `reduce: PASS` / `softmax: PASS` / `REDUCE_TEST_PASS cases=64` |

**踩坑记录（fd / IOMMU）**：改容量时最初仍把 blob 副本放 `malloc`，当 task 数超过 ~250–500 时 `hb_bpu_task_pt_config` 在内部为每个 task 分配 4 个 per-core task-data buffer，先触发 `RLIMIT_NOFILE`（默认软限制 1024）再触发 `Set BPU Core0 IOMMU MAP failed`。逐步验证后确认：① `hb_bpu_task_alloc` + `pt_config`（malloc blob）每 task 占 4 个 fd，`task_free` 会归还；② 把 blob 换成 `hb_bpu_mem_alloc(..., BPU_CACHEABLE)` 后，800 个 task 的 `pt_config` 不再增加 fd、也不消耗 IOMMU mapping；③ 同时 `s600_open` 主动把 `RLIMIT_NOFILE` 软限制提到 4624，为每 binding 的 BPU blob handle 和用户 buffer 留余量。两者合起来 900 task 预算才在板上真正可用。

## 9. 限制与后续

- 拷贝版 `s600_run` 仍只返回首个 OUT buffer；多 OUT 目前只在 ext 路径全部 invalidate（应由调用方直接读各 OUT buffer）。
- 只支持 `TASK_TYPE_SYNC` 同步任务；未做异步/流水线/多核并行。
- 缓存 key 基于 kernel 字段指针/长度与 ext 指针值，不做内容哈希：缓存期间原地修改 kernel 字节需 `s600_reset`；若调用方每次都分配全新的 ext 指针（不复用），binding 槽满后会持续重绑定（每次约 0.38 ms），此时可考虑调大 `S600_MAX_BINDINGS` 或复用 buffer。
- 默认 `S600_MAX_SESSIONS=256`、`S600_MAX_BINDINGS=640`、`S600_MAX_TASKS=900` 是为了覆盖 Qwen3（6 个 TAE kernel × 56 权重 × 3 指针集 = 591 binding/M，M=1+M=16 共 1182）+ torchfl 40+ op（~100 sessions）；默认每 binding 多一个 BPU blob handle，900 个最小按页约 3.6 MiB。可用编译宏调小（`S600_MAX_BINDINGS=1` 即严格的一次绑定/重绑定模型）。
- `S600_MAX_TASKS` 是 **每个 `s600_ctx`** 的预算，不是进程级全局上限；同一进程创建多个 `s600_ctx` 时各自最多 900 task，硬件 `hb_bpu_task_alloc` 的 ~1010 上限和 fd 可能被多个 ctx 合计超过。torchfl/TAE 单 ctx 使用即可；多 ctx 场景需自行降低 `S600_MAX_TASKS`。
- 只要 `S600_MAX_TASKS` 设得接近 ~1010，就需要依赖 BPU-resident blob 路径（当前实现）和 `RLIMIT_NOFILE` 足够大；若把 `S600_MAX_TASKS` 调得超过硬件 task 上限，失败会打印 `hb_bpu_task_alloc failed` 并返回 -1，不会泄漏计数。
- 共享 image 默认 8 MiB（当前最大 kernel image 3,997,696 B）；若 kernel image 更大需用 `-DS600_SHARED_IMAGE_SIZE=...` 重新编译，否则调用时返回 -1 并打印错误。共享 image 每个进程一份，进程退出前不会归还 BPU 内存。
- 由于共享 image 需要按活动 kernel 切换，多个 kernel 交替时每次切换有一次 `memcpy`+CLEAN（1.4MB 约 0.09–0.13 ms）；同一 kernel 连续调用无此项开销。
- `s600_run_ext_ex` 的掩码是 64 位，只能控制 idx 0..63；idx>=64 的 buffer 需要走 `s600_run_ext` 的全量 CLEAN/OUT-INVALIDATE 或调用方自行维护 cache。
- `s600_bench` 的 `avg_us` 包含全部 iters（没有单独的 warmup 统计）；没有 `s600_bench_ext`。
- 库只接受内存中的 blob/image/spec 结构，不解析 spec 文本、不读文件（解析放在测试/示例/Python 层）。
- 错误码只区分成功（0）与失败（-1），原因打印到 stderr。
- 板级初始化（`bpu_lock.sh`、`setup_board.sh`、capture 文件）不在库内处理。
