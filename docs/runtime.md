# s600-ops 运行期（runtime）与 Python 绑定

## 1. 概览

`s600ops` 的 runtime 负责把「静态内嵌的 task blob + image + 补丁表」在内存里拼装成一个可下发的 BPU 任务：

- **板端原生**：只在 aarch64 板子上用 `gcc` 编译，链接 `/usr/hobot/lib/libbpu`；
- **不走 hbdk / hbm / hbrt4**，也不经过 x86 交叉编译；
- **库本身不读任何文件**（`libs600ops` 里没有 `fopen`）：blob / image / buffer 表 / 补丁表都由调用方以内存指针传入；kernel 字节由自研生成器产出，hbdk capture 只当测试 oracle；
- 提供 C API（`include/s600ops.h`）和 Python ctypes 绑定（`python/s600ops/__init__.py`）；
- 除了拷贝版 `s600_run`，还提供**调用方提供缓冲区指针的零拷贝接口 `s600_run_ext` / `s600_run_ext_ex`**（给 TAE / torch_fl 的 host-mapped tensor 用）；
- `s600_ctx` 里缓存 BPU core、最多 256 个按 kernel 缓存的 session（LRU）、EXT 模式下每个 kernel 最多 640 个指针绑定（binding），以及一个 ctx 级 **task 预算（默认 900）**，避免重复 `hb_bpu_core_open`、`task_alloc` 和 `task_pt_config`；超出预算时按 LRU 重绑定/淘汰，task 数不会泄漏；
- 支持 **异步下发与流语义**：所有 task 用 `TASK_TYPE_TRIG_TASK` 创建，既有同步 API 立即 `task_wait`，新增 `s600_stream` + `s600_run_ext_async` / `s600_run_async` + `s600_stream_sync` / `s600_ctx_sync`；同一 image 的连续任务直接入硬件队列，image 变化时先 drain 前序任务（详见 3.8 / 8.7）；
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
make bin/tests/test_runtime_async  # 异步/stream/ring/依赖/预算 + Qwen3-like 混合序列基准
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
-DS600_MAX_INFLIGHT=256  /* 每个 ctx 异步队列最大 in-flight 任务数；超过时自动 drain 最旧任务 */
-DS600_COPY_RING_SLOTS=4 /* s600_run_async 每个 kernel 的 copy ring 槽数（每槽独立 session/device buffer/task） */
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

- 计时用 `CLOCK_MONOTONIC`。任务统一以 `TASK_TYPE_TRIG_TASK` 创建；同步 API 在 `hb_bpu_core_process` 后立即 `hb_bpu_task_wait`（阻塞语义不变），计时覆盖 `core_process + task_wait`（不含分配/拷贝/回填/读回/缓存维护）。
- `s600_run`：`time_us` 为单次提交+等待耗时。
- `s600_bench`：同一 task 上连续提交+等待 `iters` 次（`iters >= 1`），`avg_us` 为**全部 iters 次**的平均值；输入只上传一次，输出在最后一次之后读回。因任务类型改为 TRIG_TASK，这个值现在包含 `task_wait`（实测与旧 TASK_TYPE_SYNC 的 `core_process` 阻塞时间基本一致）。
- `s600_run_ext` / `s600_run_ext_ex`：`time_us` 为单次提交+等待耗时。
- 异步 API 本身不返回单次耗时；可用 stream sync 前后的 wall time 衡量。
- 失败时向 `stderr` 打印原因并返回 `-1`（`s600_open` 失败返回 `NULL`）。

### 3.6 多 session 缓存、EXT 指针绑定与 task 预算

板端实测固定开销：`hb_bpu_core_open` 约 0.9–4 s（打开 `/dev/bpu_core0..3` 等），`hb_bpu_task_pt_config` 约 **0.35 ms**，一次 task 构建（含 blob 拷贝/回填/`task_alloc`/`pt_config`）约 **0.4–0.6 ms**，而一次 `core_process` 只需约 160 µs；切换一次 1.4MB 共享 image 的 `memcpy`+`CLEAN` 约 **0.09–0.13 ms**。因此 `s600_ctx` 做了三层缓存：

1. **BPU core 句柄**：首次调用时懒打开，之后一直复用，直到 `s600_close`。
2. **session LRU 缓存**（`S600_MAX_SESSIONS`，默认 256 槽）：key 为 `(mode, kernel identity)`，其中 `mode` 是 COPY/EXT，kernel identity 是 `blob/blob_len/image/image_len/bufs/nbufs/patches/npatches` 的指针与长度。每个 session 持有 buffer 元数据，以及：
   - COPY session：自己拥有的 BPU 数据 buffer + 1 个 binding；
   - EXT session：**不拥有**数据 buffer，可以有最多 `S600_MAX_BINDINGS`（默认 640）个 binding。
3. **binding**：`blob_copy`（已回填补丁，**BPU 内存**）+ `task`（`TASK_TYPE_TRIG_TASK`）+ 调用方指针快照 `ext_ptrs` + `inflight` 标记/稳定 id。session 构建/查询顺序：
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

### 3.8 异步下发与流（`s600_stream`）

接口（`include/s600ops.h`）：

```c
typedef struct s600_stream s600_stream;

s600_stream *s600_stream_create(s600_ctx *ctx);
int s600_stream_destroy(s600_stream *st);   /* 先等该 stream 已提交任务完成 */
int s600_stream_sync(s600_stream *st);      /* 等该 stream 到当前提交点 */
int s600_ctx_sync(s600_ctx *ctx);           /* 等 ctx 所有 stream 的任务 */

int s600_run_ext_async(s600_stream *st, const s600_kernel_t *k,
                       void *const *bufs, size_t nbufs,
                       uint64_t clean_mask, uint64_t invalidate_mask);
int s600_run_async(s600_stream *st, const s600_kernel_t *k,
                   void *const *inputs, size_t ninputs,
                   void *out, size_t out_size);
```

**运行机制**

- 每个 task 用 `TASK_TYPE_TRIG_TASK` 创建；`hb_bpu_core_process` 只入队（实测约 10–15 µs 返回），完成由 `hb_bpu_task_wait` 等待。同步 API（`s600_run*`/`s600_bench`）在提交后立即等待，因此前后行为对调用者完全兼容。
- 一个 ctx 有一条**全局 FIFO 提交队列**（所有 stream 共用；单硬件核）。每个 stream 记录自己最后一次提交的全局序号 `last_seq`；`s600_stream_sync(st)` 等待全局队列推进到 `last_seq`（可能顺带等到了其它 stream 更早提交的任务）；`s600_ctx_sync(ctx)` 等待整条队列排空。状态：`ctx->jobs_head/tail`、`next_seq/drained_seq`、`ninflight`；每个 binding 有 `inflight`，每个 job 记录 task、session、binding id、ext 的 `invalidate_mask` 或 copy 的 `out`。
- **同一 image 连续任务直接入队**：同 stream 内 A 写 buffer、B 读同一 buffer 的依赖链在一次 `sync` 前全部入队；板测确认同 image 的 TRIG_TASK 在单核队列上按提交顺序执行（8.7 的 A→B 依赖测试 10/10）。
- **image 切换**：在 `s600_run_ext_async` / `s600_run_async` 中，如果 `k->image` 与当前共享 image 的活动 image 不同，先 drain 整个 ctx 的 in-flight 队列（等所有前序 task 完成），再 `memcpy`+CLEAN 新 image，然后入队。这是必须的：共享 image 地址被所有 task 引用，提前覆盖会让前面尚未执行的 task 用错 image（8.7 有反例）。因此跨 kernel 交替时每个 image 组边界会串行化；同一 image 组内的任务可以排队。
- **队列深度**：最多 `S600_MAX_INFLIGHT`（默认 256）个 in-flight job；达到上限时 enqueue 会先完成最旧任务再继续。板测 128 个任务可连续入队不阻塞；默认 256 在硬件 task 预算 900 内，并保证预算满时总有 idle binding 可回收。
- **binding/task 复用与 in-flight**：
  - 同一 task handle 不会在 in-flight 时重复提交（板测发现同一 task 连续提交两次、第二次 wait 会返回 `rc=-4`）。
  - EXT 精确指针集命中时若该 binding 空闲则直接提交；若该指针集仍在 in-flight，先找同 session 里空闲的同指针集 binding，没有则 `drain` 到该 task 完成后复用原 binding（因此同一指针集连续提交是**串行且正确**的，最终结果取最后一次）。
  - 新 binding 分配/淘汰永远跳过 in-flight binding；session 淘汰跳过含 in-flight binding 的 session；预算满且没有空闲可回收 binding 时先 drain 最旧任务再重试。EXT 的 in-flight 任务被 `reset`/`close`/`destroy` 前都会先 drain，不会释放正在执行的 task。
- **copy 路径 ring**：`s600_run_async` 的输入在**调用返回前**拷贝进内部槽的 device buffer（所以调用者可立即复用输入数组）；`out` 在任务完成（sync/drain）时写回，因此 `out` 必须保持有效到 sync。每个 kernel 最多 `S600_COPY_RING_SLOTS`（默认 4）个槽，每槽是一个独立缓存的 COPY session（独立 device buffer + task）；4 个槽都忙时，enqueue 会等待最旧在飞任务完成并复用其槽。槽在 ctx session 缓存中（受 `S600_MAX_SESSIONS`/`S600_MAX_TASKS` 约束），异步 copy 用到的 kernel 最多占 4 个 session。
- **ext 缓存维护**：`clean_mask` 在 enqueue 前立即执行；`invalidate_mask` 延迟到任务完成（drain/sync）时执行。因此调用方在 sync 之前不应读输出，也不应覆盖/复用该任务的输入或输出 buffer。
- **失败处理**：参数校验失败在任何状态修改之前返回 -1；`hb_bpu_core_process` 入队失败时释放 job、binding 不置 in-flight；task wait 失败会报错、退出 stream_sync/ctx_sync 并返回非 0（等待失败的 job 仍会从队列移除并归还 binding/计数，避免卡死；之后不应依赖该任务结果）。

**调用约定（重要）**

1. **同步点之前不要碰 buffer**：`s600_run_ext_async(st, ..., bufs, ...)` 返回后，调用方可以继续准备后续任务，但在 `s600_stream_sync(st)` / `s600_ctx_sync(ctx)` / `s600_stream_destroy(st)` / `s600_reset(ctx)` / `s600_close(ctx)` 之前，不得覆盖/释放/重复使用该任务读写的任何 buffer（除非该 buffer 只被后面的同 stream 任务按顺序使用；torch_fl 负责依赖与 buffer 生命周期）。copy 路径的 `out` 同理。
2. **同步 API 与异步混用**：旧 `s600_run*`/`s600_bench` 在开始时自动 `ctx_sync`（drain 本 ctx 全部异步任务），然后再执行；因此“先 enqueue 若干异步，再调同步 API”是安全的，同步 API 返回时之前 enqueue 的异步结果都已就绪。
3. **多 stream**：同一 ctx 的多个 stream 可以交替入队；执行顺序是全局提交顺序；单个 stream 内保证提交顺序。`stream_destroy` 只等待该 stream 已提交的任务（可能连带完成其它 stream 更早的任务），然后释放 stream；其它 stream 的未完成任务继续有效。
4. **多 ctx**：共享 image 和 BPU core 是进程级资源；**同一时刻只允许一个 ctx 有 in-flight 异步任务**。若 ctx B 有异步任务时在 ctx A 调异步 API 或同步 API，会报错提示先 sync 对方；`s600_ctx_sync` 可清空。普通同步多 ctx 交替（无 in-flight）保持兼容。
5. **reset/close**：`s600_reset` 先 drain 全部异步任务（copy 路径会写回 `out`），再清空 session；`s600_close` 先 drain，再释放所有用户 stream、session、core。用户必须在 `s600_close` 之前持有/销毁自己创建的 `s600_stream`（close 会释放它们，之后 stream 指针失效）。

C 示例：

```c
s600_ctx *ctx = s600_open();
s600_stream *st = s600_stream_create(ctx);

/* 依赖链：A 写 X，B 读 X；同一 image，一次 sync */
s600_run_ext_async(st, &mul, bufs_a, 3, 0ull, 1ull << 2);
s600_run_ext_async(st, &mul, bufs_b, 3, 0ull, 1ull << 2);
s600_run_async(st, &mul, copy_ins, 2, copy_out, 4096);
/* 此时不要读 X/copy_out，也不要覆盖输入 */
s600_stream_sync(st);
/* 这里 X 和 copy_out 才有效 */

s600_stream_destroy(st);
s600_close(ctx);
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

/* 异步：stream 内按提交顺序执行；sync 前不要读输出/覆盖 buffer */
s600_stream *stream = s600_stream_create(ctx);
s600_run_ext_async(stream, &k, tensors, 3, 0ull, 1ull << 2);
s600_run_async(stream, &k, ins, 2, out, out_size);
s600_stream_sync(stream);
s600_stream_destroy(stream);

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
| 建任务 | `task_alloc(TASK_TYPE_SYNC)` → `task_pt_config(blob)` | 每个 binding 以 `TASK_TYPE_TRIG_TASK` 建一次并缓存；指针变化优先复用 binding；binding 槽满或超过 `S600_MAX_TASKS` 预算时按 LRU 重绑定/跨 session 淘汰 |
| 开核/执行 | `core_open(0xffffffff, CHOOSE_BY_CAP)` → `core_process` | core 在 ctx 里缓存；同步 API 提交后 `task_wait`，异步 API 入全局 FIFO 队列，`stream_sync`/`ctx_sync` 等待 |
| 读输出 | 输出 buffer `BPU_MEM_INVALIDATE` 后写文件 | 拷贝版 invalidate 首个 OUT 并拷回；ext 默认 invalidate 全部 OUT，`ext_ex` 按 `invalidate_mask` |
| 释放 | 未显式释放（进程退出回收） | `s600_reset` 释放全部 session；`s600_close` 释放 session + `core_close`；所有错误路径清理部分构造对象 |

## 7. 资源管理

- `s600_ctx` 持有：懒打开的 BPU core、最多 `S600_MAX_SESSIONS`（默认 256）个 session（LRU 替换）、`ntasks`（当前 live task 数，上限 `S600_MAX_TASKS` 默认 900）、累计统计，以及异步提交状态（默认 stream、用户 stream 链表、全局 FIFO job 队列、`next_seq/drained_seq/ninflight`）。
- 进程级：**一块共享 image**（`S600_SHARED_IMAGE_SIZE`，默认 8 MiB），首次运行分配，直到进程退出才释放（`s600_reset`/`s600_close` 都不释放，以保证 firmware 侧 image 地址不变）；所有 `s600_ctx` 共享它。
- 每个 session 持有：buffer 元数据；COPY session 还持有自己的 BPU 数据 buffer；每个 binding 持有 **BPU 内存 blob 副本** + task（+ EXT 指针快照）。因此默认配置下最多 900 个 task/blob 对（约 900 个 BPU blob handle，最小按页分配，约 3.6 MiB；加上 task 自身开销）。
- 构建失败时在内部释放已分配部分（含 `ntasks` 回退）；session 满时按 LRU 释放（释放其全部 binding/task）；binding 满或 task 预算满时按 LRU 重绑定/跨 session 淘汰（不触碰共享 image）；若原 session 因此失去最后一个 binding，则移除该 session；若构建/绑定创建因资源不足失败，会尝试淘汰其它 session 重试。
- `s600_reset(ctx)`：先 `ctx_sync` 完成所有异步任务（copy 路径写回 `out`），再释放全部 session（全部 binding/task + COPY buffer），`ntasks` 归零，保留 core、共享 image、stream 对象与统计；同时清空活动 image 标记，下次运行重新拷贝 kernel image。
- `s600_close(ctx)`：先 `ctx_sync`，再释放所有用户 `s600_stream`、全部 session 并关闭 core；共享 image 保留到进程退出（若进程还会创建新 ctx，直接复用同一地址）。
- `s600_open` 会尝试把进程 `RLIMIT_NOFILE` 软限制提高到 `4 * S600_MAX_TASKS + 1024`（不超过硬限制）；若失败只打印告警。
- `s600_run_ext`/`s600_run_ext_ex` 的调用方 buffer 不归库管理：库只读写其地址，绝不 `free`/`hb_bpu_mem_free`；调用方需在 `s600_reset`/`s600_close` 之后才能释放这些内存（或使用 `s600_reset` 后再释放）。
- 内存/任务数上限：默认 256 session × 640 binding，同时受 ctx 级 `S600_MAX_TASKS=900` 约束（`ntasks` 永不超限、无泄漏）；若 BPU task/内存紧张可编译期调小 `S600_MAX_SESSIONS` / `S600_MAX_BINDINGS` / `S600_MAX_TASKS`（`S600_MAX_BINDINGS=1` 即退化为「每次指针变化原地重绑定」）。
- 非线程安全；并发访问需要外部串行（本仓库用 `/tmp/bpu_lock.sh`）。多个 `s600_ctx` 各自打开 core 和自己的 session 缓存，但共享同一进程级 image；**同一时刻只允许一个 ctx 有 in-flight 异步任务**（其他 ctx 的异步/同步 API 会报错提示先 sync）；普通同步多 ctx 交替仍然可用。同一进程里不要并行跑两个 ctx。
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
- 引入异步改造后（任务类型改为 TRIG_TASK，同步 API 提交后立即 wait）复测：`test_tae_prepare_bench --mm-only` + `S600_TAE_MM_MODE=ext` 两次运行 M=1 wall **127.781 / 130.030 ms**（dev 106.832 / 108.752 ms）、M=16 wall **206.989 / 209.325 ms**（dev 108.824 / 110.623 ms），`bit-identical: f16=yes f32=yes`，`rebinds=0`、`nsessions=12`、`ntasks=90`；与改造前持平/略好。`test_tae_mm_f16_seq 1 28 0` ext 路径 wall **120.3–122.7 ms**（dev 100.4–102.6 ms）。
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

### 8.7 异步/stream 验证与 Qwen3-like 混合序列基准

**可行性实验（直接 libbpu probe、单 kernel VPU mul flag-0 buffer）**

| 场景 | 结果 |
|---|---|
| 同步基线 `TASK_TYPE_SYNC`（K=20） | 平均 **178.1 µs/task** |
| `TASK_TYPE_TRIG_TASK` enqueue 单次 | 首次 35–45 µs，之后 **10–15 µs/call**（立即返回） |
| K=8 enqueue+wait | enqueue 118.9 µs；总 928.5 µs → **116.1 µs/task** |
| K=32 | enqueue 379.5 µs；总 3591.5 µs → **112.2 µs/task** |
| K=64 | enqueue 776.4 µs；总 7256.1 µs → **113.4 µs/task** |
| K=128 | enqueue 1336.6 µs；总 16696.5 µs → **130.4 µs/task**（没有入队失败/阻塞；至少可排 ≥128） |
| `TASK_TYPE_TRIG_CORE` + `core_wait` | 8 个任务按完成顺序逐个返回（等长同 kernel 按提交顺序），总 931.0 µs |
| 同一 task 先 wait 再提交 | 正常（两次 out 均正确） |
| 同一 task 不 wait 连续提交两次 | 两次 `core_process` 都 rc=0，第二次 `task_wait` **rc=-4** → 不能并发复用同一 task handle |
| 同 image 依赖 A→B（A 写 X，B 读 X） | **10/10 正确**（X=6，Z=X×2=12）→ 单核队列按提交顺序执行 |
| 同 core 换 image（mul A 后 add B） | 输出 6（仍是 A 的结果，非 5）→ image 锁存 |
| close/reopen core 或先全 mask 后 mask=1 | 仍输出 6 → **close/reopen 不重置 image latch** |
| 显式 core mask | `core_open` 对 mask=1/2/4/8/3/15 都 rc=0 且 handle=1；但 **mask 不含 bit0**（2/4/8/6/12/14）时 `core_process`+wait rc=0、耗时相同、输出恒为 0；dmesg 出现 `arm-smmu-v3 ... bpu1_smmu` fault；4 个 core 均 power=1/clk=1.5GHz → 目前**只有 core0 能正确执行**，多核真并行暂不可用（记为后续） |
| 共享 image 下切 image 不等前序 | A enqueue 后立即覆盖 B image：wait B=5，wait A=**5**（错误，应为 6）；A wait 完再覆盖 B：A=6、B=5 正确 → **切 image 前必须 drain** |

**`tests/test_runtime_async` 默认配置结果**（`PASS`，failures=0）：

- 依赖链 A→B→C（同一 image，一次 sync）：X=6、Z=12、T=36 正确。
- 同指针集连续入队 4 次（仍在 in-flight）：最终 out=6；不会重复提交同一个 task。
- image 交替 mul/add/mul/add：6/5/20/9 全部正确。
- 可缓存 buffer（`BPU_CACHEABLE`）+ `clean_mask=0x7` / `invalidate_mask=1<<2`：输出 6 正确（验证延迟到完成后的 INVALIDATE）。
- copy ring：连续 16 次 `s600_run_async`（同一 kernel）后一次 sync；enqueue 后把 host 输入改成 99，16 个输出仍为 2,4,...,32 → 输入是在 enqueue 时拷贝、ring 槽复用正确。
- 同步/异步混用：async ext → 同步 `s600_run`（自动 drain）→ async ext + async copy → sync，结果均正确。
- 多 stream：s1/s2 交替；跨 stream image 切换（mul→add→mul）6/5/20 正确；`stream_destroy(s1)` 带 in-flight 时完成 s1 且不破坏 s2 的 pending 任务。
- `stream_destroy` / `reset` / `close` 带 in-flight：都会先完成并写回输出；reset 后 `nsessions=0 ntasks=0`。
- 错误路径（NULL stream/ctx/kernel、nbufs 太小、bufs 为 NULL、copy 输入/输出尺寸不足等）全部返回 -1 且不留下 in-flight；随后正常调用成功。
- 全局 task 预算压力（默认 900/640）：两 kernel 共 916 个指针集（458 mul + 458 add，同一 arena 切分）→ `ntasks=900`、`task_evictions=16`、`rebinds=0`、`nsessions=2`，两组输出（6/5）全部正确；reset 后归零。
- 小配置覆盖验证：`-DS600_MAX_INFLIGHT=8 -DS600_COPY_RING_SLOTS=2 -DS600_MAX_TASKS=32 -DS600_MAX_BINDINGS=16 -DS600_MAX_SESSIONS=16` 重新编译后同一测试仍 `PASS`（`ntasks=32 task_evictions=8 rebinds=16`），验证了队列上限、ring 等待和预算/in-flight 交互。

**Qwen3-like 混合序列同步 vs 异步基准**（`test_runtime_async` 内）：每层 28 次 dispatch、5 个 image 组：TAE mm64 ×12（4 个投影 ×3 hi/lo term，同 image）、TAE mm128 ×6（2 个 bmm/attention 类 matmul ×3 term，同 image）、VPU `mul` ext ×2 + `s600_run_async` copy ×2（同 image）、`exp` ×4、`add` ×2（中间件/softmax/reduce 代理）；28 层/token；每次 enqueue 前模拟 **50 µs host 准备**（共 39.2 ms/token）；3 次重复取平均：

| 模式 | wall/token | 每次 dispatch | 相对同步 |
|---|---|---|---|
| 同步 `s600_run_ext_ex`/`s600_run` | **178.97–180.61 ms** | 228–230 µs | — |
| 异步 `s600_run_ext_async`/`s600_run_async` + 一次 `stream_sync` | **111.26–111.61 ms** | 142 µs | **快 37.8–38.3%（约 68–69 ms/token）** |

统计（一次运行）：sync `hits=3130 misses=6 binding_builds=27 rebinds=0 task_evictions=0 nsessions=6 ntasks=27`；async `hits=3129 misses=7 binding_builds=28 rebinds=0 task_evictions=0 nsessions=7 ntasks=28`（async 多一个 copy ring session；无泄漏/无重绑）。

> 说明：benchmark 直接用静态 `s600_kernel_tae_mm64_si8`/`mm128_si8` 和 VPU 静态 kernel，3-term 是同一 TAE kernel 的 3 个指针集（真实 Qwen3 的 M=1/M=16 56-handle 场景仍由 `test_runtime_capacity` 覆盖）；尚未把 `s600_tae_mm_f16` 高层 wrapper（内部同步 `s600_run_ext_ex`）改造成异步，因此这里测的是 runtime 异步队列本身在这类混排里的收益上限参考。真实 Qwen3 decode 的 TAE 投影若要在客户端异步，需要调用方直接按 3-term 调用 `s600_run_ext_async`（或后续给 TAE 增加 async 接口）。

**回归（最终树，全部套 `/tmp/bpu_lock.sh`，无残留）**

| 测试 | 结果 |
|---|---|
| `test_runtime` | `RESULT: PASS` |
| `test_runtime_ext` | `RESULT: PASS`（默认 640 下 `[rebind] skipped`） |
| `test_runtime_capacity` | `PASS (failures=0)` |
| `test_runtime_async` | `ASYNC TEST PASS` |
| `test_tae_shapes` | `PASS` |
| `test_vpu_ops` | `PASS` |
| `test_vpu_reduce` | `REDUCE_TEST_PASS cases=73` |
| `test_tae_mm_f16_seq 1 28 0`（ext） | rc=0，wall 120.3–122.7 ms / dev 100.4–102.6 ms |
| `test_tae_prepare_bench --mm-only`（ext） | M=1 wall 127.8–130.0 ms / dev 106.8–108.8 ms；M=16 wall 207.0–209.3 ms / dev 108.8–110.6 ms；`rebinds=0`、`task_evictions=0`、`ntasks=90`、bit-identical |

## 9. 限制与后续

- 拷贝版 `s600_run` 仍只返回首个 OUT buffer；多 OUT 目前只在 ext 路径全部 invalidate（应由调用方直接读各 OUT buffer）。
- 异步/stream 已支持：任务统一用 `TASK_TYPE_TRIG_TASK`，单硬件核上一条 FIFO 队列；但**只有 core0 能正确执行**（显式 mask 2/4/8 无输出且触发 bpu1_smmu fault，见 8.7），所以目前没有多核真并行；多 stream 只是逻辑队列，硬件上串行。
- image 切换（不同 kernel）必须 drain 整个 ctx 的前序任务；同一 image 的连续任务才能排队。因此异步收益主要来自同 kernel 组内（TAE 3-term、同一 elementwise/copy kernel 连续调用等）；跨 kernel 交替的组边界仍是同步点。后续若能把多个 kernel 同时放进不同 image（受 image latch 限制）或解决多核，才能进一步流水。
- `s600_run_ext_async`/`s600_run_async` 的调用方必须在 sync 前保持 buffer 有效且不被覆盖；copy 路径的 `out` 和 ext 路径的输入/输出都受此约束（详见 3.8）。同指针集在 in-flight 时再次提交会等待前一个 task（串行），不会并发执行。
- 异步任务上限为 `S600_MAX_INFLIGHT`（默认 256）；超过时 enqueue 会自动 drain 最旧任务（可能阻塞）。板测至少 128 个任务可无阻塞入队；硬件队列真实深度未探到硬上限。
- 同一时刻只允许一个 `s600_ctx` 有 in-flight 异步任务（共享 image/单核）；多 ctx 异步需先 `s600_ctx_sync`。`s600_close` 会释放用户未显式销毁的 `s600_stream`，close 之后 stream 指针失效。
- Python 绑定目前仍只有同步 API（`s600_run*` / `s600_bench`）；异步/stream 先只暴露 C API，后续如需 Python 可加薄封装。
- 缓存 key 基于 kernel 字段指针/长度与 ext 指针值，不做内容哈希：缓存期间原地修改 kernel 字节需 `s600_reset`；若调用方每次都分配全新的 ext 指针（不复用），binding 槽满后会持续重绑定（每次约 0.38 ms），此时可考虑调大 `S600_MAX_BINDINGS` 或复用 buffer。
- 默认 `S600_MAX_SESSIONS=256`、`S600_MAX_BINDINGS=640`、`S600_MAX_TASKS=900` 是为了覆盖 Qwen3（6 个 TAE kernel × 56 权重 × 3 指针集 = 591 binding/M，M=1+M=16 共 1182）+ torchfl 40+ op（~100 sessions）；默认每 binding 多一个 BPU blob handle，900 个最小按页约 3.6 MiB。可用编译宏调小（`S600_MAX_BINDINGS=1` 即严格的一次绑定/重绑定模型）。
- `S600_MAX_TASKS` 是 **每个 `s600_ctx`** 的预算，不是进程级全局上限；同一进程创建多个 `s600_ctx` 时各自最多 900 task，硬件 `hb_bpu_task_alloc` 的 ~1010 上限和 fd 可能被多个 ctx 合计超过。torchfl/TAE 单 ctx 使用即可；多 ctx 场景需自行降低 `S600_MAX_TASKS`。
- 只要 `S600_MAX_TASKS` 设得接近 ~1010，就需要依赖 BPU-resident blob 路径（当前实现）和 `RLIMIT_NOFILE` 足够大；若把 `S600_MAX_TASKS` 调得超过硬件 task 上限，失败会打印 `hb_bpu_task_alloc failed` 并返回 -1，不会泄漏计数。
- 共享 image 默认 8 MiB（当前最大 kernel image 3,997,696 B）；若 kernel image 更大需用 `-DS600_SHARED_IMAGE_SIZE=...` 重新编译，否则调用时返回 -1 并打印错误。共享 image 每个进程一份，进程退出前不会归还 BPU 内存。
- 由于共享 image 需要按活动 kernel 切换，多个 kernel 交替时每次切换有一次 `memcpy`+CLEAN（1.4MB 约 0.09–0.13 ms）；同一 kernel 连续调用无此项开销。
- `s600_run_ext_ex` 的掩码是 64 位，只能控制 idx 0..63；idx>=64 的 buffer 需要走 `s600_run_ext` 的全量 CLEAN/OUT-INVALIDATE 或调用方自行维护 cache。
- `s600_bench` 的 `avg_us` 包含全部 iters（没有单独的 warmup 统计）；没有 `s600_bench_ext`。任务改为 TRIG_TASK 后，`s600_run*`/`s600_bench` 的 `time_us`/`avg_us` 包含 `task_wait` 阻塞时间（与旧的 TASK_TYPE_SYNC 阻塞时间基本一致）。
- 库只接受内存中的 blob/image/spec 结构，不解析 spec 文本、不读文件（解析放在测试/示例/Python 层）。
- 错误码只区分成功（0）与失败（-1），原因打印到 stderr。
- 板级初始化（`bpu_lock.sh`、`setup_board.sh`、capture 文件）不在库内处理。
