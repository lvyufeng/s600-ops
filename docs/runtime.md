# s600-ops 运行期（runtime）与 Python 绑定

## 1. 概览

`s600ops` 的 runtime 负责把「静态内嵌的 task blob + image + 补丁表」在内存里拼装成一个可下发的 BPU 任务：

- **板端原生**：只在 aarch64 板子上用 `gcc` 编译，链接 `/usr/hobot/lib/libbpu`；
- **不走 hbdk / hbm / hbrt4**，也不经过 x86 交叉编译；
- **库本身不读任何文件**（`libs600ops` 里没有 `fopen`）：blob / image / buffer 表 / 补丁表都由调用方以内存指针传入；kernel 字节由自研生成器产出，hbdk capture 只当测试 oracle；
- 提供 C API（`include/s600ops.h`）和 Python ctypes 绑定（`python/s600ops/__init__.py`）；
- 除了拷贝版 `s600_run`，还提供**调用方提供缓冲区指针的零拷贝接口 `s600_run_ext` / `s600_run_ext_ex`**（给 TAE / torch_fl 的 host-mapped tensor 用）；
- 每个 `s600_ctx` **绑定一个 BPU core**（`s600_open()` 绑定 core0；`s600_open_on_core(i)` / `s600_open_multi(n, out)` 可为 core0..3 各建一个 ctx），缓存该 core 的 handle、最多 256 个按 kernel 缓存的 session（LRU）、EXT 模式下每个 kernel 最多 640 个指针绑定（binding），以及一个 ctx 级 **task 预算（默认 900）**，避免重复 `hb_bpu_core_open`、`task_alloc` 和 `task_pt_config`；超出预算时按 LRU 重绑定/淘汰，task 数不会泄漏；
- 支持 **异步下发与流语义**：所有 task 用 `TASK_TYPE_TRIG_TASK` 创建，既有同步 API 立即 `task_wait`，新增 `s600_stream` + `s600_run_ext_async` / `s600_run_async` + `s600_stream_sync` / `s600_ctx_sync`；不同 kernel 的任务可连续进入同一条硬件 FIFO 队列（详见 3.8 / 8.7）；
- **整个进程共享一块 BPU image arena**（`S600_SHARED_IMAGE_SIZE`，默认 64 MiB）：BPU firmware 锁存的是 image 映射基址，而 image 内代码/模板是位置相关的；因此每个 kernel image 按 `s600_reloc_t` 表重定位后放进 arena 里一个固定 slot（默认从非零偏移 `S600_ARENA_START=0x1000` 开始），所有 task 仍指向同一 image 基址，但不同 kernel 可以同时驻留、连续排队，不再需要切图/drain。没有 reloc 表（`reloc==NULL`）的旧 kernel 走 base-0 单 image 兼容路径（详见 3.3 / 3.8 / 8.7）。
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
-DS600_MAX_TASKS=900     /* 每个 ctx 内所有 session 的 task 总数上限，默认 900（低于进程级 ~1016 实测硬上限） */
-DS600_MAX_CORES=4       /* 支持的最大 BPU core 数，默认 4 */
-DS600_SHARED_IMAGE_SIZE=67108864 /* 进程级共享 image arena 字节数，默认 64 MiB（必须 >= 最大 kernel image；分配失败会依次降级到 32/16/8/4 MiB） */
-DS600_ARENA_START=0x1000        /* 第一个 arena slot 的字节偏移，默认 0x1000（非零，确保测试覆盖重定位路径） */
-DS600_ARENA_ALIGN=0x1000        /* slot 对齐（2 的幂，默认 4 KiB） */
-DS600_MAX_INFLIGHT=56   /* 每个 ctx 异步队列最大 in-flight 任务数（默认 56；运行时有效上限=min(此值,56)，见 8.10） */
-DS600_COPY_RING_SLOTS=4 /* s600_run_async 每个 kernel 的 copy ring 槽数（每槽独立 session/device buffer/task） */
```

`s600_open`/`s600_open_multi` 会把进程的 `RLIMIT_NOFILE` 软限制提高到至少 `4 * S600_MAX_TASKS * S600_MAX_CORES + 1024`（不超过硬限制；失败只告警）。默认 15424：每个 task 即使走非 BPU blob 路径也最多占 4 个 fd，另留 1024 给 BPU buffer/共享 image/普通文件；若需要更多 fd，调用方可在 `s600_open` 之前自行 `setrlimit`。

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

### 3.3 image arena 与重定位（`s600_reloc_t`）

**整个进程只分配一块 image arena**：首次运行任何 kernel 时用 `hb_bpu_mem_alloc(S600_SHARED_IMAGE_SIZE, 513)` 分配（`513 = BPU_SHARED | BPU_CACHEABLE`；默认 64 MiB；若 64 MiB 分配失败会依次尝试 32/16/8/4 MiB 并告警），之后直到进程退出都不释放，保证 image 的 device/host iova 和主机 VA 不变。所有 session 的 `IMGDEV` / `IMGHOST` / `IMGADDR` 补丁都写这块 arena 的基址 + 该 kernel 的 slot 偏移 + delta。

- **有 reloc 表的 kernel（`k->reloc != NULL`）**：首次见到该 kernel 元组（session miss）时，runtime 按身份 `(image ptr, image_len, blob ptr, blob_len, reloc ptr, nreloc)` 查找/分配一个 arena slot（默认从 `S600_ARENA_START=0x1000` 开始，4 KiB 对齐），把 `k->image` 拷到 `base + slot`，按 `s600_reloc_t` 表把 image 内的位置相关地址加上 `slot`，再 `CLEAN`。blob 的 `IMG*` 补丁写成 `base + slot + delta`。之后所有 task 的 image 基址都相同，**不同 kernel 之间不再需要 drain 或重拷 image**。slot 身份还附带 image 内容的 64 位快速指纹（SplitMix64 混合；仅在 session miss/刷新时计算，热路径不重算）：同一元组对应内容变化时刷新 slot 内容。
- **重定位编码**（`include/s600ops.h`）：
  ```c
  typedef struct { uint32_t off; uint32_t kind; } s600_reloc_t;
  /* kind 0: word = 0x1??????? | (addr >> 4)  -> (word & 0xF0000000) | ((addr+S)>>4)
     kind 1: word = 0x01?????? | (addr >> 8)  -> (word & 0xFF000000) | ((addr+S)>>8)
     kind 2: word = u32 raw image byte offset -> word += S */
  ```
  `off` 是 image 内 32 位字的字节偏移。VPU 的 call site / command 模板引用用 kind 0/1；TAE 用 kind 0/1（旧的 bmm 占位表 `nreloc=0` 也按 arena 路径处理）。
- **无 reloc 表的 kernel（`k->reloc == NULL`）**：保留旧路径——若当前 base-0 image 不是它，先 drain 整个 ctx 的 in-flight 队列，再把 image 拷到 base 0 并 `CLEAN`，同时把全部 arena slot 标为 invalid；之后其他 arena kernel 的 session 命中时会发现 slot invalid 并在原偏移刷新。Arena 满时新 kernel 也会回退到 base 0（打印告警，正确性不变，但切图重新退化为 drain）。
- `image_len==0` 的兼容路径按 4096 B 零页处理（只用于无 reloc kernel）。

> 为什么不是每个 session 各自分配 image：实测 BPU 锁存的是 image 映射基址；image 内 call 目标/command 模板引用是位置相关的（8.7 的 reloc 探针）。所以不能直接把不同 image 放到不同分配或未重定位的偏移。现在所有 task 仍共用同一 image 基址，但各 kernel 以重定位后的 slot 形式**同时**驻留在 arena 里。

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
2. **session LRU 缓存**（`S600_MAX_SESSIONS`，默认 256 槽）：key 为 `(mode, kernel identity)`，其中 `mode` 是 COPY/EXT，kernel identity 是 `blob/blob_len/image/image_len/bufs/nbufs/patches/npatches` 的指针与长度。**每次命中还校验内容指纹 `kernel_content_hash(k)`**：包含 blob、patches/reloc/bufs 表，以及 `image_len <= S600_SESSION_HASH_MAX`（默认 256KiB）的全部 image 字节；更大的 image 只采样头/尾 64B + 元数据/表（不每 step 全量 hash 大图）。指针地址相同但内容不同（例如 per-weight compact image free 后 malloc 复用同一地址）时不会命中旧 session：空闲旧 session 立即淘汰并按新内容重建。`image_len > S600_SESSION_HASH_MAX` 的镜像在缓存期间须保持存储稳定；若要在同地址换内容，请逐 ctx 调 `s600_kernel_invalidate(ctx, k)` 后再复用。每个 session 持有 buffer 元数据，以及：
   - COPY session：自己拥有的 BPU 数据 buffer + 1 个 binding；
   - EXT session：**不拥有**数据 buffer，可以有最多 `S600_MAX_BINDINGS`（默认 640）个 binding。
3. **binding**：`blob_copy`（已回填补丁，**BPU 内存**）+ `task`（`TASK_TYPE_TRIG_TASK`）+ 调用方指针快照 `ext_ptrs` + `inflight` 标记/稳定 id。session 构建/查询顺序：
   - 先按 `(mode, kernel)` 查 session（命中计数 `hits`，未命中 `misses` 并新建）；
   - EXT 模式下按**完整 ext 指针集**查 binding：命中后先校验缓存 binding 的 DEV/HOST IOVA 是否仍与当前 BPU 映射一致（`binding_iova_stale()`，见 8.11）；一致则直接提交、**不做 `pt_config`**；若调用方 `hb_bpu_mem_free` 后重新 `alloc` 得到相同 CPU VA 但新 IOVA，则自动 `binding_retarget()` 刷新 blob/task（`rebinds++`），而不是使用旧 device 地址；`s600_purge_bindings(ctx)` 可显式清空 EXT binding 缓存；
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

**image 驻留**：有 reloc 表的 kernel 首次注册后，其 image 以重定位后的 slot 形式常驻 arena；之后同一 kernel 的 session 命中直接复用该 slot（只做一次 `slot->valid` 检查，O(1)），不重拷、不重定位、不 drain。多个不同 kernel（如 Qwen3 每层的 5 个 shape）各自占据一个固定 slot，可以连续入队执行。没有 reloc 表的 kernel 仍按 base-0 单 image 逻辑切换，切换一次拷贝一次。

**不可变性约定**：session/binding 缓存 key 先按浅层指针/长度匹配，再校验内容指纹 `kernel_content_hash`（阈值内完整 image；大图只校验元数据/blob/表并采样头尾）。因此小/中 image（<=256KiB，含 compact per-weight w8 kernel）即使释放后 malloc 复用同一地址、内容不同，也**不会**命中旧 session（`tests/test_runtime_cache.c` 覆盖原地改 rodata 的场景）；对 `image_len > S600_SESSION_HASH_MAX` 的镜像，缓存期间必须保持 image 存储稳定，若确需同地址复用不同内容，需逐 ctx 调用 `s600_kernel_invalidate(ctx, k)`（或 `s600_reset(ctx)`）再复用。新 kernel 复用同一 `img` 缓冲但 blob/reloc 指针不同是安全的，会得到独立 slot。
- `s600_kernel_invalidate(ctx, k)`：淘汰 `ctx` 中与 `k` 浅身份匹配的 session（返回淘汰数 >=0；若匹配 session 仍有 in-flight 或 graph pin 则返回 -1 且不淘汰，需先 sync/`graph_destroy`）。用于大 image 同地址被释放/改写的场景；每个曾缓存该 kernel 的 ctx 各调用一次。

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
- 指针应来自 `hb_bpu_mem_alloc`（flag 0/1 均可）或已注册/映射、能被 `hb_bpu_mem_device_iova`/`hb_bpu_mem_host_iova` 解析的区域。`ADDR` 直接写该主机虚拟地址；`DEV`/`HOST` 写 **所属 ctx 的 core 索引**对应的 iova（`s600_open()` 即 core0；`s600_open_on_core(i)` 用 `core_index=i`）；`IMGDEV`/`IMGHOST` 同样按该 core 的共享 image iova 回填。每个 core 有独立 SMMU，必须用对应 core 的 iova，否则 task 会 SMMU fault/输出 0。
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
- **不同 kernel 的任务可以直接连续入队**：有 reloc 表的 kernel 各占 arena 中一个固定 slot，所有 task 的 image 基址相同，因此同一 stream 内 A 写 buffer、B 读同一 buffer 的**跨 kernel** 依赖链也能在一次 `sync` 前全部入队；板测确认单核 TRIG_TASK FIFO 对同 image 不同 kernel 也保序（8.7 的 mul→add→mul 依赖链 6/10/20）。
- **image 放置与切图**：
  - `reloc != NULL`：`session miss` 时 `arena_ensure_kernel` 按身份查/分配 slot；新 kernel 只做 `memcpy`+应用 reloc+CLEAN 到自己的 slot，**不 drain 其他 in-flight kernel**。同一元组内容指纹变化时在**原 slot 偏移**刷新（绑定 blob 的 `IMG*` 偏移不变），只有该 slot 或 legacy base-0 仍有 in-flight 时才 drain。
  - `reloc == NULL`：走旧 base-0 单 image 路径；同 legacy image 仍在 base-0 时可直接入队，否则 drain 整个 ctx 后拷贝并要求 arena 后续重新刷新。
  - `arena` 满（默认 64 MiB 足够；小配置回退时）：当前新 kernel 回退 base-0（drain + copy + 失效全部 slot），正确性保持但退化为旧切图性能。
  - 无 reloc 的 legacy image 与 arena 可交错：legacy 写入会让所有 arena slot invalid，arena kernel 的 session 命中会刷新 slot；arena 写入若覆盖 base-0 区域则让 legacy 失效；必要时按 slot/legacy 的 in-flight 计数 drain，保证不会在 task 使用中覆盖 image。
- **进程级 task 预算（2026-06 修复，重指针集场景）**：`hb_bpu_task_alloc` 是**进程级 ~1010–1016 live task 上限**，仅靠 per-ctx `S600_MAX_TASKS=900` 无法阻止多 ctx 累计超限：此前 4 个 ctx 各 56 个每步新指针集在总 task=1016 时每个新 binding 先 `hb_bpu_task_alloc` 失败（rc=-3，打印大量错误、耗时反升），再回退 retarget。现在 `binding_task_alloc/free` 原子维护进程级 `g_live_tasks`，分配前同时检查 per-ctx 900 和 **全局 `S600_MAX_TASKS_GLOBAL=1000`**（可用 `-D` 覆盖）；任一预算满时不再调用 `hb_bpu_task_alloc`，而是走已有 LRU 复用/retarget 已有 free binding（同 session 或同 ctx 其它 session；`task_evictions` 计入）。单 ctx 仍最多 900 task；多 ctx 合计 ≤1000。板测 4 ctx × 56 新指针 × 12 步 = 2688 次 `s600_run_ext_ex`：0 次 `task_alloc` 失败、全局 ntasks 封顶 1000、后续稳定 rebind（见 §8.13）。若所有 ctx 的 binding 都被 graph pin 或 in-flight 占满且全局满，则新 session/binding 仍可能因无 free binding 可复用而失败（需 sync/destroy graph/关闭 ctx 释放）；固定图 retarget 不新建 task，不增加 live task 数。
- **队列深度与反压**：每核硬件 TRIG_TASK 队列是有限的——实测 core1/2/3 第 65 个 `hb_bpu_core_process` 返回 `BPU_INVAL(-2)`（core0 在同样探针里可接受 300+，但同样按保守值限制）。因此 `S600_MAX_INFLIGHT` 默认 **56**，且运行时有效上限强制为 `min(S600_MAX_INFLIGHT, 56)`；达到上限时 enqueue 先 `ctx_drain_one` 完成最旧任务再继续。若 `hb_bpu_core_process` 仍返回失败（例如队列满/竞争），`ctx_enqueue_job` 会自动 drain 最旧 job 并重试（有界），队列空后仍失败才返回 -1 并打印原因；**不会静默丢任务**。`test_runtime_async`/`test_runtime_multi` 的压力测试（预热的 112 个 ext 任务、多 stream、copy ring、4 核各 112 任务）均通过；详见 8.10。
- **binding/task 复用与 in-flight**：
  - 同一 task handle 不会在 in-flight 时重复提交（板测发现同一 task 连续提交两次、第二次 wait 会返回 `rc=-4`）。
  - EXT 精确指针集命中时若该 binding 空闲则直接提交；若该指针集仍在 in-flight，先找同 session 里空闲的同指针集 binding，没有则 `drain` 到该 task 完成后复用原 binding（因此同一指针集连续提交是**串行且正确**的，最终结果取最后一次）。
  - 新 binding 分配/淘汰永远跳过 in-flight binding；session 淘汰跳过含 in-flight binding 的 session；预算满且没有空闲可回收 binding 时先 drain 最旧任务再重试。EXT 的 in-flight 任务被 `reset`/`close`/`destroy` 前都会先 drain，不会释放正在执行的 task。
- **copy 路径 ring**：`s600_run_async` 的输入在**调用返回前**拷贝进内部槽的 device buffer（所以调用者可立即复用输入数组）；`out` 在任务完成（sync/drain）时写回，因此 `out` 必须保持有效到 sync。每个 kernel 最多 `S600_COPY_RING_SLOTS`（默认 4）个槽，每槽是一个独立缓存的 COPY session（独立 device buffer + task）；4 个槽都忙时，enqueue 会等待最旧在飞任务完成并复用其槽。槽在 ctx session 缓存中（受 `S600_MAX_SESSIONS`/`S600_MAX_TASKS` 约束），异步 copy 用到的 kernel 最多占 4 个 session。
- **ext 缓存维护**：`clean_mask` 在 enqueue 前立即执行；`invalidate_mask` 延迟到任务完成（drain/sync）时执行。因此调用方在 sync 之前不应读输出，也不应覆盖/复用该任务的输入或输出 buffer。
- **失败处理**：参数校验失败在任何状态修改之前返回 -1；`hb_bpu_core_process` 入队失败时释放 job、binding 不置 in-flight；task wait 失败会报错、退出 stream_sync/ctx_sync 并返回非 0（等待失败的 job 仍会从队列移除并归还 binding/计数，避免卡死；之后不应依赖该任务结果）。

**调用约定（重要）**

1. **同步点之前不要碰 buffer**：`s600_run_ext_async(st, ..., bufs, ...)` 返回后，调用方可以继续准备后续任务，但在 `s600_stream_sync(st)` / `s600_ctx_sync(ctx)` / `s600_stream_destroy(st)` / `s600_reset(ctx)` / `s600_close(ctx)` 之前，不得覆盖/释放/重复使用该任务读写的任何 buffer（除非该 buffer 只被后面的同 stream 任务按顺序使用；torch_fl 负责依赖与 buffer 生命周期）。copy 路径的 `out` 同理。
   **BPU buffer 释放/重分配（stale binding）**：runtime 的 EXT binding 按 CPU 指针集缓存，并保存 DEV/HOST IOVA。如果调用方 `hb_bpu_mem_free()` 了曾传给 EXT API 的 BPU 块，建议在 free 之前/之后立即调用 `s600_purge_bindings(ctx)`（保证没有其它线程/ctx 仍在使用该块）；如果忘记 purge，runtime 会在下一次相同指针集命中时用 `hb_bpu_mem_device_iova()`/`host_iova()` 校验并在 IOVA 变化时自动刷新 binding（见 8.11）。**绝不能在任务仍 in-flight 时释放其 buffer**；purge 会先 drain 本 ctx 的异步任务，但不会等待其它 ctx 的任务。
2. **同步 API 与异步混用**：旧 `s600_run*`/`s600_bench` 在开始时自动 `ctx_sync`（drain 本 ctx 全部异步任务），然后再执行；因此“先 enqueue 若干异步，再调同步 API”是安全的，同步 API 返回时之前 enqueue 的异步结果都已就绪。
3. **多 stream**：同一 ctx 的多个 stream 可以交替入队；执行顺序是全局提交顺序；单个 stream 内保证提交顺序。`stream_destroy` 只等待该 stream 已提交的任务（可能连带完成其它 stream 更早的任务），然后释放 stream；其它 stream 的未完成任务继续有效。
4. **多 ctx / 多核**：不同 core 的 ctx 可以同时有 in-flight 任务；每个 ctx 有独立 core handle、独立 FIFO 队列、独立 session/binding/task 预算和独立 image 补丁（按本 ctx 的 core 索引）。同一 ctx 内仍按提交顺序执行；跨 ctx 没有顺序保证（需要跨核依赖时，先 `s600_ctx_sync()` 写出方 ctx）。详见 3.9。
5. **kernel 存储复用与失效**：`s600_kernel_invalidate(ctx, k)`（见 3.6）淘汰指定 kernel 身份的 session；小图靠自动内容指纹，大图靠该 API 或唯一生命周期。`s600_purge_bindings`/`s600_reset` 仍为全局清理。
6. **reset/close**：`s600_reset` 先 drain 全部异步任务（copy 路径会写回 `out`），再清空 session（arena slot 保留；同一 kernel 元组若 image 内容变了，下次 miss 通过内容指纹刷新）；`s600_close` 先 drain，再释放所有用户 stream、session、core（arena 保留到进程退出）。用户必须在 `s600_close` 之前持有/销毁自己创建的 `s600_stream`（close 会释放它们，之后 stream 指针失效）。
6. **image/reloc 元组**：`k->image` 和 `k->reloc` 表在 kernel 被缓存/排队期间保持只读；同一个 kernel 元组若原地改 image 内容，必须先 `s600_reset` 再运行。不同 kernel 复用同一块临时 `img` 缓冲（blob/reloc/bufs 指针不同）是安全的。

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

### 3.9 多核（core0..3）与 per-core handle

**根因（2026-06 修复）**：每个 BPU core 有独立 SMMU/IOMMU domain，`hb_bpu_mem_alloc()` 返回的内存对 core0..3 有各自不同的 `device_iova`/`host_iova`。旧 runtime 对所有 task 都写 `hb_bpu_mem_device_iova(ptr, 0)` / `host_iova(ptr, 0)`，且只用 `core_open(0xffffffff)` 一个 handle；task 落到 core1..3 时 blob 里是 core0 的 iova，于是 `bpu1_smmu` fault、输出恒 0。现在改为：

- `hb_bpu_core_open(&core, 1u << core_index, CHOOSE_BY_CAP)`：每个 ctx 只打开自己那一个 core（mask 是单 bit），避免多核选择与 blob 单地址的矛盾。
- 新增 per-core API（`include/s600ops.h`）：

```c
s600_ctx *s600_open(void);                         /* = core 0（兼容旧行为） */
s600_ctx *s600_open_on_core(uint32_t core_index);  /* 绑定到指定 core */
int       s600_open_multi(uint32_t ncores, s600_ctx **out);
/* ncores==0 表示所有可用 core（上限 S600_MAX_CORES=4）；成功返回打开的
 * ctx 数（1..4），out[0..ret-1] 依次绑定 core 0..ret-1；失败返回 -1。
 * 每个 ctx 独立，用完后分别 s600_close()。 */
uint32_t  s600_ctx_core(const s600_ctx *ctx);      /* 返回绑定的 core */
```

- **每个 ctx 的 session 记录自己的 `core_index`**：`S600_PATCH_DEV`/`HOST` 用该 core 的 `hb_bpu_mem_device_iova/host_iova(ptr, core_index)`；`IMGDEV`/`IMGHOST` 用共享 image 的 `dev[core_index]`/`host[core_index]`（共享 image 仍以 `BPU_SHARED|BPU_CACHEABLE` 分配，`dev` 对 4 核相同、`host` 分核）。同一块用户 buffer 可由多个核的 ctx 共享（各自回填自己的 iova）；也可以每核各自分配。
- **共享 image arena**：进程级一块，所有 ctx 共用；有 reloc 表的 kernel 按身份/指纹占固定 slot，不同核可同时使用不同 slot（新 slot 分配只追加，不覆盖）。slot 元数据/发布用进程级互斥锁保护；`s600_reset`/`s600_close` 只动本 ctx 的 session。
- **不共享的东西**：core handle、FIFO 队列、session LRU、binding/task 预算、`ntasks`/统计、默认 stream/用户 stream 都是 per-ctx。因此 4 个 ctx 各有独立的 900 task 预算（运行时层面）。
- **线程模型**：推荐两种用法：
  1. **每核一个 ctx + 每核一个线程**（同步 `s600_run*`/TAE wrapper）或每核一个 stream + 1 个 host 线程轮询/入队；
  2. **每核一个 ctx + 每核一个 stream**，在每核线程里异步 enqueue + `s600_stream_sync`。
  不同 ctx 的 session/binding 缓存互不共享、互不竞争；共享 image 的校验/新 slot 发布有锁。**同一个 ctx 不能被多线程同时调用**；同一线程串行操作多个核的 ctx 也可以，但单线程 enqueue 太快时可能成为吞吐瓶颈（实测小 VPU 任务单线程入队只能到 2.8x，4 线程可达 3.7–3.9x）。
- **task/blob 资源**：为绕开每 binding 一个 `hb_bpu_mem_alloc` 的 2048 映射上限，binding 的 blob 改为 **per-session BPU blob pool**（固定 stride 切片 + 回收链表；一个 chunk 覆盖几十个 binding），session 释放时整块释放；900 task 预算才真正可用。但 **`hb_bpu_task_alloc` 的 task 句柄仍是进程级硬上限 ~1016**（4 核合计，不是每核 900 独立；进程内多核总 live binding 建议 ≤~1000）。若必须每核 ~900 独立 task，请使用 **每核一个进程**（每进程 `s600_open_on_core(i)`），同时也能避开 TAE 高层模块的进程级全局 scratch。
- **多核注意事项/限制**：
  - `reloc == NULL` 的 legacy kernel 走 base-0 写 image，会失效所有 arena slot；多核并发时只支持 reloc kernel。arena 满回退 base-0 同样会打印告警，多核并发场景应保证 `S600_SHARED_IMAGE_SIZE` 足够。
  - 多核并发只支持“新 slot 分配/命中”；若同一 kernel 元组原地改 image 内容（需 `s600_reset` 后重新注册）与其它核 in-flight 重叠，会先 drain 本 ctx，必要时报错要求先 sync 其它 ctx。
  - `s600_open()` 仍是 core0（旧测试/单核路径不变）；要 4 核必须显式使用 `s600_open_multi()`/`s600_open_on_core()` 并为每个核分配工作。
  - TAE 高层 `s600_tae_mm_f16()` 等模块带进程级 scratch/worker pool，头文件已声明 **not thread-safe**；同进程多核线程直接调 TAE wrapper 需要调用方串行或改用底层 `s600_run_ext_async` + 每核 buffer。4 个核各起一个进程调用 TAE wrapper 是当前最稳的 4 核 TAE 用法；runtime 层已支持同进程 4 核各 ctx。
  - Python 绑定暂未暴露 `s600_open_on_core`/`s600_open_multi`，目前先走 C API 或 4 进程。

### 3.10 统一显存管理（`s600_mem_*`）

接口（`include/s600ops.h`）：

```c
void *s600_mem_alloc(size_t bytes, uint32_t flags, s600_mem_category_t cat);
int   s600_mem_free(void *ptr);
int   s600_mem_set_limit(uint64_t bytes);
int   s600_mem_set_pool_limit(uint64_t bytes);
int   s600_mem_purge_pool(void);
int   s600_mem_stats(s600_mem_stats_t *stats);
```

- **覆盖范围**：进程内一块全局管理器同时记录 ① 用户通过 `s600_mem_alloc()` 分配的权重/KV/激活/表/scratch/graph buffer；② runtime 自己分配的共享 image arena（`S600_MEM_CAT_ARENA`）、session blob pool（`BLOB`）、COPY ring 数据 buffer（`COPY`）。TAE/own 自己直接调用 `hb_bpu_mem_alloc()` 的私有池**尚未计入**（除非它们改用 `s600_mem_alloc`）；因此 `s600_mem_stats` 是“runtime + 已迁移调用方”的完整账本，不是进程所有 BPU 内存的强制上限。`s600_mem_free()` 只接受 `s600_mem_alloc()` 返回的指针；对原始 `hb_bpu_mem_alloc()` 指针返回 -1（应使用 `hb_bpu_mem_free`）。
- **flags / category**：`flags` 直接映射 libbpu 位（0 非缓存；`S600_MEM_FLAG_CACHEABLE=1`、`S600_MEM_FLAG_SHARED=0x200`）；`cat` 仅用于统计/诊断/上限归因（`ARENA/BLOB/COPY/WEIGHT/ACTIVATION/KV/SCRATCH/COPY_ENGINE/GRAPH/USER`），不影响分配位置。`s600_mem_stats` 返回 in_use/pooled/mapped 字节、峰值、累计 alloc/free/reuse、`n_pool_frees`、`n_oom`、`limit_bytes`、`pool_limit_bytes` 以及每类别的 in_use/pooled/peak/allocs；`n_oom` 在显存不足（libbpu 返回 0 或超过硬上限）时递增，并打印请求/类别/当前 in_use/pooled/limit。
- **池化与释放**：`s600_mem_free` 默认把块放回管理器复用池（按 flags 匹配、选最小的足够大块复用；同址复用计数 `n_reuses`），不立即归还 libbpu；默认池上限 16 MiB、最多 256 块（`S600_MEM_POOL_LIMIT` / `S600_MEM_POOL_MAX_BLOCKS`）。`s600_mem_set_pool_limit` 可调小（超出的池块立即归还）；`0` 关闭池化；`s600_mem_purge_pool()` 归还全部池块。`s600_mem_free` 把池块真正归还 libbpu 时递减 `mapped_bytes` 并 `n_pool_frees++`。
- **硬上限与 OOM**：`s600_mem_set_limit(bytes)` 限制 `mapped_bytes`（in_use+pooled）；先尝试淘汰池块满足请求，仍不够则返回 NULL、`n_oom++` 并打印诊断；`0` 表示不限。调小上限不会驱逐 in-use 块；后续分配失败。上限是进程全局的（所有 ctx/线程共享），不是 per-ctx。
- **线程安全/生命周期**：`s600_mem_*` 自带全局互斥锁，可多线程并发 alloc/free；`s600_mem_stats` 可随时读取。统计数据累计不清零（`s600_reset` 不清）；共享 image arena 是进程级、直到退出才释放，所以 `ARENA.in_use` 在 `s600_close` 后仍为 64 MiB（或降级后的容量）。`s600_mem_free` 必须在没有 in-flight task 使用该 buffer 时调用（与原有 buffer 生命周期规则一致；需要时先 `s600_stream_sync`/`s600_ctx_sync`/`s600_purge_bindings`）。
- **大块 arena + 静态 offset**：runtime 的 EXT/Copy 路径以 buffer 的 CPU 指针为输入，内部用 `hb_bpu_mem_device_iova(ptr, core)`/`host_iova(ptr, core)` 取 IOVA；板端验证 `s600_mem_alloc(4 MiB)` 后的内部子地址 `base+4096`、`base+8192` 可直接用于 `s600_run_ext_ex`、`s600_copy`（DMA）和 `s600_gather_rows`，IOVA/DMA 随 offset 正确递增。因此推荐模型侧用少量大块（权重 arena、KV arena、workspace、表 arena）+ 静态 offset，避免每 token 分配触碰进程级 2048 映射/1016 task 上限。offset 必须保持稳定（arena 不释放/不迁移）；同一大块内的子地址被 runtime 视为不同 `bufs[]` 指针，绑定/缓存按精确指针集区分。

### 3.11 设备拷贝引擎（`s600_copy*` / `s600_gather_rows*`）

```c
typedef struct { void *dst; const void *src; size_t bytes; } s600_copy_seg_t;
int s600_copy_segs_async(s600_stream *st, const s600_copy_seg_t *segs, size_t nsegs);
int s600_copy(s600_ctx *ctx, void *dst, const void *src, size_t nbytes);
int s600_copy_async(s600_stream *st, void *dst, const void *src, size_t nbytes);
int s600_gather_rows(s600_ctx *ctx, void *dst, const void *table,
                     const uint64_t *row_indices, size_t nrows, size_t row_bytes);
int s600_gather_rows_async(s600_stream *st, void *dst, const void *table,
                           const uint64_t *row_indices, size_t nrows,
                           size_t row_bytes);
```

- **实现**：`dst`/`src`/`table` 必须是 BPU 可访问地址（`s600_mem_alloc` 或 `hb_bpu_mem_alloc` 返回的基址/内部 offset 均可）。**默认使用 host-mapped CPU fast path**（`S600_COPY_CPU_FAST=0` 可强制回到 DMA）：每段先合并 dst/src 连续的相邻段（`copy_coalesce_segs`，零字节段丢弃），再按端点的 `hb_bpu_mem_is_cacheable()` 决定：non-cacheable 段直接 `memcpy`；cacheable 段 `BPU_MEM_INVALIDATE`（src）→ `memcpy` → `BPU_MEM_CLEAN`（dst）（约 1µs/次 flush）；若端点不被 libbpu 识别（如普通 host `malloc` 或 DMA-only 场景）则回退 `hb_bpu_memcpy(dst,src,bytes,CPU_TO_BPU)`。**一致的调用约定**：cacheable src 若由 CPU 写过，调用前仍需 `BPU_MEM_CLEAN`（与 DMA 路径相同）；cacheable dst 由 CPU 写完并由 worker `CLEAN`，BPU 读取安全；CPU 读 cacheable 结果时仍需 `BPU_MEM_INVALIDATE`。**顺序**：copy job 仍在 copy worker 的 FIFO job 内执行（等 `wait_seq`/BPU drain），完成后才推进 `copy_done`；`ctx_flush_copies` 在后续 BPU 提交前等待，因此 BPU→copy→BPU 顺序不变。**静止态内联**：提交时若 ctx 完全静止（`jobs_head==NULL`、`copy_head==NULL`、`copy_done==copy_issued`、`ninflight==0`、当前 stream 已 drain），`s600_copy*_async` 可在调用线程直接完成该 copy 并同时推进 `copy_issued/copy_done`（错误仍通过下次 sync 返回 -1），省去 ~13–15µs 的 worker 唤醒/等待；有任意 BPU/copy 在飞时走 worker FIFO。`s600_copy`/`s600_gather_rows` 同步路径也使用同一 fast path/回退。板端实测 BPU→BPU 64 KiB DMA 平均约 57 µs（~1.15 GB/s，见 §8.12）；DMA 回退仍用 `CPU_TO_BPU`。
- **多段 scatter（`s600_copy_segs_async`）**：一次提交 `nsegs` 个 `(dst,src,bytes)` 段，合并为**一个 copy job**（不是 n 个 job），按数组顺序在同一 worker 中 DMA，段间无 host 往返；适合 isa2 KV write（每层多块）、embedding 行 scatter、attention K/V 打包。`segs` 数组在返回前被复制，调用方可立即复用；零字节段跳过（允许空指针）；`nsegs==0` 直接返回 0；`segs==NULL` 或非零段 dst/src 为空、nsegs 溢出返回 -1；同 stream 排序与失败语义同 `s600_copy_async`（某段 DMA 失败 → job 失败 → 下次 sync 返回 -1）。测试见 `test_runtime_engine` 的 4×256B 非连续/逆序 scatter。
- **gather**：按 `row_indices` 逐行从 `table + idx*row_bytes` 拷到 `dst + i*row_bytes`，`row_indices` 是 host 数组，在**提交时**被复制进 job（之后调用方可复用/修改索引数组）；`nrows==0`/`row_bytes==0`/空指针返回 -1。适合 embedding 行拷贝、KV gather、argmax 候选输出等。索引值不做边界检查（调用方保证在 table 范围内）。
- **同步/异步与排序**：
  - 每个 ctx 懒启动一个 copy worker 线程（`pthread`）；异步 job 按提交 FIFO 执行。
  - `s600_copy_async`/`s600_gather_rows_async` 捕获提交时 `st->last_seq` 作为 BPU 依赖：copy 会等到同 stream 上此前提交的 BPU 任务全部 drain 后再 DMA（即 BPU→copy 顺序）。同一 ctx 后续 BPU 任务提交前会先 `ctx_flush_copies()` 等待此前 copy 完成（copy→BPU 顺序，包括 `s600_run_ext*`、`s600_run_async`、`s600_graph_launch`）；因此**同一 stream 上 BPU 与 copy 交织保持提交顺序**。
  - 同一 ctx 不同 stream：BPU 依赖只取提交 copy 的那条 stream 的 `last_seq`，不会等其它 stream 的后续任务；跨 stream 请显式 sync 或 event。
  - `s600_copy`/`s600_gather_rows` 同步版先 `ctx_drain_all` 并等待此前所有 copy job（退化为完全同步），然后直接在本线程执行 DMA；适合步末/初始化。
  - `s600_stream_sync`/`s600_stream_destroy`/`s600_ctx_sync`/`s600_event_sync`/`s600_reset`/`s600_close` 都会等待相关 copy job；`s600_graph_sync` 在 graph 含 copy 节点时等待 copy。`s600_reset/purge/close` 在释放 buffer 前等待 copy。
  - copy 失败（`hb_bpu_memcpy` 非 0）会记录 `copy_last_fail_seq`，使包含该 job 的 sync/event_sync 返回 -1（并在 stderr 打印），不会无限等待。
- **限制**：copy job 目前无显式队列上限/取消；单段极大 copy 会阻塞 worker（可用多 job 流水）；`s600_copy_async` 不做 IOVA 校验；cacheable CPU 写 src 仍需调用方先 CLEAN（与 DMA 约定相同），DMA 回退时同样要求源数据对 DMA 可见；目标 buffer 在 sync 前有效；gather 索引越界可能触发 SMMU fault，调用方保证合法。CPU fast path 依赖 `hb_bpu_mem_is_cacheable()` 识别 `s600_mem_alloc`/`hb_bpu_mem_alloc` 指针（base 与内部 offset 均已板测可识别；`malloc` 返回 -1 会回退 DMA）；`S600_COPY_CPU_FAST=0` 禁用 fast path/内联，全部走 DMA worker。

### 3.12 事件与跨核依赖（`s600_event_*`）

```c
s600_event *s600_event_create(s600_ctx *ctx);
int   s600_event_record(s600_event *ev, s600_stream *st);
int   s600_event_query(const s600_event *ev);
int   s600_event_sync(s600_event *ev, int timeout_ms);
int   s600_stream_wait_event(s600_stream *st, s600_event *ev);
void  s600_event_destroy(s600_event *ev);
```

- **记录点**：`s600_event_record(ev, st)` 捕获当时 `st->last_seq`（该 stream 此前所有 BPU 任务）与 `ctx->copy_issued`（该 ctx 此前所有 copy job）；可重复 record 重新武装（re-arm）。
- **同 ctx（单核）**：ctx 是全局 FIFO，event 之后的任何同 ctx 提交天然排在 event 点之后；`s600_stream_wait_event(consumer, ev)` 在 `ev->ctx == consumer->ctx` 时**不阻塞**、直接返回 0（真正的顺序由 FIFO + copy flush 保证）。`s600_event_sync(ev, timeout)` 在 owner 线程（创建/提交该 ctx 的线程）上会驱动 `ctx_drain_until_seq` 并等待 copy 到记录点，可在不阻塞其它线程的情况下完成；`event_query` 返回 1/0。
- **跨核（不同 ctx）**：libbpu 2.2.15 **没有公开的设备 event/跨核等待原语**（`TASK_TYPE_GRAPH` 不可靠，未依赖）。`s600_stream_wait_event(consumer, ev)` 跨 ctx 时调用 `s600_event_sync(ev,-1)`，即 **host 侧等待 producer 点完成**（producer 的 BPU 任务 drain + copy 完成）后才返回；从而保证 consumer 后续提交在 producer 之后。`timeout_ms<0` 无限等；`timeout_ms>=0` 超时返回 -1。若 `event_sync` 在**非 owner 线程**调用，它只在 `sync_cv` 上等待，必须由 owner 线程继续 drain/驱动 producer ctx；否则会一直等到超时（ctx 本身非线程安全，不允许多线程同时操作同一 ctx）。
- **生命周期**：event 保存 `ctx` 指针；必须在 `s600_close(ctx)` 之前 `s600_event_destroy(ev)`，否则 `ctx` 释放后指针失效。未 record 的 event：`query`/`sync`/`wait` 返回 -1。`event_destroy(NULL)` 安全。跨核 event 在 producer 完成后可重复使用（重新 record）。这是正确性优先的 host 同步，不是设备级零延迟依赖；若后续 libbpu 提供设备 event，可在不改变 API 的前提下替换内部实现。

### 3.13 预构建设备图（`s600_graph_*`）、capture、retarget 与 scalar

接口（`include/s600ops.h`）：

```c
s600_graph *s600_graph_create(s600_ctx *ctx);
int   s600_graph_add_node(s600_graph *g, const s600_kernel_t *k,
                          void *const *bufs, size_t nbufs,
                          uint64_t clean_mask, uint64_t invalidate_mask);
int   s600_graph_add_node_ex(s600_graph *g, const s600_kernel_t *k,
                             void *const *bufs, size_t nbufs,
                             uint64_t clean_mask, uint64_t invalidate_mask,
                             uint64_t retarget_mask);
int   s600_graph_add_copy_node(s600_graph *g, void *dst, const void *src, size_t nbytes);
int   s600_graph_set_node_arg(s600_graph *g, size_t node_idx,
                              uint32_t arg_idx, void *new_ptr);
int   s600_graph_set_node_scalar(s600_graph *g, size_t node_idx,
                                 uint32_t blob_off, uint32_t width, uint64_t value);
int   s600_graph_finalize(s600_graph *g);
int   s600_graph_launch(s600_graph *g, s600_stream *st);
int   s600_graph_launch_ex(s600_graph *g, s600_stream *st, uint32_t flags);
int   s600_graph_sync(s600_graph *g);
size_t s600_graph_node_count(const s600_graph *g);
void  s600_graph_destroy(s600_graph *g);
int   s600_graph_capture_begin(s600_ctx *ctx, s600_graph *g);
int   s600_graph_capture_end(s600_ctx *ctx);
```

- **范围**：一个 graph 绑定一个 `s600_ctx`（一个 BPU core）；4 核 = 4 个 graph/ctx，可配合 event/stream 做跨核依赖。支持的节点：EXT kernel 节点（`s600_run_ext*` 的同一套 `s600_kernel_t` + 索引化 `bufs[]` + 64 位 clean/invalidate mask；要求 `reloc != NULL`，legacy base-0 kernel 在 finalize 时拒绝）和 copy 节点（`s600_graph_add_copy_node`，内部 `hb_bpu_memcpy`）。**不支持** COPY/`s600_run` 节点（其内部数据 buffer 与 host copy-in/out 语义不适合重放）；`s600_run`/`s600_run_async` 在 capture 期间会直接返回 -1。
- **finalize 预构建**：校验 kernel/bufs、分配/获取 session、为每个节点取得 binding 并 `pins++` 固定（pin 的 binding/task 不会被 LRU/eviction/purge 回收）；非 retargetable 节点若指针集完全相同且空闲可共享 binding；**retargetable（`retarget_mask!=0`）节点强制独占 binding/task**，避免修改一个节点的 blob 影响另一个节点。`finalize` 可重复调用（幂等返回 0）；一旦 finalize 后不能再 `add_node*`。节点保存 kernel 指针与 bufs 指针数组副本；调用方须保持 kernel 结构（含 blob/image/reloc）与 buffer 指针在 graph 生命周期内有效/稳定。**绑定不复制 kernel image 内容**；arena 放置按 session 正常流程；若 kernel image 内容原地变化仍需 `s600_reset` 语义（graph 会随 reset 失效）。
- **launch**：`s600_graph_launch(g, st)`（`st=NULL` 用该 ctx 默认 stream）先 `ctx_flush_copies` 等待此前 copy，再按节点顺序逐个处理：若节点有 `dirty` 先 retarget，若 `scalar_dirty` 先写 blob+`pt_config`；按需做 IOVA 校验/retarget、clean、入队。每个 BPU 节点在提交前会遵守每 ctx in-flight 上限（≥56 时先 drain 最旧任务）；重复使用同一 binding 的相邻节点/上次 launch 未完成时会先 drain 该 binding。整个 launch 在一次调用内完成全部入队（无逐节点 API 往返/同步），返回 0 表示已全部排队；错误返回 -1 并把 `last_error` 置位（可能已有前面节点入队，调用方应 `graph_sync` 排空后处理）。`graph_sync` 等待该 graph 的 BPU 节点（实际 `ctx_drain_all`，可能连带完成其它 stream 更早任务）+ copy 节点；`last_error` 或任一等待失败/节点失败返回 -1。launch 后到 `graph_sync`/`s600_ctx_sync` 前不得覆盖/释放节点 buffer。
- **重复 launch**：支持，每步 KV 内容原地更新不需要重建图；每次 launch 都会按各节点 mask 做 CLEAN/INVALIDATE（mask 对 cacheable buffer 生效），并重新校验 IOVA（默认）。in-flight 上限是 **每 ctx**（56），graph 节点与普通 async 任务共享该 ctx 的 FIFO、队列/反压与 task 预算。
- **retarget（每步改 buffer 指针/offset）**：`s600_graph_set_node_arg(g,node,arg,new_ptr)` 仅允许 `arg < 64` 且该 bit 在 `retarget_mask` 中（capture 生成的节点默认 `retarget_mask=UINT64_MAX`；手工节点请用 `add_node_ex` 声明）；`new_ptr` 是完整 BPU 地址，可直接 `base + pos*stride`（大 arena 子地址已验证可用），非 NULL。**生效时间**：在 finalize 前调用只更新节点 bufs（finalize 以新指针建 binding）；finalize 后调用只标记 `dirty`，**在下次 `graph_launch` 时**调用 `binding_retarget`：复用同一 session/task，重算 ext 指针/IOVA/cacheability、重建 blob 并 `hb_bpu_task_pt_config`（不重建 session/task，不重新分配 task）；随后按新 cacheability CLEAN。若上次 launch 的该节点仍在 in-flight，下一次 launch 会先 drain 该 binding 再 retarget（不会在任务执行时改 task data）。连续 launch 正确但会在该节点边界串行；每步变化的槽建议双缓冲（a/b 两个固定槽+两次 retarget）或把变化做成 kernel 的基址+offset/scalar 参数以保持队列满。retarget 后 `ctx->stats.rebinds++`。
- **scalar patch**：`s600_graph_set_node_scalar(g,node,blob_off,width,value)` 在下次 launch 时把 `width`（1/2/4/8）字节 little-endian 写入该节点 `blob_copy + blob_off`、CLEAN、再 `hb_bpu_task_pt_config`（与 dirty 同时存在时先 retarget 指针再覆盖 scalar）；`blob_off+width` 必须 ≤ kernel `blob_len`。这是通用字节 patch，不解释语义：kernel 模板/生成器必须在 task blob 中预留 scalar 槽（例如 pos/row-index），并确保该偏移不与 runtime 的 ADDR/DEV/HOST patch 区重叠；若不预留则不要用 scalar，改用 retarget 指针或设备侧索引 buffer。scalar 可按节点多个偏移重复设置（同 off+width 覆盖更新）。
- **TRUST_IOVA**：`s600_graph_launch_ex(g, st, S600_GRAPH_LAUNCH_TRUST_IOVA)` 跳过每节点 ext IOVA 的二次校验（省去约 3–4 µs/node），仅应在 **静态 PlanHandle** 上使用：节点 buffer 指针/映射自 finalize 后不释放/不重分配（KV 内容更新、DMA 写入、retarget 到其它同样长期存活的槽不受影响；retarget 新指针本身会重新计算 IOVA）。若可能 free/realloc 同 VA 的 BPU buffer，必须用默认 `s600_graph_launch()`（全量校验）或先 `s600_purge_bindings` 并重建图。板测 32 节点：safe 14.38 µs/node、trust 11.00 µs/node、async_batch 14.10 µs/node（见 §8.12）。
- **copy 节点**：`s600_graph_add_copy_node(g,dst,src,nbytes)` 把设备 DMA 作为节点；launch 开始时等待此前 ctx copy；copy 节点后的 BPU 节点会在边界 `ctx_flush_copies` 等待 copy；BPU 节点后的 copy 会等待此前 BPU 任务（`wait_seq=st->last_seq`）；连续 copy 节点在 worker FIFO 异步执行；`graph_sync` 等待 graph copy；`graph_destroy` 也等待。copy 节点支持 **per-launch retarget**：`s600_graph_set_node_arg(g, node, 0, new_dst)` / `arg=1, new_src`（直接改节点字段，无需 `retarget_mask`/blob repatch，下一次 launch 生效；非 NULL 校验）。需要动态 offset 的 pack/unpack 可以建 copy 节点后每步 `set_node_arg`；也可在 `graph_launch` 前用 `s600_copy_async`/`s600_copy_segs_async`（launch 会 flush）。混合 copy/BPU 图在 copy 边界仍会串行（正确性优先）。
- **capture/scope**：`s600_graph_capture_begin(ctx,g)` 后，scope 内成功执行的 `s600_run_ext`/`s600_run_ext_ex`/`s600_run_ext_async` **照常执行**（因此采集轮结果正确、wrapper 的 host 代码正常跑）并被按顺序追加为 graph 节点（bufs 指针副本 + 当时 clean/invalidate mask；`s600_run_ext` 映射为 idx<64 全 mask；capture 节点默认 `retarget_mask=UINT64_MAX`）。`s600_graph_capture_end(ctx)` 结束；随后 `finalize`/`launch` 重放**仅记录到的 device EXT 节点**。**重要限制**：capture 不会记录/重放 C++ wrapper 里的 host `memcpy`/打包/解包/量化/拆分/累加，也不捕获 copy 路径（`s600_run`/`s600_run_async` 在 capture 中返回 -1）；因此只适用于“单次 ext 调用/中间无 host 数据相关变换/临时 buffer 不复用释放”的零拷贝静态布局 wrapper。对 `OwnAddRmsnormOut` 的 host pack/unpack、`SiluMulOwn` 的 host pad copy 等，必须先改成零拷贝静态布局（或把变换做成 kernel/copy 节点），否则 replay 会读旧 scratch/写错槽。同一 ctx 不支持嵌套 capture；`s600_reset`/`s600_purge_bindings`/`s600_close` 清除活动 capture 并使所有活图失效；`graph_destroy` 若正被 capture 也清除活动 capture。
- **与 purge/reset/close 交互**：`s600_purge_bindings(ctx)` 先 drain BPU、等 copy、**invalidate 所有活图**（解除节点 pin、置 `g->ctx=NULL`、`last_error=-1`），再释放全部 EXT session；`s600_reset`/`s600_close` 同样先 drain+等 copy+invalidate 图再释放 session/task。失效后的 graph：`launch`/`sync` 返回 -1（打印 invalidated），`add_node` 返回 -1，`destroy` 仍安全（只释放节点元数据，不碰已失效 ctx/session）。调用方若需继续用图，应重新创建/`finalize`；推荐销毁顺序 `graph_sync` → `graph_destroy` → `s600_purge_bindings` → 释放 buffer/`s600_mem_free` → `s600_close`。`s600_graph_destroy` 会先等待该图 pending BPU/copy，再 unpin、摘链、释放节点/标量数组。
- **性能/硬件限制**：libbpu 没有公开的多任务命令缓冲/设备图提交原语；runtime 的“graph”是 **host 预构建绑定 + 紧循环 `hb_bpu_core_process`**。收益来自去掉逐节点 API 校验/session 查找/blob patch/clean 预算、一把 launch 入队和一次 sync；每节点仍受 `hb_bpu_core_process` 约 10–11 µs 的固件/驱动固定开销限制（板测 trust 11.0 µs/node）。这不是硬件级单命令图；若未来固件开放多 task 命令缓冲，可在同一 API 内部替换提交方式。

### 3.14 静态 offset 大 arena（`s600_arena_*`）

```c
typedef struct s600_arena s600_arena;
s600_arena *s600_arena_create(size_t bytes, uint32_t flags, s600_mem_category_t cat);
int   s600_arena_alloc(s600_arena *a, size_t bytes, size_t align,
                       void **out_ptr, size_t *out_offset);
int   s600_arena_reset(s600_arena *a);
int   s600_arena_stats(const s600_arena *a, size_t *size, size_t *used,
                       size_t *peak_used, size_t *nblocks);
int   s600_arena_alloc_kv_layer(s600_arena *a, size_t n_kv_heads,
                                size_t max_seq, size_t head_dim,
                                size_t elem_bytes, void **out_k,
                                void **out_v, size_t *out_layer_bytes);
void  s600_arena_destroy(s600_arena *a);
```

- `s600_arena_create` 用 `s600_mem_alloc(bytes, flags, cat)` 申请**一整块** BPU 内存（计入对应类别账本），之后 `s600_arena_alloc` 以 bump 方式切出 `align`（2 的幂，0=>64）对齐的子块，返回 arena 内指针与相对 offset；失败（溢出/空间不足/非 2 的幂 align）返回 -1 且不改变 used。`reset` 回绕 used/blocks（保留 peak，已有子指针仍映射但会被后续分配覆盖）；`stats` 返回 capacity/used/peak/blocks；`destroy` 在无 in-flight 使用时把整块归还 `s600_mem_free`（回收池）。
- 目的：对接 qwen3 全 device 预算（w8 1-term ≈0.95–1.0GB：权重 596MB + KV@2048 235MB + workspace 64 + images 64 + tables）——**启动时一次分配，按类别/层切静态 offset**，避免每 token 分配与 2048 映射/task 上限问题；`run_ext`/copy/gather/graph 都接受 arena 内部指针（`base+offset`，已验证 IOVA 随 offset 正确），graph retarget 也直接接受新 offset 指针。
- 建议布局（示例，不是固定 ABI）：`weights_arena`（`WEIGHT`，~600MB，1-term w8 权重/scales 按层偏移）；`kv_arena`（`KV`，按层/按块拆成多个 ≤256–512MB 的 arena 或大块，因为**单次 libbpu 映射上限约 1.7GiB**，KV@L2048 用 8-head 布局约 235MB，不要试图一次分配 >1.7GiB 的 KV 大块）；`table_arena`（`USER`/`KV`，qknorm/rope 表，按 position 或每层切）；`act_arena`（`ACTIVATION`/`SCRATCH`，激活/workspace/logits，按层或双缓冲静态切分）。每层/每类 offset 在启动时记录一次，运行期只传指针/offset（如需每步变化用 graph `set_node_arg` 换内部指针，不新建 task）。
- **KV 按层 helper**：`s600_arena_alloc_kv_layer(a, n_kv_heads, max_seq, head_dim, elem_bytes, &k, &v, &layer_bytes)` 在 arena 内按 `K[h][p][d]`、`V[h][p][d]` 连续分配一层（64B 对齐；`layer_bytes = 2 * n_kv_heads * max_seq * head_dim * elem_bytes`），头地址为 `k + ((h*max_seq)+p)*head_dim*elem_bytes`；适合 8-head GQA KV 布局。每层调用一次即可，总 KV 超过 ~1.7GiB 或 arena 容量时按层/层组拆多个 arena；零尺寸/乘法溢出返回 -1（V 分配失败时 K 已 bump，建议预留足够容量或 reset）。板测 `test_runtime_engine` 用 8 head×16 seq×32 dim×2B 验证 K/V 地址、layer_bytes=16384 及 head 寻址。
- 线程安全：alloc/reset/stats 有 per-arena 互斥锁；`destroy` 要求无并发使用；`s600_mem_stats` 可按 `cat` 看到各 arena 占用；与 `s600_mem_purge_pool`/`s600_mem_set_limit` 同一套管理器。

### 3.15 多核/多请求编排 helper

```c
int s600_graph_launch_multi(s600_graph *const *graphs,
                            s600_stream *const *streams, size_t n, uint32_t flags);
int s600_graph_sync_multi(s600_graph *const *graphs, size_t n);
int s600_event_record_multi(s600_event *const *events,
                            s600_stream *const *streams, size_t n);
int s600_stream_wait_events(s600_stream *st, s600_event *const *events, size_t n);
int s600_ctx_sync_multi(s600_ctx *const *ctxs, size_t n);
```

- 典型模式：
  1. **单核 decode 链**：1 个 ctx/stream + 1 个 graph（28 节点/步）→ `graph_launch` + `graph_sync`；其余 3 核空闲（不浪费 task 预算）。
  2. **多请求 / prefill token-parallel**：4 个 `s600_open_multi` ctx，各建一个同构 graph + 独立 stream/输入输出 tile（只读权重指针共享；runtime 按 core 重新 patch IOVA），`s600_graph_launch_multi(g, st, 4, 0)` 一次提交 4 核，`s600_graph_sync_multi(g, 4)` 一次 join。`launch_multi` 会尝试所有 graph 并返回 -1（已 launch 的仍需 sync/destroy）；`sync_multi` 继续同步剩余 graph 后返回 -1。
  3. **lm_head 4 核 split + fan-in**：4 核各算 partial 输出（各一个 graph），每核 `s600_event_create` 后在各自 stream 上 `s600_event_record_multi(ev, st, 4)`；consumer（如 core0）用 `s600_stream_wait_events(st0, ev, 4)` 等待 4 个完成点（同 ctx 立即过、跨 ctx 为 host 等待，见 3.12），再在 core0 上 launch 一个 reduction graph 汇总到最终输出，`graph_sync` 结束。`s600_ctx_sync_multi` 可一次 drain 多 ctx（不依赖 graph 时用）。
  4. **无 graph 的异步任务**也可用 `s600_event_record_multi`/`s600_stream_wait_events`/`s600_ctx_sync_multi` 编排；注意每个 ctx 仍应只被一个线程操作（每核一线程），helper 本身在调用线程顺序调用各 ctx 的 API，不会跨线程访问。
- 板测 `test_runtime_parallel`：4 核独立链（共享 B、每核独立 A/X/O）、第二次带 `TRUST_IOVA` launch、4 核 partial→4 event→core0 fan-in reduce（输出 40）全部通过；4 核 3 条 add 链在 core0 上顺序执行也验证跨核 buffer 读可见性。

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

多核 C 示例：

```c
s600_ctx *c[S600_MAX_CORES];
int nc = s600_open_multi(0, c);          /* 4 核 -> nc=4 */
for (int i = 0; i < nc; i++) {
    s600_stream *st = s600_stream_create(c[i]);
    /* 各核准备自己的 bufs[i]（EXT）或直接用 s600_run*(c[i], ...) 同步接口 */
    /* 4 个线程各自 s600_run_ext_async(st, ...) + s600_stream_sync(st) */
    s600_stream_destroy(st);
}
for (int i = 0; i < nc; i++) s600_close(c[i]);
```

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
- `Kernel` 持有 ctypes 数组，保证 C 调用期间指针有效；结构体布局与 `include/s600ops.h` 一致（`BufDesc` 24 B、`PatchDesc` 24 B、`RelocDesc` 8 B、`KernelStruct` 88 B、`CacheStats` 72 B）。Python 构造的 `Kernel` 默认 `reloc=NULL`（走旧 base-0 路径）。
- 可运行 demo：`python3 examples/py_demo.py`。

## 6. 与 `tools/mk_run.cpp` 的对应

| 步骤 | `tools/mk_run.cpp` | `src/runtime.c` |
|---|---|---|
| 分配 buffers | 每个 spec buf：`hb_bpu_mem_alloc(size ?: 4096, 0)` | 拷贝版同；ext 版不分配（用调用方指针） |
| 填输入 | 全量 `memset` 0；usage=1 按序读文件 | 拷贝版每次清零并按 `idx` 升序 `memcpy` 调用方输入（NULL 则保持 0）；ext 版不拷贝 |
| image | `hb_bpu_mem_alloc(img_size, 513)` + `memcpy` | 进程级共享 image arena（`S600_SHARED_IMAGE_SIZE`，默认 64MiB）分配一次；有 reloc 的 kernel 首次/刷新时拷入固定 slot + 应用 reloc + CLEAN，之后常驻复用；`reloc==NULL` 或 arena 满回退 base-0（drain + copy + 失效 arena） |
| flush | 每个 buffer + image：`BPU_MEM_CLEAN` | 拷贝版每次对数据 buffer；ext 默认对全部 buffer，`ext_ex` 按 `clean_mask`；image 仅在写入/刷新 arena slot 后 CLEAN（热路径不重复） |
| 回填 | 遍历字段表写 core/addr/dev/host/imgdev/imghost | 同（写 binding 的 BPU 内存 blob 副本，用 `memcpy` + CLEAN；支持 IMGADDR） |
| 建任务 | `task_alloc(TASK_TYPE_SYNC)` → `task_pt_config(blob)` | 每个 binding 以 `TASK_TYPE_TRIG_TASK` 建一次并缓存；指针变化优先复用 binding；binding 槽满或超过 `S600_MAX_TASKS` 预算时按 LRU 重绑定/跨 session 淘汰 |
| 开核/执行 | `core_open(1 << core_index, CHOOSE_BY_CAP)` → `core_process` | core 在 ctx 里缓存；同步 API 提交后 `task_wait`，异步 API 入该 ctx 的 FIFO 队列，`stream_sync`/`ctx_sync` 等待；多核用 `s600_open_multi`/`s600_open_on_core` |
| 读输出 | 输出 buffer `BPU_MEM_INVALIDATE` 后写文件 | 拷贝版 invalidate 首个 OUT 并拷回；ext 默认 invalidate 全部 OUT，`ext_ex` 按 `invalidate_mask` |
| 释放 | 未显式释放（进程退出回收） | `s600_reset` 释放全部 session；`s600_close` 释放 session + `core_close`；所有错误路径清理部分构造对象 |

## 7. 资源管理

- `s600_ctx` 持有：绑定的 `core_index`、懒打开的对应 BPU core handle、最多 `S600_MAX_SESSIONS`（默认 256）个 session（LRU 替换）、`ntasks`（当前 live task 数，上限 `S600_MAX_TASKS` 默认 900）、累计统计，以及异步提交状态（默认 stream、用户 stream 链表、该 ctx FIFO job 队列、`next_seq/drained_seq/ninflight`）。
- 进程级：**一块共享 image arena**（`S600_SHARED_IMAGE_SIZE`，默认 64 MiB；失败降级到 32/16/8/4 MiB），首次运行分配，直到进程退出才释放（`s600_reset`/`s600_close` 都不释放，以保证 firmware 侧 image 地址不变）；所有 `s600_ctx` 共享它。arena slot 元数据（偏移/大小/身份/指纹/in-flight 计数）随进程生命周期增长，不回收；默认 64 MiB 覆盖当前 VPU+TAE 全部 kernel image。
- 每个 session 持有：buffer 元数据；COPY session 还持有自己的 BPU 数据 buffer；binding 的 **blob 副本**从该 session 的 BPU blob pool（默认 ~64 KiB/chunk，固定 stride 切片，回收复用）分配；每个 binding 另持有 task（+ EXT 指针快照）。这样 blob 只占少量 `hb_bpu_mem_alloc` 映射，900 task 预算才可用；session 释放时整块释放 blob pool。
- 构建失败时在内部释放已分配部分（含 `ntasks` 回退）；session 满时按 LRU 释放（释放其全部 binding/task）；binding 满或 task 预算满时按 LRU 重绑定/跨 session 淘汰（不触碰共享 image）；若原 session 因此失去最后一个 binding，则移除该 session；若构建/绑定创建因资源不足失败，会尝试淘汰其它 session 重试。
- `s600_reset(ctx)`：先 `ctx_sync` 完成所有异步任务（copy 路径写回 `out`），再释放全部 session（全部 binding/task + COPY buffer），`ntasks` 归零，保留 core、共享 image arena、stream 对象与统计；清空 legacy base-0 活动标记（下次 legacy 运行重拷）；arena slot 保留，下次 session miss 时按内容指纹复用或刷新（原地偏移不变）。
- `s600_purge_bindings(ctx)`（新增，见 8.11）：先 `ctx_sync`/drain 全部异步任务，再只释放所有 **EXT** session（binding/task/blob 及其 `s->iova_checks`），`nsessions`/`ntasks` 相应减少；保留 core、共享 image arena/slot、COPY session、stream 对象与累计统计。返回 0；invalid ctx 或等待 in-flight 失败时返回 -1（队列仍被排空、EXT 缓存仍被清掉）。下次 EXT run 重建 session/binding（复用 arena image slot）；用于在 `hb_bpu_mem_free()` 释放曾被缓存引用的 BPU buffer 之前/之后显式失效缓存。
- `s600_close(ctx)`：先 `ctx_sync`，再释放所有用户 `s600_stream`、全部 session 并关闭 core；共享 image arena 保留到进程退出（若进程还会创建新 ctx，直接复用同一 arena/slots）。
- **统一显存管理器**：`s600_mem_*` 维护进程级分配表/复用池/分类统计/上限/OOM（见 3.10）；runtime 内部 arena/blob/COPY 申请已全部改走它，`s600_reset`/`s600_close` 释放的块默认进入复用池（最多 16 MiB / 256 块），并非立即归还 libbpu；需要确认实际映射释放时调 `s600_mem_purge_pool()`。TAE/own 私有 `hb_bpu_mem_alloc/free` 仍绕过该管理器，统计不覆盖。`s600_close` 后共享 image arena 仍在 in_use（进程级生命周期），不是泄漏。
- **copy worker 与同步原语**：每个 ctx 懒启动一个 copy worker 线程并在 `s600_open` 初始化 `sync_mu/sync_cv`；`s600_close` 会先 drain、等待 copy、invalidate 图、置 `copy_stop` 并 `pthread_join` 后再销毁 mutex/cond。事件/拷贝等待使用该 cv；copy 失败会在下次 sync/event_sync 返回 -1。
- **进程级 live task 预算**：`g_live_tasks` 原子计数，所有 ctx 共享 `S600_MAX_TASKS_GLOBAL=1000`；每个 ctx 仍受 `S600_MAX_TASKS=900` 限制。`binding_task_free` 在所有 `reset/close/session evict` 路径递减（含 COPY/EXT/graph pinned 释放）；`s600_reset`/`s600_close` 后全局计数回落，不应残留 task。`S600_MAX_TASKS_GLOBAL` 应与 `hb_bpu_task_alloc` 进程上限（~1010–1016）保持余量，不要设到接近硬上限。
- **graph pin 资源**：每个活图节点 pin 一个 EXT binding/task（retargetable 节点独占）；这些 task 计入 ctx `ntasks` 且不会被会话/binding LRU 淘汰或 `s600_purge_bindings` 前的旧逻辑回收；`s600_purge_bindings`/`reset`/`close` 先 invalidate 图（解除 pin）再释放 session。若图 pin 过多导致 task 预算紧，优先用非 retargetable 共享节点或减少同时存活的图。
- `s600_open`/`s600_open_multi` 会尝试把进程 `RLIMIT_NOFILE` 软限制提高到 `4 * S600_MAX_TASKS * S600_MAX_CORES + 1024`（默认 15424，不超过硬限制）；若失败只打印告警。
- `s600_run_ext`/`s600_run_ext_ex` 的调用方 buffer 不归库管理：库只读写其地址，绝不 `free`/`hb_bpu_mem_free`。调用方可以在 `s600_reset`/`s600_close` 之后释放这些内存，或先调用 `s600_purge_bindings(ctx)`（同时保证没有其它 ctx/线程仍在使用该 buffer）；从 HEAD `85a1a1c` 起 runtime 还会在 EXT binding 命中时自动校验 IOVA（见 8.11），所以 free + realloc 返回同 VA 不同 IOVA 时也会自动刷新，但显式 purge 仍推荐用于及时释放 task/blob 并避免短暂持有悬空指针。
- 内存/任务数上限：默认 256 session × 640 binding，同时受 ctx 级 `S600_MAX_TASKS=900` 约束（`ntasks` 永不超限、无泄漏）；若 BPU task/内存紧张可编译期调小 `S600_MAX_SESSIONS` / `S600_MAX_BINDINGS` / `S600_MAX_TASKS`（`S600_MAX_BINDINGS=1` 即退化为「每次指针变化原地重绑定」）。
- **每个 ctx 不是线程安全的**；多核并行时每个线程使用自己的 core-bound ctx（`s600_open_multi` 返回的 `c[i]`），ctx 之间共享 image arena 的元数据已用互斥锁保护。多个 core-bound ctx 可以同时有 in-flight 任务；跨 ctx 无顺序保证，依赖需 `s600_ctx_sync()` 或额外同步。只需保证不同线程不同时调用同一个 ctx 即可。
- 跨进程互不影响；每个进程首次运行都会分配自己的共享 image arena（默认 64 MiB，可能降级）。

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
$ ./bin/tests/test_runtime_multi    # 4 核 per-core IOVA 正确性 + 4 线程并行加速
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
- **当时的结论（后被 8.7 修正）**：当时把现象归因于「firmware 锁存/只认第一个 task 的 image 地址」。实际上 **BPU 锁存的是 image 映射基址；真正的问题是 image 内代码/命令模板是位置相关的**（call 目标与 command 模板引用都编码为 image 内绝对偏移），放进非零 offset 或不同分配而不重定位必然执行错。当时同一块大分配里给不同 session 不同 offset 也失败，正是因为**没有做重定位**，而不是固件不认不同 offset。

**第一阶段修复（历史）**：runtime 改为整个进程只使用**一块固定地址的共享 image**（当时 `S600_SHARED_IMAGE_SIZE` 默认 8 MiB，`hb_bpu_mem_alloc(..., 513)` 一次，直到进程退出不释放，保证 iova/VA 不变）。所有 session 的 `IMG*` 补丁都指向这块共享 image 的基址 + delta；每次运行前 `shared_image_activate()` 在当前活动 kernel 的 `image` 指针/长度变化时把 `k->image` 拷进共享 image 并 CLEAN；`s600_reset` / `s600_close` 清空活动标记但不释放共享 image。这样所有 task 的 image 地址始终相同，同时保留多 session / binding 缓存与 ext 零拷贝。

**最终形态（8.7）**：共享分配升级为 **packed image arena**。所有带 reloc 表的 kernel 各自占用固定 slot（默认从 0x1000 开始），首次注册时拷贝并按 `s600_reloc_t` 表重定位，之后常驻；所有 task 仍共用同一 image 基址，因此不同 kernel 可以同时驻留并连续排队，不再需要在 kernel 间拷贝/切图。`reloc==NULL` 的旧 kernel 或 arena 满回退时仍走上述 base-0 单 image 路径。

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
- **再引入 packed arena + reloc 后**（同一同步 benchmark，image 不再逐 shape 拷贝）：`test_tae_prepare_bench --mm-only` M=1 wall **108.49–110.60 ms**（dev 103.68–105.81 ms）、M=16 wall **187.78–192.32 ms**（dev 106.60–110.48 ms），`bit-identical: f16=yes f32=yes`，`rebinds=0`、`task_evictions=0`、`ntasks=90`；`test_tae_mm_f16_seq 1 28 0` ext 路径 wall **105.31–106.43 ms**（dev 101.13–102.24 ms）。相对上一轮省下的是 shape 切换时共享 image 的 memcpy+CLEAN 与等待，device 时间基本不变（详见 8.7）。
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

### 8.7 异步/stream、packed arena/reloc 验证与 Qwen3-like 混合序列基准

**A. 异步/stream 可行性实验（历史，仍有效；直接 libbpu probe、单 kernel VPU mul flag-0 buffer）**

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
| 显式 core mask | `core_open` 对 mask=1/2/4/8/3/15 都 rc=0 且 handle=1；但 **mask 不含 bit0**（2/4/8/6/12/14）时 `core_process`+wait rc=0、耗时相同、输出恒为 0；dmesg 出现 `arm-smmu-v3 ... bpu1_smmu` fault；4 个 core 均 power=1/clk=1.5GHz → 当时**只有 core0 能正确执行**（**已由 8.8 修复**：根因是 blob 用 core0 的 per-core IOVA；现在 per-core ctx 已可 4 核并行） |

> 早期探针曾把「同 core 换 image 输出仍是旧结果、close/reopen 不重置」解释为 firmware 锁存首个 image 地址。后续 imgprobe/reloc 实验推翻了这一解释，见 B：锁存的是 image 映射基址，真正的问题是 image 内代码/模板**位置相关**，未重定位时放到非零偏移/不同 image 必然执行错；重定位后多个 kernel 可以在同一共享分配的不同 slot 同时工作。

**B. Packed image arena 与重定位验证（imgprobe / reloc.py，板上）**

- **位置相关证据**：未重定位、放到共享 image `0x40000` 的 mul kernel 输出保持旧值/错误；把 image 内 call site（kind 0：`0x10000000|(off>>4)`）与 command 模板引用（kind 0 `0xF0003048` 后一字、kind 1 `0xF000401C` 后一字）全部 `+0x40000`、并把 blob 的 `IMG*` patch delta `+0x40000` 后，`mul@0x40000` 正确；`add@base`、`mul@base` 在任意顺序下也正确。进一步在一个 big image 里同时放 `add@0x100000` 与 `mul@0x140000`（各带重定位），两个 kernel 共享同一 image 指针/长度，交替跑 3 轮全部正确。→ **所有 kernel 的 image 放到同一共享 arena 的固定 slot、各自按 slot 重定位，就再也不需要切图/drain**。
- **runtime 实现**：`s600_reloc_t { uint32_t off, kind; }`（kind 0/1/2）；`s600_kernel_t` 末尾追加 `reloc/nreloc`；arena 默认 64 MiB，slot 默认从 `0x1000` 开始、4 KiB 对齐；slot 身份为 `(image ptr, image_len, blob ptr, blob_len, reloc ptr, nreloc)`。session miss 时计算 image 内容 64 位指纹并查/分配 slot：内容相同复用、内容变化在原 slot 偏移刷新；不同元组分配新 slot，**不 drain 其他 in-flight kernel**。`reloc==NULL` 的 kernel 走旧 base-0 路径（drain + copy + 失效所有 arena slot）；arena 满时新 kernel 也回退 base-0（正确性保持、性能退化）。每个 job 记录所用 slot/legacy 的 in-flight 引用，只在 legacy/被覆盖 slot 仍在使用时按需 drain。
- **内容指纹踩坑（重要）**：最初用 64-bit word 的 FNV-1a（`h ^= w; h *= P`）计算 image 指纹；`test_vpu_shapes` 中 `sinpi n=32/512` 在 exp2 之后失败，排查发现 exp2 与 sinpi 的 image 只差 4 个高字节（`0x321f/0x322f/0x323f/0x325f`，VPU 模板选择字），FNV-1a 的这种 word-wise 构造对它们**产生了相同哈希**，导致把 exp2 的 slot 误判为有效。改为 SplitMix64 逐 word 混洗后 `test_vpu_shapes` 全过。该 bug 只在 vpu 加入 reloc 后走 arena 路径才暴露；强制 legacy 路径（不重定位）时 `test_vpu_shapes` 通过，也反证了失败来自指纹碰撞而不是重定位本身。
- **新增用例（`test_runtime_async`）**：
  - 跨 kernel 依赖 `mul→add→mul`（一次 sync，不手动 drain）：`X=6, Y=10, Z=20` → 硬件 FIFO 对同 image 不同 kernel 保序；跨 kernel 连续入队不再被 image 切换 drain。
  - legacy (`reloc=NULL`) ↔ arena reloc 交错：`a1=6 l1=6 a2=6 l2=6`（arena 写覆盖 base-0、legacy 写失效 arena slot、session 命中刷新 slot 均验证）。
  - image 指纹刷新：同一 `s600_kernel_t` 元组复用 `img` 缓冲，leaky_relu slope 0.2 → `s600_reset` → slope 0.5，`bad=0`（内容变化触发原 slot 刷新）。
  - 小 arena 回退：`-DS600_SHARED_IMAGE_SIZE=2800000` 编译后 `test_runtime_async` 仍 PASS（日志出现 `warning: image arena full ... falling back to base-0 image`，sync 351.45 ms / async 264.61 ms，性能如预期退化）；默认 64 MiB 配置无回退告警。

**C. `tests/test_runtime_async` 默认配置结果**（`ASYNC TEST PASS`）

覆盖：A→B→C 同 image 依赖链（6/12/36）；同指针集连续 4 次 in-flight 提交（最终 6）；`mul/add/mul/add` image 交替（6/5/20/9）；跨 kernel 依赖与 legacy/arena 交错（见 B）；cacheable buffer 的 CLEAN/INVALIDATE mask（输出 6）；copy ring 16 次异步 + 一次 sync（enqueue 后输入改 99 仍全对）；同步/异步混用；多 stream 与跨 stream image 切换（6/5/20）；`stream_destroy` 只完成本 stream；`reset`/`close` 带 in-flight；错误路径；task 预算压力 `458 mul + 458 add` → `ntasks=900`、`task_evictions=16`、`rebinds=0`、`nsessions=2`，输出全对，reset 后 `nsessions=0 ntasks=0`。小配置（`-DS600_MAX_INFLIGHT=8 -DS600_COPY_RING_SLOTS=2 -DS600_MAX_TASKS=32 -DS600_MAX_BINDINGS=16 -DS600_MAX_SESSIONS=16`）在 arena 改造后重测仍 PASS（`sets=24+24 ntasks=32 task_evictions=8 rebinds=16`，sync 169.64 / async 102.80 ms）；默认配置与 2.8MB 小 arena 回退配置也都已验证。

**Qwen3-like 混合序列同步 vs 异步基准**（`test_runtime_async`）：每层 28 次 dispatch、5 个 kernel，**按 kernel 交错**（不再按 image 分组）：TAE mm64 ×12（4 个投影 ×3 hi/lo term）、TAE mm128 ×6（3 term）、VPU `mul` ext ×2 + `s600_run_async` copy ×2、VPU `exp` ×4、VPU `add` ×2；28 层/token；每次 enqueue 前模拟 **50 µs host 准备**（39.2 ms/token）；3 次重复取平均：

| 同一交错顺序（28 dispatch/层 × 28 层） | 同步 wall | 异步 wall | 异步相对同步 |
|---|---|---|---|
| 强制 legacy（不重定位、走旧 base-0 切图） | **221.04 ms**（281.9 µs/dispatch） | **168.33 ms**（214.7 µs/dispatch） | 快 23.8% |
| **arena + reloc（当前）** | **168.04–170.33 ms**（214.3–217.3 µs/dispatch） | **106.21–106.32 ms**（135.5–135.6 µs/dispatch） | **快 36.7–37.6%（61.7–64.1 ms/token）** |

- 交错顺序下，旧路径每次 kernel 切换都要 drain/拷贝；arena 后 5 个 kernel 各在固定 slot，异步队列可跨 kernel 连续提交，async 已接近 device floor（总 device 时间约 106 ms；39.2 ms host 准备基本被隐藏）。
- 旧版（按 image 分组的顺序）异步是 111.3–111.6 ms、同步 179–180.6 ms；分组顺序本身把同 image 任务聚在一起，掩盖了切图开销。改用交错顺序后 legacy 的 async 退化到 168.33 ms，而 arena 降到 106.21 ms，才能体现 packed arena 的收益。
- 统计（arena 一次运行）：sync `hits=3130 misses=6 binding_builds=27 rebinds=0 task_evictions=0 nsessions=6 ntasks=27`；async `hits=3128 misses=8 binding_builds=29 rebinds=0 task_evictions=0 nsessions=8 ntasks=29`（不同测试顺序下 miss 数略有差异）。
- 说明：benchmark 用静态 `s600_kernel_tae_mm64_si8`/`mm128_si8` 和 VPU 静态 kernel，3-term 是同一 TAE kernel 的 3 个指针集；`s600_tae_mm_f16` 高层 wrapper 仍是同步 API（内部 `s600_run_ext_ex`），这里测的是 runtime 异步队列 + packed arena 在混排中的收益；真实 Qwen3 decode 的 TAE 投影若要在客户端异步，需要调用方按 3-term 调 `s600_run_ext_async`（或后续给 TAE 增加 async 接口）。

**D. 回归（最终树，全部套 `/tmp/bpu_lock.sh`，无残留）**

| 测试 | 结果 |
|---|---|
| `test_runtime` | `RESULT: PASS`（32 runs, failures/diffs=0） |
| `test_runtime_ext` | `RESULT: PASS` |
| `test_runtime_capacity` | `PASS (failures=0)` |
| `test_runtime_async` | `ASYNC TEST PASS` |
| `test_tae_reloc` | `PASS`（含 mm 重定位；bmm/i8 当前 `nreloc=0` 占位） |
| `test_tae_shapes` / `test_tae_bmm` / `test_tae_hilo` / `test_tae_si8` / `test_tae_mm_f16` | `PASS` |
| `test_vpu_ops` / `test_vpu_reduce` / `test_vpu_f32` / `test_vpu_f16` / `test_vpu_shapes` / `test_vpu_large` | `PASS`（`test_vpu_shapes` 修复指纹碰撞后 PASS；`test_vpu_large` 217 cases 0 failures） |
| `test_tae_mm_f16_seq 1 28 0`（ext） | rc=0，wall **105.31–106.43 ms** / dev **101.13–102.24 ms** |
| `test_tae_prepare_bench --mm-only`（ext） | M=1 wall **108.49–110.60 ms**（dev 103.68–105.81），M=16 wall **187.78–192.32 ms**（dev 106.60–110.48），`bit-identical: f16=yes f32=yes`，`rebinds=0`、`task_evictions=0`、`ntasks=90` |

> 与 arena 改造前（旧 base-0 切图）相比，`test_tae_mm_f16_seq` wall 从 ~120–123 ms 降到 ~105.6 ms，`test_tae_prepare_bench` M=1 从 ~128–130 ms 降到 ~108.5 ms、M=16 从 ~207–209 ms 降到 ~187.8 ms：省掉的是 196/196 次（或 M=16 的更多）shape 切换时 image 的 memcpy+CLEAN 与排队阻塞；device 时间基本不变。

### 8.8 多核（core0..3）修复与 4 核并行/带宽记录

**根因**：`hb_bpu_mem_alloc()` 的 `device_iova`/`host_iova` 每核不同；旧 runtime 用 core0 的 iova 回填所有 task 的 blob，task 被调度到 core1..3 时 SMMU 翻译错误 → `bpu1_smmu` fault、输出 0。单核验证（实验副本改 `core_index=i`，mask=1<<i）：core0/1/2/3 跑 `test_runtime` 全 PASS，与 mk_run 数值 IDENTICAL（约 158–160 µs/op）。随后实现 per-core ctx（`s600_open_on_core`/`s600_open_multi`），每个 ctx 的 session 按自己的 core 回填 DEV/HOST/IMGDEV/IMGHOST，并给 binding blob 加 per-session pool。

**4 核正确性**（`tests/test_runtime_multi`）：4 个 ctx 的 core0..3 各自 VPU mul（ext 与 copy 路径）输出 6/9/12/15 全对；每块 flag-0 buffer 的 4 个 core `device_iova`/`host_iova` 均非 0、且各核不同。

**4 核并行吞吐（VPU mul）**：

| 方式 | 单线程/单核 | 4 核 | 聚合倍数 |
|---|---|---|---|
| 4 线程，每核异步 stream（`test_runtime_multi`，n=16384，12 轮） | 工作 11.45 ms | wall 12.47 ms（worker max 12.12） | **3.67x** |
| 4 线程，每核同步 API（n=131072，160 task/线程） | 30.73 ms | 32.94 ms | **3.73x** |
| 4 线程，每核异步 stream（n=131072，160 task/线程） | 21.38 ms | 21.99 ms | **3.89x** |
| 单线程串行给 4 个 ctx 的 stream 入队（n=131072，160 task/核） | 9.90 ms（单核 80 task） | 14.32 ms（4 核共 320 task） | 2.76x（host 入队瓶颈） |

即：4 个 core 可以真正并行；小任务时单线程入队成为瓶颈（每任务入队 ~40 µs），每核一线程/每核一 stream 可到 ~3.7–3.9x。多核吞吐提升对 TAE 投影/大 kernel 更明显（host 开销摊薄）。

**4 核聚合带宽（TAE lm_head 1024×151936 w8，每进程/核跑 5 次平均；hi+lo 权重 311.2 MB）**：

| 场景 | 单核 dev 均值 | 单核带宽 | 4 核并发每核 dev 均值 | 每核带宽 | 4 核聚合带宽 |
|---|---|---|---|---|---|
| core0 单进程（最新构建） | 4.533 ms | 68.6 GB/s | — | — | — |
| core0..3 各一进程并发 | — | — | 9.90–11.09 ms（min 7.17–10.26） | 28.1–31.4 GB/s | **~119 GB/s**（4×~30） |
| 较早一次构建（TAE 尚慢，单核 45.9 GB/s） | 6.774 ms | 45.9 GB/s | 9.23–10.10 ms | 30.8–33.7 GB/s | ~134 GB/s |

最新一次实测：4 核并发时单核带宽从 68.6 GB/s 降到 ~30 GB/s，**聚合 ~119 GB/s，仅约 1.74x**（之前一次为 134 GB/s、2.9x）——远低于 4x，也**没有达到 150 GB/s**，说明已撞到共享 DRAM 带宽上限。如果按 fp16 权重 155.6 MB 计，单核 34.3 GB/s、聚合 ~60 GB/s。结论：tensor-parallel 把 N 摊到 4 核时，单 token/小 M 的权重读取收益会被共享带宽限制在约 **1.7–1.8x** 左右（具体随系统负载/TAE 实现变化），需要同时用 compute-bound 的 prefill 或减少权重读取（4-bit/复用）才能接近 4x；decode 还要算跨核通信/同步。

**每核 task 预算/资源上限实测**：

- 进程级 **BPU 内存映射上限 2048**（`hb_bpu_mem_alloc` 次数，Raising RLIMIT_NOFILE 后仍存在；空循环到 2048 次报 `Set BPU Core0 IOMMU MAP failed`）。因此不能每 binding 一次 `hb_bpu_mem_alloc`；改 per-session blob pool 后，blobs 只占少量映射。
- 进程级 **task 句柄上限 ~1016**（`hb_bpu_task_alloc` 到约 1016 报 `ioctl to get id failed`；2-3 个 core 各 300 task 可到 900，第 4 个 core 到 116 就满）。所以「每核 ~900 独立 task」在**同一进程**里不可实现；运行时每 ctx 预算仍独立 900，但总 live binding 建议 ≤~1000；要每核 900 必须**每核一进程**。`test_runtime_multi` 目前只验证每核正确性 + 并行度，不强制 4×900。

**备注**：TAE 高层 `s600_tae_mm_f16_oneshot` 在 core0..3 单核依次调用全部 rc=0 且 sum 完全一致；其模块 scratch/worker pool 是进程级、头文件声明 not thread-safe，所以同进程 4 核并行 TAE 需要改成每核一进程，或由 TAE owner 做 per-thread 化。

### 8.9 单算子下发开销：110 µs/task 归因与 runtime 热路径优化

环境：板端 `cb07727` 之上（本节的 runtime 改动），`/tmp/bpu_lock.sh`，Qwen3-0.6B fp16 eager、`FLAGOS_S600_ASYNC=1`。探针在 `~/dispatch_cur/probes/`（`probe_dev/probe2_dev/probe3_coherence/probe5_cache/probe6_types/probe7_cache_stress/probe_host`）以及 `libbpu_prof.c`（`LD_PRELOAD` 拦截 `hb_bpu_*`/`s600_*` 统计调用次数与耗时），都不入库。

#### 8.9.1 设备侧：~110 µs/task 是固件/驱动的 per-task 固定开销（不是电源/时钟门控）

直接走 libbpu（`vpu_mul`/`tae_mm64_si8`/`tae_mm128_si8`，`TASK_TYPE_TRIG_TASK`）：

| 实验 | 结果 |
|---|---|
| `vpu_mul`（image 49 KB，3×4 KB data）背靠背 16 task | **~109 µs/task**（enqueue 11 µs/task） |
| `tae_mm64_si8`（image 1.38 MB，3×16 KB data）背靠背 16 task | **~112 µs/task** |
| `tae_mm128_si8`（image 1.38 MB，3×64 KB data）背靠背 16 task | **~112 µs/task** |
| 单 task、队列空（TRIG_TASK/TRIG_CORE/SYNC） | enqueue 10–16 µs，enqueue→DONE **154–163 µs**（SYNC 的 `core_process` 阻塞 157–162 µs） |
| 队列深度 16 / 64 task | 108–113 µs/task（与数据量、image 大小、VPU/TAE 无关） |
| `hb_bpu_get_power/get_clk/get_frq_level` | 首个 task 后 core0..3 已是 `power=1, clk=1.5 GHz, frq_level=0(highest)` 并保持；执行期间无掉电/降频 |
| `hb_bpu_set_power(core, BPU_POWER_ON)` / `set_frq_level(HIGHEST)` 后 burst | 109.3 / 108.0 µs/task（无变化） |
| 空闲 0/1/2/5/10/25/50/100/200 ms 后单 task | 154–163 µs；随后 burst8 112–130 µs/task（无“唤醒延迟”台阶） |
| `hb_bpu_task_set_prio(task, 2)` | 110.6 µs/task（无变化） |
| `TASK_TYPE_GRAPH` | `core_process` 立即返回（enqueue 2.8 µs），但 task 永远停在 `TASK_PROCESS`，`core_wait`/`task_wait` 超时（rc=-4），输出不写；需要外部 trigger/依赖，不能直接替代 TRIG_TASK |
| `hb_bpu_task_processing_time`（未公开头文件 API） | 返回 -7（不可用） |

结论：**~110 µs/task 是 BPU 固件/驱动对每个 task 的固定处理成本**，与数据量、image 大小、kernel 类型、电源/时钟状态、优先级无关；host 侧 `hb_bpu_core_process` 只占 ~10–15 µs（enqueue）。因此单核设备地板 = 任务数 × ~0.11 ms：Qwen3 decode 每 token ~1795 个 task → **~197 ms/token 不可再降**（要突破只能减少 task 数，如算子融合/图回放合并 task，或把独立工作分到多核；多核不降低单 task 延迟）。

#### 8.9.2 Host 侧 Qwen3 decode 分解（`cb07727`，5 个 decode step 的 `LD_PRELOAD` 统计）

每 token 中位数（3 轮交错 A/B 的 phase_decode，含 hook；单轮 498–513 ms）：

| 项目 | 每 token | 说明 |
|---|---|---|
| **decode wall** | **508.4 ms** | 5 step 的中位数；含首步 |
| 进程 CPU（`process_time`） | 256.5 ms | host 侧真实占用（其余 ~250 ms 阻塞等设备） |
| `hb_bpu_task_wait` | 270.3 ms（1795 次，均 150.6 µs） | 每次同步 op 都 wake/等一次；含设备执行 ~217 ms（TAE 投影 102.8 + lm_head ~4.5 + ~1000 个 VPU task×~110 µs）与同步往返 ~30–50 µs/task |
| `hb_bpu_core_process` | 42.5 ms（1795 次，均 23.7 µs） | libbpu 入队成本；只能减少调用次数 |
| `hb_bpu_mem_cache_flush` | 23.4 ms（7030 次） | 其中 s600ops 自己 5515 次 / 18.7 ms，torchfl `memory.cc` 964 次 / 4.2 ms，其它 550 次 / 0.5 ms |
| `hb_bpu_task_pt_config` | 2.5 ms（138 次，均 18 µs） | 5 step 内 `task_evictions=688`（~138/token），无 rebind、无 session miss 抖动（`misses=36`） |
| `device_iova` + `host_iova` | 1.0 ms | 仅 pt_config/retarget 时打补丁用 |
| `mem_alloc`/`mem_free` | ~1.4 ms（114 次） | 解码期临时缓冲/ring |
| **非 libbpu（runtime 内部 + torchfl + PyTorch/ATen/Python）** | **~165–190 ms** | CPU 256.5 − libbpu host ~66 ms；其中 runtime 自身热路径 ~2–5 ms/token（`probe_host`：cached binding 的 `s600_run_ext_async` enqueue 9.7 µs/次，其中 core_process 占 ~8 µs；`s600_run` sync 往返 158 µs/次，设备 ~110 µs），其余是 Python/ATen dispatch（~2800 个 aten op/token）、torchfl 封装/`__torch_function__`、tensor 分配/zero/copy staging 等 |

#### 8.9.3 本次 runtime 优化（均在 `src/runtime.c`）

1. **cache 维护按 cacheability/角色最小化**（`binding_cache_bits()` + `hb_bpu_mem_is_cacheable`，每个 binding 在构建/retarget 时查询一次并缓存）：
   - 实测语义（`probe5`/`probe7`，1000/500 次紧循环 0 失败）：`BPU_NON_CACHEABLE`（flag 0，runtime 与 torchfl 的数据 tensor 都用它）**完全不需要** CLEAN/INVALIDATE（CPU 与设备一致）；`BPU_CACHEABLE`（flag 1，TAE hi/lo 权重、多 OUT 测试缓冲）仍必须按调用方掩码 CLEAN/INVALIDATE。
   - COPY 路径：只对 IN/WORKSPACE 且 cacheable 的 buffer 做 CLEAN；OUT 不再 CLEAN、也不再 INVALIDATE（`invalidate_first_out()` 对 COPY 变 no-op）；IN 带 src 时不再先 memset 整个 buffer（memcpy 已覆盖全区，仅补尾）。
   - EXT 路径：`clean_ext_all`/`clean_ext_mask` 对所有 non-cacheable buffer 都跳过 CLEAN（最初只跳过 flag0 OUT，IN/WORKSPACE 仍做空 flush；现按 `binding_buf_cacheable` 实际 cacheability 跳过）；`invalidate_mask`/`invalidate_all_out` 对 flag0 全部跳过；cacheable buffer 行为不变。`s600_run_ext_ex` 的显式掩码语义对 cacheable 缓冲保持不变。实测（LD_PRELOAD 计数）：flag0 的 `run_ext`/`run_ext_ex` CLEAN 次数 `2 → 0`/调用，flag1 保持 `3/1`、`2/3` 不变。
2. **`scan_kernel` 结果按 ctx 缓存**（32 项 direct-mapped，key = blob/image/bufs/patches/reloc 指针+长度）；命中时不再逐次遍历 patch/reloc 表、不再 calloc/free presence 位图；`s600_reset()` 清空缓存以保留「原地改 kernel 后 reset」语义。
3. **async job 描述符 free-list**（`ctx->job_free`），稳态提交/完成不再 malloc/free。
4. 负结果（未改默认值）：`S600_MAX_TASKS` 900→980/1000 时 decode 的 `task_evictions` 仍为 ~690（工作集 > 1000，不是预算紧），wall/CPU 无稳定收益；`S600_COPY_RING_SLOTS=2` 反而变慢（487.5 vs 474.5 ms），默认保持 4。

回归：`test_runtime_async`（含新加的 `test_cache_maintenance_modes`）、`test_runtime_ext`、`test_runtime_capacity`、`test_tae_reloc`、`test_vpu_reduce`、`test_tae_mm_f16_seq 1 2 0` 全部 PASS；`test_runtime` 仅 `mk_run` oracle 一项因板子重启丢失 `/tmp/mk_run`（`sh: /tmp/mk_run: not found`）失败，CPU 误差/bench/repeat 均通过。

| 指标（每 token） | `cb07727` | 本次优化 | 变化 |
|---|---|---|---|
| s600ops 自己发起的 cache_flush 次数 | 5515 | 1314 | **−76%** |
| s600ops cache_flush 时间 | 18.7 ms | 4.5 ms | **−14.2 ms** |
| 全部 cache_flush 时间 | 23.4 ms | 10.5 ms | −12.9 ms |
| decode CPU 时间（3 轮中位） | 256.5 ms | 236.7 ms | **−19.8 ms（−7.7%）** |
| decode wall（3 轮中位） | 508.4 ms | 485.9 ms | **−22.5 ms（−4.4%）** |
| `phase1_bench` decode 中位（无 hook） | 501.9 ms | 494.1 ms | −7.8 ms |

剩余可削减点（供 torchfl / 后续）：`memory.cc` 的 `flush()` 对部分 tensor 会 flush 整个 allocation block，964 次/token ≈ 4.2–5.5 ms/token，flag0 buffer 可整体跳过；torchfl ext 路径给所有 buffer（含 OUT）都置 clean mask，可少置位；TAE f32 的临时/输出缓冲用 `BPU_CACHEABLE` 才需要 invalidate；每 token 1795 次 `task_wait` 的同步往返（~30–50 µs/次）需要把一批 op 异步提交、每 token 只 sync 一次（图回放/plan）才能消掉，但 197 ms 的 device 地板只有减少 task 数（TAE 3-term 融合等）或分核才能突破。

### 8.10 每核硬件队列深度 64 与 runtime 反压（2026-06，基于 HEAD 3d676f1）

**问题**：`vpu-sched` 在 4 核并发测量时发现每核硬件队列深度约 64。我们用 baseline 运行时（`S600_MAX_INFLIGHT=256`，先同步预热全部 binding 让后续 enqueue 达到最快）在 core1 复现：第 65 次 `hb_bpu_core_process()` 返回 `rc=-2`（`BPU_INVAL`），第 65 个 async 任务入队失败；core2/core3 同样 `fail_at=64`（0-based）。core0 在同样探针里接收 200、300 个任务都没有返回 -2（core0 队列行为/深度与 core1..3 不同，具体原因未在 runtime 层继续区分）；因此 runtime 对所有 core 统一采用保守上限 56。

| 场景（预热 100/200/300 个 pointer set 的 VPU mul） | baseline `S600_MAX_INFLIGHT=256` | 修复后 |
|---|---|---|
| core0 连续 async enqueue 100/200/300 | 全部成功 | 全部成功（按 56 反压） |
| core1 连续 async enqueue 100 | **第 65 个 fail_at=64, rc=-2** | 112 全部成功，sync 后输出全对 |
| core2/core3 连续 async enqueue 200 | **第 65 个 fail_at=64, rc=-2** | 4 核各 112 个并发全部成功，输出全对 |

**修复**（`include/s600ops.h`、`src/runtime.c`，无新增导出符号，ABI 0.2.0 不变）：

1. `S600_MAX_INFLIGHT` 默认值 `256 → 56`；`runtime.c` 定义 `S600_INFLIGHT_LIMIT = min(S600_MAX_INFLIGHT, 56)`，即使编译期把它覆盖成 >56 也不会超过硬件安全值（仍可覆盖成更小，如测试用的 8）。
2. `s600_run_ext_async()`/`s600_run_async()` 在达到上限时先 `ctx_drain_one()`（完成最旧 job、应用 copy-out/invalidate），再继续入队；所有 stream 共用该 ctx 计数与队列。
3. `ctx_enqueue_job()` 在 `hb_bpu_core_process()` 返回非 `BPU_OK` 时，只要本 ctx 还有 in-flight job 就 `ctx_drain_one()` 后重试（最多 `S600_HW_QUEUE_DEPTH*2=128` 次）；队列空或 drain 失败才返回 -1 并打印 `hb_bpu_core_process (async) failed rc=...`，调用方能明确看到失败，任务不会被静默丢弃（失败路径不置 `b->inflight`、不占计数）。
4. 压测：
   - `test_runtime_async` 新增 `test_queue_backpressure`：预热 112 个 pointer set 后单 stream 连续 enqueue 112 个 ext 任务、同 ctx 两 stream 交替 112 个、copy ring 连续 80 个 `s600_run_async`；全部 enqueue rc=0、sync rc=0、输出全对；`ASYNC TEST PASS`。原有 benchmark 仍为 sync 164.05 ms/token（209.3 µs/dispatch）vs async 106.25 ms/token（135.5 µs/dispatch），async 快 35.2%。
   - `test_runtime_multi` 4 核各预热 112 个 set 后 4 线程并发 enqueue+sync：每核 112 个全部成功、bad=0、`MULTI TEST PASS`；同轮 4 核 VPU 并行加速 3.30x。
   - 为验证 retry 分支本身，临时构建 `S600_SAFE_INFLIGHT=80`（故意高于硬件 64）跑 `test_runtime_multi`：core1..3 触发 `rc=-2` 后自动 drain+重试共 143 次，4 核各 112 个任务仍全部正确（`bad=0`，`MULTI TEST PASS`）；正常默认 56 构建不会进入该重试路径。
5. 新增/扩展回归：`test_runtime_async`、`test_runtime_multi`、`test_tae_mm_batch 5 all`、`test_own_silu_mul` 全 PASS；`test_runtime` 除 `mk_run` oracle 因板上 `/tmp/mk_run` 缺失一项外，CPU 对比（max_abs_err=2.3e-7、0/1024 outliers）、bench 160.5 µs、32 次 repeat 全部通过（与 8.9.3 记录的缺 `mk_run` 环境问题一致）。

**非 cacheable buffer 的 CLEAN 修复**：`clean_ext_all`/`clean_ext_mask` 原实现只对 flag0 的 OUT 跳过，flag0 的 IN/WORKSPACE 仍调用 `hb_bpu_mem_cache_flush`；现统一按 `binding_buf_cacheable()`（`hb_bpu_mem_is_cacheable` 的每 binding 缓存位）跳过。用 LD_PRELOAD 拦截 `hb_bpu_mem_cache_flush` 实测（预热后单次调用）：

| 调用 | flag0 CLEAN/INV（修复前） | flag0 CLEAN/INV（修复后） | flag1 CLEAN/INV（两版相同） |
|---|---|---|---|
| `s600_run_ext`（全量） | 2 / 0 | **0 / 0** | 3 / 1 |
| `s600_run_ext_ex(clean_mask=3, invalidate_mask=7)` | 2 / 0 | **0 / 0** | 2 / 3 |

（`run_ext_ex` 的 inv 计数为 3 是因为该探针把 `invalidate_mask=7` 、`clean_mask=3` 传入，含 3 个 cacheable buffer 的 invalidate 路径；flag1 两版逐项不变。）

**可选（异步批处理用法）**：本次没有新增批量提交 API（避免扩 ABI）；现有 `s600_run_ext_async`/`s600_run_async` 一次 enqueue 一个任务、由后台硬件队列连续执行，配合一次 `s600_stream_sync()` 就是推荐的同核批处理方式。`test_runtime_async` benchmark 显示 async 批处理相比逐任务同步仍快 ~35%；`vpu-sched` 测的 ext sync `task_wait` 145–185 µs、copy path 163–226 µs、enqueue ~20 µs 与 8.9 的归因一致，进一步降低单次提交成本需要减少 task 数或图回放，而不是再加一层薄封装。

### 8.11 stale EXT binding：根因、自动 IOVA 校验与 `s600_purge_bindings`（2026-06，基于 HEAD 85a1a1c）

**根因**：EXT session/binding 缓存按 kernel 身份 + 调用方 CPU 指针集命中；binding 的 `blob_copy` 里写死了构建时的 DEV/HOST IOVA，task 也由该 blob 配置。S600 上 `hb_bpu_mem_free()` 后再次 `hb_bpu_mem_alloc()` 会返回**同一 CPU VA 但不同 IOVA**（见下），于是指针集仍然“命中”，旧 binding 却继续用已释放/旧映射的 device 地址 → 输出错值/0。TAE 在第三次 `weight_prepare`/free 循环复现（`s600_reset` 或常驻权重则正常），已在 `85a1a1c` 用按大小回收的 BPU block pool 规避（`tae_bpu_alloc/tae_bpu_free`，不再 `hb_bpu_mem_free`）。这是 runtime 通用隐患：VPU/own/torchfl 等任何调用方 free/realloc 被 EXT 缓存引用的 BPU 指针都可能触发。

**板端实测（`/tmp/stale_alloc_probe`，libbpu 2.2.15）**：3 个 4 KiB flag0 缓冲每次 `free` 后重新 `alloc`，CPU VA 完全不变（如 `0xffffa48c0000/0xffffa3ad0000/0xffffa3ac0000`），而 device/host IOVA 每一轮都变化（iter0→1 即变化）；`hb_bpu_mem_device_iova()` 234.7 ns/call，`hb_bpu_mem_host_iova()` 231.6 ns/call。

**baseline 复现**（`/tmp/stale_repro.c` 链接 HEAD `85a1a1c` 的 lib，不 purge）：首次输入 (2,3) → out=6；free 后重新 alloc 得到同 VA/新 IOVA，输入 (4,5)（期望 20）再跑 → **out=0**。修复后同一探针 → **out=20**，`rebinds 0→1`。

**修复机制**（`include/s600ops.h`、`src/runtime.c`，无结构体布局/已有符号变化）：

1. **`s600_purge_bindings(s600_ctx *ctx)`（新增导出）**：先 `ctx_drain_all()` 完成本 ctx 全部 in-flight 异步任务（copy-out/invalidate 照常执行，**不会释放仍被队列引用的 binding**），再释放所有 EXT session（binding/task/blob/`iova_checks`），保留 core、共享 image arena/slot、COPY session、stream 和累计统计。返回 0；invalid ctx 或 wait 失败返回 -1（队列仍排空、EXT 缓存仍清）。下一次 EXT run 重新走 `session_create`/`binding_build_fresh`，用当前映射重新 patch；arena 中同一 kernel 的 image slot 直接复用。
2. **命中时自动校验 IOVA**：`session_build_shared()` 在 EXT session 建立时扫描 `k->patches`，对每个出现 DEV/HOST 补丁的 buffer 生成去重检查表 `iova_checks[]`（每个 entry 是 buffer idx + patch kind + blob 内首个该 kind 补丁的 8 字节偏移）。`binding_iova_stale()` 在每次 EXT 指针集命中时，从 `b->blob_copy` 读出当初 patch 进去的 8 字节期望值，与当前 `hb_bpu_mem_device_iova()` / `hb_bpu_mem_host_iova()` 比较（纯 64 位整数比较，无字符串/扫描）：
   - `cur != old && cur != 0`：IOVA 迁移到新映射 → 同步/异步路径自动 `binding_retarget()`（重算 `cache_bits`、重拷/重 patch blob、优先复用 task 的 `pt_config`，失败则重建 task；`stats.rebinds++`）；如果 retarget 失败则丢弃该 binding 并在本轮重新 acquire。
   - `old != 0 && cur == 0`：buffer 已 free 且尚未 realloc（悬空映射）→ 返回明确错误（`cached EXT binding buffer mapping is gone (freed BPU buffer not reallocated); call s600_purge_bindings() ...`，run API 返回 -1），不会静默使用悬空/旧地址。
   - 相同指针集仍在 in-flight 时，`get_ext_binding_async()` 先等该 binding drain，再对复用的 binding 做同样校验/刷新。
   - 校验覆盖 `s600_run_ext`/`s600_run_ext_ex`/`s600_run_ext_async`；COPY 路径的 buffer 由 runtime 自己拥有，不做该校验；`s600_run_ext_async`/`s600_run_async` 的 signal 路径共用 `get_ext_binding_async()`。
3. **开销控制**：`runtime.c` 编译宏 `S600_BINDING_IOVA_CHECK`（默认 **2**）：`2` 校验每个唯一 `(buffer,DEV/HOST)` 对（3 个 buffer 的 VPU/TAE 约 6 次 lookups）；`1` 每个 buffer 只查一次（优先 DEV，否则 HOST）；`0` 关闭自动校验（此时调用方**必须**在 free 前显式 `s600_purge_bindings`）。板端 64 预热指针集、每批 32 个 `s600_run_ext_async`（不触发 56 反压）的 enqueue host 开销：baseline best 10.74 / avg 11.21 µs，默认全量校验 best 13.49 / avg 14.04 µs（**+2.75–2.83 µs/enqueue**，约 +25% 入队 host 时间；相对 ~110 µs 的单 task 约 2.5%；`test_runtime_async` 混合序列 benchmark 的 sync/async wall 在噪声内：sync 170.08 ms、async 106.22 ms，async 快 37.5%）。若某部署把入队 host 开销置于最高优先级，可编译 `-DS600_BINDING_IOVA_CHECK=1`（约减半）或 `0` 并严格在 free 前 purge。

**`hb_bpu_mem_free` 调用点审计（`grep -R hb_bpu_mem_free src/`）**

| 文件/位置 | 释放对象 | 是否可能被 runtime EXT 缓存引用 | 结论/风险 |
|---|---|---|---|
| `src/runtime.c`：`binding_ensure_blob` 失败路径、`binding_release_blob`、`session_free` 的 blob chunk、COPY `s->ptrs` | runtime 自己分配的 blob/chunk/COPY 数据 buffer | 否（EXT 的 `ext_ptrs` 是调用方指针，runtime 从不 free；binding/blob 由 runtime 自己管理生命周期） | 安全；`s600_reset`/`s600_close`/session 淘汰/Binding LRU 只释放 runtime 自己拥有的 task/blob/COPY buffer，不触碰调用方 BPU 内存 |
| `src/tae/tae_mm_f16.c`（`tae_bpu_free`，`ensure_scratch`/weight 释放） | TAE 权重/scratch | 是（TAE 高层 wrapper 内部把这些 buffer 传给 `s600_run_ext_ex`/async） | **85a1a1c 已修复**：`tae_bpu_alloc/free` 是进程内按精确字节大小的回收池，不再 `hb_bpu_mem_free`，VA/IOVA 全程稳定；pool 节点本身 `malloc/free`，不释放 BPU 映射。不再有直接 `hb_bpu_mem_free` 调用 |
| `src/tae/tae_bmm.c`：`bmm_ensure_device`、`bmm_ensure_long`、`bmm_ensure_multi` | 设备 A/B/C buffer | 仅在**分配失败的错误清理路径** free 刚分配、尚未写入全局/尚未传给 runtime 的临时 buffer | 安全；成功路径的设备 buffer 持久存活，后续不 free |
| `src/vpu/vpu_reduce.c`：`dev_grow(ctx, ...)`（`g_bmm_dev[4]`） | 合并 bmm 的 cacheable 设备 staging buffer | **是**：`bmm_merged_ext` 把 `g_bmm_dev` 的子指针作为 EXT 输入/输出传给 `s600_run_ext_ex` | 原风险点：后续更大 shape 触发 `dev_grow` 时 free+alloc 若得到同 VA/新 IOVA，旧 binding 会 stale。**vpu 当前工作区已配合修改：`dev_grow` 在 `hb_bpu_mem_free` 前调用 `s600_purge_bindings(ctx)`（vpu 侧改动，非本次 runtime 提交范围；若该改动未合入则 runtime 自动校验仍会 retarget 兜底）**；也可进一步改为回收池/按最大 shape 常驻 |
| `src/own/*` | 无 `hb_bpu_mem_alloc/free` 调用 | own 算子使用调用方传入的 buffer | 由调用方（torchfl/测试等）负责；若调用方 free/realloc 曾被 EXT 缓存引用的 BPU 指针，依赖 runtime 自动校验或 purge |
| `tests/*` | 测试直接 alloc/free BPU buffer | 部分测试在 reset/close 前释放（既有写法）；新测试刻意模拟 | runtime 自动校验/显式 purge 后安全；本次新增 stale 回归覆盖 |

`src/runtime.c` 自身释放路径结论：**安全**——它只释放自己拥有的共享 image、blob chunk/slice、COPY 数据 buffer 和 task，从不 `hb_bpu_mem_free` 调用方的 EXT buffer，也不在 in-flight 时释放（`s600_purge_bindings`/`s600_reset`/`s600_close` 都先 drain；session/binding 淘汰只选非 in-flight binding）。另：`s600_reset`/`s600_close` 会清空全部 session（含 EXT），释放后下一次 run 自然重建；`s600_purge_bindings` 是保留 COPY 与 image/arena 的轻量版本。

**回归（最终树，`~/bpu_lock.sh` 串行，未 kill -9）**

| 测试 | 结果 |
|---|---|
| baseline `/tmp/stale_repro_base`（HEAD 85a1a1c，不 purge） | 首次 out=6；同 VA/新 IOVA 后 out=**0**（复现 stale） |
| fixed `/tmp/stale_repro_new` | 首次 out=6；同 VA/新 IOVA 后 out=**20**（自动 retarget，`rebinds 0→1`） |
| fixed `/tmp/stale_unmapped_probe`（free 后不 realloc 直接 run） | rc=**-1**，stderr 明确提示 `cached EXT binding buffer mapping is gone ... call s600_purge_bindings()`（无静默旧值） |
| `test_runtime_async`（新增 `test_stale_binding_iova` + 原 queue/benchmark） | **PASS**：auto-detect sync out=20.0（rebinds 0→1）；auto-detect async out=42.0；显式 purge 后 `nsessions=0/ntasks=0`，out=72.0；带 in-flight job purge out=110.0；原有 `async` benchmark sync 170.08 / async 106.22 ms/token（快 37.5%） |
| `test_runtime_multi` | **PASS**：4 核并行 3.00x；4 核各 112 个预热 async 任务 bad=0 |
| `test_runtime`（fixtures `~/bpumirror/cap_*`） | **PASS**（`mk_run` oracle IDENTICAL，CPU max_abs_err=2.31e-7，bench 160.3 µs，32 repeat 0 diff） |
| `test_tae_mm_f16_reuse` | **PASS**：repeat-1024 / random / mixed / m16 / batch / threads 全 OK，`fixed_maxdiff=0` |
| `test_tae_mm_batch 5 all` | **PASS**（lm_head 1/2/3/4 core 正确；4-core layer 0.992 ms） |
| `test_own_silu_mul` | **ALL OK** |

**说明/限制**：自动校验只覆盖 EXT binding 的 DEV/HOST 补丁；`ADDR` 是 CPU VA（指针集已匹配）、`IMG*` 是 runtime 自己拥有的共享 image（地址终身稳定）、`CORE` 是常量。调用方若在任务 in-flight 时释放/覆盖 buffer，旧 task 可能已经访问了错误内存，runtime 无法事后修复——必须等 `stream_sync`/`ctx_sync` 或 `s600_purge_bindings()` 完成后再 free。purge 是本 ctx 操作；多 ctx 共享同一 BPU buffer 时需对每个仍缓存它的 ctx purge，自动校验则在各自下一次命中时兜底。

### 8.12 运行时引擎：统一显存/copy/event/graph/retarget（2026-06，HEAD 48527ad 之上 WIP）

环境：S600 板、gcc 13.3、`libbpu` 2.2.15；所有测试经 `~/bpu_lock.sh`。新增测试 `tests/test_runtime_engine.c` 一次覆盖：统一显存（分类/池复用/硬上限 OOM/4 线程并发/runtime arena+blob 归账）、DMA copy 与 gather（sync/async）、copy↔BPU 同 stream 顺序、同 ctx/跨核 event、graph（多节点链、重复 launch、copy 节点、capture、per-launch retarget 含 in-flight 重入、purge 失效安全、32 节点入队基准）。板端结果：**ENGINE TEST PASS**；上游回归 `test_runtime_async`、`test_runtime_multi` 在加入本阶段代码后 PASS。

实测数据（32 个独立 4 KiB 三元组 `mul` 节点）：
- `s600_graph_launch`（默认全量 IOVA 校验）：**14.38 µs/node**；
- `s600_graph_launch_ex(TRUST_IOVA)`：**11.00 µs/node**（接近 `hb_bpu_core_process` 硬件下发下限）；
- 32 次 `s600_run_ext_async` 批量入队：**14.10 µs/node**；
- 32 节点 graph launch+sync wall：safe 3.69 ms / trust 3.58 ms（warmup 3.70 ms；含 32 × ~110 µs 设备执行）。
- 结论：graph 的核心收益是**一次调用整图提交 + 一次 sync**、去掉逐节点 host API/同步与后续可 retarget/capture；per-node 仍受 `core_process` 固定开销限制。`TRUST_IOVA` 适合静态 PlanHandle；默认 launch 保持 IOVA 安全校验。
- 大 arena+offset 探针：`s600_mem_alloc(4 MiB)` 后 `base+4096/+8192` 作 `run_ext_ex` 输入输出（输出 6）、`s600_copy` 64 KiB（match=1）、`s600_gather_rows`（match=1）均通过；`hb_bpu_mem_device_iova` 随 offset 正确递增（base=fd2c00000, +0x1000, +0x2000），`host_iova` 同理。
- 早前 DMA 探针：BPU→BPU `hb_bpu_memcpy` 64 KiB 平均约 57 µs（~1.15 GB/s）；flag0/flag1 与 CPU_TO_BPU/BPU_TO_CPU 两个方向均 rc=0、数据正确。
- 显存统计样例（engine test）：runtime 归账后 `arena=67108864`，blob 池/复用与 4 线程并发后 `n_allocs=409, n_frees=408, n_reuses=399, n_oom=1`；池默认 16 MiB。注意共享 arena 在 `s600_close` 后仍 in_use；stats 不清零。
- retarget 生效：`set_node_arg` 后下一次 launch 通过 `binding_retarget` 在同一 task 上重 patch（两次 retarget 后输出 36；上一轮 in-flight 时再次 set+launch 输出仍正确）；scalar patch 边界/宽度校验通过，实际 scalar 槽执行待 kernel 生成器预留槽后由 isa/own 验证。
- capture：两次 `s600_run_ext_ex`（mul→add）在 scope 内执行（y=9），重放时改输入（a=3,b=4）launch+sync 得 y=16；copy 路径在 capture 中返回 -1；capture 不捕获 host pack（已限制/文档说明）。

### 8.13 第二阶段：进程级 task 预算、copy_segs、arena、多核图与 hybrid 单节点（2026-06，HEAD 7c8a10a 之上 WIP）

- **task_alloc 失败复现/修复**：4 ctx（`s600_open_multi(4)`）× 56 新指针集/步 × 12 步 = 2688 次 `s600_run_ext_ex`：
  - 修复前：`sum_ntasks` 停在 **1016**（进程硬上限），开始报 `s600_run_ext_ex: hb_bpu_task_alloc failed rc=-3`；全程 **1672 行**该错误；输出仍正确（build 失败后回退 retarget），但每步先失败一次 syscall + 打印，耗时反升（与 torchfl `ntasks=452` 同根因：单 ctx 452 + 其余 ctx/任务已达 1016）。
  - 修复后（`S600_MAX_TASKS_GLOBAL=1000`）：**0 行 `task_alloc` 失败**，`sum_ntasks` 封顶 **1000**，2688 次调用 fail=0；`test_runtime_engine` 中同一用例 `calls=2688 global_ntasks=1000/1000 evictions=1688 rebinds=1688`，任务数不增长、输出正确。单 ctx 900 行为不变（`test_runtime_capacity` 仍 PASS）。
- **copy_segs_async**：`s600_copy_segs_async` 4×256B 非连续/逆序散射 + 0 字节段 + 越界/空指针校验通过；与 `s600_copy_async`/BPU 顺序同测通过。
- **arena helper**：`s600_arena_*` 对齐/边界/重置/统计/内部指针 DMA 与 `s600_arena_alloc_kv_layer`（8 head × 16 pos × 32 dim × 2B，layer_bytes=16384、K/V 偏移 8192、head 寻址、零/溢出参数拒绝）测试通过；大 arena+offset 探针（4MiB 子地址 +4096/+8192）在 `run_ext_ex`/`s600_copy`/`s600_gather_rows` 全部正确。
- **多核/多请求**：`test_runtime_parallel` PASS——4 核独立链（共享 B、每核独立 A/X/O）2 轮（含 `TRUST_IOVA`）输出正确；4 核 partial 输出（4×(1+2+3+4)×2=40）→ 4 个 event → `s600_stream_wait_events` fan-in → core0 上 3 节点 reduction graph，输出 40 正确。
- **hybrid 单节点**：`hybrid_emit.py` 生成的两个 hybrid image 作为**一个** `s600_graph` 节点，重复 launch 2 次 + 每轮输出 arg retarget（`s600_graph_set_node_arg` 换 C 槽）：
  - `tae_mm64_si8`（ACU+VPU 基础 hybrid）：image 1,376,256B、blob 1288B、relocs=12、patches=26；graph 输出 vs 静态 `s600_tae_mm64_si8`：`relL2=0.000e+00 bitdiff=0/4096`，**PASS**。
  - `tae_mm64_si8_plus1`（额外插入 1 个 VPU call 段）：image 1,376,256B、relocs=15；graph 输出 vs 静态：`relL2=0.000e+00 bitdiff=0/4096`，**PASS**。
  - `tae_mm64_si8_plus2`（额外插入 2 个 VPU call 段；relocs=18）：graph 单节点重复 launch+retarget 输出 vs 静态 `bitdiff=0/4096`，**PASS**。此前 plus2 timeout 的根因是 `tests/test_tae_emit_probe.c` 里 `s600_reloc_t relocs[16]` 截断了 18 条 reloc（丢最后 2 条 `@VTEXT` reloc），不是 ACU↔VPU barrier 问题；改为 `[64]` 后 tae probe 与 runtime graph 测试都通过。
  - 说明 `s600_graph_add_node_ex` 对 hybrid super-task（单 task 多段 ACU/VPU）无需特殊处理；graph 预构建/pin/retarget 流程与普通 kernel 一致。
- **w8 per-weight rodata（compact 路线 A 已成立）**：tae 用 `AcuEmitter.emit(..., compact=True)` 板测 `1,1024,1024` image 从 1,376,256B 降到 **36,864B**，`test_tae_emit_probe` `relL2=0 maxabs=0 bad=0 PASS`；per-channel w_scale 写入 per-weight compact kernel rodata q[1]，M=1/M=16 各一位图（各 36,864B）。runtime **无需改动**即可承接 compact image（仍走 s600_arena/session/graph）；通用 image overlay/共享 text（B）暂不需要。tae 确认 Qwen i8 ACU text 中**没有** rodata/text 绝对地址，地址均由 task blob 的 `IMG*` patch（kind4/5/6）在绑定时写入——因此若未来需要 B'，可把 quantInfo 改为独立 buffer（`bufs[3]`）+ blob 的 `DEV/HOST/ADDR` patch，base image 共享一份 text，runtime 现有 per-node bufs/retarget 即可支持，无需新 ABI。
- **retarget / copy-node retarget 开销实测**（独立基准，56 个 `vpu_mul` 节点/步、32 个 4KiB copy 节点）：
  - 普通 56 节点 graph launch（`TRUST_IOVA`，无 retarget）：**10.70 µs/node**（launch-only 599 µs/56 节点）。
  - 每步对全部 56 节点 `set_node_arg`（dirty）后 launch：**30.83 µs/node**（1726.6 µs/56 节点）→ 每个 retarget 节点约 **+20.1 µs**（`binding_prepare` 重算 IOVA/blob patch/CLEAN + `hb_bpu_task_pt_config`；复用同一 task，不新建 task / 不增加 live task）。
  - 整步 wall（56 节点设备执行 ~6.2ms）：无 retarget **6292 µs** vs 全 retarget **6855 µs**（**+563 µs，+8.9%**；设备执行与 host 重 patch 部分重叠）；输出正确（maxerr=0）。
  - **增量 changed-arg 优化后**（`s600_graph_set_node_arg` 只对 dirty mask 中的 arg 更新 `ext_ptrs`/blob 中相应 ADDR/DEV/HOST patch，不重拷 template、不重算未变 buffer 的 IOVA；仍做一次 CLEAN+`hb_bpu_task_pt_config`）：56 节点 retarget launch **27.18 µs/node**（1521.8 µs/步），比全量 retarget 的 30.83 µs/node 降约 12%（每节点省 ~3.65µs）；整步 wall **6806.6 µs**（对比无 retarget 6329.6 µs，+477µs/+7.5%），输出 maxerr=0。剩余 ~16µs/节点主要是 `hb_bpu_task_pt_config` 固定开销，进一步优化需 kernel 侧改成“基址+pos/scalar”避免每步改指针。
  - 32 个 copy 节点每步全 retarget：整步 966–996 µs（~30–31 µs/node，含 32×4KiB DMA + launch/sync），retarget 本身只改节点字段，额外开销接近 0；输出正确。
  - 结论：qknorm 每步 56 个 per-pos 表 retarget 的 host 开销约 **1.1ms/步 launch / +0.56ms/步 wall**（相对 97ms FD 约 +0.6%）；若后续成为瓶颈，可做“基址+pos/scalar”kernel 参数（本步零重 patch）或按 changed-arg 的增量 blob patch 优化（当前为全量 patch+pt_config，单次约 20µs）。launch 前统一批量应用（当前实现）已避免 56 次 API 往返。
- **重试/错误回收**：全局预算满时新 binding 自动走 retarget/回收；`hb_bpu_task_alloc` 若因其它原因失败，`session_acquire_binding` 仍在有 free binding 时回退 retarget（有边界重试），不会泄漏 `ctx->ntasks`/`g_live_tasks`；`test_runtime_capacity` 的 1200 唯一指针集仍按 per-ctx 900 淘汰。

### 8.14 copy_segs 小段性能评估（2026-06，单核板测；当前实现未改 copy worker）

按 isa2 场景模拟 16/32/64 段 × 2–8 KiB（`/tmp/copy_bench.log`，`s600_mem_alloc` 的 non-cacheable / cacheable 两种 flags；async=当前 `s600_copy_segs_async`+sync，directDMA=主线程逐段 `hb_bpu_memcpy`，cpu=逐段 `memcpy`，cpu+flush=cacheable 时每段 src INVALIDATE + dst CLEAN，bigDMA=等价字节单次 `s600_copy_async`）：

| case | nseg×bytes | total | async | directDMA | bigDMA | cpu | cpu+flush |
|---|---|---|---|---|---|---|---|
| decode8h-nc | 16×2 KiB | 32 KiB | 89.5 µs | 76.4 µs | 56.1 µs | **22.7 µs** | 22.8 µs (nc) |
| decode8h-cache | 16×2 KiB | 32 KiB | 46.5 µs | 33.8 µs | 52.8 µs | 0.6 µs | **31.4 µs** |
| prefill8h-nc | 64×8 KiB | 512 KiB | 1820 µs | 1841 µs | **302 µs** | 353 µs | 354 µs (nc) |
| prefill8h-cache | 64×8 KiB | 512 KiB | 1823 µs | 1850 µs | **298 µs** | 25.1 µs | 197 µs |
| 32×4K-nc | 32×4 KiB | 128 KiB | 847 µs | 861 µs | **103.8 µs** | 89.2 µs | 89.5 µs (nc) |
| 32×4K-cache | 32×4 KiB | 128 KiB | 854 µs | 855 µs | **103.2 µs** | 4.3 µs | 74.1 µs |

结论：
- 当前 `async` 与 `directDMA` 几乎相同，慢在 **每段 `hb_bpu_memcpy` 的固定调用/DMA 描述符开销**（4KiB/8KiB 段每段约 26–29 µs，2KiB 段约 4.8–5.6 µs）；job/worker 同步只占 ~13–20 µs/批。与 isa2 实测 73/407 µs 同量级（他们的段数/字节组合不同）。
- **连续段合并收益最大**：512 KiB 拆 64×8 KiB 的 DMA 1820 µs → 单次 302 µs（**6×**）；128 KiB 拆 32×4 KiB 847 µs → 104 µs（**8×**）。若 isa2 的 head-major/prefill 段在 dst/src 上存在连续 run，提交时合并连续段（无需新 API）即可大幅改善；完全离散的 head 布局仍需 descriptor 批量或 CPU/内核融合。
- **CPU fast path 有 3–9× 潜力**：non-cacheable 段可直接 CPU `memcpy`（22.7 vs 89.5 µs；353 vs 1820 µs；无 cache 维护，coherent）；cacheable 段必须 src `BPU_MEM_INVALIDATE` + dst `BPU_MEM_CLEAN`（每段 flush ~1 µs；decode 31.4 vs 46.5–89.5 µs；prefill 197 vs 1820 µs）。语义上仍放在 copy worker 的 job 内（保持 stream FIFO/BPU 顺序/失败传播），仅在段执行处替换；需要 `hb_bpu_mem_is_cacheable(ptr)` 能识别 host-mapped 指针（base 与 interior offset 需验证），并把 cacheable 的维护放在 worker 内完成 CLEAN 后再 signal；若调用方不确定一致性，可加环境变量开关（如 `S600_COPY_CPU_FAST=0/1`）。
- 建议顺序：① 连续段合并（低风险，纯 DMA 路径）；② 非 cacheable 段 CPU fast path（无一致性风险）；③ cacheable 段 CPU fast path（带 INVALIDATE/CLEAN，需与 isa2 验证 BPU↔copy 交织）；④ 最终把 KV write 融进 hybrid/ACU-VPU kernel，彻底省掉 host copy 段（与 tae/isa2 对齐）。

**实现后实测（2026-06，`S600_COPY_CPU_FAST` 默认开；`/tmp/copy_bench2_cpu_inline.log` / `..._dma_inline.log`；单位 µs/次含 sync）**：

| case | DMA 回退(env=0) | 默认 CPU fast path | 加速 |
|---|---|---|---|
| 2×4KiB contig noncache | 40.87 | **5.69** | 7.2× |
| 2×4KiB contig cache | 40.89 | **4.45** | 9.2× |
| 2×4KiB scatter noncache | 63.55 | **6.27** | 10.1× |
| 16×4KiB contig noncache | 69.37 | **41.54** | 1.7×（未缓存带宽极限） |
| 16×4KiB contig cache | 69.77 | **12.01** | 5.8× |
| 16×4KiB scatter noncache | 406.96 | **49.97** | 8.1× |
| 16×4KiB scatter cache | 407.48 | **43.93** | 9.3× |
| 16×2KiB scatter noncache | 91.78 | **29.73** | 3.1× |
| 64×8KiB contig cache | 300.85 | **67.35** | 4.5× |
| 64×8KiB contig noncache | 300.86 | **321.89** | 0.9×（uncached CPU 反而慢于大块 DMA；建议 cacheable 或连续大段） |

`tests/test_own_kvwrite`（含 `s600_copy_segs_async` 的 token-major/head-major KV write；`S600_COPY_CPU_FAST` 开/关，`/tmp/phase5_all/own_kvwrite_{cpu,dma}.log`）：
- decode 8-head native：**73.90 → 12.24 µs/层**（host memcpy 2.58µs；28 层 2069→343µs），mismatch=0；
- decode 16-head expanded：**132.93 → 24.31 µs/层**（host 5.07µs）；
- prefill head-major 8-head native：**402.64 → 51.12 µs/层**（host 40.55µs；28 层 11274→1431µs），mismatch=0；
- prefill head-major 16-head expanded：873.16 → 101.77 µs/层；prefill 16-head expanded：1910.43 → 385.37 µs/层；全部 `ALL OK`。
- 说明：2×4KiB/16×4KiB 连续 cache 达到/超过目标（<15µs / ~12µs）；16×4KiB 离散段因每段 2 次 cache flush（~35µs）约 44–50µs（仍比 DMA 407µs 快 8–9×）；KV write 布局若为 cacheable 或连续大段收益更大；后续可继续合并 flush 区间/或融进 hybrid。

## 9. 限制与后续

- 拷贝版 `s600_run` 仍只返回首个 OUT buffer；多 OUT 目前只在 ext 路径全部 invalidate（应由调用方直接读各 OUT buffer）。
- 多核已支持（2026-06 修复）：根因是每个 core 的 SMMU/IOVA 不同，旧代码用 core0 iova 回填所有 blob；现在 `s600_open_on_core(i)`/`s600_open_multi()` 每核一个 core-bound ctx + 自己的 handle/session/binding 缓存，补丁按 core 回填。`s600_open()` 仍只绑定 core0；4 核必须用多核 API 并给每个 ctx 分配工作。4 核并行实测 3.67–3.89x（每核一线程/一 stream），单线程入队约 2.76–2.9x；TAE lm_head 4 核聚合约 119–134 GB/s（受共享 DRAM 带宽限制，最新一次 ~119 GB/s）。详见 3.9 与 8.8。
- 多核限制：`reloc==NULL` legacy/arena 满 base-0 路径不能与其它核并发（会失效全部 slot）；`hb_bpu_task_alloc` 是进程级 ~1016 上限（不是每核 900）；TAE 高层 wrapper 模块 scratch 非线程安全，同进程 4 核 TAE 需每核一进程或改底层 async；Python 绑定暂只暴露单核同步接口。
- 仍会触发 drain/切图的情况：① `k->reloc == NULL` 的旧/手写 image kernel（走 base-0 兼容路径）；② arena 满（默认 64 MiB 覆盖当前 VPU+TAE 全部 image；小配置或未来更大 image 集合可能触发）时回退 base-0 并打印告警；③ legacy 与 arena 交错时若 legacy task 仍在飞或覆盖了 slot 区域，会按需 drain 以保证不覆盖在用 image。④ 同一 kernel 元组内容变化且在原 slot 刷新时，若该 slot/legacy 仍有 in-flight 会先 drain。
- 重定位表由 VPU/TAE 生成器维护，runtime 只校验 `kind<=2`、`off+4<=image_len` 并按编码应用；若某个 image 还包含未列出的位置相关字，会表现出输出错误。当前 VPU（kind 0/1）和 TAE mm（kind 0/1）已验证；TAE bmm/i8 目前 `nreloc=0` 占位（按 arena 路径放入 slot，无重定位）。
- `s600_run_ext_async`/`s600_run_async` 的调用方必须在 sync 前保持 buffer 有效且不被覆盖；copy 路径的 `out` 和 ext 路径的输入/输出都受此约束（详见 3.8）。同指针集在 in-flight 时再次提交会等待前一个 task（串行），不会并发执行。
- **stale EXT binding（2026-06，HEAD 85a1a1c 后）**：EXT binding 按 CPU 指针集缓存并记录 DEV/HOST IOVA；libbpu 的 `hb_bpu_mem_free`+`alloc` 会复用 CPU VA 但换 IOVA，因此调用方 free 曾传给 EXT API 的 BPU 块前应调用 `s600_purge_bindings(ctx)`（或保留在稳定池）。runtime 在每次指针集命中时用 `hb_bpu_mem_device_iova()`/`hb_bpu_mem_host_iova()` 做 64 位校验：同 VA/新 IOVA 自动 `binding_retarget`（`rebinds++`），悬空映射返回明确 -1；详见 8.11。`S600_BINDING_IOVA_CHECK=2` 默认全量校验（约 +2.8 µs/enqueue），可编译为 1（每 buffer 一次）或 0（关闭自动校验，必须显式 purge）。`src/vpu/vpu_reduce.c::dev_grow(ctx, ...)` 原先在 free+realloc 后被 EXT 缓存引用；vpu 当前工作区已改为在 `hb_bpu_mem_free` 前调用 `s600_purge_bindings(ctx)`（vpu 侧改动，待其提交；未合入时 runtime 自动校验仍兜底）。TAE 已在 85a1a1c 用回收池规避。
- 异步任务上限为 `S600_MAX_INFLIGHT`（默认 56；有效上限 `min(S600_MAX_INFLIGHT,56)`，见 8.10）：每核硬件 TRIG_TASK 队列实测 core1..3 在 64 深度满（第 65 个 `hb_bpu_core_process` 返回 `BPU_INVAL(-2)`）；core0 可接受 300+，但统一按 56 保守反压。达到上限时 enqueue 先完成最旧任务；若 `hb_bpu_core_process` 仍失败则自动 drain 最旧 job 后重试，队列空后仍失败返回 -1，不会静默丢任务。
- 每个 ctx 的 API 非线程安全；多核时每个线程使用自己的 core-bound ctx（不同 ctx 可同时 in-flight，image arena 元数据有锁）；`s600_close` 会释放用户未显式销毁的 `s600_stream`，close 之后 stream 指针失效。
- Python 绑定目前仍只有同步 API（`s600_run*` / `s600_bench`），`KernelStruct` 已补 `reloc/nreloc` 字段（ABI 88 B）但 Python 构造的 `Kernel` 默认 `reloc=NULL`（走 base-0 路径）；异步/stream 与 reloc arena 先只暴露 C API，后续如需 Python 可加薄封装。高层 TAE f16 wrapper（`s600_tae_mm_f16` 等）、bmm/reduce 等仍是同步 API，内部调用 `s600_run_ext_ex` 时会自动 drain；如需客户端重排/异步，需按 3-term 使用 `s600_run_ext_async` 或后续增加 async wrapper。
- 缓存 key 基于 kernel 字段指针/长度（含 `reloc/nreloc`）与 ext 指针值；有 reloc 表的 kernel 在 session miss/刷新时会额外比较 image 内容 64 位指纹（SplitMix64；热路径 session 命中不重算）。缓存期间原地修改同一 kernel 元组的 image/reloc 内容必须 `s600_reset`；不同 kernel 复用同一 `img` 缓冲（blob/reloc 等不同）会分配独立 slot。若调用方每次都分配全新的 ext 指针（不复用），binding 槽满后会持续重绑定（每次约 0.38 ms），此时可考虑调大 `S600_MAX_BINDINGS` 或复用 buffer。
- 默认 `S600_MAX_SESSIONS=256`、`S600_MAX_BINDINGS=640`、`S600_MAX_TASKS=900` 是为了覆盖 Qwen3（6 个 TAE kernel × 56 权重 × 3 指针集 = 591 binding/M，M=1+M=16 共 1182）+ torchfl 40+ op（~100 sessions）；blob 已改 per-session pool（chunk 64 KiB / session，按需增长），不再每 binding 一个 BPU handle。可用编译宏调小（`S600_MAX_BINDINGS=1` 即严格的一次绑定/重绑定模型）。
- 实测 Qwen3 decode 的 binding 工作集大于 1000：把 `S600_MAX_TASKS` 提到 980/1000 并不能减少 `task_evictions`（仍 ~138/token），因此默认保持 900；减少重配需要从源头减少不同指针集（TAE M=1/M=16 的 591×2 binding、torchfl 的 40+ op 指针集），而不是抬预算（参见 8.9）。
- `S600_MAX_TASKS` 是 **每个 `s600_ctx`** 的预算，运行时会分别限制；但 `hb_bpu_task_alloc` 本身是 **进程级 ~1016 上限**，4 核同进程总 live task 不能达到 4×900（实测 3×300+116≈1016 即满；数据 buffer 还受进程级 2048 BPU 内存映射上限约束）。多核同进程建议总 binding ≤~1000（~250/核）；要每核 ~900 独立 task，使用每核一个进程。
- 只要 `S600_MAX_TASKS` 设得接近 ~1010，就需要依赖 BPU-resident blob 路径（当前实现）和 `RLIMIT_NOFILE` 足够大；若把 `S600_MAX_TASKS` 调得超过硬件 task 上限，失败会打印 `hb_bpu_task_alloc failed` 并返回 -1，不会泄漏计数。
- 共享 image 是进程级 **arena**，默认 64 MiB（`S600_SHARED_IMAGE_SIZE`）；分配失败按 32/16/8/4 MiB 依次降级并告警，全部失败才报错。arena slot 元数据不回收（进程退出才释放），默认容量按当前 VPU + TAE 全部 kernel image 之和留有余量；若 kernel image 集合更大，需调大 `S600_SHARED_IMAGE_SIZE`，否则 arena 满时新 kernel 回退 base-0（打印告警、正确性保持但切图重新串行/drain）。`S600_ARENA_START`（默认 0x1000，非零）和 `S600_ARENA_ALIGN`（默认 0x1000）可编译期覆盖；`S600_ARENA_START` 为 0 时也支持，但默认非零以确保测试覆盖重定位路径。
- 性能上，有 reloc 表的 kernel 在 session 稳态下无 image 拷贝/drain 开销；`reloc==NULL` 的 kernel 或 arena 满回退时每次切换仍有 `memcpy`+CLEAN（1.4MB 约 0.09–0.13 ms）。
- `s600_run_ext_ex` 的掩码是 64 位，只能控制 idx 0..63；idx>=64 的 buffer 需要走 `s600_run_ext` 的全量 CLEAN/OUT-INVALIDATE 或调用方自行维护 cache。
- `s600_bench` 的 `avg_us` 包含全部 iters（没有单独的 warmup 统计）；没有 `s600_bench_ext`。任务改为 TRIG_TASK 后，`s600_run*`/`s600_bench` 的 `time_us`/`avg_us` 包含 `task_wait` 阻塞时间（与旧的 TASK_TYPE_SYNC 阻塞时间基本一致）。
- 库只接受内存中的 blob/image/spec 结构，不解析 spec 文本、不读文件（解析放在测试/示例/Python 层）。
- 错误码只区分成功（0）与失败（-1），原因打印到 stderr。
- 板级初始化（`bpu_lock.sh`、`setup_board.sh`、capture 文件）不在库内处理。

### 9.1 本阶段新增限制与后续（runtime engine，2026-06）

- **无设备 event/硬件图提交**：当前 event 跨核是 host 等待（producer 点完成）；graph 仍是 host 预构建 + 紧循环 `hb_bpu_core_process`，没有硬件多任务命令缓冲，per-node 下限约 10–11 µs。单核长链（hybrid super-task）可显著减少节点数；跨核依赖需 host event 或等 libbpu 新原语。
- **capture 不捕获 host 侧 memcpy/pack/unpack/量化**，也不捕获 copy 路径；只适合零拷贝静态布局的单次 ext wrapper。带 host 变换的 wrapper 需改零拷贝或用显式 `add_node`/`add_copy_node`，或由 TAE/own 暴露 kernel 级节点。
- **TAE/own 高层未迁移到统一显存/graph 节点**：`TaeMmBatchInto`/`TaeAttnF16` 仍内部同步且用私有 BPU 分配；`s600_mem_stats` 不包含它们，partial graph 暂只能覆盖 own/VPU 节点，TAE 需提供 per-job/per-core 的 `s600_kernel_t*`+bufs 或 graph batch helper。
- **retarget/copy 节点**：retarget 每次 launch 可能触发 `pt_config`（约数 µs/节点，待专项量测）；retargetable 节点独占 task；copy 节点暂不支持 per-launch retarget，copy/BPU 混合在 copy 边界会串行；scalar patch 依赖 kernel blob 预留槽，当前无通用标量参数 ABI。
- **graph 与 purge/reset**：purge/reset/close 会使活图失效（需重建）；图 pin 的 task 占用 ctx 900 task 预算，且进程级 `hb_bpu_task_alloc` 约 1016 上限，4 核同进程大量图/TAE 任务需控制总 task 数；大数据模型建议少量大 arena+静态 offset（offset 子地址已验证可用）。
- **统一显存**：`s600_mem_set_limit` 只约束经过管理器的分配（runtime arena/blob/COPY + `s600_mem_alloc`），TAE/own 直接 `hb_bpu_mem_alloc` 不受限；池化默认保留最多 16 MiB/256 块，若不希望进程退出前保留映射可用 `s600_mem_set_pool_limit(0)` 或定期 `purge_pool`。
- **copy 引擎**：DMA 带宽约 1.15 GB/s（64 KiB 测量），大块/多 job 可流水但 worker 单线程 FIFO；gather 不做索引越界检查；copy job 无取消/超时；`hb_bpu_memcpy` 的 cache flag 目前统一用 CPU_TO_BPU（BPU→BPU 实测正确）。
- **scalar patch** 目前是 task blob 字节级 patch，不校验语义/重叠；kv_write/embedding/argmax 的 scalar 槽需 isa/own 生成器配合。copy node 的每步动态目标、以及 hybrid super-task（单节点多段 ACU/VPU image）接口留待下一阶段。

### 9.2 第二阶段新增限制/后续（2026-06，HEAD 7c8a10a 之后）

- **进程级 task 预算**：`S600_MAX_TASKS_GLOBAL=1000` 低于实测 ~1016 硬上限；若进程里还有其它 runtime 之外的 `hb_bpu_task_alloc` 调用或固件可用 task 少于预期，可能仍会失败；此时应降低全局预算或减少 live graph pin。跨 ctx 的 task 回收目前只在同一 ctx 内进行（不跨线程抢占其它 ctx 的 free binding）；若 4 个 ctx 各自强制新绑定且全局满，需要先 sync/关闭/减少某 ctx 的 pin。
- **hybrid super-task**：runtime 已验证单节点混合 image（`tae_mm64_si8`、`plus1`、`plus2`）可跑、可重复 launch、可 retarget 输出，均与静态 `s600_tae_mm64_si8` bit-identical；之前 plus2 timeout 是测试 harness 的 `relocs[16]` 截断（plus2 有 18 条 reloc），已定位不是 barrier 问题。tae/llc-isa 的 multi-segment/plusN 组合后续可直接用 runtime graph 单节点验证。
- **w8 rodata**：compact image 路线（A）已板测通过（1.376MB→36,864B），runtime 无改动即可用；通用 image overlay/共享 text（B）暂缓。若将来做 B'（quantInfo 作为独立 buffer），runtime 需要支持 `s600_kernel_t` 的单份 text image + per-weight buffer（现有 graph per-node bufs/retarget 已覆盖 buffer 部分；image 共享只需 kernel 模板按同一 image 指针缓存）；届时需 tae 生成对应的 `DEV/HOST/ADDR` patches，无需新 reloc 语义（ACU text 不含 rodata 绝对地址）。
- **retarget/copy 节点开销**：已实现 changed-arg 增量 patch（只重算 changed buffer 的 IOVA/相应 blob 项，省掉 template memcpy 与未变 buffer 重算）；实测从 **+20.1 µs/节点** 降到约 **+16.1 µs/节点**（56 节点/步：launch 27.18 vs 无 retarget 11.09 µs/node；整步 wall 6806.6 vs 6329.6 µs，+7.5%）；剩余主要是 `hb_bpu_task_pt_config` 固定开销。进一步需 kernel 接受“基址+pos/scalar”（每步零重 patch）或任务级批量配置原语。copy 节点 retarget 只改节点字段，额外开销接近 0。
- **arena**：`s600_arena` 是简单 bump allocator，不支持单个子块 free（只能 reset 整块/destroy）；单块仍受 libbpu 单次映射 ~1.7GiB 上限，KV 请按层/块拆分；arena 的 flags 在创建时固定（cacheable 与否），混合 cacheable/non-cacheable 需拆多个 arena。
- **跨核 device event（libbpu 限制）**：当前 libbpu 2.2.15 公共头文件没有设备 event/wait/跨核 doorbell API；`TASK_TYPE_GRAPH` 依赖条件不可靠（实测易永久 pending/超时）；`hb_bpu_task_set_cb` 回调线程生命周期不安全。故跨核 event 仍为 host 等待（producer 点完成）。已把设备 event 抽象在 `s600_event_sync`/`s600_stream_wait_event` 之后，未来 libbpu 提供原语时可在不改 API 的前提下替换为设备级等待。
- **多核 helper**：`s600_graph_launch_multi`/`sync_multi` 在调用线程顺序操作各 ctx，不创建线程；真正的 4 核并行需要 4 个线程各操作一个 ctx（或由各 ctx 已有 in-flight 重叠）；`stream_wait_events` 跨核仍为 host 等待（无设备 event）。TAE/own 的 4 核 TAE batch 仍按原路径运行。
- **文档/接口**：`s600_copy_segs_async`、`s600_arena_*`/`s600_arena_alloc_kv_layer`、多核 helper、`s600_kernel_invalidate` 为 7c8a10a 之后新增导出，SDK 需重新打包；`S600_OPS_ABI_VERSION` 仍保持 0x000200（纯增量，`s600_kernel_invalidate` 为新增导出符号）。
- **session 缓存内容指纹**：<=`S600_SESSION_HASH_MAX`(256KiB) 的 image 每次 session 命中做完整内容 hash（4-lane hash；graph launch 热路径不走 session lookup，不受影响）；更大 image 只校验元数据/blob/表 + 头尾采样，需保持存储稳定或显式 `s600_kernel_invalidate(ctx,k)`。若未来要求大图也无条件检测，可加唯一 kernel id/generation 字段或让调用方定义失效流程；tae compact per-weight 小图已自动覆盖。
- **copy_segs 小段**：已实现连续段合并 + CPU fast path（默认开，`S600_COPY_CPU_FAST=0` 回退 DMA）+ 静止态内联；见 §8.14 实测。cacheable CPU 写 src 仍需调用方先 CLEAN（与 DMA 约定一致）；跨步 16×4KiB 离散段受每段 cache flush 限制约 44–50µs；若后续进一步优化可合并 flush 区间/融进 hybrid。
