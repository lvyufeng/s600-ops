# s600-ops release SDK（发布 SDK 但不暴露逆向）

本文档说明如何从私有开发仓 `s600-ops` 产出**只含 stripped 预编译库**的发布 SDK，
以及版本/ABI 约定、对外发布方式、Torch-FL 加载约定和内核镜像字节保护的现状。

核心原则：

- **ISA 编码/生成器、逆向文档、测试与 kernel 源码是私有资产，永远不进入发布包。**
- 发布包只包含 `libs600ops.so`、`ABI.txt`、`VERSION`、`README.txt`；对外发布目录
  `dist/release/` 只放 tarball、`.sha256`、`README.md` 与 `RELEASE_NOTES.md`。
- 公开仓不能直接沿用当前 `s600-ops` 的历史：当前 git 历史里已经提交过
  `kernels/` 下的生成器与 `docs/` 内部资料。公开仓必须**新开一个仓**，或
  **重写历史**后再公开；见「私有仓 vs 对外发布」。

---

## 1. SDK 内容

`tools/make_dist.sh` 在板端（aarch64）生成：

| 文件 | 说明 |
|------|------|
| `dist/libs600ops.so` | release 构建并 strip 的共享库，属于 SDK 本体 |
| `dist/ABI.txt` | 导出的 C ABI 符号清单（函数 + `const` 内核数据表），每行一个 |
| `dist/s600ops-sdk-<ver>-aarch64.tar.gz` | 发布 tarball，内容为 `s600ops-sdk-<ver>-aarch64/` 目录 |
| `dist/s600ops-sdk-<ver>-aarch64.tar.gz.sha256` | tarball 的 sha256（`sha256sum` 格式，路径为相对名） |
| `dist/s600ops-sdk-<ver>-aarch64-obf.tar.gz` | 可选：内核字节混淆版 tarball（重建普通版后会被 `dist/` 清理；由 `make_release.sh` 固化） |
| `dist/release/` | `tools/make_release.sh` 整理的最终上传目录（见 2.5） |

tarball 内目录：

```
s600ops-sdk-0.3.0-aarch64/
  libs600ops.so    stripped shared library（依赖 /usr/hobot/lib/libbpu.so）
  ABI.txt          368 个导出符号（310 个函数 + 58 个 const 内核数据表）
  VERSION          0.3.0
  README.txt       简短使用说明
```

当前 SDK 版本 **0.3.0**，ABI **0x000300**，基于 main `d60decc`（+ A3/QK4 提交）。
相对 0.2.0（342 符号）新增 **26 个函数符号、无移除**，共 **368 符号**
（310 函数 + 58 `const s600_kernel_*` 数据表）：

- TAE compact M=1 attention：`s600_tae_bmm_qk_i8_2term_dev`、`s600_tae_bmm_pv_i8_2term_dev`、
  `s600_tae_bmm_qk_i8_2term_bmm24_dev`、`s600_tae_bmm_pv_i8_2term_bmm24_dev`、
  `s600_tae_bmm_qk_i8_1term_dev`、`s600_tae_bmm_pv_i8_1term_dev`；
- TAE 权重导出：`s600_tae_mm_f16_export_bcat`（f16 → W2 bcat）；
- own KV/quant 打包：`s600_own_pack_v_i8_blocks{,_bytes}`、
  `s600_own_pack_probs_i8_pv{,_l,_bytes,_l_bytes}`、`s600_own_quant_pack_v_pv{,_bytes}`、
  `s600_own_softmax_heads_i8_run`；
- own multi-row quant 扩展：`s600_own_quant_f16_mr2`、`s600_own_quant_f16_mr2_hm{,_p}`、
  `s600_own_quant_f16_mr_hm`、`s600_own_quant_mr2_{hm_,}in_bytes`、
  `s600_own_quant_mr2_{hm_,}supported`、`s600_own_quant_mr_hm_{in_bytes,supported}`。

自 203 版以来的累计新增：runtime（graph/event/arena/mem/copy/gather/
`s600_purge_bindings`）、TAE（token-major bmm、GQA、w8、decode device、compact M=1、
bcat 导出）、own（causal/head-batched softmax、f16 argmax、f16→int8 quant、embedding lookup、
KV write、causal mask、qknorm_compact、separate add_rmsnorm、i8 KV 打包等）。

**模型包（独立发布）**：Qwen3-0.6B A3+QK4 的 6 个 supertask 模型目录
（`a3qkv8s_k/a1q4b/a2qk4a/a3_t1..3`）与 `qktab.bin/a3_sK.bin/a3_sV.bin` 不进入
`libs600ops.so`，作为独立 release asset `s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz`
发布；源码/预构建模型在 `examples/qwen3_a3/`。权重（W2 881MB + f16 embedding/lm_head）
不随包发布，使用 `tools/qwen3/export_a3_weights.py` 从 HF Qwen3-0.6B 导出。

公开头清单（ABI 声明来源，位于私有仓 `include/`，**不随 SDK 发布**）：

`s600ops.h`、`s600vpu.h`、`s600tae.h`、`s600own.h`、`s600own_multiadd.h`、
`s600own_qknorm_big.h`、`s600own_embed.h`、`s600own_mask.h`、`s600own_kvwrite.h`、
`s600own_qknorm_compact.h`、`s600own_add_rmsnorm.h`、`s600own_softmax.h`、
`s600own_argmax.h`、`s600own_quant.h`、`s600own_quant_mr.h`（及被 `s600vpu.h`
包含的 `s600vpu_kernels.inc`）。

**SDK 不直接携带 `include/*.h`。** 现有 `include/s600*.h` 带有大量面向内部开发的
布局/逆向说明注释，不适合原样发布。SDK 消费者可以：

- 通过 `dlsym` 使用 `ABI.txt` 中的符号（Torch-FL 采用此方式）；或
- 后续单独生成一份**脱敏最小公开头**（只保留类型定义与函数原型，去掉实现细节注释）
  再放进发布包；不要直接拷贝当前头文件。

`dist/` 已被 `.gitignore` 忽略，发布产物不进入私有开发仓历史。

---

## 2. 构建与发布流程（板端）

板子：`sunrise@192.168.100.167`（aarch64，`/usr/hobot/lib/libbpu.so`）。
同步代码时排除 `.git`、构建产物与 `dist/`：

```bash
tar czf - --exclude=.git --exclude=__pycache__ --exclude='*.o' \
    --exclude='*.a' --exclude='*.so' --exclude=dist . | \
  sshpass -p sunrise ssh -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 \
    sunrise@192.168.100.167 \
    'rm -rf ~/s600-ops-verify && mkdir -p ~/s600-ops-verify && tar xzf - -C ~/s600-ops-verify'
```

板端构建与打包（`make_dist.sh` 自己编译 release 目标，不依赖先 `make`；
建议从 clean HEAD 构建，避免带上未提交的并发改动）：

```bash
cd ~/s600-ops-verify
bash tools/make_dist.sh                         # 普通发布 SDK -> dist/
S600_SDK_OBFUSCATE=1 bash tools/make_dist.sh    # 混淆版 -> 覆盖 dist/
```

也可以 `make dist` / `make dist-obf`（等价于上面两条）。

注意 `make_dist.sh` 每次会 `rm -rf dist`，所以连续构建两种版本时后一次会覆盖
前一次的 tarball。最终整理发布目录请用 `tools/make_release.sh`（见 2.5），它会把
普通/混淆两种 tarball 都固化到 `dist/release/`。

调试/单元测试库（含 `-g`）仍可用 `make -j8` 后跑 `make bin/tests/<name>`。

### 2.1 Release 编译参数

`tools/make_dist.sh` 独立于开发 `Makefile` 的 `-g` 构建，使用：

```
-O2 -DNDEBUG -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-ident
-ffile-prefix-map=$ROOT=. -fmacro-prefix-map=$ROOT=.
-fPIC -pthread -Iinclude
```

链接：

```
-shared -Wl,--build-id=none -Wl,--gc-sections -Wl,-z,relro,-z,now
-Wl,--version-script=dist/s600.map
-L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread
```

随后 `strip --strip-all`、`objcopy --remove-section=.comment`、`chmod 0755`。
`-s` 不在链接参数里，这样 `dist/build/libs600ops.unstripped.so` 保留本地符号，
供 ABI 审计与混淆原型使用；它**不会**被打进 tarball。

### 2.2 ABI 导出白名单

`tools/gen_symmap.py` 只从公开头文件 `include/s600*.h` 推导导出表：

- 普通函数声明（`s600_*_(`）；
- 头文件及其递归 `#include` 的本地 `.inc` 中的 `extern` 数据声明
  （`s600_kernel_vpu_*`、`s600_kernel_tae_*`）；
- 单 token-pasting 声明宏（`S600_VPU_OP_DECL(op)` → `s600_vpu_<op>_make[_n]`）；
- `static inline` 头文件辅助函数（如 `s600_own_add_rmsnorm_fill_in`、
  `s600_own_qknorm_big_fill_table`）先在头文件里剥掉函数体，不进入导出表；
- 先剥离注释，因此只出现在注释里的内部 helper 名字不会被误导出。

生成 `dist/s600.map`（`global: ...; local: *;`）和 `dist/ABI.txt`。
`make_dist.sh` 在打包前做**双向**校验：

- 头文件声明但未导出 → 失败；
- 导出但不在头文件声明 → 失败；
- 实测要求 `nm -D --defined-only` 的结果与 `ABI.txt` 完全一致。

公开头列表为：`s600ops.h`、`s600vpu.h`、`s600tae.h`、`s600own.h`、
`s600own_multiadd.h`、`s600own_qknorm_big.h`、`s600own_embed.h`、
`s600own_mask.h`、`s600own_kvwrite.h`、`s600own_qknorm_compact.h`、
`s600own_add_rmsnorm.h`、`s600own_softmax.h`、`s600own_argmax.h`、
`s600own_quant.h`、`s600own_quant_mr.h`、`s600own_quant_mr2.h`、
`s600own_pack_v_pv.h`、`s600own_pack_probs_pv.h`（`s600vpu.h` 递归包含
`s600vpu_kernels.inc`）。

当前为 **368 个符号**（310 个函数 + 58 个 `const s600_kernel_*` 数据表）。
相对 0.2.0（342）新增 26 个函数、无移除（清单见上文 0.3.0 段）。

历史：192 →（202：+12/-2）→（203：+1）→（335：+132）→（339：+4）→（342：+3，
最终 `d0f9215`）→（0.3.0：+26，368 符号，基于 `d60decc` + A3/QK4）。

旧的仅按正则提取函数名的原型会漏掉宏生成的 `s600_vpu_<op>_make*`、内核数据表，
并会把 `static inline` 辅助函数算进来；`static inline` 函数体会先被剥除（含各
own 头的 `fill_*` 辅助函数）。现已修复并纳入双向校验。

### 2.3 Release 暴露面审计

对最终 `dist/libs600ops.so` 的验证项（`make_dist.sh` 自动检查关键项）：

```bash
nm -D --defined-only dist/libs600ops.so | awk '{print $2}' | sort | uniq -c
readelf -SW dist/libs600ops.so | grep -E '\.(debug|zdebug|symtab|comment)'
readelf -n dist/libs600ops.so | grep NT_GNU_BUILD_ID
strings -a dist/libs600ops.so | grep -E '/home/|/Users/|/root/|/tmp/|devbox|drobot|lvyufeng|sunrise|s600-ops|kernels/|docs/|src/|GCC:|Ubuntu|clang'
```

当前 release 库的结果：

- 无 `.debug*` / `.symtab` / `.comment` 节；无 `NT_GNU_BUILD_ID`；
- 上述路径/用户名/主机名/编译器标识 `strings` 检查为空；
- 动态导出只有 `T`（函数）和 `D`（`const` 数据表）：普通版与混淆版均为
  `284 T + 58 D = 342`；
- 仍会保留的字符串是：公开 API 的错误信息（`s600_...: ...`）以及
  `vpu_add`、`tae_bmm48_...` 等内核表调试名（它们在数据表 `.name` 字段里，
  属于运行时数据结构的一部分）。这些不含 ISA 编码/生成器/路径信息，当前接受；
  如后续要进一步收敛，可在私有侧给 `.name` 字段做发布期替换，但那是源码级改动，
  不在本次范围。
- 审计以**普通版**为准；混淆版的 `.rodata` 是高熵随机字节，`strings` 可能偶然
  出现极短的类路径片段（如 `.pyQn`），属于随机噪声，不代表字符串泄漏；对混淆版
  仍应检查完整路径前缀/用户名/工具链标识（上述命令已去掉裸 `.py` 匹配）。

### 2.4 板端 smoke 测试

`tools/smoke_sdk.c` 是只依赖 `dlopen`/`dlsym` 的 ABI smoke，不链接开发头文件：

```bash
cp ~/s600-ops-verify/tools/smoke_sdk.c /tmp/smoke_sdk.c
gcc -O2 -Wall -Wextra /tmp/smoke_sdk.c -o /tmp/smoke_sdk -ldl
~/bpu_lock.sh /tmp/smoke_sdk \
  ~/s600-ops-verify/dist/libs600ops.so ~/s600-ops-verify/dist/ABI.txt
```

检查内容：

- `s600_abi_version() == 0x000200`、`s600_version() == "0.2.0"`；
- 关键符号 `s600_open`/`s600_close`/`s600_run`/`s600_tae_mm_f16`/
  `s600_tae_bmm_f32`/`s600_tae_bmm_f16_qk`/`s600_own_rmsnorm_make_rows`/
  `s600_own_rope_make_rows`/`s600_own_silu_mul_make`/`s600_own_add_make`/
  `s600_own_add_rows_make`/`s600_own_add_rmsnorm_make_rows`/
  `s600_own_qknorm_make_rows`/`s600_own_qknorm_big_make_rows`/
  `s600_vpu_tanh_make`/`s600_tae_bmm_f32_multi` 以及 `s600_kernel_*` 数据表；
- `ABI.txt` 中每个符号均可 `dlsym`；
- 真实执行一次 `s600_open()` + `s600_close()`。

本次 0.2.0（HEAD `d0f9215`，342 符号）发布包实测（普通版与混淆版都跑）：

- `smoke_sdk`：`ABI.txt symbols resolved: 342/342`、`s600_open()/s600_close() OK`、
  `smoke SDK: PASS`（普通/混淆均 PASS）；
- 直接链接发布包 `libs600ops.so` 的功能测试（全部 `~/bpu_lock.sh` 串行，普通/混淆均通过）：
  - `tests/test_own_softmax_heads.c`：`ALL OK`（T=16/1，H=16，kv 16..2048，
    relL2 ~4e-8～7.5e-8）
  - `tests/test_own_quant.c`：`ALL OK`（M×K 组合含扩展 24-K，fixed/dyn，
    `max_scale_err=0`，fixed `maxdiff=1`，dyn `diff=0`）
  - `tests/test_own_quant_mr.c`：`ALL OK`（M=16，K=1024/2048，task_us≈175/309 µs）
  - `tests/test_own_argmax.c`：`ALL OK`（vocab 17/1000/151936，vocab=151936 ≈1.0 ms）
  - `tests/test_tae_bmm_tm.c`：`PASS`（token-major decode/prefill、decode device
    chain、GQA、新 shape 注册与 w8 scaled 全部 OK）
  - `tests/test_tae_w8_proj_quant.c`（TAE w8 + own_quant 端到端）：`PASS`
    （relL2=5.431e-3，fixed/dyn 均 OK；混淆版同量级）
- 审计：普通/混淆均无 `.comment`/debug/`.symtab`/build-id；`strings` 无路径/用户名/
  工具链标识；`nm -D` 为 `284 T + 58 D = 342`，与 `gen_symmap.py --list` 双向 MATCH
  （普通、混淆均校验）。

**BPU 纪律**：任何会打开 BPU 的测试（包括 smoke 的 open/close）都必须通过
`~/bpu_lock.sh <cmd>` 串行执行；不要删除不属于自己的 `/tmp/bpu.lock`，
不要 `kill -9` BPU 进程（锁脚本通过 `trap EXIT` 清理）。

### 2.5 整理发布目录（`dist/release/`）

`tools/make_release.sh` 负责把最终产物整理成可直接上传发布目录：

```bash
# 推荐：一次构建混淆版 + 普通版（普通版最后构建，dist/ 根为普通版）
bash tools/make_release.sh

# 只发普通版（不构建/不附带混淆版）
bash tools/make_release.sh --no-obf

# 用已经构建好的 tarball 直接整理（不再重编，保持现有 sha256）
bash tools/make_release.sh \
  --normal /path/to/s600ops-sdk-0.2.0-aarch64.tar.gz \
  --obf    /path/to/s600ops-sdk-0.2.0-aarch64-obf.tar.gz
```

生成的 `dist/release/` 包含：

| 文件 | 说明 |
|------|------|
| `s600ops-sdk-0.2.0-aarch64.tar.gz` | 普通版 SDK（默认推荐） |
| `s600ops-sdk-0.2.0-aarch64.tar.gz.sha256` | 普通版校验和 |
| `s600ops-sdk-0.2.0-aarch64-obf.tar.gz` | 可选：内核字节混淆版 |
| `s600ops-sdk-0.2.0-aarch64-obf.tar.gz.sha256` | 混淆版校验和 |
| `README.md` | 面向使用者的简短说明（内容/兼容性/Torch-FL 用法） |
| `RELEASE_NOTES.md` | 版本、ABI、校验和、已支持算子、模型/数值验证摘要、混淆说明与限制 |

`make_release.sh` 会校验 tarball 内 `ABI.txt` 的条目数与 `nm -D` 导出一致，
并重新计算 `.sha256`。**对外发布只上传 `dist/release/` 里的 tarball、`.sha256`、
`README.md`（可附 `RELEASE_NOTES.md`）；不要上传源码、`ABI.txt` 以外的内部文件
或私有仓历史。**

本次 0.2.0 发布实测（HEAD `d0f9215`，板端 clean HEAD 构建 `make_release.sh`）：

- 普通版 tarball：`dist/release/s600ops-sdk-0.2.0-aarch64.tar.gz`，**1,116,180 B**，
  sha256 `f7b1e3b3d2509080648b7fb945688f410cb2ee0f67e38969166891cbcd2c384f`；
  tarball 内 `libs600ops.so` 8,456,536 B；
- 混淆版 tarball：`dist/release/s600ops-sdk-0.2.0-aarch64-obf.tar.gz`，**8,099,742 B**，
  sha256 `979f7df42005a5f4dc66592829016f51fbeb18629aa364e0e7ddeacd38bdc7c4`；
  tarball 内 `libs600ops.so` 8,522,072 B；
- 两者 `ABI.txt` 与 `nm -D` 导出数均为 **342**（`284 T + 58 D`），
  `s600_abi_version()==0x000200`、`s600_version()=="0.2.0"`。

> 说明：以上 sha256/大小是 clean `d0f9215` 板端构建并固化到本次 `dist/release/`
> 的结果。重新构建会因 tar/gzip 时间戳产生不同的 tarball sha256（`--normal/--obf`
> 复用旧 tarball 时保持不变）；正式发布一律以 `dist/release/*.sha256` 为准，并同步
> 更新 Torch-FL 的 `DEFAULT_SDK_SHA256`。若基于更新后的 HEAD 发布（例如后续运行时
> 提交新增了导出符号），需重新运行 `make_release.sh` 并同步更新本节的符号数/校验和。

---

## 3. 版本与 ABI 约定

`include/s600ops.h` 版本区（唯一事实来源）：

```c
#define S600_OPS_VERSION     "0.3.0"
#define S600_OPS_ABI_VERSION 0x000300u
uint32_t    s600_abi_version(void);   /* 返回 S600_OPS_ABI_VERSION */
const char *s600_version(void);       /* 返回 S600_OPS_VERSION */
```

约定：

- **ABI 版本** `MAJOR*0x10000 + MINOR*0x100`：`0x000300` 表示当前 3.0 代 C ABI。
  任何破坏兼容的改动（删/改导出符号、改公开结构体布局、改调用约定）必须递增
  `MAJOR`；只新增向后兼容符号递增 `MINOR`。`S600_OPS_VERSION` 是展示/发布版本，
  可与 ABI 版本独立递增。
- 导出的函数签名与 `const s600_kernel_*` 数据表是 ABI 的一部分；`ABI.txt` 是
  发布包内的实际清单。**不在 `ABI.txt` 里的符号都是本地的**（`local: *;`），
  随时可变，不承诺兼容。
- 消费者加载后应先检查 `s600_abi_version()`；Torch-FL 侧应要求
  `abi == 0x000300`（或按兼容规则 >= 期望且同 MAJOR），再使用符号。
- 版本函数本身自 0.2.0 起导出；旧库没有这两个符号，因此消费端用
  `dlsym` 检查到缺失即可判定为不兼容的旧 SDK。
- 链接依赖：`libbpu.so` 通过 `DT_NEEDED` + `rpath=/usr/hobot/lib` 引入；
  运行环境必须存在 `/usr/hobot/lib/libbpu.so`。

---

## 4. 私有仓 vs 对外发布（新仓/重写历史）

**现状**：`s600-ops`（远端 `lvyufeng/s600-ops`）是私有开发仓，历史提交里已经包含
`kernels/own/*.py`、`kernels/vpu/*.py`、`kernels/tae/*.py` 等 ISA 生成器、
`docs/` 内部逆向文档和 `tests/`。即使现在把 `src/` 移走，历史仍然可被检出，
所以**不能直接把这个仓设为公开**。

推荐做法（二选一，本文只给流程，不实际执行）：

### 方案 A：新开公开发布仓（推荐）

1. 新建空仓（例如 `lvyufeng/s600-ops-sdk` 或组织仓），默认分支如 `main`。
2. 只提交发布资产：`README.md`、`RELEASE_NOTES.md`、
   `s600ops-sdk-<ver>-aarch64[-obf].tar.gz` 与对应 `.sha256`
   （即 `tools/make_release.sh` 生成的 `dist/release/` 内容）；也可以把
   tarball 放 release 附件、仓里只留 README 和校验和。
   建议把大文件放 GitHub/OpenI Release 附件，而不是塞进 git 历史。
3. 首次提交从零开始，**不**把私有仓的 git 历史 push 过去。
4. 发布前在全新 clone 里复核：无 `kernels/`、`docs/` 内部文档、`src/`、
   `include/` 内部头、`tests/`；`strings`/`nm` 审计通过。
5. Torch-FL 的下载 URL 指向该公开仓的 release 资产，并 pin sha256。

### 方案 B：公开前重写私有仓历史

如果一定要复用 `lvyufeng/s600-ops` 名字，需要重写历史后再公开：

1. 备份私有仓（bundle / 镜像）。
2. 用 `git filter-repo`（或 `git filter-branch`）从所有历史中删除
   `kernels/`、`docs/`（内部部分）、`tests/`、`src/`、内部 `include/`，
   只保留发布资产；注意还要清理 tag/分支/reflog。
3. 在新仓校验 `git log --all --stat`，确认任何提交里都不存在生成器/逆向资料。
4. 再改为公开并 push（或在托管平台新建空仓后 push 重写后的历史）。
5. 原私有仓继续保留完整开发历史，仅对内部成员可见。

无论哪种方案，**私有仓继续保留**源码/生成器/docs/tests；对外只发布预编译 SDK。

---

## 5. Torch-FL 侧加载约定（已与 `sdk_loader.py` 对齐）

Torch-FL 的加载器 `torch_fl/accelerator/bpu/sdk_loader.py`（不在本仓范围）已实现，
当前行为与本节约定一致：

解析顺序：

1. `S600OPS_LIB`：显式指向 `libs600ops.so` 的路径；存在则直接使用。
2. `S600OPS_ROOT`：目录 + `/libs600ops.so`。
3. `~/.cache/torch_fl/s600ops/<ver>/libs600ops.so`（已有缓存）；`<ver>` 默认
   `DEFAULT_SDK_VERSION = "0.2.0"`，可用 `S600OPS_SDK_VER` 覆盖。
4. 下载 `S600OPS_SDK_URL`（`file://` 或 `http(s)`），用 `S600OPS_SDK_SHA256`
   或内嵌 `DEFAULT_SDK_SHA256` 校验 sha256，加锁解压到临时目录后原子发布到缓存。

相关开关/常量（均已对齐）：

- `S600OPS_SDK_SHA256`（必填或使用内嵌值；64 位十六进制，校验失败拒绝加载）；
- `S600OPS_SDK_OFFLINE=1` 禁止下载（只用本地/缓存）；无缓存时报错含
  `network download disabled`；
- `S600OPS_SDK_CACHE` 覆盖缓存根（默认 `~/.cache/torch_fl/s600ops`）；
- `S600OPS_SDK_VERBOSE=1` 输出下载/校验日志；
- `DEFAULT_SDK_ABI = 0x000300`、`DEFAULT_SDK_VERSION = "0.3.0"`、`DEFAULT_SDK_URL`、
  `DEFAULT_SDK_SHA256` 为 `sdk_loader.py` 顶部常量。

校验与解包：

- 加载后若库导出 `s600_abi_version` / `s600_version`，要求
  `s600_abi_version() == 0x000300` 且 `s600_version() == 期望版本`（默认 `"0.3.0"`）；
  旧私有库没有这两个符号时跳过检查。当前 368 符号 SDK 两者都存在，会严格校验。
- 解包只接受常规文件/目录，拒绝绝对路径、`..`、symlink；在 tarball 内查找
  `libs600ops.so`，把其同目录的常规文件（`ABI.txt`、`VERSION`、`README.txt`）一起
  拷入 `<cache>/<ver>/`。本 SDK tarball 的目录结构满足要求。
- 解析结果写回 `S600OPS_LIB`，随后由 C++ runtime 懒加载。

**发布前需要更新 Torch-FL 内嵌常量**：0.3.0 发布时 `sdk_loader.py` 应更新为
`DEFAULT_SDK_VERSION = "0.3.0"`、`DEFAULT_SDK_ABI = 0x000300`、
`DEFAULT_SDK_URL = "https://github.com/lvyufeng/s600-ops/releases/download/v0.3.0/s600ops-sdk-0.3.0-aarch64.tar.gz"`、
`DEFAULT_SDK_SHA256 = "01f55363b311d2d9f26e68965f6edc9ef0a0aed6a8f9436416fa03f594fcd992"`。
发布时把 `DEFAULT_SDK_URL` 指向 `dist/release/s600ops-sdk-0.3.0-aarch64.tar.gz`
的发布地址，把 `DEFAULT_SDK_SHA256` 换成 `dist/release/` 中普通版 `.sha256`
（混淆版 `-obf` 不作为默认下载；需要时用户可用 `S600OPS_LIB`/`S600OPS_ROOT`
或 `S600OPS_SDK_URL` 指定）。在 Torch-FL 仓根执行的一条命令：

```bash
URL='https://github.com/lvyufeng/s600-ops/releases/download/v0.3.0/s600ops-sdk-0.3.0-aarch64.tar.gz' \
SHA='01f55363b311d2d9f26e68965f6edc9ef0a0aed6a8f9436416fa03f594fcd992' \
python3 - <<'PY'
import os, re, pathlib
p = pathlib.Path("torch_fl/accelerator/bpu/sdk_loader.py")
s = p.read_text()
url, sha = os.environ["URL"], os.environ["SHA"]
s, n1 = re.subn(r'^DEFAULT_SDK_URL = .*$', f'DEFAULT_SDK_URL = "{url}"', s, flags=re.M)
s, n2 = re.subn(r'^DEFAULT_SDK_SHA256 = .*$', f'DEFAULT_SDK_SHA256 = "{sha}"', s, flags=re.M)
assert n1 == 1 and n2 == 1, (n1, n2)
p.write_text(s)
PY
```

环境变量 `S600OPS_SDK_URL` / `S600OPS_SDK_SHA256` 可在不改代码时覆盖内嵌值，
但 sha256 必须始终与发布 `.sha256` 一致。板上已验证 loader 用
`S600OPS_SDK_URL=file:///…/s600ops-sdk-0.3.0-aarch64.tar.gz` +
`S600OPS_SDK_SHA256=<普通版 sha>` 可完成下载→校验→解压到缓存→加载并通过
ABI/版本检查。

---

## 6. 内核镜像字节保护（原型与结论）

### 6.1 现状与真正敏感的资产

- 真正敏感的是 **ISA 指令编码/生成器**（`kernels/own/*.py`、`kernels/vpu/*.py`、
  `kernels/tae/*.py` 及 IR），它们只在私有仓，**不进入 SDK**。
- `libs600ops.so` 里仍以明文/压缩形式嵌入了 kernel image/blob 字节：
  - own：`own_*_img_*` / `own_*_blob_*`（raw；包括 silu/rmsnorm/rope/qknorm/
    qknorm_big/qknorm_compact/softmax/heads/quant/argmax/embed/mask/kvwrite/
    multiadd/add 等 `own_silu_*`、`own_rms_*`、`own_rope_*`、`own_qkn_*`、
    `own_qknb_*`、`own_madd_*`、`own_add_*` 等；当前 `own_*` rodata 符号
    426 个，全部纳入混淆）；
  - TAE：`blob_*`、`high_*`、`bufs_*`/`patches_*`/`reloc_*` 表，以及
    `shared_*lz4` 共享常量区；
  - VPU：`s600__*` 下的 image/blob/text/cmd/bufs/patches/base_reloc/tpl 表
    （image 多为 LZ4 压缩）。
- 这些数据都在第一个 `PT_LOAD`（`R E`）的 `.rodata` 中；`s600_kernel_*`
  导出描述符在 `.data.rel.ro`，本次混淆**不动**含指针/重定位的表。

只靠发布期 `strings` 审计不能隐藏二进制镜像；攻击者拿到 `.so` 后仍可离线提取。
因此定位是**提高门槛、降低随手提取**，不是加密。

### 6.2 已实现的可选原型（不改 `src/own`、`src/tae`、`src/vpu`、`kernels/`）

新增 `tools/obfuscate_kernels.py`，在 `S600_SDK_OBFUSCATE=1` 时由
`make_dist.sh` 调用：

1. 读取未 strip 的 `dist/build/libs600ops.stage.so`，用 `nm -S -P` 找出
   `.rodata` 中的内核数据符号（`own_*`、`blob_*`、`high_*`、`bufs_*`、
   `patches_*`、`reloc_*`、`s600__*`、`shared_*`），当前命中 **3124 段、
   7,886,237 字节**（含新增 own 核的 `own_softmax_*`/`own_quant_*`/`own_argmax_*`/
   `own_embed_*`/`own_mask_*`/`own_kvwrite_*` 等，`own_*` 数据符号 531 个；
   普通版 `.rodata` 中仅剩 540 B 的 9 个小型内部表未覆盖）。
2. `--emit-c` 生成 `dist/build/sdk_unmask.c`：包含每段的文件偏移/长度/种子、
   按 ELF `PT_LOAD` 的 `p_align`（本板 64 KiB 页！）对齐的 mprotect 页表，
   以及一个 `__attribute__((constructor(101)))` 构造器。
3. 该构造器链接进 `.so` 自身，**先于** `vpu_data.c` / `tae_data.c` 的默认优先级
   构造器运行（它们会在加载时解码镜像）：用 `dladdr()` 取自身加载基址，
   `mprotect(RW)` → 对每段做 xorshift64* 流异或 → 恢复原始页权限。
4. `--mask` 把最终 `.so` 中这些段原地异或，再 `strip`/`objcopy`。
   构建脚本用两轮链接迭代，确保构造器里的偏移表与最终布局一致。
5. `S600_SDK_UNMASK_DEBUG=1` 可打印 `[s600 unmask] base=... / done`。

关键点：

- **没有修改任何 `src/` 源码**；只增加了一个发布期生成并链接的构造器对象。
  默认 `make dist` 不启用，库行为与未混淆版本一致。
- 实测（板端，HEAD `d0f9215`）：混淆后的 `dist/libs600ops.so` 通过 smoke
  （342 符号全部 `dlsym`、open/close、ABI/版本），以及直接链接该 `.so` 的测试：
  `tests/test_own_softmax_heads`、`tests/test_own_quant`、`tests/test_own_argmax`、
  `tests/test_tae_bmm_tm`（含 decode device chain）、`tests/test_tae_w8_proj_quant`、
  `tests/test_own_quant_mr` 等均通过；普通版与混淆版结果一致（详见 2.4/发布记录）；
  task 耗时同一量级。
  混淆只在加载期一次性 XOR 约 7.89 MB，运行期无逐次开销。
- 明文检查：在未混淆 `.so` 中 `blob_mm32_si8` 的 32 字节片段，在混淆后 `.so` 中
  已不存在。
- **代价**：混淆后大量原本为 0 的 image padding 变成高熵数据，tarball 从约
  1.06 MB 涨到约 7.72 MB（普通版 1,116,180 B / `.so` 8,456,536 B；混淆版
  8,099,742 B / `.so` 8,522,072 B；本次 0.2.0/d0f9215 构建）。如果发布体积敏感，
  可只混淆非零/已压缩的 blob 段，或保持默认关闭。
- 构造器在加载时临时把包含 `.text` 的页（本板第一个 `PT_LOAD` 是 `R E` 整体）
  改为 RW，随后恢复 `R|X`；加载期单线程，构造器自身代码位于另一页，实测安全。
  若未来链接布局把构造器代码放进被混淆页，需要调大 `PT_LOAD` 对齐或拆分页权限。
- **不是安全边界**：种子由符号名确定性派生、算法在二进制里，root/调试器可直接
  dump 解密后的内存或镜像；只能提高静态提取门槛。真正的保护来自生成器不进
  SDK、发布物最小化、私有仓隔离与访问控制。

### 6.3 更彻底的后续方案（需要他人范围配合，本次未做）

若要在不依赖加载期原地解密的前提下进一步保护，可考虑：

1. **生成器 `--obfuscate`**：在 ISA 生成器输出 `src/own/*.c` 时把 image 压缩 +
   简单 XOR 为 blob，运行时由 own/tae/vpu 模块一次性解出并校验；需要改
   `kernels/own` 生成器与 `src/own/*.c`（他人范围），并且会改变运行时初始化路径。
2. **外置 blob + 运行时解压到堆**：把 kernel 数据移出 `.so` 作为加密 blob 文件
   随 tarball 发布，`runtime` 首次使用时读入并解密；需要新增 `src/` 文件并改
   load 路径（他人范围），且多一次文件 I/O。
3. **链接脚本拆分只读内核段**：把内核数据归到独立 section 并单独加密/映射，
   免去 mprotect 整个 `.text` 页；需要源码 `section` 属性或生成器配合。

这些方案的收益有限（root 仍可 dump 内存），且会触碰并发开发中的 `src/own`、
`src/tae`、`src/vpu`，本次只记录设计，不改动。

---

## 7. 已知限制

- **有 root 就能 dump**：混淆只增加静态分析成本；内存中的镜像、解密后的页、
  `ptrace`/`/proc/pid/mem` 都可被特权用户读取。
- 内核二进制本身可被反汇编/提取；SDK 只能保证不携带生成器与逆向文档。
- 当前 SDK 不带头文件，C/C++ 调用方需按 `ABI.txt` 自备原型或使用脱敏公开头。
- `.so` 运行期依赖板端 `/usr/hobot/lib/libbpu.so` 与 BPU 驱动；x86/无 BPU 环境
  只能做加载/符号检查，不能执行 kernel。
- 混淆原型依赖加载期 `mprotect`；若目标系统/安全策略禁止对已加载库改页权限，
  需要改用 6.3 的外置 blob 方案。
- 发布 tarball 的 sha256 每次构建都可能变化（即使源码相同，受链接/工具链影响）；
  Torch-FL 应以发布时生成的 `.sha256` 为准并 pin 住。
- 当前库 `strings` 仍含公开错误信息与内核表调试名（见 2.3），不含路径、用户名、
  生成器或 ISA 文本。
