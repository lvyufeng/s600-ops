# Qwen3 i8 TAE 形状/tiling 模型报告（stage 2）

本文件记录 `shape_tiling.py` / `build_shape_model.py` / `shape_tiling_model.json`
的规则来源、支持矩阵、板端验证结果和未闭式项。板端验证全部用
`~/bpu_lock.sh` 串行、`timeout` 限时，未 `kill -9`；int8 路径对 CPU 精确参考
输出（`relL2` / `maxabs` / `bad`），验收线为 `relL2=0, maxabs=0, bad=0`。

## 1. 交付物

| 文件 | 说明 |
|---|---|
| `kernels/tae/emit/shape_tiling.py` | 形状/tiling 模型；`tiling(M,K,N,terms=1)` 供 `acu_emit.py` hook 调用；`chain_plan(M,K,N)` 给 M>16 的多 launch 分解；`--self-test` / `--report M K N` |
| `kernels/tae/emit/build_shape_model.py` | 从 `kernels/tae/ir_qwen/*.ir` 抽取模板、验证后生成 `shape_tiling_model.json`（`--write`） |
| `kernels/tae/emit/shape_tiling_model.json` | 结构化模板（base64 字）＋ header 的 T 线性斜率＋参考程序 md5；不含可执行 blob/捕获字节 |
| `tests/test_tae_emit_rows.c` | 板端诊断探针：按 16 行块打印 relL2/bad 与 row0 值（M>16 负结果靠它定位） |
| `tests/test_tae_emit_mchain.c` | 板端 M 组合探针：同一 M=16 image 按 row-block 多次 launch，比较整块输出 |
| `src/tae/tae_i8_newdata.c` | `build_shape_model.py --emit-c` 生成：4 个新 shape 的 compact image/blob/bufs/patches 常驻数组 + `s600_tae_i8_register_shape()` 构造函数注册（不手改 `tae_i8_mm_data.c`） |
| `kernels/tae/emit/REPORT_SHAPE.md` | 本报告 |

接口与 `acu_emit.py` 的约定不变：`tiling(M,K,N,terms=1)` 返回 `None` 或 dict，
必须含 `ops`/`imms`；本模型额外带 `family`/`name`/`schedule`，layout/bufs/blob/
patches 走 emitter 默认路径（已板测），没有改 `acu_emit.py`、`qwen_i8_model.json`、
`hybrid_emit.py`、runtime/own 的任何文件。

`terms=1/2/3` 在 i8 ACU 程序层是**同一个程序**（ACU 只做 int8 形状计算；1-term
w8/2-term/3-term hi-lo 只影响调用方的权重 slab 与 scale 组合），所以 `terms`
只做参数校验并记入元数据。

## 2. 程序结构（i8，K=1024，Nt=256 均匀分块）

每个 N-tile 是一段直线式 body；T = N/256（偶数，≥2）：

| 段 | M=16 | M=1 |
|---|---:|---:|
| header + tile 0 | 924 | 332 (hdr) + 438 (tile 0) |
| interior body ×(T-2) | 332 | 302 |
| final body | 292 | 258 |
| 总指令数 | `924 + 332(T-2) + 292` | `332 + 438 + 302(T-2) + 258` |

- M=16 final body = interior body 去掉第 2 条 setup 对（内部指令 `[80:120]`）。
- M=1 final body = interior `[0:76] + [116:296] + [296] +` 单条 `S` flag
  （内层 body 没有 S4；末尾 5 条 flag 只保留 `0x400`）。
- 交错规律：一次任务内按 N-tile 顺序执行，**不拆 K**（K=1024 的 preamble
  A-load 一对即覆盖整 K；K=2048/3072 是 preamble 对重复，N-tile body 不变）。

### 2.1 逐字节规则（interior body）

M=16（下标相对 332 条 interior body）：

- 8 个本地缓冲地址槽在奇/偶 tile 之间切换两套地址（`J_BUF`: 8,16,24,32 与
  81,91,101,111；`J_ALT2`: 125,133,141,149；`J_R14`: 169,183,197,211）。
- 4 个 setup CMD 槽 = `0x80*j + {0, 0x20, 0x40, 0x60}`（`J_LIN`: 45,55,65,75）。
- 1 个 setup CMD 槽 = `0x8*j + 8`（89）；另 3 个 = `{0x800,0x1000,0x1800}*T + 8*j + 8`
  （99,109,119）。
- 4 个 step 槽 = `0x20*j + {0, 0x600, 0xc00, 0x1200}`（300,309,318,327）。
- 4 个 setup DIM 槽 = `8*T`（86,96,106,116）。
- 4 个 setup DIM 槽 = `0x20*T`（298,307,316,325）。
- 3 个 DIM 槽 = `{0x80,0x100,0x180}*T + 0x20*j`（309,318,327）。
- 其余约 290 个 imm 与 opcode 全常量。

M=1 是同一套公式的平移版（没有 4 个 `0x20*T`/`{0x80,0x100,0x180}*T` 槽）：
`J_BUF` 4,12,20,28,77,87,97,107；`J_LIN` 41,51,61,71；`J_ALT2` 121,129,137,145；
`J_R14` 165,179,193,207；小槽 85=8j+8、296=0x20j；T 槽 82,92,102,112=8T 与
95,105,115=`{0x800,0x1000,0x1800}*T+8j+8`。

### 2.2 header / tile 0 的 T 线性

M=16：21 个 imm 槽对 T 线性，斜率均为 8 的倍数（`hdr_t_indices`）；
M=1：header 7 个（176,224,227,272,275,320,323；斜率 8/8/0x800/8/0x1000/8/0x1800）
＋tile0 7 个（82,92,95,102,105,112,115；同斜率）。模板在 T=12（N=3072）记录，
`build_program()` 用 `v = v(T=12) + slope*(T-12)` 外推。

### 2.3 校验

`build_shape_model.py --write` 与 `shape_tiling.py --self-test` 会逐字节重建：

| shape | T | 指令数 | md5(ops‖imms) 前 12 位 | 结果 |
|---|---:|---:|---|---|
| 16x1024x1024 | 4 | 1880 | `e8a7164647a4` | OK |
| 16x1024x3072 | 12 | 4536 | `5b057020eef8` | OK |
| 1x1024x1024 | 4 | 1632 | `caa6bb70d595` | OK |
| 1x1024x3072 | 12 | 4048 | `0742f64740a0` | OK |

同时与 stage-1 `qwen_i8_model.json` 的 12 个程序比对一致（`vs stage-1 ... OK`）。
说明：N=2048（hbdk 原 tiling 640×3+128）与 N=151936（2048×74+384）不在均匀
256 tiling 的 T 公式内，走 stage-1 exact 表；但 N=2048 用本模型 T=8（自选
8×256）同样板测 PASS（见 §3）。

## 3. 板端验证（M=16 / M=1，新 N）

命令：把 emit 目录拷到板端，`timeout 600 bash ~/bpu_lock.sh timeout 40
~/tae_batch_work/bin/tests/test_tae_emit_probe DIR ITERS`；`rows_probe` 用于
新 shape 逐行诊断。`avg` 为 `ITERS` 次平均（非 compact image，1.3MB；tae 的
compact 路径更小更快，见备注）。

| shape | family | 指令数 | text B | avg ms | relL2 / bad | 结果 |
|---|---|---:|---:|---:|---|---|
| 16x1024x512 | n_tile_256 T=2 | 1216 | 9728 | 0.503 (1) | 0 / 0 | PASS |
| 16x1024x2048 | n_tile_256 T=8（自选 tiling） | 3208 | 25664 | 0.510 (1) | 0 / 0 | PASS |
| 16x1024x4096 | n_tile_256 T=16 | 5864 | 46912 | 0.274 (5)；0.530 (1) | 0 / 0 | PASS |
| 16x1024x6144 | n_tile_256 T=24 | 8520 | 68160 | 0.296 (5)；0.552 (1) | 0 / 0 | PASS |
| 1x1024x2048 | exact（回归） | 1818 | 14544 | 0.342 (2) | 0 / 0 | PASS |
| 1x1024x4096 | m1_n_tile_256 T=16 | 5256 | 42048 | 0.269 (5) | 0 / 0 | PASS |
| 1x1024x6144 | m1_n_tile_256 T=24 | 7672 | 61376 | 0.297 (5) | 0 / 0 | PASS |
| 16x1024x1024 | exact（基线回归） | 1880 | 15040 | 0.501 (1) | 0 / 0 | PASS |

- 所有 PASS 均 `maxabs=0`、`bad=0`（输出与 CPU int8 参考逐元素相等）。
- `16x1024x4096` / `16x1024x6144` 经 tae 的 `AcuEmitter.emit(...,compact=True)`
  板测：**0.230ms / 0.257ms**（image 118,784B / 172,032B），relL2=0。
- compact 尺寸（tae 生成/确认）：`1x1024x4096` img 114,688B（text 42,048B，
  ro 0x1000，acu 0x11000）；`1x1024x6144` img 163,840B（text 61,376B，
  acu 0x19000）；4 个新 shape 共约 569KB 二进制。
- M=1 compact 板测（tae，`/tmp/tm.log`）：`1x1024x4096` img 114,688B **0.226ms**
  relL2=0 PASS；`1x1024x6144` img 163,840B **0.254ms** relL2=0 PASS
  （非 compact 为 0.269/0.297ms）。融合 gate/up（N=6144）M=1 一次 TAE mm
  约 0.254ms，对比 2×N=3072（约 2×0.26–0.33ms）更省。
- 已知旧负结果（stage-1/tae 背景，非本模型范围）：K 仿射仅 K=2048/2560/3072
  PASS，K=1536/2304/4096 FAIL；N=1536 插值板端挂起（后由 N-tiling 取代），
  N=3072 原为 N=1024 的 1880 + 2×1328 ins 外推；现 N-tiling 已给出统一公式。

## 4. M > 16：单 task 未闭式与已验证的替代方案

### 4.1 单 kernel 负结果（有明确证据）

在 16x1024x1024 的 exact 程序上按候选规则改 M 字段（`patch_m` 实验，M=32/64/128）：

| 变体 | 改哪些字段 | 板端现象（rows_probe） |
|---|---|---|
| `none` | 不改（M=64 缓冲） | rows 0..15 正确；16..63 保持 0（未写） |
| `mac` | 只改 MAC `12400003` DIM0 hi = M-1 | 同 none：rows 0..15 正确，其余 0 |
| `mac,p` | 再改 P 组 `00600003` DIM0 hi = M/2-1 | 同 none |
| `aload` | 只改 header `00600003` DIM0 lo / DIM2 lo | 输出全 0（kernel 失效） |
| `hdr,aload` | 再改 header `00400003` DIM1/DIM2 lo | 输出 0 或 NaN 垃圾，rows0..15 也坏 |
| `load` | 改 11000 组 DIM0 lo（M/2 系数） | row0 对但 rows0..15 3/4 坏（不是 A-load） |

结论：
1. M=16 的 header A-load（`00400003`+`00600003`）与 local allocator 是按 16 行
   分配的；仅改 MAC/P 的 M 字段不会多读 A 行，仅改 header 字段会破坏布局。
2. 单 task M=64 需要 hbdk tiler 对 M>16 的完整 header/A-load 结构（或重写
   local SRAM allocator），不能由现有 16 行模板的少数 DIM 字段推出。
3. blob 每个 buffer 只有一组 base 地址（A：6 个 patch 槽同值；B：6 个；C：6 个；
   img：10 个），ACU text 内全是本地 SRAM 地址；单个 kernel 无法用多组 A/C
   描述符。要单 task 多 row-block，需要 emitter/runtime 支持多组 A/C 描述符
   并在 ACU 内切换（或 hybrid super-task 多段），属于跨模块改动。

### 4.2 已验证的 M 组合方案（多 launch，同一 task context）

M=16 kernel 是 **row-block 无关**的：把 A 基址 +`row*K`、C 基址 +`row*N*4`，
同一 image/blob 每次 launch 只算 16 行，重复 M/16 次得到完整 M×N。
`shape_tiling.chain_plan(M,K,N)` 返回这些描述符：

```
M=64,K=1024,N=1024:
  #0 rows 0..15   A+0       C+0
  #1 rows 16..31  A+16384   C+65536
  #2 rows 32..47  A+32768   C+131072
  #3 rows 48..63  A+49152   C+196608
```

板端 `tests/test_tae_emit_mchain.c`（同一 `s600_ctx`，EXT 绑定，每次换
`devs[1]`/`devs[2]`）：

| M_target (N=1024,K=1024) | launches | avg ms/iter | relL2 / bad | 结果 |
|---:|---:|---:|---|---|
| 32 | 2 | 0.510 | 0 / 0 | PASS |
| 64 | 4 | 0.846 | 0 / 0 | PASS |
| 128 | 8 | 1.487 | 0 / 0 | PASS |
| 256 | 16 | 2.892 | 0 / 0 | PASS |
| 64 (N=4096) | 4 | 0.958 | 0 / 0 | PASS |

注意：单次 launch 约 0.23–0.27ms（compact），多 launch 的增量来自 launch/
绑定开销（4 次 0.846ms ≈ 4×0.21ms）。对 prefill（每层 3 个 super-task 预算
58ms）这仍偏贵，**单 task 大 M 是待解项**；可行方向：
- 与 tae/runtime 合作做多段 super-task（每段 A/C 基址不同，B 共享）；
- 或等 hbdk tiler M>16 的 header/A-load 规则（29-shape f32 数据里有 M 变化
  样本，但 i8/ f32 的 header 结构不同，尚未映射）。

### 4.3 单 task 后续实验（2026-12-26，M=32/64，全部负结果）

在 §4.1 的负结果之后，按 llc-isa 的 `docs/acu_isa.md §9.5`（M=16 闭式：
`00400003` DIM0=`((K/64)*(M/4)-1)<<16|(M/4-1)`、preamble `00600003`
DIM0=`(2*K/64-1)<<16|(M/2-1)`/DIM2=`0x10000|M`、body `00600003`
DIM0=`(M/2-1)<<16|(T/8-1)`/DIM1=`(M<<16)|1`、MAC `DIM0=(M-1)<<16|(T/16-1)`）
和发现 **M=16 每 tile 有 4 个 FIN 存储组（每 4 行一个，bank0/bank1 交替）**
（N=1024 时 tile0 在 `0x1fff00..0x1fff60`，tile j>0 在 `0x1fff80..0x1fffe0`；
CMD=`j*0x20+r*0x200`；M=1 为 1 个 FIN 组），做了单 kernel M=32 的扩展实验：

| 变体 | 改动 | 板端结果（rows_probe，32×1024） |
|---|---|---|
| `dims` | 只改 preamble/body/MAC 的 M 字段（`tools/acu_mprobe.py`） | rows0..15 正确、16..31=0；`relL2=0.707` |
| `dims_nopre` | 同上但不改 preamble `00600003` DIM0/DIM2 | 同上（rows0..15 正确，16..31=0） |
| `fin` | `dims` + 每 tile 在 FIN 前插入 4 个新 FIN 组（r=4..7，地址 `0x1fff00+0x20r`/tile 偏移） | 0..15 行 78% 正确、16..31 仍 0，末 tile 有 NaN 斑块 |
| `fin_contig` | 同上，地址连续 `0x200000+0x20r` | 类似（rows0..15 76% 正确） |
| `fin_f0/f3/f4` 组合（`F0`=`2*x+1`、`F3`=`2*x+1`、`F4`=加倍、`pre4` 等 12 种） | 尝试把 FIN 的 F0/F3/F4 解释成 8 行块 | 均 FAIL；`F0+F4` 时 row16 的 8 列输出出现
其他行的数值（`-2046 3014 2039 ...` 与 row48 参考一致），说明 FIN 的地址/M 分组与 MAC
本地地址的 row-block 布局相关，不是单纯 `2*x+1` 能对齐 |
| `no-patch` 对照（`acu_mprobe --no-patch`） | 只把缓冲扩到 32 行 | rows0..15 正确，16..31 为 0/garbage |

结论：单 kernel M=32 需要 **(a) FIN 存储组结构随 M 扩展（M/4 个，含其初始化块、
bank 选择与 `ADDR`/`CMD`/`F0` 规则）+ (b) MAC 的本地 A/C 地址按 row-block 重排**
（M=16 中 FIN 的 `ADDR=0x1fff00+0x20r` 与 MAC 的 A `0x1fff00+0x20e`、B `0x1fff80+0x20e`
是同一地址空间的交错布局；多 row-block 时这个交错需要重算）。`F0=2x+1` 类猜测不成立；
未解，继续列为待解项。当前可用方案仍是 §4.2 的 `chain_plan`（多 launch，relL2=0）。

### 4.4 单 task 相关的字段语义线索（后续工作）

对比 N=1024（Nt=256）与 N=2048（Nt=640，精确捕获）的 tile body：

- `J_LIN` 4 个 setup CMD 槽（M=16: 45,55,65,75）：tile1 在 Nt=256 时是
  `0x80,0xa0,0xc0,0xe0`，在 Nt=640 时是 `0x140,0x190,0x1e0,0x230`。
  即 `v(j,k) = j*(Nt/2) + k*(Nt/8)`，与 `Nt` 成线性、与 K 无关。
- 3 个 T 相关槽（M=16: 309,318,327）= `{0x80,0x100,0x180}*T + 0x20*j`，
  `0x20*j` 与 `Nt/8` 对应，T 项随总 N 线性。
- 这些槽很可能是 TAE DMA 的 C/B 描述符字段（按 Nt 与总 N 缩放），但要据此
  让同一 ACU text 处理 4 个 M row-block，还需要定位 A 的 row-block DDR 偏移与
  header A-load（`00400003`/`00600003`）的 M 计数语义；当前未定，故单 task
  仍列为待解，不把推测性改法写进 `shape_tiling.py`。

## 5. 支持矩阵

| M | K | N | 路径 | 状态 |
|---:|---:|---|---|---|
| 1 | 1024 | 1024/2048/3072/151936 | exact | 既有，回归 PASS |
| 1 | 1024 | 512, 2048, 3072, 4096, 6144, …（N%512==0, N≥512） | m1 N-tile | 4096/6144 板测 PASS；2048 回归 PASS |
| 1 | 1024 | 1280 等 T 奇数 | — | 未支持（final 的奇偶集合未定） |
| 16 | 1024 | 1024/2048/3072/151936 | exact | 既有 |
| 16 | 1024 | 512, 2048, 3072, 4096, 6144, …（N%512==0, N≥512） | N-tile | 512/2048/4096/6144 板测 PASS |
| 16 | 2048/3072 | 1024 | exact | 既有（K 扩展 / P 组随 K 变，见 §6） |
| 16/64/128/256 | 1024 | 1024, 2048(自选), 3072, 4096, 6144, 151936 | chain_plan（M/16 次 M=16） | 32/64/128/256（N=1024）与 64（N=4096）板测 PASS |
| 其它 | — | — | — | `tiling()` 返回 None，`describe()` 标 unsupported |

`tiling(M,K,N)` 的查找顺序：本模型 N-tile（M=1/16,K=1024,N%512==0）→
stage-1 exact（`qwen_i8_model.json`，含 12 个原 shape）→ None。

## 6. 待解 / 下一步

1. **M>16 单 task**：需要 hbdk tiler 的 M 分块/header 规则或新的多描述符
   emitter/runtime 支持；当前交付多 launch 方案（`chain_plan`）。
2. **K 方向的 N 扩展（未实现）**：N-tile 目前只做 K=1024。Qwen 的 o_proj
   （K=2048,N=1024）与 down（K=3072,N=1024）在 M=16/M=1 已 exact；K=2048/3072
   的 N>1024 尚未实现。已核对：与 K=1024 相比，K=2048/3072 的 N=1024 exact 程序
   在 header（block0 长度 1040 vs 924）和每个 body（332/292 长）分别有 ~75/60 个
   imm 随 K 变（`00011000` 的 DIM1/DIM2 与 ADDR_A、`00500003` 的 DIM/ADDR、
   `00600003`/`12400003` 的 K 相关 DIM 等，规律与 `docs/acu_isa.md §9.4`
   的 K 闭式一致，但 local ADDR 的 K 重排需要 K-参数化模板/allocator）。
   Qwen 当前不需要该组合（qkv/gate/up 都是 K=1024；o/down 的 N=1024 已 exact），
   故列为按需待解。
3. **Nt=2048/384/128 的通用 tiling 选择**：`N=151936` exact 用的 2048×74+384；
   本模型用 Nt=256 均匀分块（T 偶数）覆盖所有 512 倍数；Nt=640/128 的 hbdk
   启发式未复现（也不需要，因为自选 tiling 已 PASS）。
4. **T 为奇数**（N=256 的奇数倍，如 768/1280/3840）：已做 T=3/5 板测
   （M=16 768/1280 与 M=1 768/1280）：前 T-1 个 tile 全对，**仅最后一个 tile
   全错**（`col256 bad: 0 0 4096` / `0 0 0 0 256`）；对 final body 的奇偶地址集
   做了 8 种 `(J_BUF, ALT2, R14 奇/偶)` 组合穷举仍 FAIL（bad 几乎不变）。推测
   odd T 的 final body 除奇偶集外还有额外 T/奇偶相关字段（或 hbdk 对 odd T 用
   不同 tiling），未解；`tiling()` 对 T 奇数返回 None（不改用偶数 T 覆盖 N%512==0）。
5. **w8 静态表**：tae 已在 `include/s600tae.h` + `src/tae/tae_mm_f16.c` 提供
   `s600_tae_i8_register_shape()`（线程安全；注册后 `find_kernel`/w8 全可见）。
   `build_shape_model.py --emit-c` 生成 `src/tae/tae_i8_newdata.c`：
   嵌入 4 个新 shape（`16x1024x4096/6144`、`1x1024x4096/6144`）的 compact
   image/blob/bufs/patches，static 常驻，导出 `void
   s600__tae_i8_newdata_register(void)`（非 static），同时保留 constructor 调用。
   注意：**静态库链接时未引用 archive member 的 constructor 不会执行**，所以
   `tae_mm_f16.c` 里用 `extern ... __attribute__((weak))` 引用并首次
   `find_kernel`/`shape_exists` 时调用；无该文件时也能干净链接。
   文件自动进 `Makefile` 的 `wildcard src/*/*.c`，不改 `tae_i8_mm_data.c`。
   板端（clean 重编）已验证 4 个新 shape `supported=1`、w8 scaled/PASS。

## 7. 复现命令

```bash
# 生成/校验 model（从只读 IR 抽取模板）
python3 kernels/tae/emit/build_shape_model.py --write

# 模型自检（逐字节重建 4 个参考 shape）
python3 kernels/tae/emit/shape_tiling.py --self-test

# 查看某个 shape 的调度与 M 组合计划
python3 kernels/tae/emit/shape_tiling.py --report 16 1024 6144
python3 kernels/tae/emit/shape_tiling.py --report 64 1024 1024

# 生成注册用 C 文件（embed compact image，constructor 注册；含 4 个新 shape）
python3 kernels/tae/emit/build_shape_model.py --emit-c

# 经 acu_emit hook 发射（新 N / M=1）
python3 kernels/tae/emit/acu_emit.py --shape 16,1024,4096 --out-dir /tmp/out_16_4096
python3 kernels/tae/emit/acu_emit.py --shape 1,1024,6144  --out-dir /tmp/out_1_6144

# 板端（锁内、限时）
#   拷贝 out 目录到板端后：
timeout 600 bash ~/bpu_lock.sh timeout 40 ~/tae_batch_work/bin/tests/test_tae_emit_probe DIR 5
#   本仓库两份新探针（板端 gcc 与 libs600ops.a 链接，方法见文件头注释）：
#   rows_probe DIR [iters]          -> 逐 16 行块 relL2/bad + row0 对比
#   mchain_probe DIR M_target [n]   -> 组合 M=16 kernel 的 M_target 行结果
```

板端构建探针的例子（在板端 `~/acu_shape_work`）：

```bash
gcc -O2 -I../tae_batch_work/include -o rows_probe rows_probe.c \
    ../tae_batch_work/libs600ops.a -L/usr/hobot/lib -lbpu \
    -Wl,-rpath,/usr/hobot/lib -lm -pthread
```
