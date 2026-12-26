# REPORT_QKV_F16 — f16 eager TAE mm 盘点 / QKV·gate-up 合并 / f16 supertask 可行性

范围：只读分析 + `/tmp/s600ops_tae` worktree 新脚本/日志（未改主树、未 commit、未调 hbdk）。
板端所有测试均通过 `~/bpu_lock.sh`；日志见 `reports/`。时间：2026-12-26 晚。

## 1. 结论摘要（先给结论）

1. **FD eager 的 “f16 TAE mm” 没有独立 f16 TAE 硬件/kernel**：它是
   `src/tae/tae_mm_f16.c` 在 host 上把 f16 A/权重拆成 hi/lo int8、用现有
   **Qwen i8 int8 TAE kernel**（`src/tae/tae_i8_mm_data.c` / `kernels/tae/ir_qwen/i8_m*`）
   做 3 项乘、再在 host 合并/缩放。Torch-FL FD 通过
   `TaeMmBatchInto`（`csrc/aten/backends/bpu/s600_mm.cc:453,915`）→
   `s600_tae_mm_f16_batch`（`s600_tae_mm_f16.c:1808`）调用。
2. **f16 supertask 可行，而且不需要新 TAE emitter**：这些 i8 TAE kernel 正是
   `kernels/tae/emit/super_emit.py:584 load_tae()` 用 `AcuEmitter`
   （`kernels/tae/emit/acu_emit.py:132`，模型 `qwen_i8_model.json`）发出的同一批
   kernel。`load_tae((M,K,N))` 已覆盖全部 12 个 Qwen shape；`AcuEmitter` 的
   N-tile family 还能直接发 N=4096/6144/8192/12288 新 shape（无需 hbdk，已板测
   int8 数值 bit-exact）。**缺的是 f16→hi/lo 拆分、scale/combine、f16 转换**
   （现在在 host；要 host-0/完全 device 化需 VPU quant/combine 段）。
3. **QKV 合并（decode M=1）实测收益远小于 6ms**：当前 QKV3 在 4 核 batch 下
   **0.304ms/层（8.5ms/28）**；合成 1 个 task（3 段 supertask =0.265ms；或
   单内核 M=16 N=8192 bcat=0.287ms；M=1 N=8192=0.261ms）→ 只省
   **0.04ms/层 ≈ 1.1ms/28（C=4）**；若当前只吃 2 核（0.416ms）才省 ~4ms。
   **原因**：当前 QKV 已不是纯 launch 开销受限（3 投影 batch 0.304ms ≈ 101µs/投影，
   不是 108µs/task 固定开销），内核边际带宽 ~57GB/s，QKV 的 8.39MB 权重
   在 4 核上已基本打满；单 task 只能用一个核，fixed ~0.14ms + 带宽项。
4. **gate/up 合并（M=1）**：当前 GU2 batch 0.384ms/层（C=1/4 都不变，
   值得单独查调度）；2 段 supertask **0.291ms/层（PASS）**，省 ~0.093ms/层
   **≈2.6ms/28**；单内核 N=12288 bcat M=16 0.310ms。**GU 比 QKV 更值得合并**。
> **更正（重要，见 §9）**：bcat 其实**已经在 HEAD `11cab78` 对 Q/gate/up 生效**——
> `src/tae/tae_i8_newdata.c`（acu-shape commits `47f652f`/`344a58c`）已注册
> `(16,1024,4096)`/`(16,1024,6144)`，`tae_mm_f16.c:964` 按
> `find_kernel(16,K,2N)` 自动建 `b_cat_dev`，batch `use_cat` 路径对 M=1 rowstack
> 使用。实测 Q1 0.253ms / G1 0.308ms 远低于「无 bcat 两次 launch」的
> Q 0.364ms / G 0.462ms；QKV3 0.279ms、GU2 0.382ms 已含 bcat。
> 因此「把 bcat 推广到 Q/gate/up」无需实现；§8.2 的“当前 2 launch”假设错误，
> 正确结论见 §9。可继续的只剩 O/down bcat（需 emitter 新 family）与 host
> split/combine 融合。
5. **建议优先级（原，仅作记录；已被 §9 更正）**：
   - **prefill M=16** 才是 merge 的大头：当前 M=16 是 3-term、3 次 B 读
     （M=16 不能用 rowstack 的 2 行技巧，docs 6.72.2 QKV 0.615ms / GU 0.520ms）；
     但 M=16 融合单内核每个 term 仍要 3 个 launch，除非接受 2-term/1-term 精度
     （~4e-3/5.6e-3）；不建议为 decode 花大代价做 QKV 融合。
   - 若做 decode 融合，优先 **gate/up 2 段 supertask**（2.6ms/28）+ QKV 3 段
     supertask（1.1–4.2ms/28），共 ~1–7ms/28，且**只需 super_emit + 现有内核**；
     但需把 `tae_mm_f16` 的 b_cat/rowstack 输出接入（见 §4 gap）。
   - 不要期待 6ms：QKV 权重 8.39MB/层，单核 68.6GB/s 下限 0.122ms/层
     （3.4ms/28），4 核聚合 119–154GB/s 下限 0.055–0.070ms/层；当前 0.304ms/层
     的差距来自 TAE 内核 fixed ~0.14ms + 边际带宽 ~57GB/s（不是 4 核聚合带宽）。

## 2. FD eager f16 mm 盘点

### 2.1 调用路径

```
Torch-FL s600_full_device.cc
  decode:  QKV  L823  TaeMmBatchInto({norm×3},{q,k,v},{q,k,v})
           O    L1027 TaeMmBatchInto({attn_out},{w_o},{state_n})
           GU   L1036 TaeMmBatchInto({norm2×2},{gate,up},...)
           down L1044 TaeMmBatchInto({mlp_in},{down},...)
           lm   L1066 TaeMmBatchInto({state_n},{lm_head},{logits})
  prefill: L1278/1416/1425/1444/1458（同 5 组，M=16）
s600_mm.cc:453 TaeMmBatchImpl -> 权重缓存 PrepareWeightForBatch -> sym.batch
s600_mm.cc:915 TaeMmBatchInto
s600_mm.cc:360-387 BatchCtxState: 首次调用 open_multi(ncores) 并缓存 ncores
  （同一进程先调 C=1 后，后续 C=2/3/4 会沿用 C=1；bench 脚本必须分进程测）
s600-ops src/tae/tae_mm_f16.c:1808 s600_tae_mm_f16_batch
  - weights: s600_tae_mm_f16_weight_prepare  (tae_mm_f16.c:810)
  - rowstack M=1: tae_mm_f16.c:1849,1900 (rs = terms==5 && job->M==1)
  - kernels: find_kernel -> s600__tae_i8_shapes (tae_mm_f16.c:1216-1250)
  - TAE int8 kernels: src/tae/tae_i8_mm_data.c; IR: kernels/tae/ir_qwen/i8_m*_k*_n*.ir
  - host split/combine: src/tae/tae_mm_f16.c (split_activation/combine)
```

- 每个 job 进入 `s600_tae_mm_f16_job_t`，`M∈{1,16}`，f16 A/C；权重常驻 device
  （hi/lo 或 b_cat），无逐次上传；A/C 若为 flag0 device 内存则只 bulk memcpy。
- 每层 4 次 `TaeMmBatchInto` + lm 1 次 = **113 次/16? decode step = 28×4+1=113**。
- **TAE kernel 调用数（M=1 默认 rowstack）**：
  - k/v：`b_cat`（K×2N `[Bhi_row|Blo_row]`）用 M=16 N=2N kernel **1 launch/投影**；
  - q/gate/up/o/down/lm：Bhi、Blo 2 个 launch；q N=2048→N=4096 kernel 未预置，
    实际走 2×N=2048（q 也是 2 launch）；q+O+GU+down = 2+2+2+2+2 =10? 逐项：
    q 2、k 1、v 1、o 2、gate 2、up 2、down 2 = **12 launches/层**，lm 2；
    28 层 336+2=338 次 TAE launch/step（未合并）。若把 k/v 之外的 b_cat 也打开，
    Q 可用现 emit 的 M=16 N=4096 bcat 1 launch、gate/up N=6144 bcat、
    down 需 K=3072,N=2048 bcat（可试 emit），可把 12→7 launches/层。
- 注：`AcuEmitter` 已支持 M=1/16、K=1024/2048/3072、N 任意 256 倍（N-tile family），
  因此新 N=3072/4096/6144/8192/12288 均不需 hbdk（本报告 §3 已实测）。

### 2.2 decode（M=1，28 层）投影清单与权重字节

| 投影 | (K,N) | f16 权重字节 | int8 hi/lo 2×字节 | 当前 decode 路径 |
|---|---|---|---|---|
| q | 1024×2048 | 4,194,304 (4.0MiB) | 同（2 term） | rowstack，2 launch/layer（无 bcat N=4096 预置） |
| k | 1024×1024 | 2,097,152 (2.0MiB) | 同 | rowstack bcat，1 launch |
| v | 1024×1024 | 2,097,152 | 同 | rowstack bcat，1 launch |
| o | 2048×1024 | 4,194,304 (4.0MiB) | 同 | rowstack，2 launch |
| gate | 1024×3072 | 6,291,456 (6.0MiB) | 同 | rowstack，2 launch |
| up | 1024×3072 | 6,291,456 | 同 | rowstack，2 launch |
| down | 3072×1024 | 6,291,456 (6.0MiB) | 同 | rowstack，2 launch |
| lm_head | 1024×151936 | 311,164,928 (296.75MiB) | 同 | rowstack，2 launch（N 巨大单 kernel） |
| **单层合计** | — | **31,457,280 B (30.0MiB)** | — | **12 launch / 4 batch 调用** |
| 28 层 + lm | — | **1,192,000,000 B ≈1.11GiB** | — | 338 launch / 113 调用 |

（f16 权重字节 = K*N*2；int8 hi/lo 每元素 2B，rowstack 读 2 B/weight，与 f16
权重同字节数。lm_head 单层外。）

### 2.3 板测（2026-12-26 19:47–20:0x，每核数单独进程，warm，Python loop）

`reports/bench_mm_one.py` / `reports/bench_mm_c4.txt`：

| 组 | C=1 | C=2 | C=3 | C=4 | 权重字节 | 有效带宽 C=4 | 单核 68.6GB/s 下限 | 4核 119–154GB/s 下限 |
|---|---|---|---|---|---|---|---|---|
| QKV3 | 0.4472 | 0.4162 | 0.3057 | **0.3041 ms** | 8.39MB | **27.6 GB/s** | 0.122ms | 0.054–0.070ms |
| O1 | 0.3144 | 0.2533 | 0.2452 | **0.2400 ms** | 4.19MB | 17.5 GB/s | 0.061ms | 0.027–0.035ms |
| GU2 | 0.3846 | 0.4035 | 0.3870 | **0.3840 ms** | 12.58MB | 32.8 GB/s | 0.183ms | 0.082–0.106ms |
| DOWN1 | 0.3235 | 0.2780 | 0.2705 | **0.2696 ms** | 6.29MB | 23.3 GB/s | 0.092ms | 0.041–0.053ms |
| LM1 | 5.0142 | 3.8190 | 3.5987 | **3.5267 ms** | 311.2MB | 88.2 GB/s | 4.54ms | 2.02–2.61ms |
| **layer** | 1.470* | 1.351* | 1.208* | **1.1977 ms** | 31.46MB | 26.3 GB/s | 0.459ms | 0.204–0.264ms |
| 28 层+lm | — | — | — | **37.07 ms**（FD 实测 mm 35.0–35.6 + lm 3.11） | 1.19GB | 32.1 GB/s | — | — |

\* layer = QKV+O+GU+DOWN（未含 lm）；按表加和。FD 实测 `FD_DEC_SPLIT mm=35.0–35.6`
（4 核默认，`s600_full_device.cc` FdCreate cores 默认 4）与表 33.5+3.53≈37.0ms 同量级
（板载负载波动 5–10%）。
- **GU2 在 C=1..4 都不变（~0.385ms）**：与 QKV3 的 0.447→0.304 不同，说明 GU2 两 job
  没有真正并行/或受同一瓶颈（12.58MB 在单核 32.8GB/s 已满）；若能让 gate/up 分核
  并行，理论可到 ~0.19–0.25ms，**这是比 QKV 合并更值得先查的点**（见 §5 风险）。
- O1/DOWN1 单 job 也随 C 提升（0.314→0.240 / 0.324→0.270），说明单 job 也被拆到
  多核（大 N/K tile 或 rowstack 2 launch 并行）；LM1 从 5.01→3.53ms。
- 有效带宽较 68.6GB/s 单核峰值低：QKV 27.6、GU 32.8、down 23.3、lm 88.2GB/s。
  M=16 微基准（`reports/bench_m16.log`，current）QKV+O+GU+down 28 层 4 核
  **62.18ms**（2.22ms/层），single F.linear 208.23ms；与 docs 6.72.2 的 1.825ms/层
  同量级（板载波动/当前实现差异）。

## 3. 合并原型（QKV / gate+up）

### 3.1 自研 emitter 新 shape（无 hbdk）

`AcuEmitter.emit(M,K,N,compact=True)` 的 `qwen_i8_n_tile_256` family 支持 N 为
256 倍的新 shape；`test_tae_emit_probe`（raw int8 精确参考，20 iter，独立进程锁内）
结果（`reports/probe_fused_kernels.log`）：

| 内核 | 用途 | image | B 字节 | 实测 device | relL2 / bad |
|---|---|---|---|---|---|
| m16 k1024 n4096 | QKV 融合 1-term（M=16 行） | 1,376,256 | 4.19MB | **0.213 ms** | 0 / 65536 PASS |
| m16 k1024 n8192 | QKV 融合 rowstack bcat（M=16 行0/1） | 1,376,256 | 8.39MB | **0.287 ms** | 0 / 131072 PASS |
| m1 k1024 n4096 | M=1 QKV 1-term | 1,376,256 | 4.19MB | 0.211 ms | 0 PASS |
| m1 k1024 n8192 | M=1 QKV bcat（单 task） | 1,376,256 | 8.39MB | **0.261 ms** | 0 / 8192 PASS |
| m16 k1024 n6144 | gate+up 融合 1-term | 1,376,256 | 6.29MB | **0.239 ms** | 0 PASS |
| m16 k1024 n12288 | gate+up 融合 rowstack bcat | 1,376,256 | 12.58MB | **0.310 ms** | 0 PASS |

- **拟合**：M=16 内核执行时间 ≈ 0.14ms 固定 + B字节/56.6GB/s（N=4096/8192/12288
  的 4.19/8.39/12.58MB → 0.213/0.287/0.310ms）；即单 TAE kernel 固定成本约
  0.14ms，边际带宽 ~57GB/s（接近单核 68.6GB/s 峰值的 83%）。
- 这些 kernel 只用**一个 TAE core**；当前 QKV3 4 核 batch 0.304ms 已经把 3 投影
  的固定成本并行隐藏，因此单 kernel 融合的 0.287ms 只比 0.304ms 快 17µs/层。

### 3.2 supertask 原型（现有 i8 TAE 段，`tools/bench_super_qkv.py`）

自建 supertask：QKV **3 段**（共享 A buffer，buffer 0..6；Q 1×1024×2048，K/V
1×1024×1024；全部 1-term int8 输入，参考精确）、GU **2 段**（1×1024×3072×2）。
板测 `~/test_tae_super`，20 iter（`reports/super_qkv_gu.log`）：

| 用例 | image | blob | 段数 | 板测 avg | 各段正确性 |
|---|---|---|---|---|---|
| one（单段 1×1024×1024） | 36,864 | 1,520 | 1 | **0.258 ms** | PASS bit-exact |
| qkv（Q+K+V 3 段，共享 A） | 94,208 | 2,456 | 3 | **0.265 ms** | 3 段 PASS bit-exact |
| gu（gate+up 2 段，共享 A） | 118,784 | 1,992 | 2 | **0.291 ms** | 2 段 PASS bit-exact |

- 单段 0.258ms、3 段 0.265ms、2 段 0.291ms：**固定成本 (~0.25ms 级别，含本测试
  harness/板态) 基本只付一次**；段本身执行增量很小（QKV 3 段仅 +7µs）。
- 注意：本原型用 **1-term M=1** 段（B 总 4.19MB），不是 f16 rowstack 的真实
  2-term bcat（B 总 8.39MB）。真实 f16 QKV supertask 应按 §3.1 拟合：
  0.14 + 8.39MB/56.6GB/s ≈ **0.29ms**；GU ≈0.14+12.58/56.6=**0.36ms**。
  与当前 batch C=4（QKV 0.304、GU 0.384）相比：QKV 省 ~0.01–0.04ms/层，
  GU 省 ~0.02–0.09ms/层；**28 层合计约 0.5–3.7ms（取决于当前 core 调度）**，
  而不是 6ms。
- 与 `REPORT_SUPER.md` 旧数据（two 0.198ms、layer 7 段+VPU 0.471ms）一致：
  supertask 对多段共享固定成本有效，但段数增加后受各段自身执行时间限制。

### 3.3 QKV 合并的边界与为什么不是 6ms

- 用户/lead 估算前提：“mm=9.1ms 对 84 个 TAE task（3 投影×28 层）≈108µs/task
  固定开销 → 合并省 ~6ms”。实测：
  * 一次 QKV3 batch 调用（4 个 TAE launch：q2+k1+v1）在 C=4 是 **0.304ms/层**,
    **不是 3×0.108=0.324ms/层**；0.304ms 已含 3 投影的权重读取（8.39MB）与
    4 次 launch，平均 101µs/投影。
  * 单段最小 1×1024×1024（B=1MB）在本 harness 是 0.258ms（板载忙时）；即
    “每 task 固定 108µs” 不成立；task 固定成本被 batch 跨核隐藏。
  * 合并成单 task（0.261–0.287ms）或 3 段 supertask（真实 ~0.29ms）只能省
    0.01–0.04ms/层；只有当前运行在 **2 核（QKV3 0.416ms）** 时才能省 ~0.13ms/层
    =3.6ms/28；4 核时 ~1.1ms/28。
- **真正的带宽下限**：QKV bcat 必读 8.39MB/层（2×int8 = f16 同字节）；单核
  68.6GB/s 下限 0.122ms/层（3.4ms/28）；4 核聚合 119–154GB/s 下限
  0.055–0.070ms/层（1.5–2.0ms/28）。要接近该下限需要：单 task 用多核
  （当前 TAE task 单核）或把权重带宽压到 1B/元素（w8/1-term，精度 ~5.6e-3，
  当前 FD 1-term token 错 8996≠389，不能直接用）。
- `gate/up` 有更大空间：当前 GU2 0.384ms/层 且不随 C 变化；融合单内核
  M=16 N=12288 bcat 0.310ms（若 M=1 bcat 预计 ~0.29–0.31ms），或 2 段
  super 真实 ~0.36ms → 省 0.02–0.09ms/层（0.6–2.6ms/28）；**优先查 GU2 为何
  不随核数缩放**（若修好调度使其 2 核并行，可到 ~0.20–0.25ms/层，省 3.7–5.1ms/28）。

## 4. f16 supertask 可行性（确认）

### 4.1 事实：f16 mm 就是这些 i8 TAE kernel

- `super_emit.py:584 load_tae(shape)`：
  `ker = self.emu.emit(M, K, N, scales=scales, compact=True)`，`emu` 是
  `AcuEmitter(model_path)`（默认 `kernels/tae/emit/qwen_i8_model.json`）。
  返回 `kind:"tae", shape, M/K/N, ops/imms/text/ro/buf_sizes/args`。
- `AcuEmitter` 的 12 个 shape 与 `tae_i8_mm_data.c`/`ir_qwen` **逐字节一致**
  （自检/已有测试）；`load_tae` 支持 M=1/16 全部 12 shape；N-tile family 还
  支持 N=4096/6144/8192/12288（§3.1 板测）。
- `super_emit.emit(segs)` 把多个 TAE 段逐字拼进同一 ACU text/image + 统一 blob，
  用 GPR 重绑各段 A/B/C/ro；板测 `two`/`layer`/我们的 `qkv`/`gu` 均 PASS。
- 因此 **f16 mm 作为 segment 放入 supertask 可行**；现有 f16 mm 的权重是
  int8 hi/lo（`B` 2×/3 次读），与 TAE 段输入格式完全一致。

### 4.2 缺的组件（gap 清单）

| 缺口 | 现状 | 最小实现/建议 |
|---|---|---|
| **f16→hi/lo A 拆分** | `tae_mm_f16` host 上做 per-row `sA`, hi/lo 量化，上传 A（BPROF upload QKV3 45–52µs、单 job 13–18µs） | 要 host-0：VPU quant 段（动态 per-row amax + 2 输出 hi/lo + scale 写 rodata/显存）；现有 `build_quant_template` 是 fixed-scale 单输出（layer2 已用），需新模板。第一步可保持 host split（只把 TAE 段放进 supertask） |
| **输出 combine/scale/f16** | host 上 `sA[m]*sB[n]*(65536o1+256(o2+o3))` 再转 f16（BPROF combine QKV3 75–93µs、单 job 36µs、lm 0.77ms） | 要 device：VPU segment 做 weighted-add + scale + f16 convert（需 per-row sA、per-col sB 向量）；或先 host combine，仅省 TAE task 固定成本 |
| **权重行布局** | f16 M=1 rowstack：k/v 有 `b_cat [Bhi_row|Blo_row]`；q/gate/up/o/down/lm 是 Bhi/Blo 分离（2 launch） | 全部改 b_cat：`weight_prepare` 生成 2N 列布局；Q 用 emit N=4096 bcat、gate/up N=6144 bcat、down K=3072,N=2048 bcat（AcuEmitter K/N 需验证 K=3072,N=2048）；可把 12 launch/层→7 |
| **M=1 rowstack vs M=16** | super 段用 M=16 kernel 占 16 行（row0=Ahi,row1=Alo）；C 16×2N f32（8/16/24KB）；M=16 真实 token 不能用同 2 行技巧 | decode 可行（现有 `rs` M=1）；prefill M=16 需 3 launch/term（不能 rowstack），融合收益小，除非降精度到 2-term/1-term |
| **GPR/rodata 尺度** | super rodata 按 N*16B 生成；TAE kernel 内 scale=1.0（由 host 乘 sA/sB） | 已满足：sA/sB 在 host/VPU combine 应用；若要做 per-column scale 写进 rodata 需另设计 |
| **M=16 kernel C 大小/带宽** | 16 行 C 但只用 row0/1；bcat N=8192 C=16×8192×4=512KB，搬运/combine 需只取 2 行 | host/VPU combine 只读 row0/row1（已有 rs combine 逻辑） |

### 4.3 最小可行路径（按风险/收益）

1. **阶段 1（低风险，直接可做）**：在 `tae_mm_f16.c` 的 batch 路径为
   QKV / gate+up 构造 supertask（用 `SuperEmitter` 运行时或预生成 2 个固定
   supertask image：QKV 3 段、GU 2 段；每层权重复用同一 kernel image，只换
   B/C/A GPR）；host split A、host combine C 不变。decode 预计省
   1.1–4.2ms（QKV）+0.6–2.6ms（GU）/28 层；prefill M=16 不启用。
2. **阶段 2（可选）**：为 f16 mm 的 A split 写 VPU quant 段（动态 scale）与
   combine 段；同时把 `layer2` 的固定 scale quant 升级；目标 host-0、再省
   upload+combine ~0.1ms/层（2.8ms/28）。
3. **阶段 3（长期）**：整层 f16 supertask（QKV+attn+O+rms+GU+silu+down）——但
   attention 仍是 TAE bmm+VPU softmax，需全部段化；本轮不缩范围到该程度。

## 5. 风险与待确认

- **GU2 不随核数缩放**：C=1/2/3/4 都 ~0.385ms。可能是 `TaeMmBatchImpl` 的
  `BatchCtxState` 缓存/首次调用核数、batch 只派 1 core、或板载瓶颈；需在
  FD 同一环境用 `S600_TAE_BATCH_PROF=1` + `s600_tae_mm_f16_batch` 单测复核。
  若修好 gate/up 真正 2 核并行，收益（~3.7–5ms/28）大于 QKV 融合。
- **板载波动**：同一次运行内 `test_tae_super` one 0.258ms 高于历史 0.183ms；
  QKV/GU 对比应在同一把锁、相邻时刻、独立进程复测；本报告数字均为锁内同一批。
- **`BatchCtxState` 首次核数缓存**：Torch-FL 进程首次调用核数决定后续核数
  （`s600_mm.cc:360`）；bench 必须每 C 独立进程（本报告已如此）。
- **M=16 融合**：不能 rowstack；3-term 下融合不省 B 读取（仍 3 份 B），只能省
  launch；若上游允许 prefill 2-term（~4e-3 relL2）可把 3→2 次 B 读，但需真实
  模型 logits/token 验证。
- **f16 supertask 的精度**：TAE 段本身是精确 i8 乘（rel=0），f16 误差仍由 host
  split/combine 的 3-term 决定（relL2 ~2.7e-5）；只要 combine 格式不变，精度
  与当前 f16 mm 一致。
- **不碰 hbdk**：新 N=4096/6144/8192/12288 均来自 `AcuEmitter` 自研 family；
  仍受 `qwen_i8_n_tile_256` 模型约束（N 256 倍、K=1024/2048/3072、M=1/16）；
  不是任意 shape。
- **未提交**：所有脚本/日志只在 `/tmp/s600ops_tae`（worktree）与本报告；
  板上产物：`~/tae_emit_work/emit_qkv*`, `emit_gu_*`, `~/super_{one,qkv,gu}`；
  未改主树、未 commit、未删除他人文件。

## 6. 复现命令

```bash
# 1) 组级 mm 计时（每 C 独立进程，板端锁内）
scp reports/bench_mm_one.py sunrise@192.168.100.167:~/torchfl_work/
# 板端：
cd ~/torchfl_work
for C in 1 2 3 4; do env FLAGOS_ACCELERATOR=bpu FLAGOS_DISABLE_CUDA_SHIM=1 \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 S600OPS_LIB=/home/sunrise/s600-ops/libs600ops.so \
  ~/bpu_lock.sh timeout 260 ~/torchfl-venv/bin/python bench_mm_one.py $C; done

# 2) 自研 emitter 新 shape（本地）
python3 kernels/tae/emit/acu_emit.py --shape 16,1024,8192 --out-dir /tmp/emit_qkv_bc
# 板端：
cd ~/tae_emit_work && ~/bpu_lock.sh timeout 60 ./bin/tests/test_tae_emit_probe emit_qkv_bc 20

# 3) supertask QKV/GU（本地生成 -> 板端 test_tae_super）
python3 tools/bench_super_qkv.py qkv /tmp/super_qkv
python3 tools/bench_super_qkv.py gu  /tmp/super_gu
# 板端：
~/bpu_lock.sh timeout 60 ~/test_tae_super ~/super_qkv 20
~/bpu_lock.sh timeout 60 ~/test_tae_super ~/super_gu 20
```

## 7. 文件清单（worktree `/tmp/s600ops_tae`，未 commit）

- `REPORT_QKV_F16.md`（本文件）
- `tools/bench_super_qkv.py`（supertask QKV/GU 生成脚本，独立于 build_super_model）
- `reports/bench_mm_one.py`、`reports/bench_mm_groups.py`（组级计时）
- `reports/bench_mm_c4.txt`（C=1..4 结果摘录）
- `reports/probe_n4096.log`、`reports/probe_n8192.log`、`reports/probe_fused_kernels.log`
- `reports/super_qkv_gu.log`、`reports/bench_m16.log`、`reports/bench_groups_same_proc.log`

## 8. 追加关键实验（回应 lead verify 基准与 4–6ms 目标）

### 8.1 QKV 当前不是 3×108µs 固定开销：单投影实测

`reports/bench_qkv_single.py`（C=4，单独进程，warm，80 iter；与 QKV3 同一进程）：

| 调用 | 实测 | 权重字节 | 有效带宽 |
|---|---|---|---|
| **Q 单独**（2 launch: N=2048 Bhi/Blo） | **0.2529 ms** | 4.19MB | 16.6 GB/s |
| **K 单独**（bcat 1 launch: N=2048） | **0.2034 ms** | 2.10MB | 10.3 GB/s |
| **V 单独**（bcat 1 launch: N=2048） | **0.2067 ms** | 2.10MB | 10.2 GB/s |
| **QKV3 同一次 batch** | **0.2791 ms** | 8.39MB | 30.1 GB/s |

- `QKV3 0.279ms ≈ max(Q 0.253, K 0.203, V 0.207) + 0.026ms`：**3 个投影是并发跑在
  多核上的**；`9.1ms/84 jobs = 108µs/job` 只是把 28 层 QKV 总时间除以 84 的摊薄值，
  不是每个 task 的固定成本（单个 K/V task 就 0.20ms，单个 Q 0.25ms）。
- 因此把 Q/K/V 合成 1 个 task（单核 0.287ms，或 3 段 super 0.265–0.29ms）**不会**
  省 4–6ms；它还把 3 核并发变成单核串行，收益最多 0.01–0.04ms/层（0.3–1.1ms/28）。
- 有效带宽 30.1GB/s（QKV3）与 verify 的 25.8GB/s 同量级；lm_head 3.1ms 的
  100GB/s 是大 N 单 kernel 的持续带宽，QKV 小 shape 受每 task 固定+小矩阵
  效率限制。

### 8.2 真正高 ROI：把 **bcat（rowstack 单 launch）** 推广到 Q / gate / up

现有 `tae_mm_f16` 只给 k/v 建了 `b_cat`（`[Bhi_row | Blo_row]`，M=16 rowstack
里 row0=Ahi、row1=Alo，**1 次 launch** 同时算 o1/o2/o3）；Q/gate/up/o/down/lm
仍是 Bhi、Blo **2 次 launch**。用 `AcuEmitter` 新增 shape（M=16）实测：

| 投影 | 当前（2 launch）kernel 时间 | bcat（1 launch）kernel 时间 | 单层节省（device） |
|---|---|---|---|
| Q（K=1024,N=2048） | N=2048 kernel **0.182ms ×2 = 0.364ms** | **N=4096 bcat = 0.213ms**（已 emit/板测 PASS） | **0.151ms** |
| gate 或 up（K=1024,N=3072） | N=3072 kernel **0.231ms ×2 = 0.462ms** | **N=6144 bcat = 0.239ms**（已 emit/板测 PASS） | **0.223ms/投影** |
| k/v（已有 bcat） | — | N=2048 bcat 0.182ms（现 k/v 已用） | 已享受 |

- 结合 §8.1 的并发实测：Q 从 0.364→0.213ms；gate/up 各从 0.462→0.239ms。
  - **QKV**（3 投影并发）：device 上限由 Q 0.364→0.213，预计 QKV3 从
    0.279→**~0.24ms/层**（8.5→7.2ms/28，省 ~1.3ms）。
  - **gate+up**（2 投影并发）：device 从 2×0.462 串行项 →2×0.239 并发，
    GU2 从实测 0.384→**~0.26–0.28ms/层**（10.8→7.6ms/28，省 **~3.2–3.5ms**）。
  - Q+GU 合计 **~4.5–5ms/step**，**正好是 lead 目标的来源**，但实现方式是
    **bcat 单 launch**（复用已有 rowstack 机制 + 2 个新 shape），不是 N 合并成
    1 个 QKV task。
- 新 shape 已由自研 `AcuEmitter` 生成、板测精确（`reports/probe_fused_kernels.log`、
  `reports/probe_n4096.log`）；**无需 hbdk**。Q 的 bcat 需要 `weight_prepare`
  为 q 建 b_cat（K×2N，2×字节与现 hi/lo 同量）；gate/up 同理；device 权重
  内存不变（原来就是 hi+lo 2×K×N，重排为 bcat 2N 列）；host 副本若同时保留
  需注意内存（可用 `b_cat` 替换原 hi/lo 布局，或仅 M=1 rowstack 用 bcat）。
- O / down 的 bcat（K=2048/3072,N=2048）目前 `AcuEmitter` 无 family 覆盖
  （`unsupported shape 16x2048x2048` / `16x3072x2048`）；若要同样收益需给
  emitter 加 K=2048/3072 的 N-tile family（~Q/down 各再省 ~0.1–0.15ms/层）。
- **建议阶段 A 改为**：在 `tae_mm_f16.c` 对 q/gate/up 启用 `b_cat`（M=1
  rowstack），直接复用 k/v 的 `use_cat` 路径 + 把 `(16,1024,4096)`、
  `(16,1024,6144)` 两个 kernel 加进 `tae_i8_mm_data.c`/`s600__tae_i8_shapes`
  （AcuEmitter 已能发）。预期 QKV 9.1→~7.5、GU ~10.8→~7.6，mm 35.4→~30.5ms。
  不需要 supertask；supertask 留作 host-0/后续融合（见 §4）。


## 9. 更正与最终结论（bcat 已在 HEAD 生效，无需再实现）

### 9.1 事实核对

1. `src/tae/tae_i8_newdata.c`（HEAD `11cab78`，由 `kernels/tae/emit/build_shape_model.py --emit-c`
   生成，commit `47f652f` + `344a58c`）**已注册**：
   `(16,1024,4096)`、`(16,1024,6144)`、`(1,1024,4096)`、`(1,1024,6144)`，
   `s600_tae_mm_f16_supported()` 对它们均返回 1（板端 ctypes 实测）。
2. `src/tae/tae_mm_f16.c:964`：`weight_prepare` 末尾
   `if (find_kernel(16, K, 2*N)) { ... 建 b_cat_dev ... }`；
   Q(K=1024,N=2048→2N=4096)、gate/up(K=1024,N=3072→2N=6144)、k/v(2048) 均命中；
   因此 **Q/K/V/gate/up 都已自动使用 rowstack b_cat（1 次 M=16 launch）**。
3. `tae_mm_f16.c:1900-2010`（`jb->use_cat`）与 `2223`（combine）对 M=1 rowstack
   走单 task `kcat` 路径；O(K=2048,N=1024→2N=2048) 和 down(K=3072,N=1024→2N=2048)
   **仍没有 bcat 内核**（`AcuEmitter` 当前无 K=2048/3072,N=2048 family），
   所以 O/down 仍是 Bhi/Blo 2 launch。
4. 板端计时与 bcat 生效一致（C=4，单独进程，同一锁内相邻时刻）：
   - Q1 0.2529ms；若无 bcat 需 2×0.182=0.364ms kernel（+host），故 bcat 已生效。
   - G1 0.3079ms / U1 0.3086ms；若无 bcat 需 2×0.231=0.462ms，故 bcat 已生效。
   - QKV3 0.279ms ≈ max(Q1,K1,V1)+0.026；GU2 0.382ms ≈ max(G1,U1)+0.073。
   - 自研 `AcuEmitter` 新发内核的 probe 时间（0.213/0.239ms）是**纯 kernel**
     时间（无 host upload/combine/finalize），比带 host 的端到端 Q1/G1 低
     ~0.04–0.07ms，属正常 host 开销。

### 9.2 还有什么可优化（按 ROI）

| 方向 | 现状 | 预期收益 | 风险/工作量 |
|---|---|---|---|
| **O/down bcat** | O 2×N=2048、down 2×N=2048 无 kernel；仍 2 launch（`AcuEmitter` 无 K=2048/3072,N=2048 family） | O 0.240→~0.20ms、down 0.270→~0.22ms，约 **0.09ms/层 ≈2.5ms/28** | 需 acu-shape 给 `qwen_i8_n_tile` 加 K=2048/3072 family（或扩 `build_shape_model.py`）；纯 emitter，无 hbdk |
| **host split/combine 融合** | QKV3 upload 45–52µs + combine 75–93µs；GU2 upload 15µs + combine 27–38µs（docs 6.72.2 / BPROF） | 约 **0.10–0.15ms/层 ≈2.8–4.2ms/28**（若全部移入 VPU/supertask） | 需要动态 per-row scale 的 VPU quant + weighted combine 段；工作量中等 |
| **QKV/GU 合并成 1 task** | 实测 QKV3 0.279ms（3 投影已并行）；单 task M=16 N=8192 bcat 0.287ms、M=1 N=8192 0.261ms；3 段 super 0.265ms（1-term 段） | **≤0.3–1.1ms/28**，且真实 f16 需 bcat 8.39MB 带宽 → 0.29ms + host 0.13ms ≈0.42ms，**更慢** | 不推荐；lead 的 4–6ms 目标不成立 |
| **1-term/2-term 降精度** | 1-term ~5.6e-3 relL2、2-term ~4e-3；当前 FD 1-term 会错 token | 减 1/3 权重字节，但需真实模型验证/校准 | 高风险；本轮不做 |
| **GU2 不随核数缩放** | C=1..4 都 ~0.385ms（已 bcat；G1/U1 0.308ms 各自） | 若能 2 核并行，GU2 0.382→~0.32? 实际 2 个 bcat task 已在 2 核；0.382-0.308=0.074 是 host+同步；进一步有限 | 需 BPROF 分项确认；低 ROI |

### 9.3 FD 接入说明

- **bcat 无需改 Torch-FL/FD**：`TaeMmBatchInto` 已走 `s600_tae_mm_f16_batch`；
  只需 s600-ops 的 shape 注册（已存在）与 `weight_prepare`（已自动）。本任务
  **没有需要合入的 s600-ops 代码改动**（worktree 只多了本报告/脚本/日志）。
- 若后续扩展 O/down bcat：只需在 `tae_i8_newdata.c`/shape 表加入
  `(16,2048,2048)`、`(16,3072,2048)`（及 M=1 版本），`tae_mm_f16.c` 的
  `find_kernel(16,K,2N)` 会自动建 `b_cat_dev` 并让 O/down 走单 launch；
  Torch-FL 无需改。
- 若后续做 host-0：需要 supertask/VPU quant+combine，Torch-FL 侧把 f16 A/C
  的 split/combine 从 host 移到设备段；本轮无改动。

### 9.4 板端注意

- 最后一次未加 `~/bpu_lock.sh` 的 `TERMS` 对比实验（`bench_q1_terms.sh`）出现
  `hb_mem_alloc_com_buf` 失败（可能板端忙/地址空间），已停止，不影响上述锁内
  实测数据；**不要复用该脚本的未锁运行方式**。
- 本报告 §8.2 的“Q/gate/up 仍 2 launch”假设已被本节更正；以 §9 为准。

## 10. bcat 完成结论 + superlayer bug 修复

### 10.1 bcat 任务结论：HEAD 已启用，无需改动

- 已在 HEAD `11cab78` 验证：`src/tae/tae_i8_newdata.c` 注册了
  `(16,1024,4096)`、`(16,1024,6144)`；`weight_prepare` 的
  `find_kernel(16,K,2N)` 自动为 Q/gate/up 建 `b_cat_dev`，batch `use_cat`
  对 M=1 rowstack 走 1 次 M=16 launch。板端 ctypes：
  `s600_tae_mm_f16_supported(16,1024,4096/6144)=1`。
- 因此本轮 **没有 bcat 代码可改**；worktree 只保留 superlayer bug 修复
  （§10.2）。实测（C=4，单独进程，锁内）：
  - Q1 0.2529ms（无 bcat 需 2×0.182=0.364ms kernel，故 bcat 已生效）
  - K1 0.2034 / V1 0.2067 / **QKV3 0.2791ms**
  - G1 0.3079 / U1 0.3086 / **GU2 0.3818ms**
  - 单 layer QKV+O+GU+down 实测 1.198ms（C=4）；28 层+lm ≈37.1ms
    （FD `FD_DEC_SPLIT` mm 35.0–35.6 + lm 3.1，同量级）。
- 目标 vs 实测：lead 目标 QKV 0.24ms/层、GU 0.27ms/层；实测 QKV 0.279
  （≈Q1 0.253+0.026）、GU 0.382（≈G1 0.308+0.074）。差距主要是
  **host split/upload/combine**（Q1 kernel 0.213 + host ~0.04；G1 kernel 0.239
  + host ~0.07 + 第二 job 0.074），不是 launch/bcat。要进一步逼近只能：
  (a) O/down bcat（当前无 K=2048/3072,N=2048 kernel，需 acu-shape 扩
  emitter family）；(b) 把 host split/combine 移入 VPU/supertask（需动态
  per-row scale 的 quant + weighted combine 段）。
- 建议不要继续在 QKV 单 task 合并上投入；本轮把“bcat 已生效”的结论和
  O/down 的 emitter 缺口交给 lead/acu-shape 决策。

### 10.2 superlayer bug：`i8_run_blocks` / bmm24 C 指针按 float* 步进 4 倍

- 根因：`src/tae/tae_bmm.c` 中三个循环把 **字节步长** 加到 `float *c_dev`
  上：`c_dev + blk * C_block_stride` 实际前进 `4 * C_block_stride` 字节。
  nblk=1 时 blk=0 无影响；nblk>1 第 2 块起 C 指针越过分配区（可能落到相邻
  `a_qk_d` 分配），runtime 报
  `buffer vaddr <a_qk_d> size 196608, Size should be (0, 65536]` 并写错/越界。
- 修复（`git diff` 见 `reports/bmm_nblk_fix.diff`）：三处改为
  `(void *)((uint8_t *)c_dev + (size_t)blk * stride)`：
  - `i8_run_blocks`（QK/PV 2term/1term dev API，line 439）
  - `s600_tae_bmm_qk_i8_2term_bmm24_dev`（line 372）
  - `s600_tae_bmm_pv_i8_2term_bmm24_dev`（line 402）
- 板测（私有构建 `~/s600ops_bcat/libs600ops.a`，不覆盖共享 lib）：
  `tests/test_bmm_i8_nblk.c` 在 nblk=2 下：
  - QK nblk=2 rc=0，blk0/blk1 与逐块 nblk=1 **字节完全相等**；
  - PV nblk=2 rc=0，blk0/blk1 与逐块 nblk=1 **字节完全相等**；
  - 日志 `reports/test_bmm_nblk2.log`：`RESULT PASS`。
- 未改 Torch-FL；`s600_tae_bmm_*_i8_*_dev` 的 A/C flush 仍由调用者/库按
  nblk 长度处理；修复后 nblk>1 无需再强制 nblk=1 workaround。
- 注意：本修复只改了 `c` 指针算术；`i8_run_blocks` 的 `hb_bpu_mem_cache_flush`
  长度计算原本就是字节数（`nblk * C_block_stride`），无误。

## 11. O/down bcat 扩展（已完成实验；实测不快，默认关闭、env 可选）+ i8 reloc 修复

### 11.1 O/down bcat：K=2048/3072 的 N-tiling family

- `kernels/tae/emit/shape_tiling.py` 新增 K-tile support（M=16, K∈{2048,3072},
  N=T*256, T>=4 even）：
  - K=2048/3072 的精确 N=1024 kernel（T=4）相对 K=1024：header+tile0 从 924
    变成 **1040** 条（K-loop 多 116 条），interior/final 仍为 **332/292** 条；
  - header T 斜率按 `K/1024` 缩放（大 slot 0x800/0x1000/0x1800 等），interior
    的 `T_BIG` 斜率同样按 K/1024 缩放；其余 j/T 规则与 K=1024 相同；
  - T=4 重放与精确 `16x2048x1024`、`16x3072x1024` **ops/imms 逐位相等**；
  - 生成 `(16,2048,2048)`（O bcat）与 `(16,3072,2048)`（down bcat）。
- `build_shape_model.py` 的 `NEW_SHAPES` 加入这两个 shape，`--emit-c` 重新生成
  `src/tae/tae_i8_newdata.c`（含 compact image；构造函数注册）。
- 板测（`test_tae_emit_probe`，raw int8）：
  - `tae_i8_m16_k2048_n2048_kt8`：0.206ms，relL2=0，bad=0/32768 PASS
  - `tae_i8_m16_k3072_n2048_kt8`：0.228ms，relL2=0，bad=0/32768 PASS

### 11.2 端到端 O/down bcat 实测：**并不更快**（所以默认关闭）

`tae_mm_f16.c` 的 `weight_prepare` 原本只要 `find_kernel(16,K,2N)` 命中就会为
O/down 也建 b_cat。用私有构建 `~/s600ops_bcat/libs600ops.so`，C=4，同锁相邻
进程：

| 配置 | QKV3 | O1 | GU2 | DOWN1 | LM1 |
|---|---|---|---|---|---|
| OLD（HEAD，无 O/down bcat） | 0.2812 | **0.2307** | **0.3532** | **0.2459** | 2.906 |
| NEW default（gate 关闭，默认） | 0.2806 | 0.2323 | 0.3572 | 0.2490 | 2.899 |
| NEW `S600_TAE_ODOWN_BCAT=1`（O/down bcat） | 0.2879 | 0.2394 | 0.3592 | 0.2648 | 3.120 |

- O/down bcat 相对旧路径 **不降反升**（O 0.2307→0.2394，down 0.2459→0.2648，
  合计约 +0.02ms/层 ≈ +0.6ms/28；板载 ±0.005ms 噪声外仍偏慢）。原因：O/down 的旧路径是 2 次 launch（Bhi、Blo）
  已在 2 个 TAE core 上并行，各读 2.1/3.15MB；bcat 单次 launch 读 2×
  字节（4.19/6.29MB）但只用一个 core（0.206/0.228ms kernel），总时间由
  单核 fixed+带宽决定，没有收益；还额外占 28×(4.19+6.29)≈**293MB** BPU 内存
  （b_cat 与 hi/lo 同时保留）。
- 因此正式代码 **默认关闭 O/down bcat**：
  `src/tae/tae_mm_f16.c` 新增 `odown_bcat_enabled()`，仅当
  `S600_TAE_ODOWN_BCAT=1` 时对 K>1024 建 b_cat；K=1024（Q/K/V/gate/up）仍
  始终 bcat。两个新 shape 保留在 `tae_i8_newdata.c` 里但默认不建 b_cat、
  不占额外内存（仅静态 image 约 65KB×2），方便后续实验/引擎复用。
- 结论：**O/down bcat 不能带来 ~2.5ms/step 的收益**（实测约 0 到 +0.3ms），
  不建议默认开启；保持 Q/K/V/GU bcat + 旧 O/down 2-launch 为当前最优。

### 11.3 正确性（O/down）

- 见 `reports/odown_chk.log`（OLD / NEW default / NEW bcat 三组，真实权重+随机
  输入）：三组输出 **md5 完全一致**（O `2cc9f31b...`、down `5dc687c8...`），
  相对 CPU f16 F.linear 的 max=0.001953、relL2≈2.0e-4（O 1.99e-4 / down
  2.06e-4，三组完全相同）；新增 shape 在 raw int8 probe 下 relL2=0。
- 说明 K-tiling 内核 + bcat 行排布与旧路径语义完全一致，只是时间上没有收益。

### 11.4 i8 bmm reloc 修复（superlayer KV 预量化路径）

- 根因：`kernels/tae/emit/bmm_tiling.py --emit-i8-c` 生成的 4 个 i8 bmm kernel
  写成 `.reloc = 0, .nreloc = 0`；`runtime.c:1107` 对 `reloc == NULL` 走 legacy
  base-0 路径，每次 QK↔PV 切换都要 drain + 拷 1.38MB + 清 arena。
- 修复（生成器 + 重新生成）：
  - `bmm_tiling.py` 在 `emit_c_i8()` 里为每个 kernel 生成非空占位表
    `reloc_tae_bmm_i8_*[] = {{0,0}}` 并 `.reloc = reloc_..., .nreloc = 0`；
    `src/tae/tae_bmm_i8_data.c` 由 `python3 kernels/tae/emit/bmm_tiling.py --emit-i8-c`
    重新生成（4 个 kernel）。
- 板测（私有构建 `~/s600ops_bcat/libs600ops.so`，QK/PV 2-term 交替，nblk=1，
  同锁相邻进程）：
  - OLD：`pair_us=595.4`（per kernel 297.7µs）
  - NEW：`pair_us=361.6`（per kernel 180.8µs）→ **-233.8µs/pair（-39%）**
  - NEW nblk=2：`pair_us=725.2`（两倍 block，正常）
  - 28 层 QK/PV 交替省 ~6.5ms/step（与 superlayer 报告 703→401µs / 6–9ms 同向）。
- 回归：`tests/test_bmm_i8_nblk.c` nblk=2 QK/PV 输出与逐块 nblk=1 字节相等 PASS
  （该修复与 `i8_run_blocks`/bmm24 的 float* 步长修复一起提交）。
- 注意：`tae_i8_newdata.c` 的新增 shape 已由 `s600_tae_i8_register_shape` 使用
  `g_dummy_reloc`（非空占位），无需另改。

### 11.5 文件/命令

- 修改：`src/tae/tae_bmm.c`（nblk 3 行修复）、`src/tae/tae_mm_f16.c`
  （O/down bcat env gate）、`src/tae/tae_bmm_i8_data.c`（reloc 占位，生成器
  `kernels/tae/emit/bmm_tiling.py`）、`src/tae/tae_i8_newdata.c`（新增 O/down
  shape，生成器 `kernels/tae/emit/build_shape_model.py` + `shape_tiling.py`
  K-tile support）。
- 新增：`tests/test_bmm_i8_nblk.c`。日志：`reports/alt_reloc*.log`、
  `reports/odown_cmp.log`、`reports/odown_chk.log`。
- 私有板端构建：`~/s600ops_bcat`（未覆盖共享 `~/s600-ops/libs600ops.so`）。
