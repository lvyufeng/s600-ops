# FUSION_PASS — torch.compile 式模式化融合 pass 原型（decode layer → hybrid super-task）

作者：isa（并行任务 `fusion-pass`，隔离 worktree `/tmp/s600ops_fusion`，基于主树
`11cab78`，**未 commit**）｜时间盒 60–90 min

新增文件（只在 worktree 里）：

| 文件 | 说明 |
|---|---|
| `kernels/tae/emit/fusion_pass.py` | 原型全部代码：IR、pattern 匹配、lowering、planner（buffer/GPR/rodata/预算拆任务）、super_emit 发射、5 种 mode |
| `kernels/tae/emit/fusion_examples/results.txt` | 下面所有结果的原始日志（可复现） |
| `kernels/tae/emit/FUSION_PASS.md` | 本文件 |

没有改 `super_emit.py` / `build_super_model.py` / `kernels/own/*` / `src/*` /
`tests/*`；`super_emit.SuperEmitter` 仅作为后端（codegen）被调用。

---

## 0. 结论（TL;DR）

1. **回归通过（强证据）**：`--mode task2` 从 decode layer IR 自动匹配/规划/发射
   的 super-task 与手工硬编码的 `build_super_model.py --case task2`
   **逐字节一致**（`image.bin`/`blob.bin`/`meta.txt`/`bufnames.json` md5 全同，
   19 段、22 buffer、4 rodata、27 GPR、image 352,256 B、blob 5,112 B）。
   参考 image/blob 就是板测过的 Task2（0.541 ms/task、1000/1000 确定、FD cmp
   PASS，见 REPORT_SUPER / REPORT_REAL_LAYER_V2 §10.6）。⇒ pass 不是玩具。
2. **覆盖 6 类 pattern**：
   - `P_QUANT_AMAX`：动态 per-row int8 量化拆成 amax + fixed 两段（确定性，cf.
     `fa4c973`）；
   - `P_MATMUL_GROUP`：共享同一激活的 linear（Q/K/V、gate/up）→ 只量化一次，
     多个 TAE mm 段背靠背；
   - `P_LINEAR_CAST`：linear 后的 `cast f32->f16` 把 `a_scale` 乘法**折进 cast
     模板**（`build_cast_template(scale_off)`），每个 linear 省 1 个 VPU 段：
     `--naive`（不折）23 段/image 380,928 B → 融合后 19 段/image 352,256 B；
   - `P_ADD_RMSNORM`：residual add + rmsnorm → 2 个 VPU 段（add 模板 + row2 f32
     rmsnorm 模板；若注册了 fused add+rmsnorm 模板可降到 1 段）；
   - `P_SILU_MUL`：f16 silu(g)*u → 1 个 packed VPU 段；
   - `P_QKNORM_ROPE`：qk_norm_rope（own_qknorm_cs 模板，q=16 rows/bin1024、
     k=8 rows/bin512）可进 super-task；
   - `P_ATTN_BLOCK`：kv_write + attn_qk + attn_softmax + attn_pv 识别为
     attention 区域；当前 super_emit 后端**没有 f16 TAE attention 段**，所以
     输出 mixed plan：该区域保留为外部 task（fused f16 attention task + kv
     copy job），并列出 3 条具体缺口（见 §4）。
3. **融合收益（估算，模型 `0.17 ms/task + 0.02 ms/segment`，对 Task2 预测
   0.55 ms vs 实测 0.541 ms）**：
   - 非 attention 部分（Task2 等价）：19 个 eager 算子/task → **1 个
     super-task**；按段拆 task 的"前"5.85 ms/层 → 1 super-task 0.55 ms/层
     （**~10×**；实测 0.541 ms）。
   - 整层（含 attention 混合计划）：**31 个逻辑 task → 4 个**（2 个
     super-task + 1 个 fused attention task + 1 个 kv copy job）；
     估 **5.85 → 1.17 ms/层**（28 层 **163.8 → 32.9 ms/step**）。
   - `--naive` 对比：cast+scale 折叠省 4 个 VPU 段/层、image −28.7 KB、估算
     −(4×0.02)=−0.08 ms/层（若按 REPORT_SUPER 的每 VPU 段 0.04–0.06 ms 实测
     边际，约 −0.16~−0.24 ms/层 ⇒ 28 层 −4.5~−6.7 ms）。
4. **预算拆分**（`--mode split`）：buffer 预算 32→14→12→10→8→6 时自动拆成
   1/3/3/4/5/6 个 super-task，估算 0.55/0.89/0.89/1.06/1.23/1.40 ms/层；每个
   拆出的 task 都能发射（`acu_disasm --check-image` 通过）。
5. 还差：f16 attention 段化（决定能否"一层 1 task"）、qknorm_cs 段与 taskA 的
   板测（本轮只做离线发射+disasm 校验）、FD 侧按 `bufnames.json` 绑定 taskA。

---

## 1. 怎么跑

```bash
cd /tmp/s600ops_fusion
# 参考模型（手工 Task2，--data 空目录即可）
python3 kernels/tae/emit/build_super_model.py --case task2 --data /tmp/emptyd --out /tmp/fusion_ref
# 1) 回归：pass 重建 Task2 并逐字节对比
python3 kernels/tae/emit/fusion_pass.py --mode task2 --out /tmp/fusion_out --ref /tmp/fusion_ref
# 2) 不折 scale 的对比（23 段）
python3 kernels/tae/emit/fusion_pass.py --mode task2 --naive --out /tmp/fusion_naive
# 3) 单 pattern 发射
python3 kernels/tae/emit/fusion_pass.py --mode qkv     --out /tmp/fusion_qkv
python3 kernels/tae/emit/fusion_pass.py --mode addnorm --out /tmp/fusion_addnorm
# 4) 整层混合计划（发射 task A / task C 两个 super-task + attention 外部计划）
python3 kernels/tae/emit/fusion_pass.py --mode decode  --out /tmp/fusion_dec
# 5) 预算拆分曲线（并发射 --max-buffers 12 的 3 个 task）
python3 kernels/tae/emit/fusion_pass.py --mode split   --out /tmp/fusion_split
# 镜像静态校验
for d in /tmp/fusion_out /tmp/fusion_dec/taskA /tmp/fusion_dec/taskC /tmp/fusion_qkv /tmp/fusion_split/task0; do
  python3 tools/acu_disasm.py --check-image "$d" | tail -1; done
```

全部输出见 `kernels/tae/emit/fusion_examples/results.txt`。

---

## 2. IR 设计（最小、够用）

`fusion_pass.py` 里的 `Graph` / `Op` / `Tensor`：

* `Tensor(name, shape, dtype, role)`，role ∈ `ext | state | weight | ro | act`；
  外部张量的声明顺序就是 FD 侧 buffer 契约顺序（`TASK2_EXT`：`attn, x, h,
  post_ln_w, next_in_ln_w, Wo, Wg, Wu, Wd, ro_o, ro_g, ro_u, ro_d`）。
* `Op(op, name, inputs, outputs, attrs)`：逻辑 eager 算子，不含后端细节。
  支持：`linear(x, W, ro)`（f16 激活 + per-channel int8 权重 → f32）、
  `cast(f32→f16)`、`add`、`rmsnorm`、`silu_mul`、`qk_norm_rope`、`kv_write`、
  `attn_qk`、`attn_softmax`、`attn_pv`。buffer 复用用 op 级标注 `alias=`
  （Task2 的 `O_f32`/`O16` 被 down/cast_d 复用即源于此）。
* `decode_layer_ir(with_attention=True/False)` 构造 Qwen3-0.6B（d=1024,
  ffn=3072, 16 head / 8 kv, D=128）单 token decode 层 25 个逻辑 op；不带
  attention 时与 Task2 的逻辑链完全相同（13 op）。

FD eager 算子 ↔ IR ↔ 后端段对照：

| FD eager（`s600_full_device.cc` / `decode_plan.json`） | IR op | pattern | 后端段 |
|---|---|---|---|
| `TaeMmBatchInto{q,k,v}` / `o_proj` / `gate,up` / `down` | `linear` | `P_MATMUL_GROUP` + `P_QUANT_AMAX` | amax + fixed + TAE int8 mm（+ 折叠 scale 的 cast） |
| `QkNormRopeExt(q/k)` | `qk_norm_rope` | `P_QKNORM_ROPE` | own_qknorm_cs VPU 段（q: bin1024, k: bin512） |
| KV write | `kv_write` | `P_ATTN_BLOCK` | 外部（copy job） |
| `s600_tae_bmm_f16_qk_tm_dev`, softmax, `pv_tm_dev` / `_s600_attn_f16_out` | `attn_qk`, `attn_softmax`, `attn_pv` | `P_ATTN_BLOCK` | 外部（fused f16 attention task） |
| residual add + `rmsnorm` | `add`, `rmsnorm` | `P_ADD_RMSNORM` | add VPU + rmsnorm VPU |
| `silu_mul` | `silu_mul` | `P_SILU_MUL` | packed silu VPU |
| f32→f16 cast / scale | `cast` | `P_LINEAR_CAST` | cast 模板（scale 折叠）或 `--naive` 额外 scale 段 |

`bench/full_device/decode_plan.json` 不在本仓库（在 FD 侧），所以本轮用
`decode_layer_ir()` 作为层描述；接口留在 `Graph` 级，接 FD 计划时只需按 op 名
映射成对应 IR op 即可（op 集合已与 FD eager 链一一对应）。

---

## 3. pass 流程（4 步）

```
match_regions(graph)      # pattern 匹配 -> Region 列表（有序）
   ↓
lower_regions(regions)    # 每个 Region -> 若干符号段（buffer 用张量名表示；
                          #  @Aq = 任务内共享的动态量化 scratch）
   ↓
plan_task(graph, segs)    # buffer 槽位：外部 0..n-1（契约顺序）、Aq 首次使用
                          # 分配、其它中间量按首次生产顺序各一槽（复用用 IR
                          # 的 alias 标注显式表达）；GPR：buffer i -> 4+i，
                          # rodata 块按 shape 字节数升序接在后面（GPR 3 保留），
                          # 总 GPR ≤ 30；超预算按 region 边界拆 task
   ↓
emit_specs + SuperEmitter.emit()   # -> image/blob/meta/spec/kernel.json
                                   #    + bufnames.json（FD 契约）
```

细节：
* rodata：VPU 段的 rodata 是 shape 自带块，按 `ro_key`（`("vpu",shape)` /
  `("pk",bucket)`）去重，同 shape 的段共用一块；TAE 的 per-channel ro 作为
  **输入 buffer**（`ro_buf`）绑定 GPR。
* 多 task：一个 task 的输入 = 它用到的外部张量（契约顺序）+ 先前 task 产出的
  边界张量（首次使用顺序）。
* 拆任务按 **region 边界**（同一 pattern 的段不拆开：quant 组的 scale 槽在任务
  内 `Aq` scratch 里，跨任务会失效）。

---

## 4. 结果

### 4.1 回归：`--mode task2` 与 `--case task2` 逐字节一致

```
IR ops: 13 -> regions: 6 -> segments: 19
regions: P_MATMUL_GROUP[o_proj] / P_ADD_RMSNORM[add_res1,post_ln] /
         P_MATMUL_GROUP[gate_proj,up_proj] / P_SILU_MUL[silu_mul] /
         P_MATMUL_GROUP[down_proj] / P_ADD_RMSNORM[add_res2,next_in_ln]
segments: 19  (amax,quant ×3 组 + 4 TAE mm + 4 cast + 2 add + 2 rmsnorm + 1 silu)
buffers : 22 (+4 ro blocks = 27 GPRs, limit 30)
image=352256 blob=5112 patches=135 relocs=45
  image.bin      3415587f620f IDENTICAL
  blob.bin       776a3ab67d28 IDENTICAL
  meta.txt       edda983dbab1 IDENTICAL
  bufnames.json  ccf2638c1993 IDENTICAL
REGRESSION: PASS (bit-identical image/blob/meta/bufnames)
```

（参考 `--case task2` 的 image 3415587f… / blob 776a3ab6…；板测 0.541 ms/task）

### 4.2 `--naive` 对比（cast+scale 折叠的收益）

| | segments | image | VPU rodata 段数 | 估算 ms/层 |
|---|---:|---:|---:|---:|
| 不折 scale（`--naive`） | 23（+4 个 scale 段） | 380,928 B | 4 | 0.63 |
| 折叠后（默认） | 19 | 352,256 B | 4 | 0.55 |

### 4.3 `--mode qkv`（P_MATMUL_GROUP）

x → Q/K/V 三个 linear（共享量化）+ 3 个折叠 scale 的 cast：
10 段（2 quant + 3 TAE + 3 cast + 2 qknorm）在整层计划里；单 QKV group
（`--mode qkv`：只含 3 linear + 3 cast）= 8 段、14 buffer、3 rodata、18 GPR、
image 143,360 B、blob 3,704 B，`acu_disasm --check-image` 通过。
eager（f16 路径）这里是 3 个 mm task（+ 各自 cast），融合后 1 个 task。

### 4.4 `--mode addnorm`（P_ADD_RMSNORM）

2 段（add + rmsnorm）、5 buffer、7 GPR、image 53,248 B、blob 1,992 B。

### 4.5 `--mode decode`（整层混合计划）

| task | 内容 | 段 | buffer | rodata | GPR | image | blob |
|---|---|---:|---:|---:|---:|---:|---:|
| **A** `super_fusion_attnpre` | quant x → Q/K/V mm → 3 cast → qknorm_rope q/k | 10 | 17 | 3 | 21 | 188,416 | 4,176 |
| **外部** | fused f16 attention task（QK+softmax+PV）+ kv_write copy job | — | — | — | — | — | — |
| **C** `super_task2` | = Task2（O..down..next_ln） | 19 | 22 | 4 | 27 | 352,256 | 5,112 |

外部 attention 区域识别的 3 条 f16 缺口：

1. `attn_qk`/`attn_pv`：f16 TAE GQA 内核（`src/tae/tae_bmm.c`）内部按 head 组
   `s600__tae_parallel_for` 拆多 task，不是 `AcuEmitter` 的 qwen_i8 mm 段
   （`super_emit.load_tae` 只吃 int8 mm）；需 `load_tae_f16_attention` 段或
   bmm48/bmm24/GEMV 模板（REPORT_SUPER §4 剩余项 1）。
2. `attn_softmax`：`own_softmax` 需要 8–32 KiB buffer（packed bucket）+ 每 pass
   参数切片，还不是 bin≤4 KiB 的可复用段；且现在每 head 一个 task。
3. `kv_write`：runtime copy-engine job（token-major cache = 2 个连续 2 KiB
   copy），不是 VPU/TAE 段（可在 token-major cache 下做成 bin512 VPU copy 段，
   out 指针随 pos 变，`S600_MAX_BINDINGS=640` 可覆盖 S≤512）。

任务数/收益（每 decode 层）：

| | 逻辑 task | 估算 ms/层 | 28 层 ms/step |
|---|---:|---:|---:|
| 同一份段计划逐段做 task（"前"） | 31 | 5.85 | 163.8 |
| fusion pass 输出（"后"） | **4**（A + C + attn task + copy job） | **1.17** | **32.9** |
| 参考：FD f16 eager（实测） | 312 逻辑 / 621 hw launch（28 层） | ~3.64 | ~101.8 |

模型：`0.17 ms/task + 0.02 ms/seg`；Task2 预测 0.55 vs 实测 0.541 ms；attention
task 按 0.17 ms 计，kv copy job 按半个 task 计。非 attention 部分单独看：
19 段 1 task = 0.55 ms（实测 0.541 ms），比逐段 task 的 3.6 ms 少 ~6.5×。

### 4.6 `--mode split`（预算拆分曲线，Task2 链）

| buffer 预算 | task 数 | 段 | 最大 buffer | 估算 ms/层 |
|---:|---:|---:|---:|---:|
| 32 | 1 | 19 | 22 | 0.550 |
| 14 | 3 | 19 | 11 | 0.890 |
| 12 | 3 | 19 | 11 | 0.890 |
| 10 | 4 | 19 | 10 | 1.060 |
| 8 | 5 | 19 | 10 | 1.230 |
| 6 | 6 | 19 | 10 | 1.400 |

（每个拆出的 task 都成功发射：budget 12 → 3 task，image 122,880/155,648/
139,264 B，`acu_disasm --check-image` 通过。）

---

## 5. 局限 / 还差什么

* **attention 未段化**：这是"一层 1 task"的唯一硬缺口（§4.5 的 3 条）。
  `P_ATTN_BLOCK` 目前只输出外部计划 + 缺口清单，不发射。
* **task A 未上板**：本轮只做了离线发射 + `acu_disasm --check-image`（image/
  blob 自洽）；未做数值/板测（需要 FD 侧按 `bufnames.json` 绑 8 个外部 buffer
  或写一个 taskA 的 C harness）。Task2（task C）因与板测参考逐字节相同，等价
  已验。
* **性能模型是粗估**：0.17 ms/task + 0.02 ms/seg 只由 Task2 一个点校准；
  TAE mm 段与 VPU 段的实际耗时不同（如 gate/up/down 的 mm 比 VPU 段重）。
  更准需要板测分段计时。
* **buffer 复用靠 IR 标注**：planner 不做自动 liveness 复用（否则与 Task2 的
  手工映射不一致，diff 见提交历史）；自动复用可作为 `--reattach` 选项后续加。
* **`bench/full_device/decode_plan.json` 不在此仓库**：IR 由
  `decode_layer_ir()` 构造（与 FD eager 链一一对应），未做 FD 计划文件的
  自动导入。
* 只支持 Qwen3-0.6B decode 单 token 的 shape（d=1024/ffn=3072/16h/8kv/D128）；
  其它 shape 需要给 rmsnorm/qknorm 等模板加对应变体（模板注册表已按 shape
  查表，报错信息明确）。
* `P_ADD_RMSNORM` 仍是 2 段（add + rmsnorm）：如果注册一个融合的
  add+rmsnorm 单模板，pass 只需在 `lower_regions` 换模板即可降到 1 段（这是
  剩余最直接的融合点：29 段里还有 2×2=4 段可合并成 2 段）。

---

## 6. 给 lead 的建议下一步

1. **f16 attention 段**（收益最大）：给 super_emit 加 `load_tae_f16_attention`
   （把 f16 QK/PV 的 ACU text 做成段）或按 bmm24/bmm48 模板做 decode 小 GEMV
   段；`own_softmax` 改成多 head、packed bucket 的段；`kv_write` 用 token-major
   cache 的 VPU copy 段。这样整层可望变成 **1 个 super-task**（估算
   ~0.8–1.0 ms/层 → ~25 ms/step）。
2. **融合 add+rmsnorm / qknorm+rope 单模板**：把 29 段再压缩 4~6 段（每段省
   ~0.02–0.06 ms/层）。
3. **FD 接入 task A**：按 `bufnames.json` 绑 x/Wq/Wk/Wv/ro_qk/ro_v/qk_table +
   内部 buffer，读 qr/kr 输出；task A 首板测后可确定是否把 qknorm 移到 attn
   task。
4. 把本 pass 的 `match_regions`/`plan_task` 留给后续；`--mode task2` 可当作 CI
   回归（md5 比对）。

---

## 7. taskA 上板验证与收益实测（2026-12-26，`~/bpu_lock.sh` 串行）

新增文件：
* `tests/test_fusion_task.c` — 通用 super-task 板端 runner（读 `meta.txt` +
  `bufroles.txt`；按 buffer 名确定性填输入，`--ov NAME=FILE` 把前一段输出喂给
  后一段；每 buffer 落盘 `b_<idx>_<name>.bin`；`iters` 计时取 `s600_run_ext_ex`
  的 task 时间）
* `kernels/tae/emit/fusion_examples/gen_taska_models.py` — 用 fusion_pass 的
  Backend/planner 生成 taskA 与 9 个隔离模型（`qkv`/`qkv_mm`/`tae3`/`tae1_q`/
  `cast3`/`cast_qk`/`qknorm2`/`qknorm_q`/`qknorm_k`）
* `kernels/tae/emit/fusion_examples/check_taska.py` — 纯 python 比对
  （taskA vs 3 种拆分流 + CPU 参考：cast、qknorm+rope）
* `taska_timing.txt` / `taska_compare.txt` — 原始数据

### 7.1 正确性（`taska_compare.txt`，全部 PASS）

* taskA 输出 `q,k,v,qr,kr` 与 3 种拆分流**逐位一致**（exact 2048/2048 等）：
  - flow1: `qkv`（quant+3mm+3cast 8 segs）→ `qknorm2`（2 segs）
  - flow2: `qkv_mm`（quant+3mm 5 segs）→ `cast_qk`（3cast+2qknorm 5 segs）
  - flow3: `qkv_mm` → `cast3` → `qknorm2`
* 内部量 `q_f32/k_f32/Aq` 与独立 `qkv_mm` 逐位一致（quant+TAE mm 也一致）。
* cast 残差与 CPU 参考 **bit-exact**：`y = f16(q_f32 * a_scale)`，
  `a_scale=0.00786633 = amax/127`（从 Aq word 256 读出）；q/k/v 全 0 误差。
* qknorm+rope 与 CPU 参考（f32 rmsnorm eps=1e-6 → f16 → f16 rope rotate_half）
  **bit-exact**（qr/kr relL2=0）。
* 说明当前 worktree 的 `own_qknorm_cs` + cast 模板 + int8 QKV 链在板端数值
  完全符合预期，taskA 可直接用于 FD 接入。

### 7.2 耗时（iters=200；avg / min，单位 ms；板子有负载，min 更接近真实）

| 模型（段数） | 内容 | avg | min |
|---|---|---:|---:|
| **taskA** (10) | quant+3mm+3cast+2qknorm **1 task** | **0.343** | **0.281** |
| qkv (8) | quant+3mm+3cast | 0.241 | 0.235 |
| qkv_mm (5) | quant+3mm | 0.224 | 0.218 |
| tae3 (3) | 3×TAE mm（Aq 外部） | 0.203 | 0.195 |
| tae1_q (1) | 1×TAE mm(q) | 0.166 | 0.160 |
| cast3 (3) | 3×cast | 0.165 | 0.158 |
| cast_qk (5) | 3cast+2qknorm | 0.262 | 0.203 |
| qknorm2 (2) | qknorm q+k | 0.226 | 0.178 |
| qknorm_q (1) | qknorm q | 0.185 | 0.151 |
| qknorm_k (1) | qknorm k | 0.190 | 0.152 |

（`taskA` 在 iters=100 复测 avg 0.376/min 0.287、pass2 avg 0.352/min 0.278，
`qkv` avg 0.237-0.261。单 task 固定开销 ~0.16 ms 与 REPORT_SUPER 的
0.17-0.18 ms 一致；max 列是负载抖动，略。）

**拆解**（相对 ~0.16 ms 单 task 地板）：
* 3×TAE mm 在 task 内增量 ≈ +0.04 ms（tae3 0.203 − 地板 0.166；
  tae1_q 单 mm 仅 +0.005）；
* 3×cast（VPU）增量 ≈ +0.02 ms（qkv 0.241 − qkv_mm 0.224；cast3 单独 ~地板）；
* qknorm q+k 增量 ≈ +0.06 ms（qknorm2 avg 0.226 / min 0.178；cast_qk 0.262/0.203）；
* 整 taskA ≈ 0.16 地板 + 0.12~0.18 工作 ≈ 0.28~0.34 ms，与拆件相加一致。

### 7.3 结论：taskA 保留单 task（不要拆）

| 方案（每 decode 层） | 组成 | 估算/实测 ms |
|---|---|---:|
| **taskA 单 task（推荐）** | 1 task（10 段） | **0.28 ~ 0.34** |
| 拆 2 task：`qkv` + `qknorm2` | 0.241 + 0.226（avg）/ 0.235+0.178（min） | 0.41 ~ 0.47 |
| 拆 2 task：`qkv_mm` + `cast_qk` | 0.224 + 0.262 / 0.218+0.203 | 0.42 ~ 0.49 |
| 3×TAE 单独 task（无 fusion） | 3 × 0.166 | 0.50（仅 mm） |
| FD 现路径：QKV batch + qknorm 融合 | 0.279 + 0.244~0.250 | 0.52 ~ 0.53 |

* **taskA 单 task 比任何 2-task 拆法快 0.09~0.15 ms/层（22~30%）**：多一个
  task 就多付 ~0.16 ms 固定开销，而 taskA 内 3 段 TAE mm 串行只多 ~0.04 ms
  （≈ 0.013 ms/mm），远小于拆 task 的代价；**不需要**为了 3 mm 走多核 batch。
* 相比"FD QKV batch(0.279) + qknorm 融合(0.244-0.250) + 单独 cast"的 0.52+ ms，
  taskA 省 **≈ 0.19~0.25 ms/层 ⇒ 28 层 ≈ 5.3~7.0 ms/step**；且 taskA 是 int8
  激活量化 + per-channel int8 权重路线（与 Task2 一致的 int8 superlayer 数值
  口径；f16 路径若要保留 f16 QKV 则 QKV 段不能直接复用此 taskA，需要单独
  保留 f16 mm）。
* 与 Task2（0.541 ms，板测）合计：**非 attention 部分 0.28~0.34 + 0.541 ≈
  0.82~0.88 ms/层**；加 attention 外部 task（~0.2-0.3 ms）后整层约
  1.0~1.2 ms/层（28 层 ~28-34 ms/step），与 §4.5 的估算一致（原估 1.17）。

### 7.4 FD 接入要点（taskA）

1. **bufnames**：`taskA/bufnames.json` 给定 17 个 buffer：
   外部输入（usage=1）8 个：`x`(f16[1024])、`Wq`(i8[1024,2048])、
   `Wk`/`Wv`(i8[1024,1024])、`ro_q/ro_k/ro_v`(f32[N,4])、`qk_table`(f16[2048]，
   只用前 1024 B)；
   输出（usage=2）9 个：`Aq`(scratch)、`q_f32/k_f32/v_f32`、`q/k/v`(f16)、
   `qr/kr`(f16，给 attention/QK 与 kv_write 用)。
   FD 只需绑定 8 个输入 + 读取 `qr`/`kr`（若 kv_write 仍由 FD/copy 做，还需
   `k`(f16[1024])；`v` 直接可用于 kv_write）。
2. **qk_table 动态绑定**：1 KiB 块 `[cos(128 f16)|sin(128 f16)|wq(128 f16)|
   wk(128 f16)]`，q 与 k 共用同一块（qknorm_cs 布局），只需 **1 个 buffer**。
   内容：`wq`/`wk` 是该层的权重（静态，可预置在 per-layer 的 1 KiB 块里），
   `cos`/`sin` 只随 token 位置变（每 token 512 B/层）。建议：
   - 28 层各一个**固定地址**的 1 KiB 块（fp16 28 KiB），每 token 只更新 cos/sin
     512 B/层（host 写 device 或小 copy job；或后续加一个 512B 级 VPU 段在
     taskA 内拼块）；
   - 若用 ping-pong 双缓冲（每层 2 块），指针集固定为 2 组 → runtime 的
     binding 缓存（`S600_MAX_BINDINGS=640`）不会 churn；若每 token 都换指针也
     可（28 层 × 每 token 一组新指针 → 逐 token 新建 binding，会慢）；推荐
     **固定地址 + 原地更新 cos/sin**。
3. **权重/ro 绑定**：`Wq/Wk/Wv` 与 `ro_*` 按层切换（28 组指针）→ 28 个
   binding 集，远低于 640 上限；也可用 `s600_graph_set_node_arg` 的
   retarget（每层只改 6 个 weight/ro 指针）避免重建。
4. **与 tae bcat 的取舍**：不要拆成"QKV multi-core batch task" + "cast+qknorm
   task"；QKV 3 段放 taskA 里串行只多 ~0.04 ms，而拆 task 多 0.16 ms。
   bcat 只在整个 taskA 之外仍有多个独立 task 时才有价值。
5. **后续融合**：把 `kv_write` 做成 `k`/`v` → token-major cache 行的 VPU copy
   段（2 KB/份）塞进 taskA（或 attention 侧），可再省 1 个 copy job；taskA 的
   `q`/`k`/`v`/`qr`/`kr` 都已在任务内，无额外搬运。
