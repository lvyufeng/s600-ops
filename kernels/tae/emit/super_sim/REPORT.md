# REPORT — 真实 Qwen3-0.6B 权重 decode 精度可行性模拟（int8 superlayer）

作者：superlayer ｜ 状态：模拟完成（板端 torch CPU，1 线程）。

> **注意（lead 补充）**：`gen_real_layer.py`/`cmp_real_layer.py`/`tests/test_tae_real_layer.c` 目前用 shared-g（per-tensor 权重）方案，仅用于**单 task 内核机制探针**（验证 3 组 rodata/28 GPR/image 大小/板端执行/耗时）；按 §4 结论它**不能保证 token 精度**。真实精度路径必须：权重 per-channel int8（7 个投影各自 rodata；用 A buffer 复用把 buffer 从 23 压到 ≤20 腾出 GPR：20 buf + 7 ro + 1 vpu ro + special = 28/29 可用）、激活 per-row 动态 int8（own_quant 输出 a_scale）、并在后续 VPU 段做运行时 `a_scale` 乘法；若需更稳 token，可对激活用 2-term（A2，relL2 0.042）。

工作树文件：`kernels/tae/emit/super_sim/qwen_sim.py`（模拟脚本）、
`kernels/tae/emit/super_sim/gen_real_layer.py`（真实权重单层数据生成，供下一步）、
`tests/test_tae_real_layer.c` + `kernels/tae/emit/super_sim/cmp_real_layer.py`
（真实权重单层板测探针/比对，待用）。

> **说明（重要）**：工作树里为"下一步真实权重单层 kernel"准备的
> `gen_real_layer.py`、`build_super_model.py --case layer_real`、
> `tests/test_tae_real_layer.c` 采用的是 **按输出宽度 N 合并的 3 组 rodata
> + 每类共享 per-channel 权重 scale + 固定激活 scale（shared-g）** 方案；
> 它**仅用于内核机制探针**（验证真实 int8 权重/激活能按 ro 的 per-channel
> factor 正确算出来、GPR 28 个可行、以及耗时），**按 §4 的模拟结论它不能保
> token**（fixed 激活 scale 已证不可行）。真实精度路径必须是
> **per-channel 权重 + per-row 动态激活量化 + 运行时 a_scale 乘法**（放在后续
> VPU 段），见 §4 第 1–3 条与 §4 第 8 条 realize 方案。本轮未上板测 layer_real。

## 1. 目标与模型设置

- 模型：`~/models/Qwen3-0.6B`（28 层，hidden=1024，heads=16 / kv=8，head_dim=128，
  intermediate=3072，vocab=151936，tied lm_head，bf16 safetensors → 读入 float32）。
- Prompt：`"The capital of France is"`（ids `[785,6722,315,9625,374]`），
  greedy decode 12 / 24 steps；FP32 参考 token 序列：
  ` Paris. The capital of Italy is Rome. The capital of [...]`。
- 参考实现：与 HF `AutoModelForCausalLM.generate` 对齐（手工 FP32 前向与 HF
  logits relL2 ≈ 2.5e-6，top5 一致；Qwen3 RMSNorm 是 `w * x/rms`（w 非零中心），
  RoPE 为 rotate_half 配对 (i, i+64)，q/k_norm 在 rope 前）。
- 模拟路径（decode 一步一 token，KV cache；attention 内部 f32/QK^T f32/softmax
  f32/PV f32，qknorm/rope/rmsnorm/silu f32，残差 f32）：
  - 权重：per-output-channel int8 `w_q = round(w / (amax_row/127))`，或 per-tensor；
  - 激活：`f16`（不量化）/ per-row（每 token `s=max|x|/127`）/
    fixed per-tensor（按 (层, 投影) 用全轨迹 oracle amax 校准）；
  - 可选项：`W2=1` 权重 2-term（hi+lo int8，各含 scale；等价 TAE 2-pass），
    `A2=1` 激活 2-term，`LMQ=1` lm_head int8（per-row 激活 + per-row 权重），
    `ONLY=qkv,o,gateup,down` 逐投影消融，`DEBUG=1` per-layer hidden relL2。

## 2. 复现命令

```bash
# 脚本在板端 ~/superlayer_sim/（与工作区 kernels/tae/emit/super_sim/qwen_sim.py 相同）
# 板端注意：限 1 线程 + nice 19，避免抢占 FD 基准
SSH='sshpass -p sunrise ssh sunrise@192.168.100.167'
ssh ... 'cd ~/superlayer_sim && \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1 \
  nice -n 19 ~/torchfl-venv/bin/python qwen_sim.py'
# 环境变量选择方案，例如：
#   MODE=row PER_ROW_W=1 STEPS=24 DEBUG=1   -> 权重 per-row + 激活 per-row，24 步+分层误差
#   MODE=row PER_ROW_W=1 W2=1 A2=1          -> 权重/激活 2-term
#   MODE=row PER_ROW_W=1 LMQ=1              -> lm_head int8
#   MODE=row PER_ROW_W=1 ONLY=qkv           -> 只量化 qkv 投影（消融）
```

## 3. 模拟矩阵（prompt 同上，12 步）

| # | 权重 | 激活 | 2-term | token 命中 | tf argmax | logits relL2 mean/max | 备注 |
|---|---|---|---|---|---|---|---|
| 0 | f32 | f32 | - | 12/12 | 12/12 | 0 | FP32 参考（=HF） |
| 1 | **per-row int8** | f16 | - | **12/12** | 11/12 | **0.042 / 0.062** | 权重 int8 单独可用 |
| 2 | per-tensor int8 | f16 | - | **1/12** | 10/12 | 0.149 / 0.209 | **per-tensor 权重不够** |
| 3 | per-row int8 | **per-row int8** | - | **12/12** | **12/12** | **0.164 / 0.229** | 动态激活 scale 可用 |
| 4 | per-row int8 | fixed per-tensor（oracle 校准）| - | **0/12** | 8/12 | 0.891 / 1.344 | **fixed 激活 scale 不可行** |
| 5 | per-row int8 | per-row int8 | W2 | 1/12* | 11/12 | 0.140 / 0.181 | 权重 2-term 略降 relL2，但 token 2 是 near-tie* |
| 6 | per-row int8 | per-row int8 | A2 | 12/12 | 11/12 | 0.042 / 0.062 | 激活 2-term（见 §3.1）|
| 7 | per-row int8 | per-row int8 | A2+W2 | 12/12 | 12/12 | 0.0013 / 0.0026 | 双 2-term（见 §3.1）|
| 8 | per-row int8 | per-row int8 | LMQ=1 | **12/12** | 12/12 | 0.167 / 0.215 | lm_head int8（per-row）几乎无额外损失 |

\* 注：token 2（" Paris" 之后）FP32 的 top1 是 `.`(13)、top2 是 `,`(11)，两者
logits 非常接近；relL2 ≈ 0.14–0.16 的近似会在这种 near-tie 上翻转，因此
"12/12" 与 "1/12" 都不是稳定结论，**真正要看的指标是 logits relL2 与
teacher-forced argmax 命中**。第 3 行 relL2 0.164 对应 12/12 是运气好，
第 5 行 relL2 0.140 反而翻到 1/12 —— 说明单 token 的 token 命中对 near-tie
敏感，需要 logits relL2 压到明显 <0.1 才能稳定保 token 序列。

### 3.1 补充数字（24 步 / 2-term / lm_head / per-layer）

| 配置 | 步数 | token 命中 | tf argmax | logits relL2 mean/max |
|---|---|---|---|---|
| 权重 per-row + 激活 per-row int8 | 24 | **24/24** | **24/24** | **0.153 / 0.229** |
| 权重 per-row + 激活 per-row + **lm_head int8**（per-row）| 24 | **24/24** | **24/24** | 0.155 / 0.216 |
| 权重 per-row + 激活 per-row + **A2（激活 2-term）** | 12 | 12/12 | 11/12 | **0.042 / 0.062** |
| 权重 per-row + 激活 per-row + **W2 + A2**（双 2-term）| 12 | 12/12 | 12/12 | **0.0013 / 0.0026** |

24 步 FP32 参考文本：` Paris. The capital of Italy is Rome. The capital of Spain is
Madrid. The capital of China is Beijing. The`（模拟 24 步 token 完全一致）。

**per-layer hidden relL2**（`MODE=row PER_ROW_W=1 DEBUG=1`，相对 FP32，24 步平均）：
L0=0.047 → L1=0.063 → L2=0.082 → L3=0.096 → L4=0.095 → L5=0.096 → …峰值在
**L10–L13 ≈ 0.142–0.143** → 之后残差/rmsnorm 收缩 → 最后 L24=0.075、L25=0.069、
L26=0.066、L27=0.095。误差在中间层累积到 ~14%，再被后面层"归一化"回来；
最敏感层为 L10–L13。逐投影消融（`ONLY=qkv|o|gateup|down`）本轮未跑，
未定位单个投影的敏感度排序（脚本已支持，属后续工作）。

**关键观察**：
- 激活 2-term（A2，两次 int8 pass，TAE 2-term）把 logits relL2 从 0.164 拉回
  0.042（= 只量化权重的水平），是"保 token/降 relL2"最高性价比的选项；
- W2+A2 双 2-term 几乎无损（0.0013）；
- lm_head int8（per-row 激活 + per-row 权重）几乎不增加误差（0.155 vs 0.153），
  24 步 token 仍 24/24。

## 4. 结论与对 superlayer 设计的要求

1. **权重必须 per-output-channel int8 scale**（per-row）：
   - per-row 权重 + f16 激活 → logits relL2 0.042，token 12/12；
   - per-tensor 权重 → relL2 0.149，token 1/12。
   因此 TAE 的 rodata `q` 记录必须保留 per-channel 的 `s_w[c]`（qwen_i8 的
   `scales=` 参数正是这个），不能为省 GPR 而退化成全局/每投影单标量
   （除非做 2-term 补偿）。
2. **激活量化必须用 per-row（逐 token 动态）scale**：
   - per-row 激活（weights per-row）→ logits relL2 0.164，teacher-forced
     argmax 12/12；
   - fixed per-tensor 激活（即使按全轨迹 oracle 校准）→ relL2 0.89，token 0/12。
   不同 token / 层的激活幅度差异很大，fixed 激活 scale 会截断或损失有效位。
3. **运行时 `a_scale` 乘法需要落在后续 VPU 段**：
   TAE 的 rodata `q` 是静态 per-channel 因子，无法承载逐 token 变化的
   `s_a`。推荐链路：`own_quant`（per-row，已经输出 `a_scale` 槽）→ TAE int8 mm
   （TAE ro 只放 `s_w[c]`）→ **下一级 VPU op（rmsnorm/silu/qknorm/route）或专门
   的 scale 段读取 `a_scale` 并乘到 f32 输出上**，再做后续归一化/silu。
   （或让 TAE 的 ro 放 `s_w[c]*s_a` 需要 s_a 静态 → 仿真证明不可行。）
4. **lm_head int8 可行**：per-row 激活 + per-row 权重 int8 的 lm_head 与 FP32
   lm_head 相比，12/12 token 命中、logits relL2 ≈ 0.167（与整层 0.164 基本同量级，
   说明 lm_head 量化不是瓶颈）。lm_head 也可以用 per-row（`s=max|x|/127`）。
5. **2-term**：权重 2-term 把 logits relL2 从 0.164 降到 0.140（收益有限）；
   说明主要误差来自**激活 int8**，若需要更稳的 token，优先给激活加 2-term
   （A2）或对敏感投影用 2-term（逐投影消融未做，见 §3.1）；attention 的 QK^T/softmax/PV
   与 rmsnorm/qknorm 目前保持 f32/f16，误差预算里它们不是主因。
6. **对 19ms 目标的影响**：当前 layer2 单 task 0.502 ms/层（7 TAE mm + silu +
   rmsnorm + quant，占位输入/固定 scale）。真实方案需要：
   - 每个 GEMM 前一次 per-row 激活 quant（own_quant 段，K=1024/2048/3072 或
     用 per-row scale 在 VPU 内算）；
   - 每次 TAE 输出后一次运行时 `a_scale` 乘法（可融合进下一级 VPU 段或轻量
     VPU scale 段）；
   - 按每 VPU 段 ~0.04–0.06 ms 估，新增 4–8 段/层 ≈ +0.2–0.4 ms/层 →
     0.7–0.9 ms/层，28 层 ≈ 20–25 ms，**需要把 quant/scale 融合进现有 VPU 段
     或减少段数**才能守住 19ms。
7. **GPR / rodata 预算（真实权重单层）**：
   - 7 个投影各自 per-channel rodata → 7 个 rodata GPR；buffer 23 个（7 权重 +
     7 输出 + 4 A + 5 VPU）+ 1 个 VPU ro + 7 TAE ro + special = **32 个 GPR >
     29 可用**（reg 2,4..31，3 保留）。
   - 压缩方案（推荐，已验证可行于 layer2 的 28 GPR）：按输出宽度 N 合并 rodata：
     `N=1024: k/v/o/down`、`N=2048: q`、`N=3072: gate/up` → 3 个 rodata 区
     → 23+3+1+1=**28 GPR** ✓。代价：同 N 类的投影共享 per-channel 权重 scale
     （取类内各投影逐通道 amax 的最大值，~1 bit 余量）和同一个标量激活 scale；
     需再用模拟验证该合并的 relL2（预计介于 per-channel 0.042 与 per-tensor
     0.149 之间）。
   - 若不合并 rodata：可复用生命期不重叠的 buffer（如 O 输出复用 V 的 f32
     buffer、残差 buffer 复用 K/V），把 buffer 数从 23 压到 ≤20 即可腾出 3 个
     GPR —— 但完整层还需要 residual/add_rmsnorm 的 buffer，建议优先 "合并 ro
     + 复用 buffer" 两者结合。
8. **下一步真实权重单层 kernel 的 realize 方案**（本轮未做板测，已备好工具）：
   - `gen_real_layer.py`（板端 torch）：跑真实 layer0 prompt 最后一 token，
     导出 7 个 GEMM 的真实 int8 权重/激活（**按 N 类合并的 shared 方案，仅机制
     探针；精度路径需改成 per-channel + per-row + 运行时 a_scale**）、
     silu/rmsnorm 的真实 f16 输入、FP32 参考与 int8 参考；
   - `build_super_model.py --case layer_real --data DIR`：7 TAE mm + silu + rmsnorm
     单 task（3 组共享 rodata、28 GPR、~300KB image）；
   - `tests/test_tae_real_layer.c` + `cmp_real_layer.py`：板上跑、导出输出、
     与 int8 参考（应 ~1e-5）和 FP32 参考（预期 relL2 ≈ 0.05–0.15）比对；
   - 预估：工具已写好，待板跑 + 调 ro 语义（`q=(0,s,1,0)` 乘法位置）约 15–20 分钟。

## 5. 局限

- 单 prompt（"The capital of France is"）、greedy、12/24 步；未测多 prompt 泛化。
- FP32 参考是手工实现（已与 HF logits 对齐到 2.5e-6），但 attention 用 f32
  einsum 而非 HF 的 sdpa kernel，near-tie token 可能与 HF generate 有 1 位差异。
- 模拟中 attention（QK/softmax/PV）、qknorm、rope 保持 f32；真实 superlayer
  里它们会有 f16/f16x2 精度损失（未计入 0.164）。
- 未模拟 TAE 的 int32 累加位宽/舍入细节（int8×int8 K≤3072 在 int32 内精确，
  可忽略）。
- 未在真实权重上板测（仅有占位 layer2 板测 0.502ms/层）。
