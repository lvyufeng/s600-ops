# REPORT_REAL_LAYER_V2 — Task2（layer 非 attention supertask）阶段报告

作者：superlayer ｜ 轮次：`superlayer-layer-v2`（时间盒 90min）｜ 状态：MLP 子链板测 PASS（独立复测 0.579ms，已提交）；待 cast + add_rmsnorm 完成完整 Task2

## 1. 本轮板测结论（`~/super4/`，真实 layer0 权重 + 真实激活，`~/bpu_lock.sh`，5 iters）

`build_super_model.py --case layer2_real --data DIR`（**9 段**，`sim/gen_real_layer2.py` 产数据）：

```
quant(h2) K=1024 per-row (bin512)
  → gate mm (TAE, real per-channel ro)  → G f32 12288B
  → up   mm (TAE)                       → U f32 12288B
  → scale G 全 3072 (packed bucket 3072, 12 calls×1KB, 运行时读 A_h2 槽位)
  → scale U 全 3072 (packed bucket 3072)
  → silu f16 (packed bucket 2048, 8192B 缓冲，G16/U16 输入)
  → quant(act) K=3072 per-row (packed bucket 2048)
  → down mm (TAE) → D f32 4096B
  → scale D (bin1024, 运行时读 A_act 槽位)
```

**结果**（image 319,488 B / blob 4,016 B / 12 buffer / 100 patches / 18 relocs / 20 GPR / **0.609 ms/task**）：

| 检查 | 结果 |
|---|---|
| G（全 3072，含运行时 scale）vs int8 ref | relL2 **1.26e-5**；vs FP32 0.0281（= gen 模拟 0.0281）|
| U（全 3072，含运行时 scale）vs int8 ref | relL2 **1.43e-5**；vs FP32 0.0643（= gen 0.0643）|
| silu（packed 2048, f16）vs f32 参考 | relL2 **7.5e-4**（f16 舍入级别）|
| quant A_h2 K=1024 | dense **0/1024** 差异，a_scale 完全一致 |
| quant A_act K=3072（task 内从 silu 输出量化）| dense diff **5/3072**（silu f16 舍入导致个别码点翻转），a_scale 0.0172398 vs 0.0172552（−0.09%）|
| D 精确核对（用 dump 的 A_act 重组 int8 ref）| relL2 **1.04e-5** ✓；D vs FP32 = 0.0601（= gen 0.0601）|
| D vs Python 链路 ref | 8.6e-3（因上面 5 个码点翻转+scale 0.09%，属量化边界敏感性，非 kernel 误差）|

- **VPU 1024-f32 限制已解决**：改用 **packed 形状**（`vpu_progs` 里捕获的 `binary.mul` 桶，L1 一次装入整桶），同一份 4-vector/call 模板在 packed 桶上自动跨 12 个 1KB chunk 跑完 12288B → **G/U 的 3072 全量在 task 内完成 scale**（vp1 里只能缩 1024）。
- **packed 接入 super_emit**：新增 `load_vpu_packed(base_op, base_bucket, template_bytes)`；`build_super_model` 段 spec `{"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":N,"template_bytes":...}`。
  - 捕获切片布局（`binary.mul`，bucket 2048/3072）：`0x1000..0x2600` ACU text（704 条指令，以首个 `0x3f800000` 为 rodata 起点）；`0x2600..old_tpl` rodata（不透明，2048 桶 8KB / 3072 桶 4KB）；原模板 `old_tpl`；cmd 块 256B（模板 PC 两个寄存器 +0x14/+0x24 照常由 emitter 打补丁）。buffer 大小取桶条目 `bufs`（8192 / 12288 B ×3）；arg 约定同 own 内核 `{2:b0,4:ro,5:b1,6:b2}`。
  - 三个 VPU 段共用/独享 ro 用 `ro_key` 去重（本 task：bin512 / bin1024 / packed2048 / packed3072 共 4 个 VPU ro GPR）。
  - 已验证：scale 用**同一个** `build_scale_template(soff)`（bin 形状的 4-vector 模板）直接丢到 packed 桶上即可；silu 用 `own_kernels.SILU_TPL`；quant K=3072 用 `build_quant_template(3072, fixed=False, bucket=8192)`。
- **GPR（20/29）**：12 buffer（9 激活/权重 + 3 权重）+ 3 TAE ro + 4 VPU ro + special；余量足够后续接 cast/add_rmsnorm。

## 2. FD 接口约定（最终定稿，见发给 lead/fd2 的消息）

一个 layer = **Task1（attention：quant(h)→Q/K/V mm→scale→[cast f16]）** + **Task2（非 attention：quant(attn)→O mm→scale→cast→add_rmsnorm(post)→quant(h2)→gate/up→scale→cast→silu→quant(act)→down→scale→cast→add_rmsnorm(next)）**，均为单 supertask；权重/rodata 为离线一次性导出的每层文件（int8 权重 `B[k][n]`、每通道 rodata `(0,s_w[n],1,0)`×N），FD 只 load。

**共享状态**：`state` 6144 B = `[x f16[1024] | h_norm f16[1024] | pad 2048]`；Task2 原地更新为 `[x2 | h_next]`（`next_in_ln_w` 传下一层 input_layernorm；最后一层传 final_norm_w）。
**Task2 输入**：`attn` **4096B f16[2048]**（勘误确认）、`state`、`post_ln_w` 2048B、`next_in_ln_w` 2048B、`Wo`(2MB, K2048×N1024)、`Wg`/`Wu`(3MB, K1024×N3072)、`Wd`(3MB, K3072×N1024)、`ro_o`(16KB)/`ro_g`/`ro_u`(48KB)/`ro_d`(16KB)；**输出**：`state` 更新、`scratch` 4096B `[h2_norm|x1]`（可忽略）；权重/rodata/norm 权重**只读**。
**Task1**（P1，未做）：`quant(h_norm) K=1024 → Q/K/V mm → scale Q 全 2048/K/V → cast f16 → q_f16/k_f16/v_f16`。

## 3. 已工作 / 待接（Task2 段清单）

| # | 段 | 状态 |
|---|---|---|
| 1 | quant(attn) K=2048 per-row | ✅ v1 已板测（0 diff）|
| 2 | O mm（Wo, ro_o）| ✅ v1 已板测 |
| 3 | scale O（1024 f32）| ✅ v1 已板测 |
| 4 | **cast f32→f16**（O: 1024；G/U: 3072；D: 1024）| ❌ **未做（本轮阻塞点）** |
| 5 | add_rmsnorm(post_ln) / add_rmsnorm(next_in_ln)（`own_multiadd.build_add_rmsnorm_kernel(1)`，buf0=[x\|res]→buf2=[h\|y]，w 重复 2 次）| ⏸ 模板已有、未接进 super_emit（需验证 ro_off/模板长度）|
| 6 | quant(h2) K=1024 → gate/up mm → **scale G/U 全 3072** → silu → **quant(act) K=3072** → down mm → scale D | ✅ **本轮板测 PASS（0.609ms）** |

## 4. 阻塞点与下一步

1. **f32→f16 cast（唯一硬阻塞）**：TAE 输出是 f32，而 add_rmsnorm / silu 都是 f16 I/O，仓库里没有现成 f32→f16 kernel。已设计好写法：bin1024 形状，每次调用吃 2 个 1KB 输入 chunk（`v_even = v1+v1` 得 2×call_base+8·lane 的 stride-2 地址、`v_odd = v_even+4`），`CVT32` 取 f16 低半 + `em_shl16` + `OR` 打包成 f16x2（与 rmsnorm/rope 完全同款），port ST 写 1KB/调用；calls 0..1 出 2048B f16，calls 2..3 写进输出 buffer 的 4096B 尾段（无害）→ **输入 1024 f32 用 1 段**；packed 3072 桶上用同一模板一次处理 3072 f32（12 calls，前 6 个 call 出 6144B f16，后 6 个写尾段）→ O/D 各 1 段、G/U 各 1 段。**没有做的是**：该模板的板测验证（本次时间不够），以及 `state` 的 h 槽位被 cast 输出当 scratch 时 calls 2..3 的 2KB 尾写要落到 `state` 尾部 2048B pad（接口已预留）。
2. **add_rmsnorm 接入**：`own_multiadd.build_add_rmsnorm_kernel(1)`（bin1024，模板较长、ro_off 自定义——`load_vpu` 已按模板长度自动算 ro_off，应可直接用），需要 2 个 4096B buffer + 2048B 权重；用 f16 输入可直接先单测。
3. **rodata 走 buffer（让 28 层共享一份 image）**：目前 ro 仍在 image 里；若把 TAE ro 也绑成 buffer（`in_<idx>.bin`），image 与层无关。需板测确认 TAE ro GPR 指向 buffer 可用；不行则退化为每层一份 image（~320KB×28≈9MB，也可接受）。
4. **Task1（P1）**：quant(h) K=1024 → Q/K/V mm → scale Q 2048（packed 2048 桶，已有模板）→ cast f16（同 §4.1）。
5. **GPR 预算估算（全 Task2）**：15 buffer（attn/state/scratch/post_ln_w/next_in_ln_w/A_attn/O_f32/A_h2/G/U/D/G16/U16/act16/A_act）+ 4 权重 + 4 ro + 4 VPU ro + special ≈ 28/29（cast 输出若要独立 buffer 可能 +1；用 state 尾 pad 方案可守住 29）。

## 5. 文件（工作树，未 commit）
- `kernels/tae/emit/super_emit.py`：新增 `load_vpu_packed` + `vpu_packed` 段派发（`vpu/own/...` 依赖不变）
- `kernels/tae/emit/build_super_model.py`：新增 `--case layer2_real`（9 段 MLP 链）；`--case layer_real` 等旧用例保留
- `kernels/tae/emit/super_sim/gen_real_layer2.py`：真实 layer0 MLP 数据/参考（h2、G16/U16、int8/FP32 ref、ro/权重文件）
- `kernels/tae/emit/super_sim/cmp_layer2.py`：板测比对（含用 dump A_act 重组的精确 down 核对）
- 板端：`~/super4/`（`run_l2.sh` 一键 gen→build→test→cmp）；`~/super3` 保留 v1 数据
