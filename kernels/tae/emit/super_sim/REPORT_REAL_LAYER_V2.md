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

---

## 7. 续作（第二轮，45–60min 时间盒）— cast / add_rmsnorm 进展

### 7.1 已完成并板测
- **add + rmsnorm 分离段可用（推荐替代 fused add_rmsnorm）**：`--case addnorm`（3 buffer：x, res, w → x1, h；2 段：`own_add.gen_body_add()` + `rmsnorm_gen.gen_body_f32(1024, True)`，均 bin512，共享同一 VPU ro）：
  - add：**0/1024** diff；rmsnorm：≤1 f16 ulp（265/1024 差 1–2 ulp，f32 数学 + 单次 f16 舍入，符合 HF 语义）；5 iters 0.322 ms（含 ~0.2ms 固定开销）。
  - 好处：**不需要 buffer view/alias**，state 布局可保持 FD 的 `[x | h_norm | pad]`（x 在 offset 0），h_next 由 FD 用第二个指针 `state+2048` 绑定（或接口给 `h_buf` 单独 handle）。
- **打包进 super_emit 的 packed 支持**（上一轮已提交 45588cb）继续可用。

### 7.2 f32→f16 cast：尚未跑通（本轮阻塞点，已定位到指令级）
`build_cast_template()` 已实现并上板，但数值只部分正确：
- 设计：bin1024，per-call 读 2 KB（stride-2：`v28 = v1+v1 = 2*call_base+8*lane`（even 元素）、`v29 = v28+4`（odd 元素）），`CVT32` 取低半 + `em_shl16(11)` + `IOR` 打包 f16x2，port ST 写 1 KB。
- 修复了 `Q.I` vs `Q.IC`（寄存器-寄存器 vs 寄存器-立即数）后：j=0/j=1 两个向量输出**逐位正确**（证实 stride-2 读 + CVT32 打包 + port ST 本身可用）。
- **失败现象**（`CAST_MODE=copy` 纯 LD(reg=v28, off=128j)→ST(port, off=128j) 诊断）：
  - out[0..63] = in[2l] ✓、out[128..191] = in[128+2l] ✓（j=0/j=1 正确）
  - out[256..319] = in[512+4l]、out[64..127] = in[64+l] 等 → **j=2/j=3（LD/ST 立即数 off = 256 / 384 words）行为异常**，且跨 call 的 C 窗口（1 KB/次）相互覆盖（call c 的 port ST 写 `C+1024c+4*off`，off≥256 words 会落到下一次 call 的 drain 窗口）。
  - 结论：**每 call 的 port ST 只能安全写 0..0x3C0（≤4 向量、1 KB）**；`LD/LD-reg` 的立即数 off 在 ≥256 words 时语义与预期不同（需要再确认是 9-bit 限制、还是 C 窗口/lane 重映射问题）。
- **下一步两条路**：
  1. 只读 call 自身 1 KB 窗口（4 个 LD：even0/odd0/even1/odd1，off ∈ {0,128} 均 ≤255 ✓ 已验证可用）→ 产出 512 B f16/次；用**寄存器寻址的 ST**（不是 port ST）把 512B 写到 `C + 512*c` 拼成连续的 2 KB；需要先确定寄存器寻址 ST 的基址语义（绝对 L1 还是 C 相对）—— 可以写一个 LD→ST 探针（out buffer 预填 marker）一次确认。
  2. 或换思路：把 cast 融进 **own_quant 式的单 call 处理**（call 0 内用 `LD(0,..,29,64*i)` 的已验证寻址读全 4 KB，写 2 KB 用寄存器 ST），类似 own_quant 的 mask/scratch 技巧。
- 时间盒内未能完成，Task2 端到端（9 段 + cast/addnorm 拼接）因此未上板；已工作子集与接口不变。

### 7.3 工作树
- `kernels/tae/emit/build_super_model.py`：新增 `build_cast_template()`（含 `CAST_MODE=copy|cvt` 诊断开关）、`--case cast/cast3072`（cast 独立测试）、`--case addnorm`（add+rmsnorm 测试）
- `~/super4/casttest`、`~/super4/addnorm` 为上述两个独立测试数据目录

---

## 8. 续作（第三轮）— 完整 Task2 段序/GPR/meta 定稿 + rodata 走 buffer + addnorm 接入（cast 占位）

### 8.1 `--case task2`（完整 Task2，16 段；`PLACEHOLDER_CAST=1` 时去掉 4 个 cast 段 → 12 段）
Buffer 表（`task2_meta.txt` / `task2_bufnames.json`）：
- **FD 可见**：0 `attn`(4096,in,f16[2048])、1 `x`(2048,in/out,=state[0:2048])、2 `h`(2048,out,=state[2048:4096]→**FD 用第二个指针 `state+2048` 绑定**)、3 `post_ln_w`(2048,in)、4 `next_in_ln_w`(2048,in)、5 `Wo`(2MB)、6 `Wg`(3MB)、7 `Wu`(3MB)、8 `Wd`(3MB)、9 `ro_o`(16KB)、10 `ro_g`(48KB)、11 `ro_u`(48KB)、12 `ro_d`(16KB)
- **内部**（FD 只分配/传指针，不需初始化）：13 `Aq`(12288)、14 `O_f32`(4096)、15 `O16`(4096)、16 `X1`(2048)、17 `G`(12288)、18 `U`(12288)、19 `G16`(12288)、20 `U16`(12288)、21 `ACT16`(8192)
- 段序（16 段）：`quant(attn)K=2048(bin1024)` → `O mm` → `cast O(bin1024)` → `add x+O16→X1` → `rmsnorm(X1,post_ln_w)→h` → `quant(h)K=1024(bin512)` → `gate mm` → `up mm` → `cast G(pk3072)` → `cast U(pk3072)` → `silu(pk2048)` → `quant(act)K=3072(pk2048)` → `down mm` → `cast D(bin1024)` → `add X1+D16→x` → `rmsnorm(x,next_in_ln_w)→h`
- **GPR：27/29**（22 buffer + 4 VPU ro（bin512/bin1024/pk2048/pk3072）+ special reg3；空闲 reg 2/30/31）。**4 个 cast 段不新增 GPR**（复用 O_f32/Aq/O16/G/U/G16/U16 已有绑定）。
- 完整 build：`image=319488B, blob=5112B, patches=135, relocs=36`；**image 与层权重/scale 无关**（`--data /dev/null` 可构建）。

### 8.2 rodata 走 buffer（共享 image 服务 28 层）✅
`super_emit` 新增 TAE `ro_buf`：TAE 的 ro 指针 GPR 绑到 DDR buffer（`in_9..12`），image 不再含 per-channel rodata。MLP/完整任务实测数值不变（G/U 1.28e-5/1.48e-5、D exact 1.3e-5）→ **一个 image 可服务全部 28 层**，每层只需权重/ro 文件（按名：`Wo.bin` 等）。

### 8.3 板测（占位模式：4 个 cast 段省略，O16/D16/G16/U16 由 Python 参考喂入；真实 layer0 权重+激活，5 iters）
`0.605 ms/task`（12 段）。相对 int8 链路参考 / FP32 参考：
- `X1`（add）：**0** diff（[x|h] 布局下 add 与两指针 state 接入 ✓）
- `G`/`U`（f32，含 per-channel ro 来自 buffer；占位模式下为 raw，cmp 中 ×sa3）：**1.28e-5 / 1.48e-5**；vs FP32 0.0308/0.0679
- `ACT16`（silu，pk2048）：4.98e-4
- `A_act`（quant K=3072，pk2048）：dense 2/3072 差，scale 精确一致
- `D`（down+scale+ro buffer）：从 dump A_act 精确重组 **1.31e-5**；vs FP32 0.0844
- `x2`：2.41e-4（vs FP32 0.0426）；`hnext`：5.96e-4（vs FP32 0.0482）—— 最终 state 两槽（`x`/`h`）在 FD 布局下验证通过。
- `WARN buf 20 file 12288 > size 8192`：占位构建里 U16 只被 silu(pk2048) 引用（size 8192），gen 按完整构建写了 12288B，属良性告警。

### 8.4 等 cast 模板到位后
把 4 个 cast 段放回（`PLACEHOLDER_CAST` 不设即可），预计 +4 段、约 +0.1–0.15ms，全 Task2 ≈ 0.7–0.8ms；用 `run_t2.sh`（`PH=0`）直接重跑 gen→build→test→cmp 即可。**未 commit**。

---

## 9. 完整 16 段 Task2 端到端（isa2 cast 接入后）— 板测 PASS

### 9.1 板测（真实 Qwen3-0.6B layer0 权重+真实激活；`~/super5`；5 iters）
- **`0.726–0.765 ms / task`**（16 段全量，含 4 个 cast；占位 12 段 0.605ms → **4 个 cast 段共 +~0.13ms**，即 ~33µs/段，与 isa2 单测 0.28ms/单段（含 0.2ms 固定开销）一致）。
- 构建：**image 327,680 B / blob 5,112 B / 22 buffers / 135 patches / 36 relocs / 27 of 29 GPR**（22 buffer + 4 VPU ro + special reg3；空 reg 2/30/31）；16 段。
- 数值（vs Python int8 链路参考 / FP32 参考 relL2）：
  | 输出 | vs int8 参考 | vs FP32 | 说明 |
  |---|---|---|---|
  | `X1`（add x+O16）| **6.79e-5** | — | O16 = cast(TAE O×sa2)；差来自 f16 1-ulp |
  | `G`（TAE raw×sa3）| **1.28e-5** | 0.0308 | 含 per-channel ro from buffer |
  | `U`（TAE raw×sa3）| **1.48e-5** | 0.0679 | |
  | `G16`（cast G）| relL2 1.01e-4（48/3072 f16 差 1ulp）| — | |
  | `U16`（cast U）| relL2 7.56e-5（64/3072 f16 差 1ulp）| — | |
  | `ACT16`（silu）| 5.15e-4 | — | f16 舍入级 |
  | `A_act`（quant K=3072）| dense **2/3072** 差；a_scale 精确一致 | — | silu 边界翻转 |
  | `D`（TAE raw×sa4）| 从 dump A_act 重组 **1.31e-5**；vs py 链路 5.38e-3 | 0.0844 | py 链路差来自 2 个码点翻转 |
  | `D16`（cast D）| relL2 5.38e-3 vs oracle（同 D）| — | |
  | `x2`（final add）| 2.70e-3 | **0.0426** | 最终 residual |
  | `hnext`（rmsnorm(next)）| 3.03e-3 | **0.0483** | 最终 h（供下一层 attention）|
  - 说明：G/U/D 是 TAE 的 **raw** 输出（per-channel ro 已乘、per-row a_scale 未乘——a_scale 在 cast 里乘），比对时 ×sa3 / ×sa4。
  - cast 段本身 0 字节差（isa2 已单测 1024/3072 纯 cast 与融合 scale）；本表的残差来自上游（h2/quant/silu）的 f16 舍入/码点边界。

### 9.2 FD 交付目录（板端：`~/super6/task2_28/`，312 MB，28 层；导出脚本 `sim/export_task2_layers.py`）
```
task2_28/
  image.bin  blob.bin  meta.txt  bufnames.json      # 共享，服务全部 28 层（不含权重/scale）
  layer_0/  ...  layer_27/
      Wo.bin (2,097,152)  Wg.bin  Wu.bin  Wd.bin (各 3,145,728)   # int8 B[k][n]
      ro_o.bin (16,384)   ro_g.bin ro_u.bin (各 49,152) ro_d.bin (16,384)  # N×16B (0,s_w,1,0)
```
- 文件 md5（前 8 位）：`image.bin 3fc6da62`、`blob.bin 3d1c72c5`、`meta.txt 3989abe8`、`bufnames.json ccf2638c`；
  `layer_0/`：`Wo 50536dae`、`Wg fdef1189`、`Wu b10eb8c0`、`Wd 22ead767`、`ro_o 65885374`、`ro_g dd53aaa1`、`ro_u 49e773a2`、`ro_d 1a0eee13`。
- **校验**：`layer_0/*.bin` 与板测用的 `data/in_5..12.bin` **md5 完全一致**（即上表数字就是在这些文件上跑出来的）。
- 使用约定：FD 为 13 个 FD 可见 buffer 传 device 指针（`x`=state+0、`h`=state+2048；权重/ro 从 `layer_<i>/` 加载；内部 9 个 buffer 分配后传指针即可）；每层只换 `layer_<i>/`，image/blob/meta/bufnames 共享。
- 导出：`nice -n 19 python3 export_task2_layers.py --out OUT --shared SHARED`（28 层 1.9s；`--layers 0` 可只出单层）。

---

## 10. 跨进程非确定性/越界读排查（第 4 轮）

### 10.1 结论速览
1. **真实根因（已修）：旧 rmsnorm f32 body（`rmsnorm_gen.gen_body_f32(1024, True)`）越界读**。它用 cross-call 负偏移/L1 scratch，在 call0 读取声明的 A/B buffer 之外（lead 观测到的 C 跨进程变体 `01b71d18/851fed44` 恰是 `next_in_ln_w` tail 被扰动的特征）。改用 isa2 的 **`gen_body_f32_row2(1024)`**（所有 load 都在 [0,2048) 内、每个 call 只写自己 1KB 半区）后：
   - `~/super5` 完整 16 段（真实 layer0）自测 **0.657 ms/task**（5 iters），`cmp_task2.py` **PASS**，数值与之前完全一致（G/U 1.28e-5/1.48e-5、X1 6.79e-5、D 1.31e-5、x2 2.70e-3、hnext 3.03e-3；FP32 0.0308/0.0679/0.0844/0.0426/0.0483）。
   - C 独立测试（`test_tae_real_layer`，加锁串行，每次 1 iter）在 `~/tmp_t2r2`（row2 版）上：**20/20** `fc28fe3c/85a3b5bb`（旧 canonical）。
2. **诊断脚本的两大假象（之前所有 "flaky" 论断需以此为准重估）**：
   - Python 脚本里 `bufs[idx].copy_(torch.from_numpy(...))` 是异步的，紧接原始 C `s600_super_run_c()` 会竞态 → 必须在 copy 后 `torch.flagos.synchronize()`；建议用 C 测试或带 sync 的脚本。
   - 并发跑 BPU 会互相污染 → 板端所有 BPU 测试必须 `~/bpu_lock.sh` 串行。
   - 重新用 **C 独立工具** `tests/test_super_tailscan.c`（新增；每 buffer 分配 `2*PAD+8192` 尾、可填 tail/prefix 模式、3–6 次 base 复跑对比全 buffer）扫描 row2 版：**没有可复现的 tail/prefix 依赖**。之前报告的 ro_*(+16..128B)/Aq(+32)/ACT16(+1024)/post_ln_w 等依赖，在可靠 harness 下不再出现（是异步副本 + 偶发 flake 的假象）。判定：声明的 buffer 尺寸无需 padding，ro 走 buffer 无需额外补零。
3. **仍未完全消除的残余：约 10%（C 独立测试 9/10~5/6 偶发）的非 canonical 变体**，变化 buffer 集合为 `{1,2,13,14,15,17,18,19,20,21}`（即 x2/h/A_act/D/D16/G/U/G16/U16/ACT16；X1 及之前都不变）→ 分叉点在 **rmsnorm1/quant(h2)/gate/up** 之间，属于 **段间/引擎间时序竞态**（isa2 最小复现 `t2_q11c`：2 个 VPU 段 quant packed3072→cast D，无 TAE，14/20~30/30 波动，证明 VPU→VPU 依赖也偶发）。已试方案均**未**根治：
   - `SUPER_SYNC=all`（每段后 S1={1,4,0x4000,0x10000}，`super_emit` 中实现）：结果变为 `fb83d942/f19264e1`（**数值变了 → 不能默认开**）。
   - `SUPER_SYNC=vpu`（仅 VPU 段后 S1）：canonical 不变，但 12 次里仍 1 次变体（01b71d18），且耗时抖动增大到 0.79–1.40ms。
   - `SUPER_SYNC=s4` / `s4vpu`（剥掉每个 VPU 段尾部 S4={0x400,0x800,0x4000000,0x8000000}，全程序末尾统一加一次 S4，±段后 S1）：仍分别 1/12、2/12 变体；耗时无改善。→ 均已留在 `super_emit.py` 作为实验开关，**默认关闭**（`SUPER_SYNC=""`）。
   - 结论：需要真正的 VPU 完成/写回等待语义（VPU-slot wait / SYNC triple 或正确的 finish flag 位置），建议由熟悉 ACU ISA 的 isa2/llc-isa 跟进；`t2_q11c` 是最小验证用例。
4. **交付**：`~/super6/task2_28_fix/`（312MB，28 层 + 共享 image/blob/meta/bufnames）：
   - `image.bin` **5cd81512** (327,680B，row2 rmsnorm) / `blob.bin` 3d1c72c5 (5,112B) / `meta.txt` 775c9acd (3,482B；ro_off/reloc 随 row2 模板尺寸更新) / `bufnames.json` ccf2638c (1,502B)
   - `layer_0..27/` 权重/ro 文件与 `task2_28/` 完全相同（`layer_0`: Wo 50536dae / Wg fdef1189 / Wu b10eb8c0 / Wd 22ead767 / ro_o 65885374 / ro_g dd53aaa1 / ro_u 49e773a2 / ro_d 1a0eee13）。
   - 旧 `~/super6/task2_28/` 保留（旧 image 3fc6da62，仅 rmsnorm 模板不同）。
   - 说明：row2 修复了真实越界读（旧 rmsnorm）；残余 ~10% 段间竞态与 buffer 尺寸/内容契约无关，不因加 padding 而改变。

### 10.2 工具/改动清单（未 commit）
- `kernels/own/rmsnorm_gen.py`：isa2 的 `gen_body_f32_row2(1024)`（+helper）；`build_super_model.py` 已切换到它（isa2 改，未 commit）。
- `kernels/tae/emit/build_super_model.py`：我加的 `T2_STOP`/`T2_ONLY` 调试环境变量（截取前 k 段/指定段）。
- `kernels/tae/emit/super_emit.py`：`SUPER_SYNC` 实验开关（`all|vpu|s4|s4vpu|s4all`，默认空=原行为）；另有 `tests/test_super_tailscan.c`（新的 C 端 tail/prefix 扫描工具，编译：`gcc -O2 -I~/s600-ops/include -o test_super_tailscan test_super_tailscan.c ~/s600-ops/libs600ops.a -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread`）。
- `kernels/tae/emit/super_sim/task2_meta.txt`、`task2_bufnames.json`：同步为 row2 最终版。
- 测试卫生：**所有板端测试用 `~/bpu_lock.sh` 串行；Python harness 必须在 `copy_` 后、`run` 前后加 `torch.flagos.synchronize()`；优先级：C 工具 > 同步后的 Python**。

### 10.3 追加（与 isa2 对齐后的实验开关与待验证项）
- **packed text 尾部**：`load_vpu_packed` 的 text 末尾 = S4(op688-691) + 12 条全 0 padding（共 704 指令/5632B）；`load_vpu`(bin512/1024) = 692 指令，S4 后无 padding；`load_vpu_single` 末尾只有 `fc000000 imm=0x100`、无 S4。所以"剥 S4"必须同时截掉后面全 0 padding（的 `SUPER_SINGLE_S4=1` 已按此实现，替换了我早先只删 4 条的 `s4/s4vpu` 模式）。
- **`SUPER_SLOT`（段尾重复 VPU-slot wait triple）实验：HANG，已回退。**
  - 曾构建 `slotA`（单 S4 + 每 VPU 段尾追加 triple，image 68d24515）/ `slotB`（+`SUPER_SYNC=vpu`，image a1ac3037）。isa2 上板：两者 `test_tae_real_layer` 都**超时无输出**（hang）。
  - 原因：我把 triple 第 3 条 imm 写成了 0；native 是 `f8f00008 imm=8`。isa2 改成 imm=8 重建 `slotA2/slotB2`（md5 a1a884d4/2fac719f）**仍 hang** → 结论：**段尾（S1/S4 之后）重复 slot-wait triple 本身会等死**；不要再用 `SUPER_SLOT`。
  - 处理：`SUPER_SLOT` 与早先 `SUPER_SYNC=s4/s4vpu/s4all`（只删 4 条、未处理 packed 0-padding 的旧实验）已从 `super_emit.py` 删除；**默认构建与交付 `task2_28_fix` 完全一致**（重建校验 image `5cd81512` / blob `3d1c72c5` / meta `775c9acd`）。`super_emit.py` 剩余改动仅为 `SUPER_SYNC=all|vpu`（默认关；`all` 会改数值，勿默认开）+ isa2 的 `SUPER_SINGLE_S4`。
  - 剩余方向（未做）：只在**最后一个 VPU 调用后**保留 native 双 triple（`fc000010/0x40000000`+`f840201d`+`f8f00008`），或改 native hybrid 的排布；`t2_q11c` 是最小验证用例。
- **`SUPER_SINGLE_S4` 板测结论（isa2，用 C 工具 `test_super_tailscan -N`）**：
  - 默认构建（无开关，image `5cd81512`）在 `t2c_base` 上一次 **20/20 一致**（hash `868550c8`）；另有多次测得 5–10% 变体（rate 随负载波动）。
  - **`SUPER_SINGLE_S4=1` 单独使用会 HANG**（image `a4158ab8`：`timeout 15` 只有 BPULib 一行、无 BASE、EXIT=124；持续 hang）→ 已加硬性守卫：`SUPER_SINGLE_S4=1` 必须同时 `SUPER_SYNC=vpu|all`，否则 emit 时报 `SystemExit`（校验：默认构建仍 `5cd81512`；`S4=1 SYNC=vpu` → `0bf23fe9` 与 isa2 一致）。
  - `S4=1 + SUPER_SYNC=vpu`（image `0bf23fe9`）能返回但 20 次里多次变体，**不比默认构建更稳**；`S4=1 + SUPER_SYNC=all` 会改数值。→ 三个开关都只作实验，**默认全部关闭**。

## 10.4 quant 单模板非确定定位与两段拆分修复（第 5 轮）

### 10.4.1 结论
上一节残余的 5–10% 变体不是段间/SYNC 竞态，而是**单个 VPU 模板自身在 K 较大（或前面有长 NOP 前缀）时非确定**：同一输入下出现固定的坏输出块，且坏块只出现在输出**前缀**（前 128B 或前 640B），其余 dense 与 scale slot 与参考逐字节一致；不是 buffer padding、cache 策略、模板总长度或 scratch 地址问题（逐项排除见下）。

### 10.4.2 最小复现（单段、单 VPU 调用）
构造只含 1 个 VPU 段的 supertask（模板=`own_quant.build_body` + `Skeleton("bin")`，GPR 加 2 个 dummy），每 rep 完全重置 buffer 并重载输入：
| 用例 | 结果 |
|---|---|
| K=1024 bin512（默认模板） | **1000/1000** 同 hash |
| K=1280 bin1024 | **1000/1000** |
| K=1536 / 1792 / 2048 / 3072 | 1.5% / 6.5% / 8–13% / 15–40% 变体 |
| K=1024 + 尾部 256/512/1024 nop（模板 16.5/20.6/28.8KB） | **1000/1000**（排除模板总长） |
| K=1024 + quant loop 前 `gap(N)` | N=0: 0%；32: 43%；64: 1%；128: 34%；256: 61%；512: 94%；1024/2048: 94–96% |
| fixed-scale K=1024/2048/3072（无 amax/rec/scratch 广播/scale store） | **均 1000/1000** |
| fixed-scale K=1024 + 512 前缀 nop | flaky（2 个固定 hash） |
| copy-only（LD→ST）K=2048 / K=1024+512nop | 均 1000/1000 |
| 最小 scratch ST→LD+2×SH 广播 | 1000/1000 |
- 变体数据特征：随机输入坏块为固定 128B（如 `00 00 7f 00 ...`，与本输入绑定）；delta 输入坏块 dense 全 0；step(x0..127=1) 坏块 `[127×64, 0×64]`；identity ramp 分段饱和 127；scale slot 始终正确。
- 改 `SCR_INV`（0x1000..0x3C00 及非对齐偏移）无效；pack/conv/LD gap（4..32）全部不能根治；非 cacheable buffer 仍变体；CPU 侧 invalidate/延迟只改概率。
- 同进程连续不重置也变体（`probe_hot`），且可连续多 rep 同一 hash → 慢变微架构状态。
- 触发与**指令取指/流水相位**一致：K 影响 unrolled quant loop 前的 prologue 长度；加 NOP 改变同一条 ST 的相位；fixed 长模板（22.8KB）反而稳定。
- llc-isa 静态确认：`Skeleton("bin")` 的 loop 是 **per-call hard loop**（`call_base += 0x400`，`n_calls = input_bytes/0x400`）；bin512/bin1024/packed 对 K=1024/2048/3072 分别执行 **2/4/6 次 call**。diag 实测 bin512 确实有 `call_base=0` 与 `0x400` 两次。当前 body 忽略 call_base、每次 call 都处理整行（只有 c=0 active，其余 mask 到 scratch `0xC000`），因此既有多余 2–6× 工作，也把 hbdk 16 条 body 的 hard-loop 撑到 1500–3100 条，超出微架构验证范围。

### 10.4.3 修复：动态 quant 拆成两段（amax + fixed）
- `own_quant.build_body` 新增 `amax_only` / `write_scale`：
  1. **amax 段**（`fixed=False, amax_only=True`）：完成 amax/rec/Newton/zero-mask 后直接 `ST(0,26,27,0)`（广播 inv 写 out word0..63，word63=inv）与 `ST(0,16,17,0)`（scale 写 out[K..K+255]），不跑 quant loop。
  2. **fixed 段**（`fixed=True, write_scale=True`）：`b0=input, b1=out, b2=out`；从 B word63 读 inv 广播后量化；loop 后从 B word `dense//4` 读 scale 广播并写回 scale slot（否则 VPU 输出按整 bucket 回写会用 L1 垃圾盖掉 amax 段的 scale 与 inv）。
- 默认参数 rd 构建字节不变；`build_super_model.py` 的 task2 `quant()` 改为返回 `[amax, fixed]` 两段，3 个 quant 全拆；用 `groups` 保留 `T2_ONLY/T2_STOP` 旧索引。

### 10.4.4 验证（main 树，image `913508ecf271ecd06906b3b2380f3846` / blob `776a3ab67d2891d94148d8587c78984a` / meta `63e74932bb8728a4f563204056a2a6b2`，nseg=19）
- 单 quant 2 段：K=1024/2048/3072 各 **1000/1000**；`test_tae_real_layer` 后 dense **0 diff**，scale slot 64 word 全 == `amax/127`（bit-exact）。
- full Task2：`test_super_tailscan <dir> -1000` 连跑两次均 **1000/1000** 同 hash `23d5ba84e369252f`（全 buffer）；20 个独立进程 `test_tae_real_layer 1` **20/20** canonical `fc28fe3c7781461d62e12ca6230c0fa8 / 85a3b5bb0836f3d45efd680cfde6864d`；`~/super5/sim/cmp_task2.py` **PASS**。
- 与旧 16 段输出相比：`out_13` 仅 Aq scale slot 的 word15..63 不同（旧模板只 word0 是有效 scale，其余为残留；新模板 64 word 全是统一 scale，word0 相同，下游不读其余 word），dense 0..K-1 与其余输出逐字节一致。

### 10.4.5 代价与后续
- 时间：full Task2 约 **0.986 ms/task**（20 iters，旧 0.756ms；1-iter 约 1.0–1.1ms），比旧版慢约 30%，主要因为 3 个 quant 各多一次 VPU call，且 body 仍按 n_calls（2/4/6）重复执行整行。改 cmd `f00167f4`（0x8000|buf_size）不能改变 call 数。
- 下一步（性能/根治）：把 body 写成 **per-call 小块**（约 ≤200–400 条，每 call 用 `call_base` 处理自己的 1KB 输入/512B 输出，真正利用硬件 hard loop），既去掉 2–6× 冗余，又回到 hbdk 验证过的 body 尺寸；预期可收回并低于旧 0.657ms。拆段只是已验证的确定性止血方案。
- 其他模板审计：rmsnorm row2 body 约 2208 条、cast ~663–678 条、add 196 条、silu 143 条，尚无单段 1000× + 前缀 NOP 压力结论；若继续用当前长 body 方案，需要同样拆分或改 per-call 小块。
- 复现目录：`/tmp/sqK1024, /tmp/sqK1280..3072, /tmp/sqpre{0,512}`, `/tmp/lab_amaxfix2_{1024,2048,3072}`, `/tmp/t2split`；工具 `test_super_tailscan`、`probe_dump`、`probe_hot`。

## 10.5 FD super-task 重接验证（split Task2，2026-12-26）

- **目录**：`~/super6/task2_28_split/`（root 下 image `913508ec…` / blob `776a3ab6…` / meta `63e74932…`，与主树 `--case task2` 重建一致；`layer_0..27` 为 `task2_28_fix/layer_*` 的软链，共享权重）。`~/super6/task2_28_fix/` 保留旧 16 段 image `5cd81512`。
- **FD 无需改代码**：`FLAGOS_S600_SUPER_DIR=~/super6/task2_28_split` 直接识别 `Task2 ready`（nbufs=22），因为 super loader 按 meta/bufnames 通用加载，不绑定 16 段。
- **确定性端到端验证**：
  - `FLAGOS_S600_SUPER_LAYERS=1` 独立进程 3 次：`DEC24 tok 38297` 3/3 相同（旧路径 `tok 389`）。
  - L=1 带 `FLAGOS_S600_SUPER_DUMP` 两个独立进程：dump 目录下全部 30 个文件（`lay0_state_out_super.bin=bdc1b054…`、`lay00..27_state.bin`、`logits.bin` 等）**md5 完全一致**。→ FD super 路径与 C 独立工具一致，原“跨进程变体”已消失。
  - `FLAGOS_S600_SUPER_LAYERS=28` + `FLAGOS_S600_SUPER_PAD=0`：`DEC24 tok 1550 ok False`，两次运行 **1550** 相同；wall **79.11 / 79.87 ms**（旧 f16 路径 101–104ms；旧 super 76.5–80ms）。
  - 默认 `FLAGOS_S600_SUPER_PAD=2048` 在 L=28 装载到 **layer 24** 时 `CachingDeviceAllocator: failed to allocate 2099200 bytes` OOM；新 image 368,640B 比旧 327,680B 大 40,960B，28 层叠加 pad 后越界。现 `PAD=0` 可全 28 层运行；若需保留 padding，需 FD 侧共享 image 或减小 PAD（待做）。
- **精度**：L=1 old-vs-super 单层 `x2 relL2=4.538e-2`、`h_next relL2=4.926e-2`（与 split 前相同）；旧路径 f16 token 389，super int8 token 38297（L=1）/1550（L=28）。simulation（`REPORT.md`）表明激活 int8 是主要误差，A2 激活 2-term 可把 logits relL2 从 0.164 降到 0.042；当前 token 差异是 int8 精度翻转，不是确定性问题。
- **结论**：Task2 级非确定已闭环；FD super 路径恢复确定性（L=1/L=28 均跨进程一致）。下一步：① 性能（quant per-call/瘦身，目标把 0.986ms 降到 ≤0.657ms）；② 精度（A2 或其它方案）以恢复 token 389；③ FD 侧 PAD/image 共享或减 image。

## 10.6 quant fixed 段瘦身与 FD 最终数值（commit `0a8afb3`）

### 10.6.1 fixed 段瘦身
在 10.4 的 2 段拆分基础上，`own_quant.build_body` 的 fixed 路径做了两项优化（仅 `kernels/own/own_quant.py`）：
1. **write_scale 路径跳过 clamp**：CVT 是饱和 RN→s8，且 `inv=127/amax` 时 `|y|≤127+eps`（舍入到 -128 需 y≤-127.5，不可达）；通用 `fixed=True` 仍保留 max/min。
2. **fixed 独立最小 prologue**：只生成 v20=0、clamp 时才生成的 ±127、call mask/地址、B word63 inv 的 LD+SH 广播；不再生成 dynamic 的 0.5/1.0/2.0/128/rec/abs-mask 等常量。dynamic 与 amax 分支代码路径未变。
- 模板：fixed K1024/2048/3072 体积 11032→7512B、17944→12632B、24856→17752B；dynamic 模板 md5 仍为 `c0603e8b/b23f4c19/ca7a4783`，amax 仍为 `7196f884/88ba9224/38bd2b6c`（逐字节不变）。
- 验证：
  - fixed 通用路径（clamp=True）old vs new 单段输出 K1024/K2048 逐字节相同（`90577e1e…`/`c636f7c2…`）；split 路径 {edge,mix,neg,ones,rand,zero} × K1024/2048/3072 **18/18** 输出逐字节相同。
  - 单 quant 2-seg 1000/1000 同 hash；full Task2 重建 image `3415587f620fc49a3d448837931d9acc`、blob `776a3ab67d2891d94148d8587c78984a`、meta `edda983dbab14c5ec1bb567c9da3fa0e`（352,256B）：`test_super_tailscan -1000` **1000/1000 `23d5ba84e369252f`**（t2fix 输入，与优化前完全相同）；20/20 独立进程 canonical；与旧 split 11 个 out 文件逐字节相同；`cmp_task2.py` 仍 **PASS**（A_act dense diff=2/3072、scale=0.0176704）。
  - 时间：`test_tae_real_layer 200` **0.541ms/task**（lead 复测；isa2 0.532ms），优于旧单段 0.657/0.736ms 与拆分版 0.986ms。
- 交付：`~/super6/task2_28_split/` 已更新为上述 image/blob/meta（layers 仍软链旧权重目录）。
- `n_calls` 溯源（llc-isa，未再继续）：cmd 块内 `f00167f4/f0/fc`、`f0003020`、blob/meta buffer size 均不影响 call 数；`f00167f8` 是必需配置（改后 VPU 无输出）；bin512 vs bin1024 的 ACU text 差异只在 setup 组（`0x3f↔0x7f`、`0x10↔0x20`、`0x30↔0x60` 等），`n_calls` 应由 ACU setup 写入的字段决定；TPL_672 无基于 GPR/flag 的条件 BR，早退不可行。若未来继续压 quant，可改 ACU setup 计数或按 per-call 小 body 重写；当前 0.541ms 已不再是 FD 的主要瓶颈。

### 10.6.2 FD super-Task2 最终实测（更新后的 `~/super6/task2_28_split`）
| 配置 | 结果 |
|---|---|
| L=1, 默认 PAD | token **38297**（确定性）；FD 总 wall 101.66ms（旧 f16 路径约 101.8ms，计入旧算子） |
| L=28, `FLAGOS_S600_SUPER_PAD=0` | token **1550**（两次一致）；wall **67.83ms**（新 Task2 0.986ms 版 79.11/79.87ms；旧 f16 路径 101–104ms） |
| L=28, 默认 PAD=2048 | 仍在 layer 24 `failed to allocate 2099200 bytes`（新 image 352,256B 仍偏大 + pad × 28） |
| 确定性 | L=1 3 次 token 相同；2 次 dump 全 30 文件 md5 相同；L=28 两次 token 1550 相同 |
| 精度 | L=1 old-vs-super `x2 relL2=4.538e-2`、`h_next=4.926e-2`；token 38297/1550 与旧 389 的差异为 int8 激活精度翻转，非确定性问题；simulation 指出 A2 可将 logits relL2 0.164→0.042，为下一步恢复 token 的候选方案 |

## 10.7 FD decode 精度模拟：A2 不够，需要 W2+A2

FD 的 DEC24 脚本（`~/torchfl_work/dec_split.py`）用 8 个 token `576`（解码为 `" The"`×8）作 prompt，然后 greedy 24 步，要求末 token=389；旧 f16 路径 trace 为
`[38297, 525, 3897, 553, 279, 1196, 11, 773, 807, 525, 537, 311, 387, 21774, 13, 576, 1196, 374, 311, 4226, 279, 3405, 3118, 389]`
（解码为连贯文本）。用板端 `~/superlayer_sim/qwen_sim.py`（`PROMPT=" The"*8 STEPS=24 MODE=row PER_ROW_W=1`）做消融：

| 配置 | sim_toks（前几个） | token 命中 | tf argmax | logits relL2 mean/max/first | 说明 |
|---|---|---|---|---|---|
| FP32 ref | 与旧 f16 路径完全一致 | 24/24 | 24/24 | — | 旧 f16 路径≈ref |
| 全 int8（per-row W/A，A2=0） | `1479, 5459, 3495, 3008, 3168, 57516, 43878, 1964, ...` | 0/24 | 18/24 | 0.1880/0.5721/0.5721 | 前 9 个与 FD super L28 实际 `[1479,5459,3495,3008,3168,57516,43878,1964,3168,...]` 一致，验证 FD 实现与模拟一致 |
| 全 int8 + **A2**（A2=1） | `21806, 374, 25, 220, 16, 13, 15...` | 0/24 | 21/24 | 0.0697/0.4214/0.4214 | A2 将误差降到“仅权重 int8”水平，但首 token 仍错 |
| **仅权重 int8 + f16 激活**（MODE=f16） | `21806, 374, 25, 220, 16, 13, 15...` | 0/24 | 21/24 | 0.0696/0.4203/0.4203 | 与 A2 完全相同：此 prompt 上**权重 int8 是首 token 翻转的主因**，A2 不够 |
| 仅 Task2 投影（`ONLY=o,gateup,down`）int8 | `1479, 5459, 3495, 3008, 3168, 57516, 1825, ...` | 0/24 | 22/24 | 0.1583/0.5665/0.5665 | 前 6 个与 FD super L28 完全一致（后面差异来自其余算子 f16 vs 模拟 f32） |
| 仅 Task2 + A2 | `21806, 374, 25, 220, 16, 13, 15...` | 0/24 | 22/24 | 0.0619/0.4182/0.4182 | 仍不足；首步权重 int8 误差 ~42% |
| **W2 + A2**（权重/激活双 2-term） | 与 ref **24/24 完全一致** | **24/24** | **24/24** | **0.0014/0.0036/0.0036** | 近无损，可保 token 389 |

结论：
1. FD prompt 上仅做激活 A2（甚至权重/激活都 A2 前只留权重 int8）不能恢复 token 389；**需要权重也 2-term（W2）**，W2+A2 才 24/24 且 logits relL2 0.0014。
2. 代价：W2 使 int8 权重缓冲翻倍（Task2 权重 ~312MB→~624MB），W2+A2 每投影需约 3–4 个 int8 项（hiW·hiA、hiW·loA、loW·hiA，loW·loA 可略），TAE mm 计算量约 3–4×；在 FD 现有 28 层常驻内存下需先解决内存/权重释放（当前默认 PAD=2048 已 OOM），实现复杂度/成本显著高于刚完成的 Task2 确定性优化（需要新 TAE ro、额外 raw/cast 方案或 f16 supertask 路线）。
3. 备选：**f16 TAE supertask**（复用 FD 现有 f16 权重，无额外权重内存，token 精确）或保留旧 f16 路径（102ms）；是否接受 int8 精度需用户明确决定。
