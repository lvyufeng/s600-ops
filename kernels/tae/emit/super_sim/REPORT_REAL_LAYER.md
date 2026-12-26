# REPORT_REAL_LAYER — 真实权重单层 supertask（per-channel 权重 + per-row 激活 + 运行时 a_scale）

作者：superlayer ｜ 状态：核心链路板测通过（独立复测 PASS，已提交）｜ 时间盒 60–90min

## 1. 交付结论（TL;DR）

- **核心链路已上板跑通**：单 task 17 段 = **3× own_quant per-row**（h K=1024、attn K=2048、h2 K=1024）
  + **7× TAE int8 mm**（真实 layer0 权重，**每投影独立 per-channel rodata**）
  + **7× own VPU f32 in-place scale 段**（运行时读 quant 写出的 `a_scale`，乘到 TAE 输出上）。
- 板测（`tests/test_tae_real_layer.c`，20 iters，`~/bpu_lock.sh`）：
  - **0.598 ms / task**（image 479 KB，blob 5424 B，29 GPR，19 buffer，145 patches，30 relocs）；
  - 对照：去掉 7 个 scale 段（10 段）= 0.536 ms → **每个 VPU scale 段仅 ~9 µs**；
  - 3 个 quant 段：dense int8 与 Python 参考 **逐字节 0 差异**（1024/2048/1024），a_scale 完全一致；
  - 7 个 GEMM 输出（含运行时 scale）与 int8 参考 relL2 **1.05e-5 – 1.46e-5**；
  - 与 FP32 参考 relL2（把未在 task 内 scale 的 chunk 在 Python 里补乘 s_a 后）：
    **Q 0.0121 / K 0.0109 / V 0.0328 / O 0.0172 / G 0.0281 / U 0.0643 / D 0.0601**
    —— 与上一轮模拟的单层误差量级完全一致。
- **GPR 预算成立**：19 buffer 不够塞 → 用 **A buffer 复用**（`x_h` 复用为 `A_h2`，`x_attn` 复用为 `D`）
  压到 **12 个激活/中间 buffer**：12 buf + 7 权重 + 7 TAE ro + 2 VPU ro（bin512 + bin1024）+ special
  = **29 GPR（2,4..31 用满，正好卡线）**。

## 2. 文件（工作树，均未 commit）

| 文件 | 说明 |
|---|---|
| `kernels/tae/emit/super_sim/gen_real_layer.py` | 真实 layer0 数据生成（per-channel 权重 `w`+`ro`、per-row 激活/scale、f16 输入、参考输出） |
| `kernels/tae/emit/build_super_model.py` | `--case layer_real --data DIR`：17 段 supertask；`build_quant_template` 支持 per-row/bucket；新增 `build_scale_template` |
| `kernels/tae/emit/super_sim/cmp_real_layer.py` | 板端 dump vs int8/FP32 参考比对（分 chunk） |
| `tests/test_tae_real_layer.c` | 通用板测探针：按 `in_<buf>.bin` 填 buffer、跑、dump `out_<buf>.bin`、打印 ms（已提交版可直接用） |
| 板端工作目录 | `~/super3/`（独立于 `~/s600-ops`，不干扰 fd2；可 `bash ~/super3/run_real3.sh` 复现） |

运行：
```bash
# 板端 ~/super3（torch 只用 1 线程 nice19，BPU 用 bpu_lock.sh）
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1 \
  nice -n 19 ~/torchfl-venv/bin/python sim/gen_real_layer.py data
python3 kernels/tae/emit/build_super_model.py --case layer_real --data data --out data
~/bpu_lock.sh timeout -k 2 60 ./test_tae_real_layer data 3
~/torchfl-venv/bin/python sim/cmp_real_layer.py data
```

## 3. 任务结构与 GPR/buffer 分配

Buffer（19 个 buffer index；`0..11` 为激活/输出，`12..18` 为 7 个权重）：

| idx | 名称 | 大小 | 用途 / 复用 |
|---|---|---|---|
| 0 | x_h / A_h2 | 4096 | 外部 f16 `h`；`quant(h2)` 之后复用为 A_h2（quant 输出） |
| 1 | x_attn / D | 4096 | 外部 f16 `attn`；down mm 输出 `D` 复用（x_attn 在 quant(attn) 后已死） |
| 2 | x_h2 | 2048 | 外部 f16 `h2` |
| 3 | A_act | 4096 | 外部：dense int8[3072] + 槽位 s_a4（K=3072 packed quant 暂未接入，见 §5） |
| 4 | A_h | 4096 | quant(h) 输出：dense[1024] + 槽位[1024] |
| 5 | A_attn | 4096 | quant(attn) 输出：dense[2048] + 槽位[2048] |
| 6 | Q | 8192 | q_proj 输出（2048 f32） |
| 7 | K | 4096 | k_proj（1024 f32） |
| 8 | V | 4096 | v_proj |
| 9 | O | 4096 | o_proj |
| 10 | G | 12288 | gate_proj（3072 f32） |
| 11 | U | 12288 | up_proj |
| 12–18 | Wq,Wk,Wv,Wo,Wg,Wu,Wd | 2/1/1/2/3/3/3 MB | 真实 per-channel int8 权重（TAE B） |

GPR（29 个，reg 2,3..31）：`2`=VPU ro bin512，`4`=VPU ro bin1024，`3`=special(0xffff)，
`5..11`=7 个 TAE rodata（每投影独立 per-channel `(0, s_w[n], 1, 0)`），`12..18`=7 个权重，
`19..30`=12 个 buffer。**29/29 用满，无空闲 GPR**。

任务段顺序（17 段）：
1. `quant(h)`（bin512, K=1024 per-row, 读 buf0 写 buf4）
2. Q / K / V 三个 TAE mm（读 A_h + 各自权重/ro）→ buf6/7/8
3. scale Q/K/V（bin1024 in-place，b1 指向 A_h，从 A_h 的槽位字 256 读 s_a1）
4. `quant(attn)`（bin1024, K=2048 per-row, 读 buf1 写 buf5）
5. O mm → buf9；scale O（从 A_attn 槽位字 512 读 s_a2）
6. `quant(h2)`（bin512, K=1024 per-row, 读 buf2 写 buf0）
7. gate / up mm → buf10/11；scale G/U（从 buf0 槽位字 256 读 s_a3）
8. down mm（A_act 外部）→ buf1；scale D（从 A_act 槽位字 768 读 s_a4）

## 4. 关键机制与踩坑记录

1. **TAE per-channel rodata 语义确认**：q 记录 `(0, s, 1, 0)` 的第二字段就是输出通道的乘性
   scale（默认 `(0,1,1,0)` 恒等）。7 个投影各一块 rodata（N×16 B：q 32KB、k/v/o/down 各 16KB、
   gate/up 各 48KB），TAE 输出 = `(q_a @ q_w^T) * s_w`，与 Python int8 参考一致到 1e-5。
2. **per-row quant 段**：own_quant `build_body(K, 1, bucket, fixed=False)` 直接可用；
   per-row 模式 B buffer 不使用，b0/b1 绑同一 GPR。dense int8 与 Python `round(f16(x)/s_a)`
   逐字节一致（0 差异），写出的 `a_scale`（f32）与 Python 完全一致。
3. **运行时 a_scale 读取（小技巧，零额外 GPR）**：`own_quant` 把 a_scale 写在 out 缓冲区
   `dense` 偏移处的槽位（字 K/4）。定量 scale 内核把该槽位当作"B buffer 的第 63 字"来读：
   `LD(0, 8, 17, K/4 - 63)`（v17 = B_base + 4*lane），复用 own_quant fixed 模式的两条
   `SH(0x80,1)` 把 lane63 广播，再做 f32 `mul` in-place（b0=b1/…：b0=b2=输出 buffer，
   b1=A buffer，即只多用一个**已存在**的 GPR，不新增）。
4. **VPU 单段寻址上限（耗时最多的坑）**：想用 LD/ST 的 `word_off`（imm[31:16]）给大 buffer
   的后续 chunk 加 1024 字偏移 —— 实测 **不生效**：`word_off` 只到 0x3FF 有效（1024 字时该段
   变成空操作），且用寄存器地址 `v28 = v1 + 4096` 也失败（每个 ACU/VPU 调用的可见 L1 窗口只
   覆盖该调用的 chunk，越界地址读不到/写不回，并可能污染其它数据）。扫描实验：
   `data_off=0` 会重复缩同一段，`256/512` 只覆盖 chunk0 的部分，`1024` 完全无效果。
   → **一个 bin1024 VPU 段只能处理同一 buffer 的前 1024 f32**。
5. 因此本轮的 scale 段只覆盖每个输出的前 1024 f32：**K/V/O/D 是 1024 f32，全量完成**；
   Q（2048）只完成前半，G/U（3072）只完成前 1/3；其余 chunk 在板上为 raw（= ref/s_a），
   比对脚本按 chunk 分别核对（raw chunk 与 Python raw 参考一致到 1e-5），
   FP32 relL2 列已给出 Python 补乘后的等效值。**这不是精度问题，是 GPR/寻址预算问题**（见 §5）。

## 5. 下一步（按优先级）

1. **大输出（Q 2048 / G 3072 / U 3072 f32）的 a_scale 落地**（两条路，推荐第二条）：
   - (a) 给每个 chunk 加一个 buffer view（测试/运行时传同一分配的不同偏移指针）+ 独立 GPR：
     需 +1(Q) +2(G) +2(U) = **+5 GPR**；当前 29/29 已满，需先腾出 5 个：把 V 输出复用 A_attn
     buffer（重排：先 quant(attn)→O→quant(h)→Q,K,V，省 1）、合并 VPU ro（想个办法让
     K=1024 quant 也用 bin1024，省 1）、或减少权重/ro（不可行）。不推荐。
   - (b) **把 a_scale 融进下一级 VPU 算子**（推荐，且不占 GPR）：
     Q → qknorm+rope 段读 A_h 槽位乘 s_a1；G/U → silu 段读 buf0 槽位乘 s_a3（f32 输入或先
     f32*f16 转换）；O/D → add_rmsnorm 段读对应槽位乘 s_a2/s_a4。VPU 段实测仅 ~9 µs/段，
     融合还能省掉 7 个 scale 段（~62 µs/层）。
2. **K=3072 的 per-row quant 段**：own_quant K=3072 是 `packed` shape（bucket 8192），
   super_emit 的 `load_vpu` 目前只支持 bin 形状；需要把 `build_packed_kernel_ext` 的
   image/cmd/rodata 路径接进 `load_vpu`（或沿用 K=1536×2 分块量化再拼接）。本轮把 A_act
   以 Python 预量化（dense int8 + 槽位 s_a4）喂入，数值链路已验证。
3. **silu + add_rmsnorm（真实 f16 输入/输出）**：
   - G/U → 需 3072 f16=6144B > 4096B（bin 最大 4096B）；`own_kernels.SILU` 支持 packed 2048/4096
     桶，同样需要 packed 路径；先用 1024 f16 切片（bin512，已验证）做过渡。
   - add_rmsnorm（residual + rmsnorm）需 2 个新 buffer（x f32/f16、x1 f32），GPR 会超；
     与 (b) 融合方案一起盘：把 O/D 的 scale 融进 add_rmsnorm，并复用已死 buffer。
4. **attention（qknorm/rope/softmax/PV）+ residual**：均尚未接入，是 19ms/28 层的下一个大头。
5. **19ms 预算现状**：17 段 0.598 ms/层（≈16.7 ms/28 层，不含 attention、qknorm、rope、
   silu、rmsnorm、residual）。其中 7×TAE mm + 3×quant = 0.536 ms（约 0.48 ms 是 7 个 mm），
   VPU 段仅 ~9 µs/段 —— **VPU 段开销极小，GPR/寻址和 TAE mm 是主要成本**；后续若 TAE
   每个 mm ~68 µs 是硬底，7 个 mm 已 ~0.48 ms，需要靠减少 mm 次数（如 QKV 合并成一次
   K=1024,N=4096、gate/up 合并成一次 N=6144）来给 attention/VPU 留预算。

## 6. 局限

- 单 token（prompt 最后一 token，FP32 参考）、单层（layer 0）；未接 attention/residual。
- Q 的 [1024:2048] 和 G/U 的 [1024:3072] 在板上是 raw（未乘 s_a），比对时在 Python 中补乘；
  K/V/O/D 全量在任务内完成。
- A_act（down 的 A）与 a_scale4 由 Python 写入；h/attn/h2 的 per-row quant 在任务内完成。
- image 479 KB（17 段），未测更大 image 的加载/稳定性边界；`~/super3` 与 `~/s600-ops`
  分开，不干扰 fd2 的板端测试。
