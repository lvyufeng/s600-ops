# A3 发布包（s600-ops v0.3.0）整理说明

本文件记录 `examples/qwen3_a3/` 与相关 builder 的整理内容、验证结果和剩余风险。
（内部记录用中文；对外文档见 `examples/qwen3_a3/README.md`（英文）与 `MANIFEST.json`。）

## 1. 交付物

- `examples/qwen3_a3/models/`：6 个 release 模型 + 3 个权重/标定夹具
  - `a3qkv8s_k`（P'，17 段/19 bufs/25 GPR/225,280 B）、`a1q4b`（A1，7 段/10 bufs/17 GPR/159,744 B）、
    `a2qk4a`（A2，8 段/15 bufs/17 GPR/122,880 B）、`a3_t1`（10 段/14 bufs/180,224 B）、
    `a3_t2`（27 段/26 bufs/294,912 B）、`a3_t3`（23 段/23 bufs/315,392 B）
  - `qktab.bin`（7,340,032 B = 28×64×[qtab 2048|ktab 2048] f16）、`a3_sK.bin`、`a3_sV.bin`（各 896 B，f32[28][8]）
- `examples/qwen3_a3/MANIFEST.json`：每个文件 sha256/大小、模型角色/IO/alias、构建命令、权重布局、限制
- `examples/qwen3_a3/README.md`（英文）：概览、数据流、接口、重建、权重布局、板测、限制
- `examples/qwen3_a3/tools/`：参考实现与校验脚本（`taskA_real_ref_qk4.py`、`a3_a1q4_ref.py`、`a3_a1q4_cmp.py`、
  `check_a3qkv8s.py`、`prep_a3qkv8s_in.py`、`make_manifest.py`）
- `kernels/tae/emit/super_sim/`（收敛后的生产 builder + 描述符 + 校验参考）
- `docs/dev/a3/`：原有 4 份报告 + 本文件 + `A3_BOARD_TESTS.log` + `raw/`（旧报告与 `test_tae_a3.c` 归档）

## 2. super_sim 文件清单（保留 / 删除 / 合并）

### 保留（生产链）
| 文件 | 作用 |
|---|---|
| `build_qwen3_a3.py` | **统一入口**：一键重建 6 个 release 模型（`--models p,a1,a2,t1,t2,t3|all`），`--legacy` 出回退三联件，`--verify` 逐字节比对 |
| `build_a3qkv8s.py` | P' builder（`--k` 出 `a3qkv8s_k`；`--no-k` 出旧 `a3qkv8s`） |
| `build_taskA1_qk4.py` | A1 builder（`a1q4b` 默认 / `a1q4` 旧版带 k 路径；`_bint/concat_tpl/amax_tpl` 已内联，不再依赖 `build_taskA1.py`） |
| `build_taskA_qk4.py` | A2 builder（`--variant a2qk4a` 默认 / `a2qk4` 旧版；合并了原 `build_taskA_qk4a.py`；自带 packed-4096 loader，`bmm_seg_desc.json` 内置默认路径） |
| `build_repack.py` | 库：`repack_tpl('hi'/'lo')`（A1 使用）；删掉旧 QK3 `copy_tpl/P8/QK_PERM/main` |
| `mk_a3.py` | 库：`comb_f32_tpl/stage2_tpl/scale_to_f16_tpl/split_row/patch_meta/RD`；删掉旧 proj 模型与 `/tmp` 硬编码 |
| `mk_seq6.py` | 库：`add_f32_tpl/cast_f32_f16_tpl/gen_gateup_chunks/gen_down_chunks/split_row/wfile`（T2/T3 使用）；删掉旧 seq6 模型、缺失的 `mk_a2post_seq5` 依赖、`/tmp` 硬编码 |
| `mk_a3_full.py` | T1/T2/T3 builder（`--out/--models/--weights/--acts`；不传权重也能出模型；新增写 `bufroles.txt`） |
| `gen_a3v2.py` | 2-term 激活量化模板库（修掉 `/home/lvyufeng/...` 绝对 REPO） |
| `bmm_seg_extract.py` | 从 `src/tae/tae_bmm_i8_data.c` 提取 TAE 段描述符 → `bmm_seg_desc.json`（默认输出目录改为本目录） |
| `qk4_extract.py` | 从 `kernels/tae/ir_bmm/bmm64_m1_k128_n64.ir` 提取 QK4 描述符 → `qk4_desc.json`（默认路径改对） |
| `qk4_desc.json`、`bmm_seg_desc.json` | 内置描述符（各自生成器重跑逐字节一致） |
| `taskA_real_ref_qk4.py` 等 5 个校验脚本 | 已移入 `examples/qwen3_a3/tools/` 并去掉 `/tmp`、`/home/...` 硬编码（权重根由参数/`A3_WEIGHTS_DIR` 给出） |

### 删除（实验/坏件/重复）
- 实验/坏件：`a1q4p` 相关（`params_tpl`、`sk`/`params_qk` 分支；`build_taskA1_qk4.py` 内已删）、`a1k` 分支、
  `build_taskA_fused.py`（融合 A'，VPU 不能散写 qk_b/pv_b，已放弃）、`build_taskA.py`（旧 QK3）、
  `build_a3_taskp.py`、`build_attn_fusion.py`、`mk_a3_proto.py`、`mk_seq6_chunked_splitk.py`、
  `mk_a2p1_3term_f16_static_sA.py`、`build_taskA_qk4a.py`（并入 `build_taskA_qk4.py --variant a2qk4a`）、
  `taskA_real_ref.py`（与 `_qk4` 版完全相同，保留 `_qk4`）、`taskA_ref.py`、`qwen_sim.py`、`attn_i8_scales.*`、
  `calibrate_scales.py`、`make_real_attn_inputs.py`、旧分析脚本（`a3_ref*.py`、`a3_compare*.py`、`a3_a1_ref.py`、
  `a3_a1_cmp.py`、`analyze_real_kv.py`、`cmp_*.py`、`dump_real_kv.py`、`export_task2_layers.py`、
  `gen_real_*.py`、`s600_attn_i8_ref.h`、`task2_*.txt/json`、`run_a1q4.sh`）
- 重复描述符/加载器：`bmm_seg_extract_qk4.py`（与 `bmm_seg_extract.py` 完全相同，删；A2 改 import `bmm_seg_extract`）；
  `build_taskA_qk4.py` 里原全局 monkeypatch loader 收敛为类级 `BmmSuperEmitter.load_vpu_packed = load_vpu_packed2`
  （只影响 A2，不再污染 P'/T1-T3 的 emit）
- 报告归档：`super_sim/REPORT_ATTN_FUSION.md`、`REPORT.md`、`REPORT_REAL_LAYER*.md` → `docs/dev/a3/raw/`；
  `super_sim/test_tae_a3.c` → `docs/dev/a3/raw/`

### 修复的绝对路径
- `gen_a3v2.py`：`REPO='/home/lvyufeng/Project/s600/s600-ops'` → 相对本文件推导
- `mk_a3.py` / `mk_seq6.py`：`/tmp/s600ops_a2task2`、`/tmp/a2runner/emit_local`、`/tmp/s600ops_quant/v2`、`/tmp/s5out`、
  `/tmp/a2real`、缺失的 `mk_a2post_seq5`/`gen_a2v2` → 全部去掉；`RD` 由 `H.RD` / `--weights` 传入，权重写手在无权重时为 no-op
- `mk_a3_full.py`：`sys.path.insert(0,'/tmp')`、`/tmp/a3_out`、`H.RD` → CLI `--weights/--acts`，模型文件与权重无关
- `build_taskA_qk4.py`：`BMM_DESC=/tmp/a2bmm_c/...`、`QK4_DESC`、`out_root=/tmp/...` → 默认取本目录内置描述符与 `--out`
- `build_taskA1_qk4.py`：去掉 `/tmp`、`build_taskA1` 依赖；`build_repack.py` 默认输出/`/tmp` 路径去掉
- 校验脚本：`/tmp/a3weights`、`/tmp/a2fd3/a3p_test`、`~/...` → 参数/`A3_WEIGHTS_DIR`
- `super_emit.py`：`load_vpu_packed` 对 ≥16 KB 桶补上无 `0x3f800000` 填充时的回退（`text_end=old_tpl`），
  保持与旧构建相同的 arg 映射（`{2:b0,4:ro,5:b1,6:b2}`）；新增 `buf_off`/`buf_size_override`/memspace `delta` 支持与
  `build_taskA_qk4.py` 的类级 loader 配合，保证所有已发布模型字节不变

## 3. 统一入口与重建一致性

```sh
python3 kernels/tae/emit/super_sim/build_qwen3_a3.py --out /tmp/qwen3_a3_build --verify
```

本机与板端（干净拷贝）均验证：
```
VERIFY a3qkv8s_k: 8 files byte-identical
VERIFY a1q4b: 6 files byte-identical
VERIFY a2qk4a: 7 files byte-identical
VERIFY a3_t1: 8 files byte-identical
VERIFY a3_t2: 8 files byte-identical
VERIFY a3_t3: 8 files byte-identical
```
`--legacy` 重建的 `a3qkv8s` / `a1q4` / `a2qk4` 也与 fd2/lead 手上的旧构建逐字节一致
（`a3qkv8s` 对 `/tmp/a3fd/a3models/a3qkv8s`、`a1q4` 对 `a3_a1`、`a2qk4` 对 `a3_a2` 全部文件 0 差）。
`qk4_extract.py` / `bmm_seg_extract.py` 重跑生成的 `qk4_desc.json` / `bmm_seg_desc.json` 与仓库内置文件逐字节一致。
`tools/make_manifest.py --check` 通过。

重建中的两处"坑"（已解决，记录备查）：
1. 旧 T1-T3/a3qkv8s 是在 `mk_a3` 的 `/tmp` 路径下用旧 `super_emit` 构建的（base loader 对 16 KB 桶用
   `{2:b0,4:ro,5:b1,6:b2}` 映射）；A1/A2 在 a2hybrid 树里用自己的 ≥4096 loader（`{2:b0,4:b1,5:b2}`）。
   若把新映射放进 base loader，T1-T3/a3qkv8s 的 `comb_f32` 段里 4 字节"死参数"（arg4，模板不使用 B 输入）
   会从 `...0004` 变成 `...000X`（image 差 4/24/12/16 字节）。为保持已发布/已验证模型字节完全不变：
   base loader 保持旧映射，A2 builder 用类级 loader 装新映射。
2. 给 T1/T2/T3 补了 `bufroles.txt`（旧模型没有），使 6 个模型都能用通用 `test_fusion_task[_alias]` 跑；
   FD 对 T1-3 不读 bufroles（固定索引），不受影响（已板测确认）。

## 4. 板端验证（完整日志见 `A3_BOARD_TESTS.log`）

- `make -j4` + 4 个驱动：编译通过（仅警告）
- 6 模型通用 runner（200 iters，sync）：P' 0.3600、A1 0.2974、A2 0.2739、T1 0.3264、T2 0.4327、T3 0.4371 ms
  （sync 路径含每次 ~70-80 µs host wait；端到端走 async）
- `test_bmm_seg`：QK / PV / QK+PV 全部 **BIT-EXACT**（167.84 / 164.45 / 179.45 µs）
- `test_tae_bmm_i8`（bmm_tiling i8_2term fixtures）：**PASS**（与 REPORT_BMM_I8 数字一致）
- 现有 FD（boards 上的 torchfl 构建）+ 发布树模型端到端：
  - **DEC24 tok 389，24/24 tokens 与发布前一致，51.16 ms/step**（发布前 50.91–50.98 ms；板载波动 ±0.3 ms）
  - 日志：`qktab=loaded`、`kn from P'`、`async=1 pathA(ev-p)`、`A1=ok A2=ok wired=1`
  - S6 28 层漂移：**X2 max 5.158e-03 / last 3.272e-03，HN max 4.725e-03**，与发布前**逐位一致**
  - FD 读 `qktab.bin`/`a3_sK.bin`/`a3_sV.bin` 均指向发布包（`_QKTAB/_SK/_SV`），确认模型包自洽

## 5. 剩余风险 / 未做项

1. **权重夹具不在仓库**：`qkv/`（228 MB）、`w2/`（~650 MB）、`norm/`（除 a3_sK/a3_sV/final_norm 外的逐层 norm fixtures）
   体积大，未入库；`MANIFEST.json`/README 只给出布局与来源说明（见 `tools/qwen3/README.md`）。
   `qktab.bin`（7.3 MB）与 `a3_sK/a3_sV` 已随包；`qktab.bin` 依赖 Qwen3-0.6B 的 rope 代码生成，若模型/RoPE 参数改变需重导。
2. **FD 侧代码不在本仓库**：本次只交付 kernel 模型 + 本仓库改动；torch_fl 的 A3 路径（`s600_full_device.cc` 补丁、
   `dec_tok_a3.py` 等）仍在 fd2 的工作树/补丁里，由 lead/fd2 在 PR 提交；本仓库的端到端验证用的是板上已有 FD 构建。
3. **T1/T2/T3 的 `bufroles.txt` 为新增**：FD 不使用；若有其它工具假定旧文件集（无 bufroles）需注意。
4. **`a2qk4a` 的 ATT 槽 ≥6 KB 约定**（hi 段 calls k=2,3 的 guard 写落在 attn+4096..6143）：驱动若只留 4 KB 会越界；
   README/MANIFEST 已写明。
5. **legacy 三联件**（a3qkv8s/a1q4/a2qk4）只在本地与 fd2 旧构建做过字节对比，未单独上板重跑；
   它们的已验证数值见内部报告 `bench/full_device/PARALLEL_ROUND6.md` 与 `a3/taskA/REPORT_A2_HYBRID.md`。
6. **`super_emit.load_vpu_packed` 的双路径**（base 旧映射 vs A2 类级新映射）是一个已知的历史包袱；注释已写清，
   若未来把 T1-T3/P' 的 comb 段也切到显式 `{2:b0,4:b1,5:b2}` 映射，需要重生成其模型并重新板测，届时可删掉 base 旧映射。
7. `docs/sdk.md`、`tools/qwen3/` 未改动（按要求）。
