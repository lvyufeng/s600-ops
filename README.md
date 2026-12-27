# s600-ops

Horizon S600 (J6P / BPU `b30p`) 的**板端原生算子库**：

- **零 hbdk / hbm / hbrt4**：构建期与运行期都不依赖它们，也不经过 x86 交叉编译；
- 在板子上用 aarch64 `gcc` 直接编译，链接 `libbpu`；
- 每个 kernel 是「blob + image + 补丁表」；image/blob 由**本仓库自己的生成器**从逆向得到的
  指令字表/结构化模型发射（cature 只作开发期 oracle，不随库发布）。

## 状态

| 模块 | 内容 | 状态 |
|---|---|---|
| **runtime** | `s600_open/close/run/bench/run_ext/reset`；blob 深拷贝回填（7 种 patch：core/addr/dev/host/imgdev/imghost/imgaddr）；image 分配；计时；ctx 缓存 task | ✅ |
| **VPU f32** | 小桶 `{8..1024}` 覆盖 40 个 op（binary/unary560/unary528/736 + 新 21 op）；**Qwen3 大桶** `{2048,3072,4096,6144,8192,12288,16384,24576,32768,49152}` 覆盖旧族 binary 5 op、div、unary560 5 op、neg、以及新 op `rsqrt/pow/swish`；新 21 op：`log sigmoid rsqrt abs tanh pow mod swish/silu leaky_relu elu gelu softplus erf sinh cosh sign reciprocal ceil floor round tan` | ✅ |
| **VPU f16** | binary `add max min mul sub`（16..2048，大桶 3072/8192/16384/32768/49152）；unary560 `exp sin cos sqrt rec exp2 sinpi cospi`（8..1024，大桶 2048/16384/49152）；**f16 silu**（Qwen3 MLP，16..49152 共 17 桶，融合 VPU 程序） | ✅ |
| **VPU reduce / softmax / bmm** | `s600_vpu_reduce_f32`（sum/mean/max，55 形状覆盖含 cols 64/128/1024 × rows 1/8/16/128/256 与 16/17/2048/272/512 额外形状）、`s600_vpu_row_softmax_f32`（cols≤64、任意 rows、融合 `sm.<R>x64` 单 dispatch、全 -inf 行→NaN）、`s600_vpu_bmm_f32`（Qwen3 四形状跨 batch 合并 + 零拷贝设备 staging，prefill 5 dispatch / decode 2–3 dispatch；通用小 M/K/N 回退）；全部 f32 计算在设备上（共 61 red + 5 sm 程序） | ✅ |
| **TAE int8 matmul** | 64×64×64 si8（f32 IO）；模板 mm32/mm64/mm128 si8；**hi/lo 3-term f32**（relL2 2.9e-5）；**参数化生成**：M=N=64、K=128n（K=256..1152 已验） | ✅ |
| **Python 绑定** | `python/s600ops`（ctypes；Kernel/Context/run/bench/run_ext/reset） | ✅ |
| **Torch-FL 集成** | PR [flagos-ai/Torch-FL#1168](https://github.com/flagos-ai/Torch-FL/pull/1168)：`FLAGOS_BPU_BACKEND=s600ops` 走本库（无 hbdk） | 已开 PR |

未做：conv2d / layernorm / argmax；TAE 非 64×64 形状；新 21 op 的 f16 版本；
一般 op N>49152（bmm 专用的 `binary.mul` 已扩到 131072）；未在 Qwen3 用到的 op 大桶（见 `docs/vpu.md` §1/§6）。

## Qwen3-0.6B A3+QK4 解码（0.3.0 新增）

- 6 个 supertask 模型（P' / A1 / A2 / T1–T3）+ `qktab`/`sK`/`sV` 位于
  `examples/qwen3_a3/models/`，用 `python3 kernels/tae/emit/super_sim/build_qwen3_a3.py --out DIR --verify`
  可逐字节重建；说明见 `examples/qwen3_a3/README.md`。
- 权重不随仓库发布：`python3 tools/qwen3/export_a3_weights.py --hf-model <Qwen3-0.6B> --out <dir>`
  从 HF 权重导出 W2/A3 QKV/norm/qktab（与板端导出 1012 个文件逐字节一致），详见
  `tools/qwen3/README.md`。
- 端到端结果（S600，单核，L≤64）：**50.82–51.03 ms/token**，24/24 tokens 与 f16 参考一致；
  需要 Torch-FL 的 `FLAGOS_S600_A3=1` 路径与模型包/权重布局；设计记录见 `docs/dev/a3/`。

## 构建与测试（在板子上）

```bash
make -j4                      # -> libs600ops.a / libs600ops.so
make bin/tests/test_runtime    # 编译单个测试
/tmp/bpu_lock.sh ./bin/tests/test_runtime   # 板端 BPU 任务请串行
```

测试一览（都要在板上跑）：

| 测试 | 覆盖 |
|---|---|
| `tests/test_runtime.c` / `test_runtime_ext.c` | runtime 拷贝路径 / 外部指针零拷贝 + 缓存复用 |
| `tests/test_vpu_f32.c` / `test_vpu_f16.c` / `test_vpu_shapes.c` | 旧 family（672/560/528/736、f16）与 8 桶 |
| `tests/test_vpu_ops.c` | 新 21 op × 8 小桶（168 程序） |
| `tests/test_vpu_large.c` | Qwen3 大桶 + f16 binary/unary + f16 silu（217 cases）+ 每桶耗时 |
| `tests/test_vpu_reduce.c` | 行 reduce（55 形状）+ 行 softmax（7 cases 含 safe 全 -inf + 2 设备内存）+ bmm（4 Qwen3 host/devmem + 1 通用 = 9）；共 73 cases，数值/耗时 |
| `tests/test_tae_si8.c` / `test_tae_shapes.c` / `test_tae_hilo.c` | TAE si8（mm32/64/128）、hi/lo 3-term |

从开发机同步到板子（避免把主机编译的 `.o` 带上）：

```bash
make clean
tar czf - . | sshpass -p sunrise ssh sunrise@192.168.100.167 \
  'rm -rf /tmp/so && mkdir -p /tmp/so && tar xzf - -C /tmp/so'
# 板上: cd /tmp/so && make -j4
```

板端依赖：`gcc`、`/usr/hobot/lib/libbpu`（`-lbpu`）、`/usr/hobot/include/hb_bpu.h`。

## 目录

```
include/s600ops.h      runtime C API（kernel 描述符 / 7 种 patch / run/bench/run_ext/reset）
include/s600vpu.h      VPU kernel API（静态 kernel + _make_n 参数化 + 桶查询）
include/s600tae.h      TAE kernel API（s600_tae_mm64_si8 / s600_tae_mm64_f32）
src/runtime.c          运行期实现
src/vpu/               VPU kernel 构造 + 生成数据（vpu_data.c 由 gen_vpu_self.py --emit-c 生成）
src/tae/               TAE kernel 构造 + 生成数据（tae_data.c 由 gen_tae.py 生成）
kernels/vpu/           VPU 生成器与逆向表（gen_vpu_self.py / vpu_tables.py / vpu_progs.py）
kernels/tae/           TAE 生成器与模型（gen_tae.py / mm64k.py / ir/*.ir / shape_model.py）
python/s600ops/        ctypes 绑定
tests/  examples/  docs/
```

## 文档

- [docs/runtime.md](docs/runtime.md)：runtime API、blob/image/patch 语义、与 `mk_run` 对应、限制
- [docs/vpu.md](docs/vpu.md)：VPU kernel 表、API/参数化、数值/性能、桶与槽位规则
- [docs/vpu_image_layout.md](docs/vpu_image_layout.md)：image/blob 逆向布局、自研生成器规则、坑位
- [docs/tae.md](docs/tae.md)：TAE API、构建、精度、性能、限制
- [docs/tae_acu_ir.md](docs/tae_acu_ir.md)：ACU IR、shape 字段模型、参数化生成

## 设计要点

1. **零 hbdk**：kernel 字节完全由本仓库的生成器发射（`kernels/vpu/gen_vpu_self.py`、
   `kernels/tae/gen_tae.py`）；生成器的数据是逆向得到的指令字表 / 结构化 IR。
2. **直接下发**：runtime 把 blob 回填地址后 `hb_bpu_task_alloc/pt_config/core_open/core_process`，
   不经过 hbm/hbrt4。
3. **补丁表**：blob 里需要回填的字段按 kind 声明（见 `include/s600ops.h`），
   包括 `S600_PATCH_IMGADDR = 6`（image host VA + delta，VPU 侧引用）。
4. **零拷贝**：`s600_run_ext` 接受调用方提供的 BPU 内存指针（`hb_bpu_mem_alloc` 分配的地址）。
   注意：Torch-FL 的 flagos 张量是 `hbUCPMallocCached` 内存，`hb_bpu_mem_device_iova` 解析不了，
   所以在 Torch-FL 后端里使用 `s600_run` 拷贝路径。

## 已知限制

- f16 unary（560）精度 ~3e-3（exp/sin/cos），对 CPU f16 可能超 1e-3 → Torch-FL 后端默认回退 reference；
- 新 21 op 无 f16 版本、不支持 4 槽混编（那是旧 family 的 672/560/528/736 才有的）；大桶要求 4 槽位 uniform，混编返回 -1；
- Qwen3 大桶/新 op/f16 silu 的覆盖是稀疏的：一般大桶只到 49152（bmm 专用 `binary.mul` 新增 65536/131072），且只扩 Qwen3 用到的 op 族；f16 silu 通过 `f16.unary560` + `silu`/`swish` 或 `f16.silu` 程序命中；
- reduce/softmax/bmm 是组合/调度层 API：reduce 只支持已捕获的 (kind,rows,cols) 网格（见 `docs/vpu.md` §2.4）；softmax 仅 f32、cols≤64（融合程序 R∈{1,8,16,128,256}，缺失回退 5 dispatch）；bmm 覆盖 Qwen3 四个形状和 `M*N` 可放进已捕获行桶的形状（prefill 5 dispatch、decode QKᵀ 2、decode PV 3；仅 `R==B*M*N` 走零拷贝 ext 路径）；
- N 上限：f32 1024、f16 binary 2048、f16 unary 1024（缺更多 ACU shape 类）；
- TAE 参数化目前只覆盖 M=N=64、K=128n 家族；其它形状仍需一份 IR/模板；
- conv2d / layernorm / argmax 尚未实现（reduce/softmax 已由上述 f32 API 覆盖）。
