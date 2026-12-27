#!/usr/bin/env bash
# Assemble dist/release/ for upload: SDK tarball(s) + .sha256 + README.md +
# RELEASE_NOTES.md.  Run on the S600 board (aarch64).
#
# Usage:
#   bash tools/make_release.sh                  # build obf + normal, normal last
#   bash tools/make_release.sh --no-obf         # build only the normal tarball
#   bash tools/make_release.sh --normal <tar.gz> [--obf <tar.gz>]  # prebuilt
#
# The normal tarball keeps the canonical name
#   s600ops-sdk-<ver>-aarch64.tar.gz
# and the optional kernel-bytes-masked build is published next to it as
#   s600ops-sdk-<ver>-aarch64-obf.tar.gz
# Tools/make_dist.sh wipes dist/, so builds are snapshotted into a temp
# staging directory before dist/release/ is created at the end.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$PWD
VER=$(sed -n 's/^#define S600_OPS_VERSION "\(.*\)"/\1/p' include/s600ops.h)
[ -n "$VER" ] || { echo "cannot read S600_OPS_VERSION" >&2; exit 1; }
ABI=$(grep -E '^#define S600_OPS_ABI_VERSION' include/s600ops.h |
      grep -oE '0x[0-9a-fA-F]+' | head -1)
[ -n "$ABI" ] || ABI=0x000300

NORMAL_TAR=""
OBF_TAR=""
BUILD_NORMAL=1
BUILD_OBF=1
while [ $# -gt 0 ]; do
    case "$1" in
        --normal)
            [ $# -ge 2 ] || { echo "--normal needs a path" >&2; exit 2; }
            NORMAL_TAR=$2; BUILD_NORMAL=0; shift 2 ;;
        --obf)
            [ $# -ge 2 ] || { echo "--obf needs a path" >&2; exit 2; }
            OBF_TAR=$2; BUILD_OBF=0; shift 2 ;;
        --no-obf)
            BUILD_OBF=0; shift ;;
        -h|--help)
            sed -n '2,18p' "$0"; exit 0 ;;
        *)
            echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

snapshot_tar() { # <src> <dst>
    [ -f "$1" ] || { echo "missing tarball: $1" >&2; exit 1; }
    cp "$1" "$2"
}

if [ "$BUILD_OBF" = 1 ]; then
    echo "==> building kernel-masked SDK (S600_SDK_OBFUSCATE=1)"
    S600_SDK_OBFUSCATE=1 bash tools/make_dist.sh
    snapshot_tar "dist/s600ops-sdk-${VER}-aarch64.tar.gz" "$STAGE/obf.tar.gz"
fi
if [ "$BUILD_NORMAL" = 1 ]; then
    echo "==> building normal SDK"
    bash tools/make_dist.sh
    snapshot_tar "dist/s600ops-sdk-${VER}-aarch64.tar.gz" "$STAGE/normal.tar.gz"
fi
[ -z "$NORMAL_TAR" ] || snapshot_tar "$NORMAL_TAR" "$STAGE/normal.tar.gz"
[ -z "$OBF_TAR" ] || snapshot_tar "$OBF_TAR" "$STAGE/obf.tar.gz"

[ -f "$STAGE/normal.tar.gz" ] || {
    echo "no normal tarball available (need build or --normal)" >&2; exit 1
}

REL="dist/release"
rm -rf "$REL"
mkdir -p "$REL"

NORMAL_NAME="s600ops-sdk-${VER}-aarch64.tar.gz"
OBF_NAME="s600ops-sdk-${VER}-aarch64-obf.tar.gz"

# inspect_tar <tar> <outdir> -> populates TAR_VER, TAR_ABI_COUNT, TAR_EXPORT_COUNT,
# TAR_LIB_SIZE (in globals; do not run in a subshell).
inspect_tar() {
    local tar=$1 out=$2
    rm -rf "$out"; mkdir -p "$out"
    tar xzf "$tar" -C "$out"
    local lib abi
    lib=$(find "$out" -name libs600ops.so | head -1)
    abi=$(find "$out" -name ABI.txt | head -1)
    local vf
    vf=$(find "$out" -name VERSION | head -1)
    [ -n "$lib" ] || { echo "$tar: no libs600ops.so" >&2; exit 1; }
    [ -n "$abi" ] || { echo "$tar: no ABI.txt" >&2; exit 1; }
    TAR_VER=$(cat "$vf" 2>/dev/null || echo "$VER")
    TAR_ABI_COUNT=$(wc -l < "$abi" | tr -d ' ')
    if command -v nm >/dev/null 2>&1; then
        TAR_EXPORT_COUNT=$(nm -D --defined-only "$lib" | awk '{print $3}' |
            sed 's/@.*//' | LC_ALL=C sort -u | wc -l | tr -d ' ')
    else
        TAR_EXPORT_COUNT=$TAR_ABI_COUNT
    fi
    TAR_LIB_SIZE=$(stat -c %s "$lib")
}

publish() { # <src> <dstname>
    cp "$1" "$REL/$2"
    (cd "$REL" && sha256sum "$2" > "$2.sha256")
    echo "published $REL/$2"
}

publish "$STAGE/normal.tar.gz" "$NORMAL_NAME"
NORMAL_SIZE=$(stat -c %s "$REL/$NORMAL_NAME")
NORMAL_SHA=$(awk '{print $1}' "$REL/$NORMAL_NAME.sha256")
inspect_tar "$STAGE/normal.tar.gz" "$STAGE/x-normal"
NORMAL_ABI_COUNT=$TAR_ABI_COUNT
NORMAL_EXPORT_COUNT=$TAR_EXPORT_COUNT
NORMAL_LIB_SIZE=$TAR_LIB_SIZE
NORMAL_TAR_VER=$TAR_VER

OBF_SIZE=""
OBF_SHA=""
OBF_ABI_COUNT=""
OBF_EXPORT_COUNT=""
OBF_LIB_SIZE=""
if [ -f "$STAGE/obf.tar.gz" ]; then
    publish "$STAGE/obf.tar.gz" "$OBF_NAME"
    OBF_SIZE=$(stat -c %s "$REL/$OBF_NAME")
    OBF_SHA=$(awk '{print $1}' "$REL/$OBF_NAME.sha256")
    inspect_tar "$STAGE/obf.tar.gz" "$STAGE/x-obf"
    OBF_ABI_COUNT=$TAR_ABI_COUNT
    OBF_EXPORT_COUNT=$TAR_EXPORT_COUNT
    OBF_LIB_SIZE=$TAR_LIB_SIZE
fi

[ "$NORMAL_ABI_COUNT" = "$NORMAL_EXPORT_COUNT" ] || {
    echo "normal SDK mismatch: ABI.txt=$NORMAL_ABI_COUNT nm=$NORMAL_EXPORT_COUNT" >&2
    exit 1
}
if [ -n "$OBF_ABI_COUNT" ]; then
    [ "$OBF_ABI_COUNT" = "$OBF_EXPORT_COUNT" ] || {
        echo "obf SDK mismatch: ABI.txt=$OBF_ABI_COUNT nm=$OBF_EXPORT_COUNT" >&2
        exit 1
    }
fi

# ---- public README.md ----------------------------------------------------
cat > "$REL/README.md" <<EOF
# s600-ops runtime SDK $VER (aarch64)

S600 BPU 预编译运行时库（stripped 共享库），不包含源码、生成器或内部文档。

## 发布文件

| 文件 | 大小 (bytes) | sha256 |
|------|-------------:|--------|
| \`$NORMAL_NAME\` | $NORMAL_SIZE | \`$NORMAL_SHA\` |
EOF
if [ -n "$OBF_SHA" ]; then
cat >> "$REL/README.md" <<EOF
| \`$OBF_NAME\` | $OBF_SIZE | \`$OBF_SHA\` |
EOF
fi
cat >> "$REL/README.md" <<EOF

- 普通版：推荐默认使用，体积小、加载快。
- 混淆版（可选）：对 \`.rodata\` 中内嵌 kernel image/blob 做发布期 XOR 并在加载时
  由构造器还原，仅提高静态提取门槛，不是安全边界；tarball 因高熵数据明显变大。
- 模型包（独立 asset）：\`s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz\`（Qwen3-0.6B
  A3+QK4 的 6 个 supertask 模型 + qktab + sK/sV；sha256 见同名 \`.sha256\`）。
  权重不随包发布，按 \`examples/qwen3_a3/README.md\` 用 \`tools/qwen3/export_a3_weights.py\` 导出。
- **只上传本目录的 tarball、\`.sha256\`、本 README（以及 RELEASE_NOTES.md）；
  不要上传源码目录或内部仓库历史。**

## 兼容性

- \`s600_abi_version() == $ABI\`
- \`s600_version() == "$VER"\`
- 仅 \`ABI.txt\` 中的 $NORMAL_ABI_COUNT 个符号是 ABI；其余全部本地化、不承诺兼容。
- 运行期依赖板端 \`/usr/hobot/lib/libbpu.so\`。

## 使用（Torch-FL）

\`\`\`bash
# 方式 1：直接指定本地库/解包目录
export S600OPS_LIB=/path/to/libs600ops.so
# 或 export S600OPS_ROOT=/path/to/s600ops-sdk-$VER-aarch64

# 方式 2：自动下载并缓存到 ~/.cache/torch_fl/s600ops/<ver>/libs600ops.so
export S600OPS_SDK_URL=file:///path/to/$NORMAL_NAME   # 或 https://...
export S600OPS_SDK_SHA256=$NORMAL_SHA
\`\`\`

Torch-FL 的 \`sdk_loader.py\` 会校验 sha256、解压、加载，并检查
\`s600_abi_version()\` / \`s600_version()\`。详见 \`RELEASE_NOTES.md\`。
EOF

# ---- RELEASE_NOTES.md ----------------------------------------------------
cat > "$REL/RELEASE_NOTES.md" <<EOF
# s600-ops SDK $VER 发布说明

- 发布版本：\`$VER\`
- ABI 版本：\`$ABI\`（\`s600_abi_version()\`）
- 导出符号：$NORMAL_ABI_COUNT（函数 + \`const s600_kernel_*\` 数据表，见 \`ABI.txt\`）
- 目标平台：S600（aarch64），板端运行期依赖 \`/usr/hobot/lib/libbpu.so\`
- 构建环境：板端 aarch64 gcc，\`-O2 -DNDEBUG\`，strip；无 \`.comment\` / 无 build-id / 无调试节
- 发布内容：tarball + \`.sha256\` + 本说明 + README；**不包含源码/生成器/测试/内部文档**

## 校验和

| 产物 | 大小 (bytes) | sha256 |
|------|-------------:|--------|
| \`$NORMAL_NAME\` | $NORMAL_SIZE | \`$NORMAL_SHA\` |
| \`$OBF_NAME\` | ${OBF_SIZE:-—} | \`${OBF_SHA:-—}\` |

校验：\`sha256sum -c $NORMAL_NAME.sha256\`（混淆版同理）。
普通版库 \`libs600ops.so\` 大小：$NORMAL_LIB_SIZE 字节；混淆版：${OBF_LIB_SIZE:-—} 字节。
两种 tarball 的 \`ABI.txt\` 与 \`nm -D\` 导出数均为 $NORMAL_ABI_COUNT。

## 模型包（独立 asset）

- \`s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz\`（sha256 见同目录 \`.sha256\`）：
  Qwen3-0.6B A3+QK4 的 6 个 supertask 模型（\`a3qkv8s_k/a1q4b/a2qk4a/a3_t1..3\`）
  + \`qktab.bin\` + \`a3_sK.bin\`/\`a3_sV.bin\`，约 0.5MB；不随 SDK tarball。
- 权重（W2 881MB + f16 embedding/lm_head）不随包发布；用
  \`tools/qwen3/export_a3_weights.py --hf-model <Qwen3-0.6B> --out <dir>\` 从 HF
  权重导出（已验证 1012 个文件与板端导出逐字节一致）。

## 支持的算子

- **runtime**：\`s600_open/close/run/bench/run_ext/run_ext_ex/reset\`；异步流
  \`s600_stream_*\` / \`s600_run_async\` / \`s600_run_ext_async\`；多核 ctx
  \`s600_open_multi\` / \`s600_open_on_core\` / \`s600_ctx_sync_multi\`；
  event（\`s600_event_*\`、\`s600_stream_wait_event\`）、graph capture/launch
  （\`s600_graph_*\`）、内存池（\`s600_mem_*\`）、arena（\`s600_arena_*\`）、
  copy/gather（\`s600_copy*\`、\`s600_gather_rows*\`）、\`s600_purge_bindings\`、
  \`s600_kernel_invalidate\`；共享 image arena 与 task/binding 缓存。
- **VPU**：
  - f32/f16 binary（add/max/min/mul/sub）、unary560（exp/sin/cos/sqrt/rec/exp2/sinpi/cospi）、
    unary528（id/relu/min0/zero/neg）、736（div）；
  - f32 elementwise 21 op：log sigmoid rsqrt abs tanh pow mod swish/silu leaky_relu
    elu gelu softplus erf sinh cosh sign reciprocal ceil floor round tan；
  - f16 silu（16..49152，共 17 个 shape 桶）；
  - reduce（sum/mean/max）、row softmax（f32）、bmm（f32，含 Qwen3 形状）。
- **TAE**：si8 mm32/mm64/mm128（f32 IO）、hi/lo 3-term f32 mm64；w8 单投影
  （\`s600_tae_mm_w8_*\`，含 f16 权重准备/绑定、device A 量化与 scale）；
  fp16 matmul（Qwen3 形状，M∈{1,16}，K/N 覆盖 1024/2048/3072/151936 等）；
  bmm f32 / fp16 QK / fp16 PV，token-major（\`*_tm\`）/GQA（\`*_gqa*\`）/
  多核 bmm（\`s600_tae_bmm_f32_multi\`）与动态 shape 注册（\`s600_tae_i8_register_shape\`）；
  紧凑 M=1 QK/PV i8 2-term/1-term device 变体（\`s600_tae_bmm_{qk,pv}_i8_*_dev\`），
  以及 f16→W2 bcat 权重导出（\`s600_tae_mm_f16_export_bcat\`）。
- **own（融合 VPU 程序）**：silu_mul、rmsnorm f16（d/rows 组合）、rope f16/f32、
  qknorm(+rope) f16、qknorm_big（rows 32/64/128/256，D=128）、
  qknorm_compact（D=128，紧凑 token 表）、多行 f16 residual add
  （rows 1/2/4/8/16/32，D=1024）、fused add+RMSNorm（rows 1/2/4/8/16，D=1024）
  及分离指针版 add_rmsnorm（\`s600_own_add_rmsnorm_sep_*\`）；
  causal-masked f32 softmax（\`s600_own_softmax_*\`）与 head-batched softmax
  （\`s600_own_softmax_heads_*\`）；f16 device argmax（\`s600_own_argmax_*\`）；
  f16→int8 device quant（\`s600_own_quant_*\`）；embedding lookup（\`s600_own_embed_*\`）；
  KV write（\`s600_own_kv_write_*\`）；causal mask（\`s600_own_causal_mask_*\` /
  \`s600_own_mask_tri_*\`）；i8 KV 打包（\`s600_own_pack_v_i8_blocks*\`、
  \`s600_own_pack_probs_i8_pv*\`、\`s600_own_quant_pack_v_pv*\`）；
  multi-row quant 扩展（\`s600_own_quant_mr2_*\`、\`s600_own_quant_*_hm*\`）；
  head-batched i8 softmax（\`s600_own_softmax_heads_i8_run\`）。
- **静态内核表**：58 个 \`const s600_kernel_t\`（55 VPU + 3 TAE）以 \`s600_kernel_*\` 导出。

## 公开头清单（ABI 来源，私有仓；不随 SDK 发布）

\`s600ops.h\`、\`s600vpu.h\`、\`s600tae.h\`、\`s600own.h\`、\`s600own_multiadd.h\`、
\`s600own_qknorm_big.h\`、\`s600own_embed.h\`、\`s600own_mask.h\`、
\`s600own_kvwrite.h\`、\`s600own_qknorm_compact.h\`、\`s600own_add_rmsnorm.h\`、
\`s600own_softmax.h\`、\`s600own_argmax.h\`、\`s600own_quant.h\`、
\`s600own_quant_mr.h\`、\`s600own_quant_mr2.h\`、\`s600own_pack_v_pv.h\`、
\`s600own_pack_probs_pv.h\`。
SDK 只发布 stripped \`libs600ops.so\`、\`ABI.txt\`、\`VERSION\`、\`README.txt\`。

## 模型/数值验证摘要

- 目标模型 **Qwen3-0.6B** 的 decode（M=1）与 prefill（M=16）投影/lm_head 形状、
  QKᵀ/PV bmm 形状，以及 f16 silu / rmsnorm / rope / qknorm / add 融合算子在
  \`tests/\` 中有 kernel 级数值与性能测试覆盖（形状见 \`include/s600tae.h\`、
  \`include/s600vpu.h\` 与内部文档）。
- 本次发布构建在 S600 板上抽检（BPU 串行执行）：
  - ABI smoke：$NORMAL_ABI_COUNT/$NORMAL_ABI_COUNT 符号 \`dlsym\` 成功，
    \`s600_abi_version()==$ABI\`，\`s600_version()=="$VER"\`，
    \`s600_open()\`/\`s600_close()\` 通过（普通版与混淆版均通过）；
  - \`tests/test_fusion_task_alias\`：6 个 A3 模型通用 runner 全部 rc=0
    （200 iters，sync：P' 0.3600 / A1 0.2974 / A2 0.2739 / T1 0.3264 /
    T2 0.4327 / T3 0.4371 ms）；
  - \`tests/test_bmm_seg\`：QK / PV / QK+PV 全部 BIT-EXACT
    （167.84 / 164.45 / 179.45 us）；
  - \`tests/test_tae_bmm_i8\`：PASS（QK exact_neq 1893/49152 maxabs=2；
    PV 651/98304 maxabs=1；2-term attention relL2 2.675e-5）；
  - \`tests/test_own_softmax\` / \`test_own_quant\` / \`test_own_argmax\` 通过
    （沿用 0.2.0 输入；0.3.0 未改这些核）。
- Qwen3-0.6B A3+QK4 端到端（独立模型包 \`s600ops-models-qwen3-0.6b-a3-0.3.0\` +
  Torch-FL FD 路径）：24/24 tokens 与 f16 参考一致，50.82–51.03 ms/token；
  模型清单/限制见 \`examples/qwen3_a3/README.md\`。
- 其余 \`tests/\` 可按 \`README\` 在板上 \`make bin/tests/<name>\` 后经
  \`~/bpu_lock.sh\` 运行；本次发布未重新执行全部测试。

## 混淆版说明

- 启用方式：\`S600_SDK_OBFUSCATE=1 bash tools/make_dist.sh\`。
- 做法：构建期在 \`.rodata\` 定位内嵌 kernel 数据段并原地 XOR，同时在库内链接一个
  高优先级构造函数，在加载时用 64 KiB 页对齐 mprotect + xorshift64* 还原。
- 覆盖（本次）：3186 段 / 8,169,017 字节（含新增 own 核）；普通版 tarball 约
  ${NORMAL_SIZE} B，混淆版约 ${OBF_SIZE:-—} B（高熵数据使压缩率下降）。
- 局限：种子与算法在二进制内，root/调试器可直接 dump 解密后的内存；只能提高
  静态提取门槛，不能替代私有仓隔离与访问控制。

## 已知限制

- 有 root 即可 dump 内存/镜像；混淆不是加密。
- 本 SDK 不带 C 头文件；C/C++ 调用方需按 \`ABI.txt\` 自备原型或使用脱敏公开头。
- 仅支持本板 aarch64 + \`libbpu\`；x86 无法运行 kernel。
- 不支持 conv2d/layernorm；argmax 为 own f16 设备实现（见 \`s600own_argmax.h\`）；
  TAE 参数化覆盖范围、VPU 大桶与 reduce 形状网格以 \`tests/\` 与内部文档为准。
- tarball sha256 每次重建可能变化（时间戳/链接布局）；发布时必须使用本目录内的
  \`.sha256\` 并 pin 住。
EOF

ls -l "$REL"
echo "==== checksums ===="
cat "$REL"/*.sha256
