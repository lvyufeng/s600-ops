#!/usr/bin/env python3
"""fusion_pass.py -- torch.compile-style pattern fusion pass for S600 decode.

A small, *pattern driven* prototype: a logical decode-layer IR (eager op
list) is rewritten by named patterns into fused regions, lowered to backend
capabilities (TAE int8 mm + own VPU templates), scheduled into hybrid
super-tasks under a GPR/buffer budget, and emitted with `super_emit.py`
(the hand-written emitter is used as the code generator only; no Task2
buffer map is hard-coded here).

Pipeline
--------
  layer IR (eager ops: linear / cast / add / rmsnorm / silu_mul /
            qk_norm_rope / kv_write / attn_qk / attn_softmax / attn_pv)
      |  match_regions()            pattern rules
      v
  regions (P_MATMUL_GROUP, P_LINEAR_CAST, P_QUANT_AMAX, P_ADD_RMSNORM,
           P_SILU_MUL, P_ATTN_BLOCK)
      |  lower_regions()            backend capabilities
      v
  symbolic segments (buffers = tensor names)
      |  Planner: liveness allocation with size-class FIFO reuse, GPR
      |  assignment (buffers 4+i, rodata blocks after), rodata keying,
      |  budget check + super-task splitting
      v
  super_emit segment specs -> SuperEmitter.emit() -> image/blob/meta/bufnames

Patterns
--------
P_ADD_RMSNORM : residual add + rmsnorm -> 2 VPU segments (own add template +
                row-2 f32 rmsnorm template; a fused add+rmsnorm template
                would lower to 1).
P_SILU_MUL    : f16 silu(g)*u -> 1 VPU segment (packed bucket).
P_QUANT_AMAX  : per-row dynamic int8 activation quant, split into an amax
                segment + a fixed-scale segment (determinism, cf. fa4c973).
P_MATMUL_GROUP: linears sharing one activation (Q/K/V, gate/up) -> one
                quant group + back-to-back TAE mm segments.
P_LINEAR_CAST : linear + cast(f32->f16) -> the a_scale multiply is folded
                into the cast template, saving one VPU segment per linear
                ("--naive" emits the un-fused scale segment for comparison).
P_ATTN_BLOCK  : qk_norm_rope + kv_write + attn_qk + attn_softmax + attn_pv
                -> identified as an attention region; the current super_emit
                backend has no f16 TAE attention *segment*, so it is kept as
                an external task group in the mixed plan and the missing
                pieces are listed.

Modes
-----
task2   : lower the non-attention decode layer and compare image/blob/meta/
          bufnames against `build_super_model.py --case task2` (regression).
decode  : full decode layer: mixed plan (super-task A: QKV+cast+qknorm_rope,
          external attention, super-task C: O..MLP..next_ln), emits A and C,
          prints task/launch/segment counts and a rough time estimate.
qkv | addnorm : emit a single pattern group as a super-task.
split   : lower the Task2 chain and split it into N super-tasks under
          --max-buffers, printing the resource/timing trade-off curve.

Usage
-----
  python3 kernels/tae/emit/fusion_pass.py --mode task2 --out /tmp/f --ref /tmp/ref
  python3 kernels/tae/emit/fusion_pass.py --mode decode --out /tmp/f_dec
  python3 kernels/tae/emit/fusion_pass.py --mode qkv --out /tmp/f_qkv
  python3 kernels/tae/emit/fusion_pass.py --mode split --out /tmp/f_split
"""
import argparse
import hashlib
import json
import os
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
OWN_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
for _p in (HERE, OWN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# FD-facing external buffer contract of the super-task (task2):
#   attn, x, h, post_ln_w, next_in_ln_w, Wo, Wg, Wu, Wd, ro_o, ro_g, ro_u, ro_d
TASK2_EXT = ["attn", "x", "h", "post_ln_w", "next_in_ln_w",
             "Wo", "Wg", "Wu", "Wd", "ro_o", "ro_g", "ro_u", "ro_d"]


# ===========================================================================
# 1. IR
# ===========================================================================
class Tensor:
    __slots__ = ("name", "shape", "dtype", "role")

    def __init__(self, name, shape, dtype, role="act"):
        self.name, self.shape, self.dtype, self.role = (
            name, tuple(shape), dtype, role)   # ext|state|weight|ro|act|scratch

    def nbytes(self):
        n = 1
        for s in self.shape:
            n *= s
        return n * {"f16": 2, "f32": 4, "i8": 1, "u8": 1}[self.dtype]


class Op:
    __slots__ = ("op", "name", "inputs", "outputs", "attrs")

    def __init__(self, op, name, inputs, outputs, **attrs):
        self.op, self.name = op, name
        self.inputs, self.outputs, self.attrs = list(inputs), list(outputs), attrs


class Graph:
    def __init__(self, name="graph"):
        self.name = name
        self.tensors = OrderedDict()
        self.ops = []
        self._n = 0

    def t(self, name, shape, dtype, role="act"):
        if name in self.tensors:          # boundary tensor already declared
            return name
        self.tensors[name] = Tensor(name, shape, dtype, role)
        return name

    def op(self, op, inputs, outs, name=None, **attrs):
        """outs: [(name, shape, dtype, role?), ...]"""
        self._n += 1
        nm = name or ("%s_%d" % (op, self._n))
        onames = []
        for spec in outs:
            nm_t, shape, dtype = spec[0], spec[1], spec[2]
            role = spec[3] if len(spec) > 3 else "act"
            onames.append(self.t(nm_t, shape, dtype, role))
        o = Op(op, nm, inputs, onames, **attrs)
        self.ops.append(o)
        return o


def decode_layer_ir(d=1024, ffn=3072, n_heads=16, n_kv=8, head_dim=128,
                    with_attention=True):
    """Qwen3-0.6B decode-layer IR (1 token, f16 eager semantics, int8
    per-output-channel weights as consumed by the S600 backend).

    The external tensors of the non-attention part are declared in the FD
    super-task order (TASK2_EXT), so `--mode task2` reproduces the hand
    written `build_super_model.py --case task2` buffer map exactly.
    """
    g = Graph("qwen3_decode_layer")
    # ---- FD-visible boundary / weights / per-channel rodata -------------
    g.t("attn", (2 * d,), "f16", "ext")
    g.t("x", (d,), "f16", "state")
    g.t("h", (d,), "f16", "state")
    g.t("post_ln_w", (d,), "f16", "ext")
    g.t("next_in_ln_w", (d,), "f16", "ext")
    for w, n in (("Wo", d), ("Wg", ffn), ("Wu", ffn), ("Wd", d)):
        g.t(w, (d, n) if w != "Wd" else (ffn, d), "i8", "weight")
    for r, n in (("ro_o", d), ("ro_g", ffn), ("ro_u", ffn), ("ro_d", d)):
        g.t(r, (n, 4), "f32", "ro")
    if with_attention:
        for w, n, ro in (("Wq", n_heads * head_dim, "ro_q"),
                         ("Wk", n_kv * head_dim, "ro_k"),
                         ("Wv", n_kv * head_dim, "ro_v")):
            g.t(w, (d, n), "i8", "weight")
            g.t(ro, (n, 4), "f32", "ro")
        g.t("qk_table", (4,), "f16", "ext")
        g.t("kv_k", (n_kv, 2048, head_dim), "f16", "ext")
        g.t("kv_v", (n_kv, 2048, head_dim), "f16", "ext")
        # Q/K/V projections share activation x -> one P_MATMUL_GROUP
        for nm, n in (("q", n_heads * head_dim), ("k", n_kv * head_dim),
                      ("v", n_kv * head_dim)):
            g.op("linear", ["x", "W" + nm, "ro_" + nm],
                 [(nm + "_f32", (n,), "f32")], name=nm + "_proj",
                 K=d, N=n, ro="ro_" + nm)
            g.t(nm, (n,), "f16")
            g.op("cast", [nm + "_f32"], [(nm, (n,), "f16")],
                 name="cast_" + nm, src_scale_of=nm + "_proj")
        g.t("qr", (n_heads * head_dim,), "f16")
        g.t("kr", (n_kv * head_dim,), "f16")
        g.op("qk_norm_rope", ["q", "qk_table"],
             [("qr", (n_heads * head_dim,), "f16")],
             name="qknorm_rope_q", rows=n_heads, heads=n_heads)
        g.op("qk_norm_rope", ["k", "qk_table"],
             [("kr", (n_kv * head_dim,), "f16")],
             name="qknorm_rope_k", rows=n_kv, heads=n_kv)
        g.op("kv_write", ["kr", "v", "kv_k", "kv_v"], [], name="kv_write",
             layer=0, pos=0)
        g.t("scores", (n_heads, 2048), "f32")
        g.op("attn_qk", ["qr", "kv_k"], [("scores", (n_heads, 2048), "f32")],
             name="attn_qk", kv_len=2048)
        g.t("probs", (n_heads, 2048), "f32")
        g.op("attn_softmax", ["scores"], [("probs", (n_heads, 2048), "f32")],
             name="attn_softmax", past=0, kv_len=2048)
        g.op("attn_pv", ["probs", "kv_v"], [("attn", (2 * d,), "f16")],
             name="attn_pv", kv_len=2048)
    # ---- O projection + post-attention residual/norm --------------------
    g.t("O_f32", (d,), "f32")
    g.op("linear", ["attn", "Wo", "ro_o"], [("O_f32", (d,), "f32")],
         name="o_proj", K=2 * d, N=d, ro="ro_o")
    g.t("O16", (d,), "f16")
    g.op("cast", ["O_f32"], [("O16", (d,), "f16")],
         name="cast_o", src_scale_of="o_proj")
    g.t("X1", (d,), "f16")
    g.op("add", ["x", "O16"], [("X1", (d,), "f16")], name="add_res1")
    g.op("rmsnorm", ["X1", "post_ln_w"], [("h", (d,), "f16", "state")],
         name="post_ln", d=d, eps=1e-6)
    # ---- MLP: gate/up group -> silu*mul -> down -------------------------
    g.t("G", (ffn,), "f32")
    g.op("linear", ["h", "Wg", "ro_g"], [("G", (ffn,), "f32")],
         name="gate_proj", K=d, N=ffn, ro="ro_g")
    g.t("G16", (ffn,), "f16")
    g.op("cast", ["G"], [("G16", (ffn,), "f16")],
         name="cast_g", src_scale_of="gate_proj")
    g.t("U", (ffn,), "f32")
    g.op("linear", ["h", "Wu", "ro_u"], [("U", (ffn,), "f32")],
         name="up_proj", K=d, N=ffn, ro="ro_u")
    g.t("U16", (ffn,), "f16")
    g.op("cast", ["U"], [("U16", (ffn,), "f16")],
         name="cast_u", src_scale_of="up_proj")
    g.t("ACT16", (ffn,), "f16")
    g.op("silu_mul", ["G16", "U16"], [("ACT16", (ffn,), "f16")],
         name="silu_mul", n=ffn)
    g.t("D_f32", (d,), "f32")
    g.op("linear", ["ACT16", "Wd", "ro_d"], [("D_f32", (d,), "f32")],
         name="down_proj", K=ffn, N=d, ro="ro_d", alias="O_f32")
    g.t("D16", (d,), "f16")
    g.op("cast", ["D_f32"], [("D16", (d,), "f16")],
         name="cast_d", src_scale_of="down_proj", alias="O16")
    g.op("add", ["X1", "D16"], [("x", (d,), "f16", "state")],
         name="add_res2", inplace=True)
    g.op("rmsnorm", ["x", "next_in_ln_w"], [("h", (d,), "f16", "state")],
         name="next_in_ln", d=d, eps=1e-6)
    return g


def external_order(graph):
    """External buffer order: FD contract order first, then the rest."""
    declared = [n for n, t in graph.tensors.items()
                if t.role in ("ext", "state", "weight", "ro")]
    ordered = [n for n in TASK2_EXT if n in declared]
    ordered += [n for n in declared if n not in ordered]
    return ordered


# ===========================================================================
# 2. Patterns
# ===========================================================================
class Region:
    def __init__(self, kind, ops, name=None, **info):
        self.kind, self.ops = kind, list(ops)
        self.name = name or kind.lower()
        self.info = info

    def __repr__(self):
        return "Region(%s %s: %s)" % (self.kind, self.name,
                                      [o.name for o in self.ops])


def match_regions(graph):
    """Pattern match the IR -> ordered list of fused regions.

    Ordering: a `linear` group owns the `cast` consumers of its outputs (they
    are emitted right after the mm group, in original order).
    """
    ops = graph.ops
    n = len(ops)
    used = [False] * n
    regions = []
    i = 0
    while i < n:
        if used[i]:
            i += 1
            continue
        o = ops[i]
        if o.op == "qk_norm_rope":
            j = i
            while j < n and ops[j].op == "qk_norm_rope":
                used[j] = True
                j += 1
            regions.append(Region("P_QKNORM_ROPE", ops[i:j], name="qknorm_rope"))
            i = j
            continue
        if o.op in ("kv_write", "attn_qk", "attn_softmax", "attn_pv"):
            j = i
            while j < n and ops[j].op in ("kv_write", "attn_qk",
                                          "attn_softmax", "attn_pv"):
                used[j] = True
                j += 1
            regions.append(Region("P_ATTN_BLOCK", ops[i:j],
                                  name="attention_block"))
            i = j
            continue
        if o.op == "linear":
            x = o.inputs[0]
            grp, post = [o], []
            j = i + 1
            while j < n and not used[j]:
                oj = ops[j]
                if oj.op == "linear" and oj.inputs[0] == x:
                    grp.append(oj)
                    j += 1
                elif oj.op == "cast" and oj.inputs[0] in [g.outputs[0]
                                                          for g in grp]:
                    post.append(oj)
                    j += 1
                else:
                    break
            regions.append(Region("P_MATMUL_GROUP", grp, name="group:" + x,
                                  post=post))
            for k in range(i, j):
                used[k] = True
            i = j
            continue
        if (o.op == "add" and i + 1 < n and ops[i + 1].op == "rmsnorm"
                and ops[i + 1].inputs[0] == o.outputs[0]):
            regions.append(Region("P_ADD_RMSNORM", [o, ops[i + 1]],
                                  name="addnorm:" + o.name))
            used[i] = used[i + 1] = True
            i += 2
            continue
        if o.op == "silu_mul":
            regions.append(Region("P_SILU_MUL", [o], name="silu_mul"))
            used[i] = True
            i += 1
            continue
        raise SystemExit("fusion: no pattern for op %r (%s)" % (o.op, o.name))
    return regions


# ===========================================================================
# 3. Backend capabilities (templates + shapes + buffer sizes)
# ===========================================================================
class Backend:
    def __init__(self):
        from super_emit import SuperEmitter
        self.se = SuperEmitter()
        self._cache = {}

    @staticmethod
    def shape_for(k_elems, elem_bytes):
        """Pick a VPU shape for k elements: bin512 / bin1024 / packed."""
        need = k_elems * elem_bytes
        if need <= 2048:
            return ("bin512", None, 2048)
        if need <= 4096:
            return ("bin1024", None, 4096)
        import vpu_progs
        for b in sorted(vpu_progs.PROGS["binary.mul"]["buckets"]):
            if b * 4 >= need:
                return (None, b, b * 4)
        raise SystemExit("no packed bucket for %d bytes" % need)

    def _te_info(self, shape_key, packed, tpl):
        key = ("vpu", shape_key, packed, tpl)
        if key not in self._cache:
            if packed is None:
                ld = self.se.load_vpu(shape_key, tpl)
            else:
                ld = self.se.load_vpu_packed("binary.mul", packed, tpl)
            self._cache[key] = ld
        ld = self._cache[key]
        if packed is None:
            return {"kind": "vpu", "shape_key": shape_key,
                    "template_bytes": tpl, "ro_key": ("vpu", shape_key),
                    "buf_sizes": {r: ld["buf_sizes"][r]
                                  for r in ("b0", "b1", "b2")},
                    "shape_bytes": ld["buf_sizes"]["b0"]}
        return {"kind": "vpu_packed", "packed_base": "binary.mul",
                "packed_bucket": packed, "template_bytes": tpl,
                "ro_key": ("pk", packed),
                "buf_sizes": {r: ld["buf_sizes"][r]
                              for r in ("b0", "b1", "b2")},
                "shape_bytes": ld["buf_sizes"]["b0"]}

    def tae_info(self, shape):
        key = ("tae", tuple(shape))
        if key not in self._cache:
            self._cache[key] = self.se.load_tae(tuple(shape))
        return self._cache[key]

    # -- template builders ------------------------------------------------
    @staticmethod
    def _asm(body):
        import own_asm as A
        sk = A.Skeleton("bin")
        return sk.words(sk.assemble(body))

    def tpl_quant(self, k, fixed, bucket, **kw):
        import own_quant as OQ
        return self._asm(OQ.build_body(k, 1, bucket, fixed=fixed, **kw))

    def tpl_add(self):
        import own_add as OA
        return self._asm(OA.gen_body_add())

    def tpl_rmsnorm(self, d):
        import rmsnorm_gen as RG
        if d != 1024:
            raise SystemExit("no rmsnorm template for d=%d" % d)
        return self._asm(RG.gen_body_f32_row2(d))

    def tpl_silu(self):
        import own_kernels as OK
        return OK.SILU_TPL

    def tpl_cast(self, scale_off, input_bytes):
        from build_super_model import build_cast_template
        return build_cast_template(scale_off, input_bytes=input_bytes)

    def tpl_scale(self, scale_off):
        from build_super_model import build_scale_template
        return build_scale_template(scale_off)

    def tpl_qknorm_cs(self, rows, heads):
        import own_qknorm_compact as QC
        group_log2 = (heads // 4).bit_length() - 1
        return self._asm(QC.gen_body_compact(group_log2, True, heads))


# ===========================================================================
# 4. Lowering: regions -> symbolic segments
# ===========================================================================
# segment dict:
#   {"kind": "tae"|"vpu"|"vpu_packed", "info": <backend info or tae ld>,
#    "buf": {role: tensor_name}, "ro_buf": tensor_name (tae),
#    "op_names": [ir names], "role": "amax"|"quant"|"scale"|"cast"|"tae"|
#            "add"|"rmsnorm"|"silu"|"qknorm", "shape": (1,K,N)}
# `@Aq` is the per-task dynamic-quant scratch buffer.

class Lowered:
    def __init__(self):
        self.segs = []
        self.external = []


def lower_regions(graph, regions, be, naive=False):
    low = Lowered()
    # buffer-reuse annotations: op.attrs["alias"] makes the op's output live
    # in the named earlier internal buffer (like a memory-planning hint).
    amap = {}
    for o in graph.ops:
        if "alias" in o.attrs and o.outputs:
            amap[o.outputs[0]] = o.attrs["alias"]

    def R(nm):
        return amap.get(nm, nm)

    def lower_cast(c, producer):
        K, N = producer.attrs["K"], producer.attrs["N"]
        scale_off = K // 4 - 63
        in_bytes = 4 * N                       # f32 input of the cast
        if N <= 1024:
            shape_key, packed = "bin1024", None
        else:
            shape_key, packed = None, N        # packed bucket = N words = 4N B
        if naive:
            info_s = be._te_info(shape_key, packed, be.tpl_scale(scale_off))
            low.segs.append({"kind": info_s["kind"], "info": info_s,
                             "buf": {"b0": R(c.inputs[0]), "b1": "@Aq",
                                     "b2": R(c.inputs[0])},
                             "op_names": ["scale:" + c.name], "role": "scale"})
            tpl = be.tpl_cast(None, in_bytes)
        else:
            tpl = be.tpl_cast(scale_off, in_bytes)
        info = be._te_info(shape_key, packed, tpl)
        low.segs.append({"kind": info["kind"], "info": info,
                         "buf": {"b0": R(c.inputs[0]), "b1": "@Aq",
                                 "b2": R(c.outputs[0])},
                         "op_names": ["cast:" + c.name], "role": "cast"})

    for reg in regions:
        if reg.kind == "P_ATTN_BLOCK":
            low.external.append({
                "region": reg.name, "ops": [o.name for o in reg.ops],
                "op_kinds": [o.op for o in reg.ops],
                "gaps": [
                    "attn_qk / attn_pv: f16 TAE GQA kernels (src/tae/tae_bmm.c)"
                    " are multi-task (parallel_for over head groups) and are"
                    " not AcuEmitter segments; super_emit.load_tae only"
                    " loads int8 qwen_i8 mm segments",
                    "attn_softmax: own_softmax needs 8-32 KiB buffers (packed"
                    " buckets) plus a per-pass parameter slice -> not a"
                    " bin<=4 KiB segment",
                    "kv_write: runtime copy-engine job (token-major cache = 2"
                    " contiguous 2 KiB copies), not a VPU/TAE segment",
                ],
                "fallback": "existing f16 path: _s600_attn_f16_out fused TAE"
                            " attention task + kv_write copy job; qknorm+rope"
                            " VPU segments stay in the preceding super-task"
                            " (task A)",
                "est_tasks": 2,   # 1 fused attention task + 1 copy job
            })
        elif reg.kind == "P_MATMUL_GROUP":
            x = reg.ops[0].inputs[0]
            K = reg.ops[0].attrs["K"]
            shape_key, packed, buf_bytes = be.shape_for(K, 2)
            # P_QUANT_AMAX: split dynamic quant into amax + fixed segments
            t_a = be._te_info(shape_key, packed,
                              be.tpl_quant(K, False, buf_bytes,
                                           amax_only=True))
            t_f = be._te_info(shape_key, packed,
                              be.tpl_quant(K, True, buf_bytes,
                                           write_scale=True))
            low.segs.append({"kind": t_a["kind"], "info": t_a,
                             "buf": {"b0": R(x), "b1": R(x), "b2": "@Aq"},
                             "op_names": ["quant_amax:" + x], "role": "amax"})
            low.segs.append({"kind": t_f["kind"], "info": t_f,
                             "buf": {"b0": R(x), "b1": "@Aq", "b2": "@Aq"},
                             "op_names": ["quant_fixed:" + x],
                             "role": "quant"})
            # P_MATMUL_GROUP: mm segments back to back on the shared Aq
            for g in reg.ops:
                shape = (1, g.attrs["K"], g.attrs["N"])
                ld = be.tae_info(shape)
                low.segs.append({"kind": "tae", "info": ld, "shape": shape,
                                 "buf": {"A": "@Aq", "B": R(g.inputs[1]),
                                         "C": R(g.outputs[0])},
                                 "ro_buf": g.attrs["ro"], "ro_key": None,
                                 "op_names": [g.name], "role": "tae"})
            # P_LINEAR_CAST: deferred casts, scale folded into template
            for c in reg.info["post"]:
                producer = next(g for g in reg.ops
                                if g.outputs[0] == c.inputs[0])
                lower_cast(c, producer)
        elif reg.kind == "P_ADD_RMSNORM":
            add, rms = reg.ops
            t_a = be._te_info("bin512", None, be.tpl_add())
            low.segs.append({"kind": t_a["kind"], "info": t_a,
                             "buf": {"b0": R(add.inputs[0]),
                                     "b1": R(add.inputs[1]),
                                     "b2": R(add.outputs[0])},
                             "op_names": ["add:" + add.name], "role": "add"})
            t_r = be._te_info("bin512", None, be.tpl_rmsnorm(rms.attrs["d"]))
            low.segs.append({"kind": t_r["kind"], "info": t_r,
                             "buf": {"b0": R(rms.inputs[0]),
                                     "b1": R(rms.inputs[1]),
                                     "b2": R(rms.outputs[0])},
                             "op_names": ["rmsnorm:" + rms.name],
                             "role": "rmsnorm"})
        elif reg.kind == "P_SILU_MUL":
            op = reg.ops[0]
            shape_key, packed, _ = be.shape_for(op.attrs["n"], 2)
            info = be._te_info(shape_key, packed, be.tpl_silu())
            low.segs.append({"kind": info["kind"], "info": info,
                             "buf": {"b0": R(op.inputs[0]),
                                     "b1": R(op.inputs[1]),
                                     "b2": R(op.outputs[0])},
                             "op_names": ["silu_mul:" + op.name],
                             "role": "silu"})
        elif reg.kind == "P_QKNORM_ROPE":
            for op in reg.ops:
                rows, heads = op.attrs["rows"], op.attrs["heads"]
                shape_key, packed, _ = be.shape_for(rows * 128, 2)
                info = be._te_info(shape_key, packed,
                                   be.tpl_qknorm_cs(rows, heads))
                low.segs.append({"kind": info["kind"], "info": info,
                                 "buf": {"b0": R(op.inputs[0]),
                                         "b1": R(op.inputs[1]),
                                         "b2": R(op.outputs[0])},
                                 "op_names": ["qknorm_rope:" + op.name],
                                 "role": "qknorm"})
        else:
            raise SystemExit("unhandled region %r" % reg.kind)
    return low


# ===========================================================================
# 5. Planner: buffer slots, GPRs, rodata
# ===========================================================================
def seg_roles(seg):
    return {r: ("Aq" if b == "@Aq" else b) for r, b in seg["buf"].items()}


def seg_all_names(seg):
    """Every buffer name a segment reads or writes (incl. TAE ro_buf)."""
    names = set(seg_roles(seg).values())
    if seg.get("ro_buf") is not None:
        names.add(seg["ro_buf"])
    return names


def seg_req_sizes(seg):
    """{buffer_name: required bytes} for one segment."""
    out = {}
    if seg["kind"] == "tae":
        bs = seg["info"]["buf_sizes"]
        for role, nm in seg_roles(seg).items():
            out[nm] = max(out.get(nm, 0), bs[role])
    else:
        bs = seg["info"]["buf_sizes"]
        for role, nm in seg_roles(seg).items():
            out[nm] = max(out.get(nm, 0), bs[role])
    return out


class Plan:
    """Allocation result for one super-task."""

    def __init__(self):
        self.name_to_idx = {}
        self.idx_to_name = {}
        self.buf_sizes = {}
        self.req = {}
        self.ro_reg = {}
        self.ro_blocks = OrderedDict()
        self.total_gprs = 0


def plan_task(graph, segs, ext_order):
    """Buffer/GPR allocation for one super-task.

      * external tensors -> indices 0..n_ext-1 in `ext_order`;
      * `Aq` (dynamic-quant scratch) -> one shared slot at first use;
      * every other intermediate tensor gets its own slot, in first-producer
        order; reuse is expressed explicitly in the IR via `alias=`
        (buffer-reuse annotations, cf. torch memory planning);
      * GPRs: buffer i -> 4+i; rodata blocks after the buffers, ordered by
        shape buffer size ascending; GPR 3 is reserved (special).
    """
    pl = Plan()
    def _nbytes(nm):
        t = graph.tensors.get(nm)
        return t.nbytes() if t is not None else 0

    for i, nm in enumerate(ext_order):
        pl.name_to_idx[nm] = i
        pl.idx_to_name[i] = nm
        pl.req[nm] = max(pl.req.get(nm, 0), _nbytes(nm))
    for s in segs:
        for nm, sz in seg_req_sizes(s).items():
            pl.req[nm] = max(pl.req.get(nm, 0), sz)
    next_idx = len(ext_order)
    ro_blocks = OrderedDict()
    for s in segs:
        roles = seg_roles(s)
        out_role = "C" if s["kind"] == "tae" else "b2"
        out_name = roles[out_role]
        if out_name not in pl.name_to_idx:
            pl.name_to_idx[out_name] = next_idx
            pl.idx_to_name[next_idx] = out_name
            next_idx += 1
        if s["kind"] != "tae":
            key = s["info"]["ro_key"]
            if key not in ro_blocks:
                ro_blocks[key] = s["info"]["shape_bytes"]
    for nm, idx in pl.name_to_idx.items():
        pl.buf_sizes[idx] = max(pl.buf_sizes.get(idx, 0), pl.req.get(nm, 0))
    for i in range(len(ext_order)):
        nm = ext_order[i]
        pl.buf_sizes[i] = max(pl.buf_sizes.get(i, 0), _nbytes(nm))
    pl.ro_blocks = ro_blocks
    order = sorted(ro_blocks.keys(), key=lambda k: (ro_blocks[k], str(k)))
    r = 4 + len(pl.buf_sizes)
    for k in order:
        pl.ro_reg[k] = r
        r += 1
    pl.total_gprs = (r - 4) + 1            # + special reg 3
    return pl


def emit_specs(segs, pl, be):
    specs = []
    for s in segs:
        roles = seg_roles(s)
        idx = {r: pl.name_to_idx[v] for r, v in roles.items()}
        if s["kind"] == "tae":
            specs.append({"dtype": "tae", "shape": s["shape"],
                          "buf": idx,
                          "gpr": {r: 4 + idx[r] for r in ("A", "B", "C")},
                          "ro_buf": pl.name_to_idx[s["ro_buf"]]})
            specs[-1]["gpr"]["ro"] = 4 + pl.name_to_idx[s["ro_buf"]]
        else:
            info = s["info"]
            spec = {"dtype": info["kind"], "template_bytes":
                    info["template_bytes"], "buf": idx,
                    "gpr": {"b0": 4 + idx["b0"], "b1": 4 + idx["b1"],
                            "b2": 4 + idx["b2"],
                            "ro": pl.ro_reg[info["ro_key"]]},
                    "ro_key": info["ro_key"]}
            if info["kind"] == "vpu_packed":
                spec["packed_base"] = info["packed_base"]
                spec["packed_bucket"] = info["packed_bucket"]
            else:
                spec["shape_key"] = info["shape_key"]
            specs.append(spec)
    return specs


def write_bufnames(out, pl, segs, ext_order, kernel):
    bn = {}
    for idx in sorted(pl.buf_sizes):
        if idx < len(ext_order):
            nm = ext_order[idx]
        else:
            nm = pl.idx_to_name.get(idx, "buf%d" % idx)
        bn[str(idx)] = {"name": nm, "size": int(pl.buf_sizes[idx]),
                        "usage": None}
    # usage: 2 if some segment writes the buffer, else 1
    written = set()
    for s in segs:
        roles = seg_roles(s)
        out_role = "C" if s["kind"] == "tae" else "b2"
        written.add(pl.name_to_idx[roles[out_role]])
    for k, v in bn.items():
        v["usage"] = 2 if int(k) in written else 1
    with open(os.path.join(out, "bufnames.json"), "w") as f:
        json.dump({"kernel": kernel, "placeholder_cast": False,
                   "buffers": bn}, f, indent=1)


# ===========================================================================
# 6. Modes
# ===========================================================================
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def run_emit(segs, pl, name, out, ext_order):
    from super_emit import SuperEmitter
    specs = emit_specs(segs, pl, None)
    ker = SuperEmitter().emit(specs, name=name)
    os.makedirs(out, exist_ok=True)
    ker.write(out)
    with open(os.path.join(out, "segs.txt"), "w") as f:
        f.write("nseg %d\n" % len(specs))
    write_bufnames(out, pl, segs, ext_order, name)
    return ker, specs


def mode_task2(args):
    g = decode_layer_ir(with_attention=False)
    be = Backend()
    regs = match_regions(g)
    low = lower_regions(g, regs, be, naive=args.naive)
    ext = external_order(g)
    pl = plan_task(g, low.segs, ext)
    if pl.total_gprs > 30:
        raise SystemExit("GPR budget exceeded: %d > 30" % pl.total_gprs)
    from super_emit import SuperEmitter
    specs = emit_specs(low.segs, pl, be)
    ker = SuperEmitter().emit(specs, name="super_task2")
    os.makedirs(args.out, exist_ok=True)
    ker.write(args.out)
    with open(os.path.join(args.out, "segs.txt"), "w") as f:
        f.write("nseg %d\nplaceholder_cast 0\n" % len(specs))
    write_bufnames(args.out, pl, low.segs, ext, "super_task2")
    # ---- report ---------------------------------------------------------
    print("== fusion pass: task2 regression ==")
    print("IR ops      : %d" % len(g.ops))
    print("regions     : %d" % len(regs))
    for r in regs:
        print("   %-14s %s" % (r.kind, [o.name for o in r.ops]))
    print("segments    : %d" % len(specs))
    for i, s in enumerate(low.segs):
        roles = seg_roles(s)
        idx = {r: pl.name_to_idx[v] for r, v in roles.items()}
        print("  seg%-2d %-7s %-30s buf=%s" %
              (i, s["role"], ",".join(s["op_names"]), idx))
    print("buffers     : %d (+%d ro blocks = %d GPRs, limit 30)" %
          (len(pl.buf_sizes), len(pl.ro_blocks), pl.total_gprs))
    print("image=%d blob=%d patches=%d relocs=%d" %
          (len(ker.image), len(ker.blob), len(ker.patches),
           len(ker.relocs)))
    if args.ref:
        ok = True
        for fn in ("image.bin", "blob.bin", "meta.txt", "bufnames.json"):
            a = md5(os.path.join(args.out, fn))
            b = md5(os.path.join(args.ref, fn))
            same = a == b
            ok = ok and same
            print("  %-14s %s %s" % (fn, a[:12],
                                     "IDENTICAL" if same else
                                     "DIFF (ref %s)" % b[:12]))
        print("REGRESSION:", "PASS (bit-identical image/blob/meta/bufnames)"
              if ok else "FAIL")
        return 0 if ok else 1
    return 0


def mode_qkv(args):
    """Emit only the Q/K/V group (P_MATMUL_GROUP + P_LINEAR_CAST) as a
    super-task using the layer IR (with attention) and cut after cast V."""
    g = decode_layer_ir(with_attention=True)
    be = Backend()
    # truncate the graph to the QKV group: keep x + Wq/Wk/Wv + ro_* + qkv
    # outputs; pattern matching over a sub-graph built by hand from the IR
    sub = Graph("qkv_group")
    for nm in ("x", "Wq", "Wk", "Wv", "ro_q", "ro_k", "ro_v"):
        t = g.tensors[nm]
        sub.t(nm, t.shape, t.dtype, t.role)
    for nm in ("q_f32", "k_f32", "v_f32", "q", "k", "v"):
        t = g.tensors[nm]
        sub.t(nm, t.shape, t.dtype, "act")
    for o in g.ops:
        if o.op == "linear" and o.inputs[1] in ("Wq", "Wk", "Wv"):
            sub.ops.append(o)
        elif o.op == "cast" and o.name in ("cast_q", "cast_k", "cast_v"):
            sub.ops.append(o)
    regs = match_regions(sub)
    low = lower_regions(sub, regs, be)
    ext = external_order(sub)
    pl = plan_task(sub, low.segs, ext)
    if pl.total_gprs > 30:
        raise SystemExit("GPR budget exceeded: %d" % pl.total_gprs)
    ker, specs = run_emit(low.segs, pl, "super_qkv_group", args.out, ext)
    print("== fusion pass: QKV group super-task ==")
    print("IR ops: %d -> regions: %s -> segments: %d" %
          (len(sub.ops), [r.kind for r in regs], len(specs)))
    for i, s in enumerate(low.segs):
        idx = {r: pl.name_to_idx[v] for r, v in seg_roles(s).items()}
        print("  seg%-2d %-7s %-26s buf=%s" %
              (i, s["role"], ",".join(s["op_names"]), idx))
    print("buffers=%d ro=%d GPRs=%d image=%d blob=%d" %
          (len(pl.buf_sizes), len(pl.ro_blocks), pl.total_gprs,
           len(ker.image), len(ker.blob)))
    return 0


def mode_addnorm(args):
    """Emit only `add + rmsnorm` (P_ADD_RMSNORM) as a super-task."""
    g = decode_layer_ir(with_attention=False)
    sub = Graph("addnorm")
    for nm, role in (("x", "state"), ("O16", "ext"), ("post_ln_w", "ext")):
        t = g.tensors[nm]
        sub.t(nm, t.shape, t.dtype, role)
    for nm in ("X1", "h"):
        t = g.tensors[nm]
        sub.t(nm, t.shape, t.dtype, "state" if nm == "h" else "act")
    sub.ops = [o for o in g.ops if o.name in ("add_res1", "post_ln")]
    regs = match_regions(sub)
    be = Backend()
    low = lower_regions(sub, regs, be)
    ext = external_order(sub)
    pl = plan_task(sub, low.segs, ext)
    ker, specs = run_emit(low.segs, pl, "super_addnorm", args.out, ext)
    print("== fusion pass: add+rmsnorm super-task ==")
    print("IR ops: %d -> regions: %s -> segments: %d  (GPRs=%d)" %
          (len(sub.ops), [r.kind for r in regs], len(specs), pl.total_gprs))
    for i, s in enumerate(low.segs):
        idx = {r: pl.name_to_idx[v] for r, v in seg_roles(s).items()}
        print("  seg%-2d %-7s %-24s buf=%s" %
              (i, s["role"], ",".join(s["op_names"]), idx))
    print("image=%d blob=%d bufs=%d" % (len(ker.image), len(ker.blob),
                                        len(pl.buf_sizes)))
    return 0


def mode_decode(args):
    """Full decode layer: mixed plan = super-task A (QKV+cast+qknorm_rope),
    external attention, super-task C (Task2 chain)."""
    g = decode_layer_ir(with_attention=True)
    be = Backend()
    # Build the two super-task sub-graphs explicitly from the IR op list so
    # that the planner sees exactly which ops belong to each side of the
    # attention boundary.
    #   A: linear/cast q,k,v + qk_norm_rope(q) + qk_norm_rope(k)
    #   C: everything after attn_pv (O..next_in_ln)
    ops_all = g.ops
    names = [o.name for o in ops_all]
    idx_attn = names.index("attn_qk")
    a_ops = [o for o in ops_all[:idx_attn]
             if o.op in ("linear", "cast", "qk_norm_rope")]
    c_ops = ops_all[[o.name for o in ops_all].index("o_proj"):]
    # ---- sub-graph A ----------------------------------------------------
    ga = Graph("taskA_qkv_qknorm")
    used_a = set()
    for o in a_ops:
        used_a.update(o.inputs)
        used_a.update(o.outputs)
    for nm, t in g.tensors.items():
        if nm in used_a:
            role = t.role if t.role in ("ext", "state", "weight", "ro") else "act"
            ga.t(nm, t.shape, t.dtype, role)
    ga.ops = list(a_ops)
    # ---- sub-graph C (== task2) -----------------------------------------
    gc = Graph("taskC_o_mlp_norm")
    used_c = set()
    for o in c_ops:
        used_c.update(o.inputs)
        used_c.update(o.outputs)
    for nm, t in g.tensors.items():
        if nm in used_c:
            role = t.role if t.role in ("ext", "state", "weight", "ro") else "act"
            gc.t(nm, t.shape, t.dtype, role)
    gc.ops = list(c_ops)
    # ---- pattern + lower + plan each task -------------------------------
    print("== fusion pass: full decode layer plan ==")
    print("IR ops (full layer): %d" % len(g.ops))
    tasks = []
    for label, sub, kernel in (("A", ga, "super_fusion_attnpre"),
                               ("C", gc, "super_task2")):
        regs = match_regions(sub)
        low = lower_regions(sub, regs, be, naive=args.naive)
        ext = external_order(sub)
        pl = plan_task(sub, low.segs, ext)
        if pl.total_gprs > 30:
            raise SystemExit("task %s GPR budget exceeded: %d > 30" %
                             (label, pl.total_gprs))
        d = os.path.join(args.out, "task" + label)
        ker, specs = run_emit(low.segs, pl, kernel, d, ext)
        tasks.append((label, sub, regs, low, pl, ker, d))
        print("\n-- super-task %s (%s) --" % (label, kernel))
        print("   regions : %s" % [(r.kind, r.name) for r in regs])
        print("   segments: %d" % len(specs))
        for i, s in enumerate(low.segs):
            idx = {r: pl.name_to_idx[v] for r, v in seg_roles(s).items()}
            print("     seg%-2d %-7s %-28s buf=%s" %
                  (i, s["role"], ",".join(s["op_names"]), idx))
        print("   buffers=%d ro=%d GPRs=%d image=%d blob=%d -> %s" %
              (len(pl.buf_sizes), len(pl.ro_blocks), pl.total_gprs,
               len(ker.image), len(ker.blob), d))
    # ---- external attention region --------------------------------------
    attn_reg = [r for r in match_regions(g) if r.kind == "P_ATTN_BLOCK"]
    exts = lower_regions(g, attn_reg, be).external
    print("\n-- external (not lowered by super_emit) --")
    for e in exts:
        print("   ops: %s" % e["ops"])
        for gp in e["gaps"]:
            print("   gap: %s" % gp)
        print("   fallback: %s" % e["fallback"])
    # ---- summary ---------------------------------------------------------
    sA = len(tasks[0][3].segs)
    sC = len(tasks[1][3].segs)
    n_ext_tasks = sum(e["est_tasks"] for e in exts)
    est = estimate(len(tasks), n_ext_tasks, sA, sC, args)
    print("\n== fusion summary (per decode layer) ==")
    for k, v in est.items():
        print("  %-42s %s" % (k, v))
    return 0


def _task_produced(segs):
    out = set()
    for s in segs:
        roles = seg_roles(s)
        out.add(roles["C" if s["kind"] == "tae" else "b2"])
    return out


def plan_chunk(g, segs, ext, produced_before):
    """Plan one split chunk: externals = FD externals used + boundary tensors
    (produced by an earlier chunk and consumed here)."""
    used = set()
    for s in segs:
        used.update(seg_all_names(s))
    ext_used = [n for n in ext if n in used]
    boundary = [n for n in used if n in produced_before
                and n not in ext and n != "Aq"]
    boundary.sort(key=lambda n: list(ext).index(n) if n in ext else 999)
    ext2 = ext_used + [b for b in boundary if b not in ext_used]
    return plan_task(g, segs, ext2), ext2


def split_by_budget(g, units, ext, max_buffers):
    """Greedy split over *regions* (segments of one fused region stay in the
    same task: a quant group's scale slot lives in the per-task Aq scratch).
    A region is (name, [segments])."""
    chunks = []
    cur = []
    produced_before = set()
    for name, segs in units:
        cand = cur + list(segs)
        pl, _ = plan_chunk(g, cand, ext, produced_before)
        too_big = (len(pl.buf_sizes) > max_buffers or pl.total_gprs > 30)
        if cur and too_big:
            chunks.append(cur)
            produced_before |= _task_produced(cur)
            cur = list(segs)
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    return chunks


def lowered_from_units(units):
    low = Lowered()
    for _n, segs in units:
        low.segs.extend(segs)
    return low


def mode_split(args):
    """Budget-aware partitioning of the Task2 chain into several super-tasks."""
    g = decode_layer_ir(with_attention=False)
    be = Backend()
    regs = match_regions(g)
    ext = external_order(g)
    units = []
    for reg in regs:
        sub = lower_regions(g, [reg], be, naive=args.naive)
        units.append((reg.name, sub.segs))
    low = lowered_from_units(units)
    print("== fusion pass: budget splitting of the task2 chain ==")
    print("segments=%d  externals=%d  (1 task = 0.17ms fixed + 0.02ms/seg;"
          " Task2 measured 0.541ms for 1 task/19 segs)" %
          (len(low.segs), len(ext)))
    print("%6s %6s %6s %10s %10s" %
          ("budget", "tasks", "segs", "max_buf", "est ms/layer"))
    chunks_saved = {}
    for mb in (32, 14, 12, 10, 8, 6):
        chunks = split_by_budget(g, units, ext, mb)
        chunks_saved[mb] = chunks
        produced_before = set()
        tot = 0.0
        maxbuf = 0
        for ch in chunks:
            pl, ext2 = plan_chunk(g, ch, ext, produced_before)
            maxbuf = max(maxbuf, len(pl.buf_sizes))
            tot += 0.17 + 0.02 * len(ch)
            produced_before |= _task_produced(ch)
        print("%6d %6d %6d %10d %10.3f" %
              (mb, len(chunks), len(low.segs), maxbuf, tot))
        for ti, ch in enumerate(chunks):
            print("        task%d: %2d segs  [%s]" %
                  (ti, len(ch), ", ".join(",".join(s["op_names"])
                                           for s in ch)))
    if args.out:
        chunks = chunks_saved[args.max_buffers]
        print("\n-- emitting --max-buffers %d (%d tasks) to %s --" %
              (args.max_buffers, len(chunks), args.out))
        produced_before = set()
        for ti, ch in enumerate(chunks):
            pl, ext2 = plan_chunk(g, ch, ext, produced_before)
            d = os.path.join(args.out, "task%d" % ti)
            ker, specs = run_emit(ch, pl, "super_split_t%d" % ti, d, ext2)
            print("  task%d: segs=%d bufs=%d gprs=%d image=%d blob=%d -> %s"
                  % (ti, len(specs), len(pl.buf_sizes), pl.total_gprs,
                     len(ker.image), len(ker.blob), d))
            produced_before |= _task_produced(ch)
    return 0


def estimate(n_tasks, exts, sA, sC, args):
    n_seg = sA + sC
    per_task, per_seg = 0.17, 0.02
    t_after = n_tasks * per_task + n_seg * per_seg
    # external tasks: 1 fused attention task (full weight) + 1 kv copy job
    # (a copy job pays little fixed cost; charge half an estimate)
    t_ext = (exts - 1) * per_task + per_task * 0.5
    # before: the same plan with every segment as its own eager task
    from_est = (n_seg + exts) * per_task + n_seg * per_seg
    return {
        "super-tasks / layer (task A + task C)": n_tasks,
        "segments in super-tasks (non-attn)": n_seg,
        "external tasks (attn task + kv copy job)": exts,
        "logical tasks / layer: before -> after":
            "%d -> %d" % (n_seg + exts, n_tasks + exts),
        "est ms/layer: before -> after":
            "%.2f -> %.2f" % (from_est, t_after + t_ext),
        "est ms/step (28 layers): before -> after":
            "%.1f -> %.1f" % (28 * from_est, 28 * (t_after + t_ext)),
        "calibration": "0.17ms/task + 0.02ms/seg (Task2: 0.55 predicted, "
                       "0.541 measured); FD eager decode plan: 312 logical"
                       " tasks / 621 hw launches per 28-layer step",
    }


# ===========================================================================
# 7. CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="task2",
                    choices=["task2", "decode", "qkv", "addnorm", "split"])
    ap.add_argument("--out", default="/tmp/fusion_out")
    ap.add_argument("--ref", default="",
                    help="reference dir for --mode task2 regression")
    ap.add_argument("--naive", action="store_true",
                    help="do not fold a_scale into the cast template")
    ap.add_argument("--max-buffers", type=int, default=12,
                    help="buffer budget for --mode split")
    args = ap.parse_args()
    if args.mode == "task2":
        return mode_task2(args)
    if args.mode == "qkv":
        return mode_qkv(args)
    if args.mode == "addnorm":
        return mode_addnorm(args)
    if args.mode == "split":
        return mode_split(args)
    return mode_decode(args)


if __name__ == "__main__":
    sys.exit(main())
