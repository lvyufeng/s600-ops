#!/usr/bin/env python3
"""Generate the taskA / sub-task models for the board benchmark.

Uses fusion_pass.py's Backend/plan_task/run_emit helpers to emit small
super-tasks that isolate each pattern group of task A:

  taskA      : full task A (quant + Q/K/V mm + 3 cast + qknorm q/k)  [10 segs]
  qkv        : QKV group only (quant + 3 mm + 3 cast)              [ 8 segs]
  qkv_mm     : quant + 3 mm (no casts)                             [ 7 segs]
  tae3       : 3 mm segments only, Aq pre-quantised (external)     [ 3 segs]
  tae1_q     : 1 mm segment only (q_proj)                          [ 1 seg]
  quant1     : amax + fixed quant only                             [ 2 segs]
  cast3      : q/k/v casts only (scale fold template)              [ 3 segs]
  cast_qk    : 3 casts + qknorm q/k  (the "cast+qknorm" supertask) [ 5 segs]
  qknorm2    : qknorm q + k only                                   [ 2 segs]
  qknorm_q   : qknorm q only                                       [ 1 seg]
  qknorm_k   : qknorm k only                                       [ 1 seg]

Usage: python3 kernels/tae/emit/fusion_examples/gen_taska_models.py OUT_ROOT
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
for p in (EMIT, os.path.normpath(os.path.join(EMIT, "..", "..", "own"))):
    if p not in sys.path:
        sys.path.insert(0, p)
import fusion_pass as FP  # noqa: E402

QK_TABLE = ("qk_table", (2048,), "f16")


def vpu(info, buf, tag):
    return {"kind": info["kind"], "info": info, "buf": buf,
            "op_names": [tag], "role": tag}


def mk_tae(be, shape, A, B, C, ro, tag):
    return {"kind": "tae", "info": be.tae_info(shape), "shape": tuple(shape),
            "buf": {"A": A, "B": B, "C": C}, "ro_buf": ro, "ro_key": None,
            "op_names": [tag], "role": "tae"}


def tinfo(be, shape_key, packed, tpl):
    return be._te_info(shape_key, packed, tpl)


def emit_model(out_root, name, ext, segs):
    """ext: [(name, shape, dtype)], segs: symbolic segments."""
    g = FP.Graph(name)
    for nm, shp, dt in ext:
        g.t(nm, shp, dt, "ext")
    pl = FP.plan_task(g, segs, [e[0] for e in ext])
    if pl.total_gprs > 30:
        raise SystemExit("%s: GPR budget exceeded: %d" % (name, pl.total_gprs))
    d = os.path.join(out_root, name)
    if os.path.isdir(d):
        shutil.rmtree(d)
    ker, specs = FP.run_emit(segs, pl, name, d, [e[0] for e in ext])
    # bufroles.txt: idx name size usage
    d_bn = json.load(open(os.path.join(d, "bufnames.json")))["buffers"]
    with open(os.path.join(d, "bufroles.txt"), "w") as f:
        for idx in sorted(int(k) for k in d_bn):
            b = d_bn[str(idx)]
            f.write("%d %s %d %d\n" % (idx, b["name"], b["size"],
                                       b["usage"]))
    print("%-10s segs=%-2d bufs=%-2d ro=%d gprs=%-2d image=%-7d blob=%d" %
          (name, len(specs), len(pl.buf_sizes), len(pl.ro_blocks),
           pl.total_gprs, len(ker.image), len(ker.blob)))
    return d


def main():
    out_root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fusion_taska"
    os.makedirs(out_root, exist_ok=True)
    be = FP.Backend()
    R = FP.lower_regions

    # ---- template infos -------------------------------------------------
    qkn_q = tinfo(be, "bin1024", None, be.tpl_qknorm_cs(16, 16))
    qkn_k = tinfo(be, "bin512", None, be.tpl_qknorm_cs(8, 8))
    cast_q = tinfo(be, None, 2048, be.tpl_cast(193, 8192))
    cast_kv = tinfo(be, "bin1024", None, be.tpl_cast(193, 4096))
    q_a = tinfo(be, "bin512", None, be.tpl_quant(1024, False, 2048,
                                                 amax_only=True))
    q_f = tinfo(be, "bin512", None, be.tpl_quant(1024, True, 2048,
                                                 write_scale=True))

    # ---- (re)build taskA and qkv using the fusion pass ------------------
    g_full = FP.decode_layer_ir(with_attention=True)
    names = [o.name for o in g_full.ops]
    a_ops = [o for o in g_full.ops[:names.index("attn_qk")]
             if o.op in ("linear", "cast", "qk_norm_rope")]
    regs = FP.match_regions(g_full)
    # ---- taskA sub-graph ------------------------------------------------
    ga = FP.Graph("taskA")
    used = set()
    for o in a_ops:
        used.update(o.inputs)
        used.update(o.outputs)
    for nm, t in g_full.tensors.items():
        if nm in used:
            role = t.role if t.role in ("ext", "state", "weight", "ro") else "act"
            ga.t(nm, t.shape, t.dtype, role)
    ga.ops = list(a_ops)
    aregs = FP.match_regions(ga)
    alow = FP.lower_regions(ga, aregs, be)
    aext = FP.external_order(ga)
    emit_model(out_root, "taskA", [(n, ga.tensors[n].shape,
                                    ga.tensors[n].dtype) for n in aext],
               alow.segs)

    # qkv = the matmul group region only
    qkv_reg = [r for r in aregs if r.kind == "P_MATMUL_GROUP"][0]
    qkv_low = FP.lower_regions(ga, [qkv_reg], be)
    qkv_used = set()
    for o in qkv_reg.ops + qkv_reg.info["post"]:
        qkv_used.update(o.inputs)
    qkv_ext = [n for n in aext if n in qkv_used]
    emit_model(out_root, "qkv", [(n, ga.tensors[n].shape,
                                  ga.tensors[n].dtype) for n in qkv_ext],
               qkv_low.segs)

    # ---- small hand-built isolation models ------------------------------
    X = [("x", (1024,), "f16")]
    W3 = [("Wq", (1024, 2048), "i8"), ("Wk", (1024, 1024), "i8"),
          ("Wv", (1024, 1024), "i8"), ("ro_q", (2048, 4), "f32"),
          ("ro_k", (1024, 4), "f32"), ("ro_v", (1024, 4), "f32")]
    QKV_OUT = [("q_f32", (2048,), "f32"), ("k_f32", (1024,), "f32"),
               ("v_f32", (1024,), "f32")]

    # qkv_mm: quant + 3 mm
    segs = [
        vpu(q_a, {"b0": "x", "b1": "x", "b2": "@Aq"}, "amax"),
        vpu(q_f, {"b0": "x", "b1": "@Aq", "b2": "@Aq"}, "quant"),
        mk_tae(be, (1, 1024, 2048), "@Aq", "Wq", "q_f32", "ro_q", "q_proj"),
        mk_tae(be, (1, 1024, 1024), "@Aq", "Wk", "k_f32", "ro_k", "k_proj"),
        mk_tae(be, (1, 1024, 1024), "@Aq", "Wv", "v_f32", "ro_v", "v_proj"),
    ]
    emit_model(out_root, "qkv_mm", X + W3 + QKV_OUT, segs)

    # tae3: 3 mm only, Aq external (int8 1024 B)
    AQ = [("Aq", (1024,), "u8")]
    segs = [
        mk_tae(be, (1, 1024, 2048), "Aq", "Wq", "q_f32", "ro_q", "q_proj"),
        mk_tae(be, (1, 1024, 1024), "Aq", "Wk", "k_f32", "ro_k", "k_proj"),
        mk_tae(be, (1, 1024, 1024), "Aq", "Wv", "v_f32", "ro_v", "v_proj"),
    ]
    emit_model(out_root, "tae3", AQ + W3 + QKV_OUT, segs)

    # tae1_q: single mm
    emit_model(out_root, "tae1_q",
               AQ + [("Wq", (1024, 2048), "i8"), ("ro_q", (2048, 4), "f32"),
                     ("q_f32", (2048,), "f32")],
               [mk_tae(be, (1, 1024, 2048), "Aq", "Wq", "q_f32", "ro_q",
                       "q_proj")])

    # cast3: q/k/v casts (scale slot read from Aq at word K/4)
    F32 = [("q_f32", (2048,), "f32"), ("k_f32", (1024,), "f32"),
           ("v_f32", (1024,), "f32"), ("Aq", (8192,), "u8")]
    CAST_SEGS = [
        vpu(cast_q, {"b0": "q_f32", "b1": "Aq", "b2": "q"}, "cast_q"),
        vpu(cast_kv, {"b0": "k_f32", "b1": "Aq", "b2": "k"}, "cast_k"),
        vpu(cast_kv, {"b0": "v_f32", "b1": "Aq", "b2": "v"}, "cast_v"),
    ]
    QKV_F16 = [("q", (2048,), "f16"), ("k", (1024,), "f16"),
               ("v", (1024,), "f16")]
    emit_model(out_root, "cast3", F32 + QKV_F16, CAST_SEGS)

    # qknorm2: qknorm q + k
    QKT = [("q", (2048,), "f16"), ("k", (1024,), "f16"), QK_TABLE]
    QKR = [("qr", (2048,), "f16"), ("kr", (1024,), "f16")]
    QKN_SEGS = [
        vpu(qkn_q, {"b0": "q", "b1": "qk_table", "b2": "qr"}, "qknorm_q"),
        vpu(qkn_k, {"b0": "k", "b1": "qk_table", "b2": "kr"}, "qknorm_k"),
    ]
    emit_model(out_root, "qknorm2", QKT + QKR, QKN_SEGS)
    emit_model(out_root, "qknorm_q", [("q", (2048,), "f16"), QK_TABLE,
                                      ("qr", (2048,), "f16")],
               [QKN_SEGS[0]])
    emit_model(out_root, "qknorm_k", [("k", (1024,), "f16"), QK_TABLE,
                                      ("kr", (1024,), "f16")],
               [QKN_SEGS[1]])

    # cast_qk: casts + qknorm (the "cast + qknorm" super-task)
    emit_model(out_root, "cast_qk", F32 + [QK_TABLE] + QKV_F16 + QKR,
               CAST_SEGS + QKN_SEGS)
    print("done ->", out_root)


if __name__ == "__main__":
    main()
