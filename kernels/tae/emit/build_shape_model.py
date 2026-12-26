#!/usr/bin/env python3
"""Build ``shape_tiling_model.json`` from the captured Qwen i8 IRs.

The model is *derived* from the read-only IRs in ``kernels/tae/ir_qwen``; no
capture bytes are stored as an opaque blob.  Only the structurally meaningful
templates are kept:

    ops0 / imms0          header + tile 0 body at T = T_REF (N = 3072)
    hdr_t_indices         [imm_index, slope] pairs for the T-linear header
    ops_int               opcode list of the 332-instruction interior body
    imms_int_j1 / _j2     imm templates for j = 1 (odd) and j = 2 (even)
    ops_fin / imms_fin    final body (292 instructions) at T = 4, j = 3

``shape_tiling.build_program()`` recombines these with the rule tables in
``shape_tiling.py``.  This script self-checks that the recombination is
byte-identical to both captured shapes (16x1024x1024 and 16x1024x3072).

Usage:
    python3 kernels/tae/emit/build_shape_model.py [--write] [--check]
"""
import argparse
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
IR_DIR = os.path.join(REPO, "kernels", "tae", "ir_qwen")
QWEN_MODEL = os.path.join(HERE, "qwen_i8_model.json")
OUT_PATH = os.path.join(HERE, "shape_tiling_model.json")
NEWDATA_PATH = os.path.join(REPO, "src", "tae", "tae_i8_newdata.c")
NEW_SHAPES = [(16, 1024, 4096), (16, 1024, 6144),
              (1, 1024, 4096), (1, 1024, 6144),
              (16, 2048, 2048), (16, 3072, 2048)]

sys.path.insert(0, os.path.join(REPO, "kernels", "tae"))
sys.path.insert(0, HERE)
import gen_tae  # noqa: E402
import shape_tiling  # noqa: E402

REF_T12 = os.path.join(IR_DIR, "i8_m16_k1024_n3072.ir")
REF_T4 = os.path.join(IR_DIR, "i8_m16_k1024_n1024.ir")
REF_M1_T12 = os.path.join(IR_DIR, "i8_m1_k1024_n3072.ir")
REF_M1_T4 = os.path.join(IR_DIR, "i8_m1_k1024_n1024.ir")

S4_OP = 0xFC000000
S4_IMM = 0x400


def _load_ir(path):
    ir = gen_tae.parse_ir(path)
    ins = ir["acu_text"]["ins"]
    ops, imms = [], []
    for imm, op in ins:
        imms.append(gen_tae.resolve(imm, ir) & 0xFFFFFFFF)
        ops.append(op & 0xFFFFFFFF)
    return ops, imms


def _split_blocks(ops, imms):
    """Split into N-tile blocks at the end of every 4-instruction S4 flag run."""
    ends = []
    i = 0
    n = len(ops)
    while i + 3 < n:
        if (all(ops[i + k] == S4_OP for k in range(4))
                and imms[i] == S4_IMM):
            ends.append(i + 4)
            i += 4
        else:
            i += 1
    blocks = []
    a = 0
    for e in ends:
        blocks.append((ops[a:e], imms[a:e]))
        a = e
    assert a == len(ops), "trailing instructions after last S4"
    return blocks


def _md5(ops, imms):
    h = hashlib.md5()
    h.update(struct.pack("<%dI" % len(ops), *ops))
    h.update(struct.pack("<%dI" % len(imms), *imms))
    return h.hexdigest()


def _split_m1(ops, imms, T):
    """Split an M=1 program into header / tile0 / interiors / final.
    M=1 bodies have no S4 flags, so fixed lengths are used (asserted)."""
    exp = 332 + 438 + 302 * (T - 2) + 258
    assert len(ops) == exp, (len(ops), exp)
    out = {"hdr": (ops[0:332], imms[0:332]),
           "b0": (ops[332:770], imms[332:770])}
    pos = 770
    ints = []
    for _ in range(T - 2):
        ints.append((ops[pos:pos + 302], imms[pos:pos + 302]))
        pos += 302
    out["int"] = ints
    out["fin"] = (ops[pos:pos + 258], imms[pos:pos + 258])
    return out


def build_m1_model():
    ops12, imms12 = _load_ir(REF_M1_T12)
    ops4, imms4 = _load_ir(REF_M1_T4)
    s12 = _split_m1(ops12, imms12, 12)
    s4 = _split_m1(ops4, imms4, 4)
    # structural invariants
    assert s12["hdr"][0] == s4["hdr"][0], "M=1 header opcodes differ"
    assert s12["b0"][0] == s4["b0"][0], "M=1 tile0 opcodes differ"
    ops_int, imms_int_j1 = s12["int"][0]
    imms_int_j2 = s12["int"][1][1]
    for ops, _ in s12["int"]:
        assert ops == ops_int, "M=1 interior opcodes differ"
    ops_fin, imms_fin = s4["fin"]
    # final = interior[0:76] + interior[116:296] + interior[296] + one flag
    exp_fin_ops = (ops_int[:76] + ops_int[116:296]
                   + [ops_int[296], 0xFC000000])
    assert ops_fin == exp_fin_ops, "M=1 final opcode layout mismatch"
    assert imms_fin[-1] == 0x400

    def slopes(i12, i4):
        idx = []
        for i in range(len(i12)):
            if i12[i] != i4[i]:
                d = i12[i] - i4[i]
                assert d % 8 == 0, "slot %d delta %#x not /8" % (i, d)
                idx.append([i, d // 8])
        return idx

    hdr_t = slopes(s12["hdr"][1], s4["hdr"][1])
    b0_t = slopes(s12["b0"][1], s4["b0"][1])
    assert len(hdr_t) == 7 and len(b0_t) == 7, (len(hdr_t), len(b0_t))

    def md5pair(ops, imms):
        return _md5(ops, imms)

    m1 = {
        "ops_hdr_b64": shape_tiling._b64_words(s12["hdr"][0]),
        "imms_hdr_b64": shape_tiling._b64_words(s12["hdr"][1]),
        "hdr_t_indices": hdr_t,
        "ops_b0_b64": shape_tiling._b64_words(s12["b0"][0]),
        "imms_b0_b64": shape_tiling._b64_words(s12["b0"][1]),
        "b0_t_indices": b0_t,
        "ops_int_b64": shape_tiling._b64_words(ops_int),
        "imms_int_j1_b64": shape_tiling._b64_words(imms_int_j1),
        "imms_int_j2_b64": shape_tiling._b64_words(imms_int_j2),
        "ops_fin_b64": shape_tiling._b64_words(ops_fin),
        "imms_fin_b64": shape_tiling._b64_words(imms_fin),
        "ref": {
            "1x1024x1024": {"T": 4, "md5": _md5(ops4, imms4),
                            "instructions": len(ops4)},
            "1x1024x3072": {"T": 12, "md5": _md5(ops12, imms12),
                            "instructions": len(ops12)},
        },
    }
    return m1


def build_model():
    ops12, imms12 = _load_ir(REF_T12)
    ops4, imms4 = _load_ir(REF_T4)
    b12 = _split_blocks(ops12, imms12)
    b4 = _split_blocks(ops4, imms4)
    assert [len(o) for o, _ in b12] == [924] + [332] * 10 + [292], \
        [len(o) for o, _ in b12]
    assert [len(o) for o, _ in b4] == [924, 332, 332, 292], \
        [len(o) for o, _ in b4]

    # ---- verify structural invariants -------------------------------------
    ops0, imms0 = b12[0]
    ops_int, imms_int_j1 = b12[1]
    _, imms_int_j2 = b12[2]
    for j in range(1, 11):
        assert b12[j][0] == ops_int, "interior opcode list differs at j=%d" % j
    # final body = interior body with [80:120] removed
    ops_fin, imms_fin = b4[3]
    assert ops_fin == ops_int[:80] + ops_int[120:], "final opcode mismatch"
    assert len(imms_fin) == 292
    # header T-linear slots: only two reference T values are captured, so the
    # slope is (v12 - v4) / (12 - 4); assert every delta is a multiple of 8.
    hdr_t_indices = []
    for i in range(924):
        if imms0[i] != b4[0][1][i]:
            d = imms0[i] - b4[0][1][i]
            assert d % 8 == 0, "header slot %d delta %#x not divisible by 8" % (i, d)
            hdr_t_indices.append([i, d // 8])
    # header opcodes must be identical across T
    assert ops0 == b4[0][0]

    model = {
        "version": 1,
        "family": "qwen_i8_n_tile_256",
        "M": 16,
        "K": 1024,
        "N_tile": 256,
        "T_ref": 12,
        "T_fin_ref": 4,
        "ops0_b64": shape_tiling._b64_words(ops0),
        "imms0_b64": shape_tiling._b64_words(imms0),
        "hdr_t_indices": hdr_t_indices,
        "ops_int_b64": shape_tiling._b64_words(ops_int),
        "imms_int_j1_b64": shape_tiling._b64_words(imms_int_j1),
        "imms_int_j2_b64": shape_tiling._b64_words(imms_int_j2),
        "ops_fin_b64": shape_tiling._b64_words(ops_fin),
        "imms_fin_b64": shape_tiling._b64_words(imms_fin),
        "ref": {
            "16x1024x1024": {"T": 4, "md5": _md5(ops4, imms4),
                             "instructions": len(ops4)},
            "16x1024x3072": {"T": 12, "md5": _md5(ops12, imms12),
                             "instructions": len(ops12)},
        },
        "m1": build_m1_model(),
    }
    return model


def load_model_dict(path=OUT_PATH):
    """Load the model JSON into runtime form (base64 -> int lists)."""
    return shape_tiling.load_model(path)


def verify(model_runtime, model_json=None):
    """Regenerate N=1024 and N=3072 and compare with the captured programs."""
    ok = True
    refs = {}
    if model_json is None:
        model_json = build_model()
    refs = model_json["ref"]
    for key, T in (("16x1024x1024", 4), ("16x1024x3072", 12)):
        ops, imms = shape_tiling.build_program(model_runtime, T)
        md5 = _md5(ops, imms)
        same = (md5 == refs[key]["md5"]
                and len(ops) == refs[key]["instructions"])
        print("  %-14s T=%2d ins=%5d md5=%s %s" % (
            key, T, len(ops), md5[:12], "OK" if same else "FAIL"))
        ok = ok and same
    # M=1
    m1_refs = model_json["m1"]["ref"]
    for key, T in (("1x1024x1024", 4), ("1x1024x3072", 12)):
        ops, imms = shape_tiling.build_m1_program(model_runtime["m1"], T)
        md5 = _md5(ops, imms)
        same = (md5 == m1_refs[key]["md5"]
                and len(ops) == m1_refs[key]["instructions"])
        print("  %-14s T=%2d ins=%5d md5=%s %s" % (
            key, T, len(ops), md5[:12], "OK" if same else "FAIL"))
        ok = ok and same
    # also compare against the stage-1 JSON programs when available
    if os.path.exists(QWEN_MODEL):
        with open(QWEN_MODEL) as f:
            q = json.load(f)["shapes"]
        for key, T in (("16x1024x1024", 4), ("16x1024x3072", 12)):
            ops, imms = shape_tiling.build_program(model_runtime, T)
            s = q[key]
            same = (ops == shape_tiling._words(s["ops_b64"])
                    and imms == shape_tiling._words(s["imms_b64"]))
            print("  vs stage-1 %-14s %s" % (key, "OK" if same else "FAIL"))
            ok = ok and same
        for key, T in (("1x1024x1024", 4), ("1x1024x3072", 12)):
            ops, imms = shape_tiling.build_m1_program(model_runtime["m1"], T)
            s = q[key]
            same = (ops == shape_tiling._words(s["ops_b64"])
                    and imms == shape_tiling._words(s["imms_b64"]))
            print("  vs stage-1 %-14s %s" % (key, "OK" if same else "FAIL"))
            ok = ok and same
    return ok


def _c_bytes(name, data, per_line=24):
    out = ["static const uint8_t %s[%d] = {" % (name, len(data))]
    for i in range(0, len(data), per_line):
        out.append("    " + ",".join("0x%02x" % b
                                     for b in data[i:i + per_line]) + ",")
    out.append("};")
    return out


def _c_arrays(M, K, N, ker):
    tag = "%d_%d_%d" % (M, K, N)
    out = []
    out += _c_bytes("s600__img_%s" % tag, ker.image)
    out += _c_bytes("s600__blob_%s" % tag, ker.blob, per_line=16)
    out.append("static const s600_buf_desc_t s600__bufs_%s[] = {" % tag)
    for idx, size, usage in ker.bufs:
        out.append("    {%du, %du, %d}," % (idx, size, usage))
    out.append("};")
    out.append("static const s600_patch_t s600__patches_%s[] = {" % tag)
    for kind, off, buf, delta in ker.patches:
        out.append("    {%d, %du, %d, %du}," % (kind, off, buf, delta))
    out.append("};")
    out.append("static const s600_tae_i8_desc_t s600__desc_%s = {" % tag)
    out.append('    "%s", %d, %d, %d,' % (ker.name, M, K, N))
    out.append("    s600__img_%s, sizeof(s600__img_%s)," % (tag, tag))
    out.append("    s600__blob_%s, sizeof(s600__blob_%s)," % (tag, tag))
    out.append("    s600__bufs_%s, sizeof(s600__bufs_%s) / sizeof(s600__bufs_%s[0]),"
               % (tag, tag, tag))
    out.append("    s600__patches_%s, sizeof(s600__patches_%s) / sizeof(s600__patches_%s[0]),"
               % (tag, tag, tag))
    out.append("    NULL, 0")
    out.append("};")
    return out


def emit_newdata_c(path=NEWDATA_PATH):
    """Generate src/tae/tae_i8_newdata.c embedding the new compact images and
    registering them via a constructor (see include/s600tae.h)."""
    sys.path.insert(0, HERE)
    import acu_emit
    em = acu_emit.AcuEmitter()
    out = [
        "/* auto-generated by kernels/tae/emit/build_shape_model.py --emit-c;"
        " do not edit by hand. */",
        "/*",
        " * Self-emitted Qwen i8 shapes from the N-tiling model (stage 2).",
        " * Images are the compact layout (ro=0x1000, acu=align(0x1000+16*N,0x100));",
        " * relocs are empty for ACU-only kernels.  A constructor registers the",
        " * shapes so s600_tae_mm_f16_supported()/find_kernel()/w8 see them.",
        " */",
        '#include "s600ops.h"',
        '#include "s600tae.h"',
        "#include <stddef.h>",
        "",
    ]
    names = []
    for (M, K, N) in NEW_SHAPES:
        ker = em.emit(M, K, N, compact=True)
        tag = "%d_%d_%d" % (M, K, N)
        out += _c_arrays(M, K, N, ker)
        out.append("")
        names.append(tag)
        print("  embed %-14s img=%dB text=%dB blob=%dB bufs=%d patches=%d"
              % (ker.name, len(ker.image), ker.layout["text_bytes"],
                 len(ker.blob), len(ker.bufs), len(ker.patches)))
    out.append("/* Exported, not static: a weak reference in tae_mm_f16.c pulls")
    out.append(" * this archive member in even with a static-archive link (a")
    out.append(" * constructor alone is not run for an unreferenced member). */")
    out.append("void s600__tae_i8_newdata_register(void) {")
    for tag in names:
        out.append("    (void)s600_tae_i8_register_shape(&s600__desc_%s);" % tag)
    out.append("}")
    out.append("")
    out.append("static void __attribute__((constructor))")
    out.append("s600__tae_i8_newdata_ctor(void) {")
    out.append("    s600__tae_i8_newdata_register();")
    out.append("}")
    out.append("")
    with open(path, "w") as f:
        f.write("\n".join(out))
    print("wrote", path, os.path.getsize(path), "bytes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write shape_tiling_model.json")
    ap.add_argument("--emit-c", action="store_true",
                    help="(re)generate src/tae/tae_i8_newdata.c with the 4 new "
                         "compact shapes registered via constructor")
    ap.add_argument("--check", action="store_true",
                    help="only verify (default is verify too)")
    args = ap.parse_args()
    print("building model from", IR_DIR)
    mj = build_model()
    print("header T-linear slots:", len(mj["hdr_t_indices"]))
    print("ref:", json.dumps(mj["ref"], indent=2))
    if args.write:
        with open(OUT_PATH, "w") as f:
            json.dump(mj, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote", OUT_PATH, os.path.getsize(OUT_PATH), "bytes")
    if os.path.exists(OUT_PATH):
        mr = load_model_dict(OUT_PATH)
    else:
        mr = {
            "m1": shape_tiling._decode_model(mj["m1"]),
            "ops0": shape_tiling._words(mj["ops0_b64"]),
            "imms0": shape_tiling._words(mj["imms0_b64"]),
            "hdr_t_indices": [tuple(x) for x in mj["hdr_t_indices"]],
            "ops_int": shape_tiling._words(mj["ops_int_b64"]),
            "imms_int_j1": shape_tiling._words(mj["imms_int_j1_b64"]),
            "imms_int_j2": shape_tiling._words(mj["imms_int_j2_b64"]),
            "ops_fin": shape_tiling._words(mj["ops_fin_b64"]),
            "imms_fin": shape_tiling._words(mj["imms_fin_b64"]),
        }
    print("verify:")
    ok = verify(mr, mj)
    if args.emit_c:
        print("emit C:")
        emit_newdata_c()
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
