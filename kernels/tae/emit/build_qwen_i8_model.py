#!/usr/bin/env python3
"""Derive the bootstrap Qwen i8 TAE schedule model from the captured IRs.

This is a *bootstrap* schedule-table model for stage 1 of the self-hosted
ACU emitter: it packages the instruction streams of the 12 existing Qwen i8
kernels plus two affine shape families (K variation at N=1024, N variation
at K=1024) into a compact base64 model.  The emitter itself never reads the
captured IR files; all instruction encoding, image layout, blob patching and
relocation are performed by emit/acu_emit.py.

Stage 2 replaces these bootstrap tables with a generic tiling/schedule model.
"""
import base64
import glob
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TAE_DIR = os.path.dirname(HERE)
sys.path.insert(0, TAE_DIR)
import gen_tae  # noqa: E402

IR_DIR = os.path.join(TAE_DIR, "ir_qwen")
MODEL_PATH = os.path.join(HERE, "qwen_i8_model.json")
LOW_LEN = 0xA0000


def b64_words(vals):
    return base64.b64encode(struct.pack("<%dI" % len(vals), *vals)).decode("ascii")


def load_shape(path):
    ir = gen_tae.parse_ir(path)
    base = os.path.basename(path)[:-3]
    parts = base.split("_")
    M = int(parts[1][1:])
    K = int(parts[2][1:])
    N = int(parts[3][1:])
    assert base.startswith("i8_m") and ir["shape"] is None
    ops = [op for _, op in ir["acu_text"]["ins"]]
    imms = [gen_tae.resolve(imm, ir) for imm, _ in ir["acu_text"]["ins"]]
    ro = ir["rodata"]
    layout = {
        "ro_off": ro["addr"],
        "acu_off": ir["acu_text"]["addr"],
        "image_len": ir["image_len"],
    }
    return {
        "M": M, "K": K, "N": N, "name": "tae_" + base,
        "layout": layout,
        "text_bytes": len(ops) * 8,
        "ops_b64": b64_words(ops),
        "imms_b64": b64_words(imms),
        "rodata": {"channels": ro["channels"], "q": ro["q"]},
        "blob_b64": base64.b64encode(ir["blob"]).decode("ascii"),
        "bufs": [list(x) for x in ir["bufs"]],
        "patches": [list(x) for x in ir["patches"]],
        "relocs": [list(x) for x in gen_tae.relocs_from_ir(ir)],
    }


def diff_words(a, b):
    out = []
    for x, y in zip(a, b):
        d = (y - x) & 0xFFFFFFFF
        if d & 0x80000000:
            d -= 0x100000000
        out.append(d & 0xFFFFFFFF)
    return out


def main():
    paths = sorted(glob.glob(os.path.join(IR_DIR, "*.ir")))
    if not paths:
        raise SystemExit("no IRs in %s" % IR_DIR)
    shapes = {}
    for p in paths:
        s = load_shape(p)
        key = "%dx%dx%d" % (s["M"], s["K"], s["N"])
        shapes[key] = s
        print("loaded %-22s ins=%d ro=%#x acu=%#x img=%#x"
              % (key, len(base64.b64decode(s["ops_b64"])) // 4,
                 s["layout"]["ro_off"], s["layout"]["acu_off"],
                 s["layout"]["image_len"]))

    # Affine families: same-length shapes differing in one dimension.
    families = {}
    for M, K0, K1, N in [(16, 2048, 3072, 1024), (1, 2048, 3072, 1024)]:
        a = shapes["%dx%dx%d" % (M, K0, N)]
        b = shapes["%dx%dx%d" % (M, K1, N)]
        ao = struct.unpack("<%dI" % (len(base64.b64decode(a["ops_b64"])) // 4),
                           base64.b64decode(a["ops_b64"]))
        bo = struct.unpack("<%dI" % (len(base64.b64decode(b["ops_b64"])) // 4),
                           base64.b64decode(b["ops_b64"]))
        ai = struct.unpack("<%dI" % (len(base64.b64decode(a["imms_b64"])) // 4),
                           base64.b64decode(a["imms_b64"]))
        bi = struct.unpack("<%dI" % (len(base64.b64decode(b["imms_b64"])) // 4),
                           base64.b64decode(b["imms_b64"]))
        assert len(ao) == len(bo) == len(ai) == len(bi)
        families["k_affine_%d_n1024" % M] = {
            "family": "k_affine", "M": M, "K0": K0, "Kstep": K1 - K0,
            "N": N, "insn_count": len(ao),
            "ops_b64": a["ops_b64"], "imms_b64": a["imms_b64"],
            "dops_b64": b64_words(diff_words(ao, bo)),
            "dimms_b64": b64_words(diff_words(ai, bi)),
        }
        print("family k_affine_%d_n1024: K0=%d step=%d ins=%d"
              % (M, K0, K1 - K0, len(ao)))

    # Zero-metadata blob template for newly emitted shapes: take the base
    # blob and clear graph/name hash fields (verified inert for TAE) and the
    # variable size words filled by the emitter.
    base = bytearray(base64.b64decode(shapes["16x1024x1024"]["blob_b64"]))
    for off in (0xA8, 0x3BC, 0x3C8, 0x3CC):
        struct.pack_into("<I", base, off, 0)
    for off in (0xE0, 0x138, 0x190, 0x1E8, 0x260):
        struct.pack_into("<I", base, off, 0)
    blob_template = base64.b64encode(bytes(base)).decode("ascii")

    model = {
        "version": 1,
        "generator": "kernels/tae/emit/build_qwen_i8_model.py",
        "family": "qwen_i8",
        "low_len": LOW_LEN,
        "rodata_q": [0.0, 1.0, 1.0, 0.0],
        "blob_template_b64": blob_template,
        "shapes": shapes,
        "families": families,
    }
    with open(MODEL_PATH, "w") as f:
        json.dump(model, f, separators=(",", ":"), sort_keys=True)
    print("wrote %s (%d bytes, %d shapes, %d families)"
          % (MODEL_PATH, os.path.getsize(MODEL_PATH), len(shapes),
             len(families)))


if __name__ == "__main__":
    main()
