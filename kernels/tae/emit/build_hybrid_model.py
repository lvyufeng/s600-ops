#!/usr/bin/env python3
"""Package the existing hybrid ACU+VPU IRs (mm32/mm64/mm128 si8) into a
bootstrap model for the self-hosted hybrid image emitter.

The model keeps ACU/VPU instructions and relocatable token targets in
symbolic form so the emitter can both reproduce the original image
byte-for-byte and later place sections at new offsets (super-tasks).
"""
import base64
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TAE_DIR = os.path.dirname(HERE)
sys.path.insert(0, TAE_DIR)
import gen_tae  # noqa: E402

IR_DIR = os.path.join(TAE_DIR, "ir")
MODEL_PATH = os.path.join(HERE, "hybrid_model.json")


def tok_info(tok):
    """Return (kind, target_off) for a symbolic token, or None."""
    if not isinstance(tok, str) or not tok.startswith("@"):
        return None
    if tok.startswith("@VTEXT8("):
        return (1, int(tok[8:-1], 0))
    if tok.startswith("@VTEXT4("):
        return (0, int(tok[8:-1], 0))
    if tok.startswith("@VCMD4("):
        return (0, int(tok[7:-1], 0))
    raise SystemExit("unknown token %r" % tok)


def pack_words(vals):
    return base64.b64encode(struct.pack("<%dI" % len(vals), *vals)).decode("ascii")


def pack_pairs(pairs):
    flat = []
    for off, reg, val, tok in pairs:
        flat.extend([off, reg, val,
                     0 if tok is None else ((tok[0] << 31) | tok[1])])
    raw = struct.pack("<%dI" % len(flat), *flat)
    return base64.b64encode(raw).decode("ascii")


def load_ir(path):
    ir = gen_tae.parse_ir(path)
    name = ir["name"]
    acu_ops, acu_imms, acu_toks = [], [], {}
    for i, (imm, op) in enumerate(ir["acu_text"]["ins"]):
        tok = tok_info(imm) if isinstance(imm, str) else None
        acu_ops.append(op)
        acu_imms.append(gen_tae.resolve(imm, ir))
        if tok is not None:
            acu_toks[str(i)] = list(tok)
    cmd_blocks = []
    for blk in ir["vpu_cmd"]["blocks"]:
        pairs = []
        for off, reg, val in blk["pairs"]:
            tok = tok_info(val) if isinstance(val, str) else None
            pairs.append([off, reg, gen_tae.resolve(val, ir),
                          list(tok) if tok else None])
        cmd_blocks.append({"addr": blk["addr"], "size": blk["size"],
                           "pairs": pairs})
    vpu_text = [[int(imm), int(op)] for imm, op in ir["vpu_text"]["ins"]]
    ro = ir["rodata"]
    rodata = {"addr": ro["addr"], "channels": ro["channels"], "q": ro["q"]}
    if ro.get("const0") is not None:
        rodata["const0"] = ro["const0"]
        rodata["count0"] = ro["count"]
        rodata["value0"] = ro["value"]
    if ir.get("const_pre") is not None:
        rodata["const_pre"] = list(ir["const_pre"])
    relocs = [[off, kind] for off, kind in gen_tae.relocs_from_ir(ir)]
    return {
        "name": name,
        "shape": list(ir["shape"]),
        "image_len": ir["image_len"],
        "low_region": list(ir["low_region"]),
        "layout": {
            "rodata_off": ro["addr"],
            "acu_off": ir["acu_text"]["addr"],
            "vpu_cmd": [[b["addr"], b["size"]] for b in cmd_blocks],
            "vpu_text_off": ir["vpu_text"]["addr"],
            "vpu_text_len": len(vpu_text) * 8,
        },
        "rodata": rodata,
        "acu_ops_b64": pack_words(acu_ops),
        "acu_imms_b64": pack_words(acu_imms),
        "acu_tokens": acu_toks,
        "vpu_cmd": cmd_blocks,
        "vpu_text_b64": pack_pairs([(0, imm, op, None) for imm, op in vpu_text]),
        "blob_b64": base64.b64encode(ir["blob"]).decode("ascii"),
        "bufs": [list(x) for x in ir["bufs"]],
        "patches": [list(x) for x in ir["patches"]],
        "relocs": relocs,
    }


def main():
    model = {"version": 1, "family": "hybrid_mm_si8", "programs": {}}
    for base in ("mm32_8", "mm64_8", "mm128_8"):
        path = os.path.join(IR_DIR, base + ".ir")
        prog = load_ir(path)
        model["programs"][prog["name"]] = prog
        print("loaded %-16s acu=%d vpu_cmd=%d vpu_text=%d relocs=%d" %
              (prog["name"], len(base64.b64decode(prog["acu_ops_b64"])) // 4,
               len(prog["vpu_cmd"]),
               len(base64.b64decode(prog["vpu_text_b64"])) // 16,
               len(prog["relocs"])))
    with open(MODEL_PATH, "w") as f:
        json.dump(model, f, separators=(",", ":"), sort_keys=True)
    print("wrote %s (%d bytes)" % (MODEL_PATH, os.path.getsize(MODEL_PATH)))


if __name__ == "__main__":
    main()
