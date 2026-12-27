#!/usr/bin/env python3
"""qk4_extract.py -- emit the QK 4-term compact (M=1, 64 batch slots) TAE
segment descriptor from the captured oracle IR bmm64_m1_k128_n64.ir.

The oracle kernel is a batch=64 M=1 K=128 N=64 int8 matmul: C[s]=A[s]@B[s].
Its compiler schedule uses irregular chunks (4 A chunks x 16 slots, 20 B
chunks x 3 slots + 4 x 1 slot, 21 FIN chunks).  We retarget it to the
compact GQA layout by patching only the setup CMDs:

  A: 4096 B = [Qhi p=0..15][Qlo p=0..15],  p -> h: p<8: h=2p; p>=8: h=2(p-8)+1
     chunks: Qhi,Qhi,Qlo,Qlo  -> CMD 0,0,0x40,0x40
  B: 163840 B = 20 slots:
     [0..7]=Khi g0..7, [8]=Khi0, [9]=Khi7,
     [10..17]=Klo g0..7, [18]=Klo0, [19]=Klo1
     B chunks: 20 triples + 4 singles -> patched CMDs below
  C: 16384 B = 64 slots f32[64]:
     local slot s=16*b+p, block b terms:
       b=0: t0 QhKh, b=1: t1 QhKl, b=2: t3 QlKl, b=3: t2 QlKh
     combine_qk reads for head h (p=p(h)):
       C0=C[p], C1=C[16+p], C2=C[48+p], C3=C[32+p]

Usage:
  python3 kernels/tae/emit/super_sim/qk4_extract.py [OUT.json]
  (default OUT: qk4_desc.json next to this script; needs
   kernels/tae/ir_bmm/bmm64_m1_k128_n64.ir)
"""
import base64
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "kernels", "tae"))
sys.path.insert(0, os.path.join(REPO, "kernels", "tae", "emit"))
import gen_tae  # noqa: E402
import bmm_tiling as BT  # noqa: E402
import super_emit  # noqa: E402

ARGS = {2: "A", 4: "B", 5: "ro", 6: "C"}
RO_OFF = 0xA0BC0
LOW_LEN = 0x0A0000
Q_REC = (0.0, 1.0, 1.0, 0.0)
NAME = "bmm64_m1_k128_n64"
A_BYTES = 4096
B_BYTES = 163840
C_BYTES = 16384
A_CMDS = [0x000, 0x000, 0x040, 0x040]
# 20 triples then 4 singles; B physical slot indices (CMD = slot*0x100)
B_TRIPLE_SLOTS = [0, 3, 6, 1, 4, 9, 12, 15, 10, 13,
                  16, 11, 14, 17, 12, 15, 0, 3, 6, 1]
B_SINGLE_SLOTS = [4, 5, 6, 7]
B_CMDS = [s * 0x100 for s in B_TRIPLE_SLOTS + B_SINGLE_SLOTS]


def build():
    ir = gen_tae.parse_ir(os.path.join(REPO, "kernels", "tae", "ir_bmm",
                                       NAME + ".ir"))
    dec = BT.A.disassemble(BT.A.parse_ir(os.path.join(
        REPO, "kernels", "tae", "ir_bmm", NAME + ".ir")).insns, 0)
    ops = []
    for h in BT._setup_ops(dec):
        if h["f0"] is None or h["cmd"] is None:
            continue
        ops.append((h["idx"], (h["f0"] + 1) * 0x80, h["cmd"]))
    ops.sort()
    Aops = [o for o in ops if o[1] == 2048]
    Bops = [o for o in ops if o[1] in (24576, 8192)]
    assert len(Aops) == 4 and len(Bops) == 24, (len(Aops), len(Bops))
    ins = [[gen_tae.resolve(imm, ir) & 0xffffffff, op & 0xffffffff]
           for imm, op in ir["acu_text"]["ins"]]
    for (idx, _ch, _old), cmd in zip(Aops, A_CMDS):
        ins[idx][0] = cmd
    for (idx, _ch, _old), cmd in zip(Bops, B_CMDS):
        ins[idx][0] = cmd
    blob = bytearray(ir["blob"])
    for off, val in ((0xE0, A_BYTES), (0x138, B_BYTES), (0x1E8, C_BYTES)):
        old = struct.unpack_from("<I", blob, off)[0]
        if old != val:
            struct.pack_into("<I", blob, off, val)
    ir2 = dict(ir)
    ir2["acu_text"] = dict(ir["acu_text"])
    ir2["acu_text"]["ins"] = [("%08x" % x, op) for x, op in ins]
    ir2["blob"] = bytes(blob)
    image = gen_tae.build_image(ir2, bytes(LOW_LEN))
    return ir, image, bytes(blob)


def extract(ir, image, blob):
    pb = super_emit.parse_blob(blob)
    ms = pb["memspaces"]
    gprs = pb["gprs"][0]
    text_bytes = ms[0]["size"]
    assert text_bytes % 16 == 0, text_bytes
    ro_size = 64 * 16
    acu_off = RO_OFF + ro_size
    raw = struct.unpack_from("<%dI" % (text_bytes // 4), image, acu_off)
    imms, ops = list(raw[0::2]), list(raw[1::2])
    used_args = {}
    for op in ops:
        if ((op >> 20) & 0xFF) in (0x18, 0x98) and ((op >> 16) & 0xF) == 0:
            a = op & 0xFFFF
            used_args[a] = used_args.get(a, 0) + 1
    abs_like = [v for v in imms if 0x1000 <= v < 0x200000 and (v & 0x3) == 0]
    role_by_size = {A_BYTES: "A", B_BYTES: "B", C_BYTES: "C", ro_size: "ro"}
    ms_roles = [role_by_size.get(m.get("size"), "?") for m in ms]
    gpr_map = [(reg, typ, val, ms_roles[val] if typ == 1 and val < len(ms_roles) else "special")
               for reg, typ, val in gprs]
    seg = {
        "name": "bmm_i8_qk_c4", "kind": "tae", "dtype": "teb_bmm_i8_4term",
        "terms": 4, "bmm_kind": "qk_c4", "shape": [1, 128, 64],
        "M": 1, "K": 128, "N": 64,
        "text_bytes": text_bytes, "insns": len(ops),
        "image": {"ro_off": RO_OFF, "ro_N": 64, "ro_size": ro_size,
                  "ro_rec": list(Q_REC), "acu_off": acu_off,
                  "image_len": len(image)},
        "buf_sizes": {"A": A_BYTES, "B": B_BYTES, "C": C_BYTES},
        "args": {str(k): v for k, v in ARGS.items()},
        "setup_args_used": {str(k): v for k, v in sorted(used_args.items())},
        "blob": {"len": len(blob), "memspaces": ms, "memspace_roles": ms_roles,
                 "gprs": [[r, t, v, role] for r, t, v, role in gpr_map]},
        "image_text_sha256": hashlib.sha256(image[acu_off:acu_off + text_bytes]).hexdigest(),
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "imms_abs_like_count": len(abs_like),
        "imms_abs_like_sample": abs_like[:8],
        "ops_b64": base64.b64encode(struct.pack("<%dI" % len(ops), *ops)).decode(),
        "imms_b64": base64.b64encode(struct.pack("<%dI" % len(imms), *imms)).decode(),
    }
    return seg


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "qk4_desc.json")
    ir, image, blob = build()
    seg = extract(ir, image, blob)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump({"segments": {"qk_c4": seg}}, open(out, "w"))
    print("wrote %s: text=%d insns=%d A=%d B=%d C=%d sha=%s" % (
        out, seg["text_bytes"], seg["insns"], A_BYTES, B_BYTES, C_BYTES,
        seg["image_text_sha256"][:16]))


if __name__ == "__main__":
    main()
