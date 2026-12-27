#!/usr/bin/env python3
"""bmm_seg_extract.py -- extract the device-int8 2-term QK/PV bmm kernels as
composable TAE segments for super-task emission (a2-bmm-seg).

Reads the generated C data file (src/tae/tae_bmm_i8_data.c), rebuilds the
runtime images (LZ4 "high" block + q rodata), parses the blobs (memspace table
/ GPR bindings) with super_emit.parse_blob, and emits:

  <out>/bmm_seg_desc.json   full descriptor of the QK (and PV) segment:
                            image layout, text bytes, setup-instruction arg
                            map, buffer sizes, rodata, memspaces, GPR binding,
                            ops/imms (base64)
  <out>/qk/                 one-segment super-task (QK)
  <out>/pv/                 one-segment super-task (PV)
  <out>/qk_pv/              two-segment super-task (QK then PV)
  <out>/qk/in_*.bin ...     deterministic int8 test inputs (A, B) for the
                            board driver tests/test_bmm_seg.c

Usage:
  python3 kernels/tae/emit/super_sim/bmm_seg_extract.py [--out DIR]
  (default --out: the super_sim directory; writes bmm_seg_desc.json there and
   the one/two-segment test models + in_*.bin fixtures in OUT/qk, OUT/pv,
   OUT/qk_pv; needs src/tae/tae_bmm_i8_data.c)
"""
import argparse
import base64
import copy
import hashlib
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, EMIT)
import super_emit  # noqa: E402
from acu_emit import EmittedKernel  # noqa: E402

DATA_C = os.path.join(REPO, "src", "tae", "tae_bmm_i8_data.c")
LOW_LEN = 0x0A0000
RO_OFF = 0xA0BC0                 # S600_TAE_I8_RO_OFF in the generated data
Q_REC = (0.0, 1.0, 1.0, 0.0)     # q_tae_bmm_i8_* = {0,1,1,0} f32
ARGS = {2: "A", 4: "B", 5: "ro", 6: "C"}

# s600__tae_bmm_i8_shapes[] entries (terms=2): A/B/C bytes per 64-key block,
# block strides, from src/tae/tae_bmm_i8_internal.h + generated table.
SHAPES = {
    (16, 128, 64): {"terms": 2, "kind": "qk", "key": "2term_qk_m16_k128_n64",
                    "A": 65536, "B": 131072, "C": 196608},
    (16, 64, 128): {"terms": 2, "kind": "pv", "key": "2term_pv_m16_k64_n128",
                    "A": 49152, "B": 131072, "C": 393216},
    # compact M=1 variants (no 16-row C/A padding; PV B is 24-slot pair layout)
    (1, 128, 64): {"terms": 2, "kind": "qk_c", "key": "2term_qk_compact_m1_k128_n64",
                   "A": 4096, "B": 131072, "C": 12288},
    (1, 64, 128): {"terms": 2, "kind": "pv_c", "key": "2term_pv_compact_m1_k64_n128",
                   "A": 3072, "B": 196608, "C": 24576},
}


def lz4_block_decode(src, dst_len):
    ip, op, out = 0, 0, bytearray()
    while ip < len(src):
        token = src[ip]; ip += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[ip]; ip += 1
                lit += b
                if b != 255:
                    break
        out += src[ip:ip + lit]; ip += lit
        if ip >= len(src):
            break
        off = src[ip] | (src[ip + 1] << 8); ip += 2
        ml = (token & 0xF) + 4
        if (token & 0xF) == 15:
            while True:
                b = src[ip]; ip += 1
                ml += b
                if b != 255:
                    break
        for _ in range(ml):
            out.append(out[-off])
    assert len(out) == dst_len, (len(out), dst_len)
    return bytes(out)


def parse_data_c(path):
    src = open(path).read()

    def arr(name):
        m = re.search(r"static const uint8_t %s\[\] = \{(.*?)\};" % name, src, re.S)
        if m is None:
            raise SystemExit("array %s not found in %s" % (name, path))
        return bytes(int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1)))

    out = {}
    for (M, K, N), sh in SHAPES.items():
        key = sh["key"]
        blob = arr("blob_tae_bmm_i8_" + key)
        high = arr("high_tae_bmm_i8_" + key)
        qm = re.search(r"q_tae_bmm_i8_%s\[4\] = \{([^}]*)\};" % key, src)
        qvals = [int(x.rstrip("uU"), 16) for x in re.findall(r"0x[0-9a-fA-F]+u?", qm.group(1))]
        qrec = struct.unpack("<4f", struct.pack("<4I", *qvals))
        m2 = re.search(r"img_tae_bmm_i8_%s\[(\d+)\]" % key, src)
        image_len = int(m2.group(1))
        out[(M, K, N)] = {"blob": blob, "high": high, "image_len": image_len,
                          "qrec": qrec}
    return out


def rebuild_image(high, image_len, N, qrec):
    img = bytearray(image_len)
    high_len = image_len - LOW_LEN
    img[LOW_LEN:] = lz4_block_decode(high, high_len)
    qb = struct.pack("<4f", *qrec) * N
    img[RO_OFF:RO_OFF + len(qb)] = qb
    return bytes(img)


def extract_segment(kern, M, K, N):
    sh = SHAPES[(M, K, N)]
    image = rebuild_image(kern["high"], kern["image_len"], N, kern["qrec"])
    blob = kern["blob"]
    pb = super_emit.parse_blob(blob)
    ms = pb["memspaces"]
    gprs = pb["gprs"][0]
    text_bytes = ms[0]["size"]
    # text_bytes must be 16-aligned and even #insns; locate acu_off = ro end
    assert text_bytes % 16 == 0, text_bytes
    ro_size = N * 16
    acu_off = RO_OFF + ro_size
    raw = struct.unpack_from("<%dI" % (text_bytes // 4), image, acu_off)
    imms = list(raw[0::2])
    ops = list(raw[1::2])
    # setup args actually used in the text
    used_args = {}
    for op in ops:
        if ((op >> 20) & 0xFF) in (0x18, 0x98) and ((op >> 16) & 0xF) == 0:
            a = op & 0xFFFF
            used_args[a] = used_args.get(a, 0) + 1
    # any absolute image offsets in imms? (would need relocation)
    abs_like = [v for v in imms if 0x1000 <= v < 0x200000 and (v & 0x3) == 0]
    # blob memspace order -> role
    role_by_size = {sh["A"]: "A", sh["B"]: "B", sh["C"]: "C", ro_size: "ro"}
    ms_roles = [role_by_size.get(m.get("size"), "?") for m in ms]
    # gprs: (reg, type, memspace_index)
    gpr_map = [(reg, typ, val, ms_roles[val] if typ == 1 and val < len(ms_roles) else "special")
               for reg, typ, val in gprs]
    # text sha
    seg = {
        "name": "bmm_i8_%s" % sh["kind"],
        "kind": "tae", "dtype": "teb_bmm_i8_2term", "terms": sh["terms"],
        "bmm_kind": sh["kind"], "shape": [M, K, N],
        "M": M, "K": K, "N": N,
        "text_bytes": text_bytes, "insns": len(ops),
        "image": {"ro_off": RO_OFF, "ro_N": N, "ro_size": ro_size,
                  "ro_rec": list(kern["qrec"]), "acu_off": acu_off,
                  "image_len": len(image)},
        "buf_sizes": {"A": sh["A"], "B": sh["B"], "C": sh["C"]},
        "args": {str(k): v for k, v in ARGS.items()},
        "setup_args_used": {str(k): v for k, v in sorted(used_args.items())},
        "blob": {"len": len(blob),
                 "memspaces": ms,
                 "memspace_roles": ms_roles,
                 "gprs": [[r, t, v, role] for r, t, v, role in gpr_map]},
        "image_text_sha256": hashlib.sha256(image[acu_off:acu_off + text_bytes]).hexdigest(),
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "imms_abs_like_count": len(abs_like),
        "imms_abs_like_sample": abs_like[:8],
        "ops_b64": base64.b64encode(struct.pack("<%dI" % len(ops), *ops)).decode(),
        "imms_b64": base64.b64encode(struct.pack("<%dI" % len(imms), *imms)).decode(),
    }
    return seg, image, ops, imms


class BmmSuperEmitter(super_emit.SuperEmitter):
    """SuperEmitter that can load raw TAE segments (ops/imms extracted from an
    existing kernel) in addition to its built-in qwen_i8 AcuEmitter shapes."""

    def __init__(self, raw_segs=None):
        super().__init__(None)
        self._raw = dict(raw_segs or {})

    def load_tae(self, shape, scales=None):
        if shape in self._raw:
            return copy.deepcopy(self._raw[shape])
        return super().load_tae(shape, scales)


def make_raw_segment(seg):
    M, K, N = seg["shape"]
    ops = list(struct.unpack("<%dI" % (len(seg["ops_b64"]) // 4 * 3 // 4), b"\0"))  # placeholder
    return ops


def seg_to_raw(seg):
    ops = list(struct.unpack("<%dI" % (len(base64.b64decode(seg["ops_b64"])) // 4),
                             base64.b64decode(seg["ops_b64"])))
    imms = list(struct.unpack("<%dI" % (len(base64.b64decode(seg["imms_b64"])) // 4),
                              base64.b64decode(seg["imms_b64"])))
    M, K, N = seg["shape"]
    return {"kind": "tae", "shape": (M, K, N), "M": M, "K": K, "N": N,
            "ops": ops, "imms": imms, "text_bytes": seg["text_bytes"],
            "ro": {"N": N, "rec": tuple(seg["image"]["ro_rec"]), "bytes": None},
            "ro_size": seg["image"]["ro_size"],
            "buf_sizes": {"A": seg["buf_sizes"]["A"], "B": seg["buf_sizes"]["B"],
                          "C": seg["buf_sizes"]["C"]},
            "args": dict(ARGS)}


def write_deterministic_int8(path, n, seed):
    out = bytearray(n)
    x = (seed * 2654435761) & 0xFFFFFFFF
    for i in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (x >> 16) & 0xFF
    open(path, "wb").write(bytes(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--data-c", default=DATA_C)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kernels = parse_data_c(a.data_c)
    segs = {}
    for shape in [(16, 128, 64), (16, 64, 128), (1, 128, 64), (1, 64, 128)]:
        seg, image, ops, imms = extract_segment(kernels[shape], *shape)
        segs[shape] = seg
        tag = seg["bmm_kind"]
        open(os.path.join(a.out, "orig_%s.image" % tag), "wb").write(image)
        open(os.path.join(a.out, "orig_%s.text.bin" % tag), "wb").write(
            image[seg["image"]["acu_off"]:seg["image"]["acu_off"] + seg["text_bytes"]])
        open(os.path.join(a.out, "orig_%s.blob.bin" % tag), "wb").write(
            kernels[shape]["blob"])
        print("== %s shape=%s text=%dB insns=%d acu_off=0x%x" %
              (tag, shape, seg["text_bytes"], seg["insns"], seg["image"]["acu_off"]))
        print("   blob memspaces:", [(m.get("size"), r) for m, r in
                                     zip(seg["blob"]["memspaces"], seg["blob"]["memspace_roles"])])
        print("   gprs (reg,type,ms,role):", [tuple(x) for x in seg["blob"]["gprs"]])
        print("   setup args used:", seg["setup_args_used"],
              " (expected roles:", seg["args"], ")")
        print("   abs-offset-like immediates:", seg["imms_abs_like_count"],
              seg["imms_abs_like_sample"])
        print("   text sha256:", seg["image_text_sha256"][:16])
    desc = {"version": 1,
            "note": "TAE segments extracted from src/tae/tae_bmm_i8_data.c for "
                    "super-task composition (same format as qwen_i8 TAE "
                    "segments: ACU text + blob memspaces/GPR bindings; arg "
                    "2/4/5/6 -> A/B/C/ro, GPR regs are rebindable).",
            "segments": {s["bmm_kind"]: s for s in segs.values()}}
    with open(os.path.join(a.out, "bmm_seg_desc.json"), "w") as f:
        json.dump(desc, f, indent=1)
    print("wrote", os.path.join(a.out, "bmm_seg_desc.json"))

    raw = {shape: seg_to_raw(seg) for shape, seg in segs.items()}
    se = BmmSuperEmitter(raw)
    qk_shape, pv_shape = (16, 128, 64), (16, 64, 128)

    def emit(outdir, specs, name):
        ker = se.emit(specs, name=name)
        ker.write(outdir)
        # sanity: text blob first memspace size == sum text? print summary
        pb = super_emit.parse_blob(ker.blob)
        print("== wrote %s: image=%d blob=%d bufs=%s seg_text=%s" %
              (outdir, len(ker.image), len(ker.blob),
               [(b[0], b[1]) for b in ker.bufs], ker.layout["seg_text"]))
        return ker

    # 1) QK only: A=0 B=1 C=2 ; gpr A=4 B=5 C=6 ro=7
    qk_spec = {"dtype": "tae", "shape": qk_shape,
               "gpr": {"A": 4, "B": 5, "C": 6, "ro": 7},
               "buf": {"A": 0, "B": 1, "C": 2}}
    k1 = emit(os.path.join(a.out, "qk"), [qk_spec], "bmm_qk_super")
    write_deterministic_int8(os.path.join(a.out, "qk", "in_0.bin"),
                             segs[qk_shape]["buf_sizes"]["A"], 11)
    write_deterministic_int8(os.path.join(a.out, "qk", "in_1.bin"),
                             segs[qk_shape]["buf_sizes"]["B"], 23)

    # 2) PV only: A=0 B=1 C=2 ; gpr A=4 B=5 C=6 ro=7
    pv_spec = {"dtype": "tae", "shape": pv_shape,
               "gpr": {"A": 4, "B": 5, "C": 6, "ro": 7},
               "buf": {"A": 0, "B": 1, "C": 2}}
    k2 = emit(os.path.join(a.out, "pv"), [pv_spec], "bmm_pv_super")
    write_deterministic_int8(os.path.join(a.out, "pv", "in_0.bin"),
                             segs[pv_shape]["buf_sizes"]["A"], 31)
    write_deterministic_int8(os.path.join(a.out, "pv", "in_1.bin"),
                             segs[pv_shape]["buf_sizes"]["B"], 47)

    # 3) QK + PV in ONE super-task: QK A/B/C = 0/1/2 (gpr 4/5/6/7),
    #    PV A/B/C = 3/4/5 (gpr 8/9/10/11)
    both_specs = [
        {"dtype": "tae", "shape": qk_shape, "gpr": {"A": 4, "B": 5, "C": 6, "ro": 7},
         "buf": {"A": 0, "B": 1, "C": 2}},
        {"dtype": "tae", "shape": pv_shape, "gpr": {"A": 8, "B": 9, "C": 10, "ro": 11},
         "buf": {"A": 3, "B": 4, "C": 5}},
    ]
    k3 = emit(os.path.join(a.out, "qk_pv"), both_specs, "bmm_qk_pv_super")
    write_deterministic_int8(os.path.join(a.out, "qk_pv", "in_0.bin"),
                             segs[qk_shape]["buf_sizes"]["A"], 11)
    write_deterministic_int8(os.path.join(a.out, "qk_pv", "in_1.bin"),
                             segs[qk_shape]["buf_sizes"]["B"], 23)
    write_deterministic_int8(os.path.join(a.out, "qk_pv", "in_3.bin"),
                             segs[pv_shape]["buf_sizes"]["A"], 31)
    write_deterministic_int8(os.path.join(a.out, "qk_pv", "in_4.bin"),
                             segs[pv_shape]["buf_sizes"]["B"], 47)
    # 4) compact QK/PV single and combined super-tasks (descriptor/API test)
    qk_c, pv_c = (1, 128, 64), (1, 64, 128)
    c_specs = {
        "qk_c": [{"dtype": "tae", "shape": qk_c,
                  "gpr": {"A": 4, "B": 5, "C": 6, "ro": 7},
                  "buf": {"A": 0, "B": 1, "C": 2}}],
        "pv_c": [{"dtype": "tae", "shape": pv_c,
                  "gpr": {"A": 4, "B": 5, "C": 6, "ro": 7},
                  "buf": {"A": 0, "B": 1, "C": 2}}],
        "qk_c_pv_c": [
            {"dtype": "tae", "shape": qk_c,
             "gpr": {"A": 4, "B": 5, "C": 6, "ro": 7},
             "buf": {"A": 0, "B": 1, "C": 2}},
            {"dtype": "tae", "shape": pv_c,
             "gpr": {"A": 8, "B": 9, "C": 10, "ro": 11},
             "buf": {"A": 3, "B": 4, "C": 5}},
        ],
    }
    for name, specs in c_specs.items():
        outd = os.path.join(a.out, name)
        emit(outd, specs, "bmm_" + name + "_super")
        # input buffers: A=0/B=1 for single; A=3/B=4 for PV in combined
        for sg in specs:
            sh = sg["shape"]
            a_idx = sg["buf"]["A"]; b_idx = sg["buf"]["B"]
            write_deterministic_int8(os.path.join(outd, "in_%d.bin" % a_idx),
                                     segs[sh]["buf_sizes"]["A"], 11 + a_idx)
            write_deterministic_int8(os.path.join(outd, "in_%d.bin" % b_idx),
                                     segs[sh]["buf_sizes"]["B"], 23 + b_idx)
        outs = [sg["buf"]["C"] for sg in specs]
        open(os.path.join(outd, "outs.txt"), "w").write(
            "".join("out %d\n" % b for b in outs))
    print("DONE")


if __name__ == "__main__":
    main()
