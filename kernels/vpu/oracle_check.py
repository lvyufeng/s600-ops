#!/usr/bin/env python3
"""oracle_check.py -- byte-diff our generated VPU image components against
capture images (captures are read ONLY here as a test oracle; the generator
and the library never read capture/hbdk data).

Checks, per shape/family, that our emitted ACU scheduler text, VPU
task_command, VPU template and ACU rodata are byte-identical to the capture
after relocating the few image-relative immediates/PC fields to our layout.

Usage:
    python3 kernels/vpu/oracle_check.py [--src ../../..]
        [--extra-shapes /tmp/shapes_new]   # optional board capture JSONs

Default checks use captures already present in the research repo:
  bin1024 / bin64 / bin256 (binary f32), un1024 (560 + 528), div (736),
  f16un64 (f16 unary 560).
"""
import argparse
import glob
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_vpu_self as G  # noqa: E402
from vpu_tables import SHAPES  # noqa: E402


def u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def parse_spec(p):
    d = {"imgdev": {}}
    for line in open(p):
        t = line.split()
        if not t:
            continue
        if t[0] == "n":
            d["n"] = int(t[1])
        elif t[0] == "nbuf":
            d["nbuf"] = int(t[1])
        elif t[0] == "buf":
            d.setdefault("bufs", []).append([int(t[1]), int(t[2]), int(t[3])])
        elif t[0] in ("imgdev", "imghost", "imgaddr"):
            d["imgdev"][int(t[1])] = int(t[2])
    return d


def parse_blob(b):
    r = 0x88 + u32(b, 0x88)
    v = r + 8 + u32(b, r + 8)
    n = u32(b, v)
    ms = []
    for i in range(n):
        e = v + 4 + 4 * i
        t = e + u32(b, e)
        vt = t - i32(b, t)
        vs = u16(b, vt)
        offs = [u16(b, vt + 4 + 2 * j) for j in range((vs - 4) // 2)]
        f = lambda j: (t + offs[j]) if j < len(offs) and offs[j] else 0
        ms.append(dict(t=t, s=u64(b, f(1)), f5=t + 24))
    return ms


def extract_capture(img_path, blob_path, spec_path):
    """Return the capture's components, relocated to our layout coordinates."""
    img = open(img_path, "rb").read()
    blob = open(blob_path, "rb").read()
    sp = parse_spec(spec_path)
    ms = parse_blob(blob)
    for m in ms:
        m["delta"] = sp["imgdev"].get(m["f5"])
    text = img[ms[0]["delta"]:ms[0]["delta"] + ms[0]["s"]]
    ro = None
    for m in ms[1:]:
        if m["delta"] is not None and m["s"] > 0x1000:
            ro = m
            break
    rodata = img[ro["delta"]:ro["delta"] + ro["s"]]
    cmd_off = None
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", text, i * 8)
        if opw == 0xF8C10001 and (imm & 0xF0000000) == 0x10000000:
            cmd_off = (imm & 0x0FFFFFFF) << 4
            break
    assert cmd_off is not None
    cmd = bytearray(img[cmd_off:cmd_off + 256])
    tpl_off = None
    for k in range(32):
        reg, val = struct.unpack_from("<II", cmd, k * 8)
        if reg == 0xF0003048:
            tpl_off = (val & 0x0FFFFFFF) << 4
    assert tpl_off is not None
    # relocate capture text/cmd to our layout (only the fields we relocate)
    text = bytearray(text)
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", text, i * 8)
        if opw == 0xF8C10001 and (imm & 0xF0000000) == 0x10000000:
            struct.pack_into("<I", text, i * 8, 0x10000000 | (G.CMD_OFF >> 4))
    for k in range(32):
        reg, val = struct.unpack_from("<II", cmd, k * 8)
        if reg == 0xF0003048:
            struct.pack_into("<I", cmd, k * 8 + 4, 0x10000000 | (G.TPL_OFF >> 4))
        elif reg == 0xF000401C:
            struct.pack_into("<I", cmd, k * 8 + 4, 0x01000000 | (G.TPL_OFF >> 8))
    return dict(text=bytes(text), cmd=bytes(cmd), rodata=rodata,
                tpl_size=None, img=img, tpl_off=tpl_off, nbuf=len(ms) - 2,
                bufs=sp["bufs"])


def compare(kind, ours, cap):
    """Compare our image against a capture; return (max diff, per-part strs)."""
    bad = 0
    parts = []
    for name, off, b in (("ACU text", G.TEXT_OFF, cap["text"]),
                         ("VPU cmd", G.CMD_OFF, cap["cmd"]),
                         ("ACU rodata", G.RODATA_OFF, cap["rodata"])):
        a = ours[off:off + len(b)]
        d = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
        bad = max(bad, d)
        parts.append("%s=%d" % (name.split()[0].lower() + name.split()[-1].lower(), d))
    tsize = {"binary": 672, "f16.binary": 672, "unary560": 560,
             "unary528": 528, "736": 736, "f16.unary560": 560}[kind]
    a = ours[G.TPL_OFF:G.TPL_OFF + tsize]
    b = cap["img"][cap["tpl_off"]:cap["tpl_off"] + tsize]
    d = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    parts.append("template=%d" % d)
    bad = max(bad, d)
    return bad, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "..", "..", ".."),
                    help="research repo root (contains data/)")
    ap.add_argument("--extra-shapes", default=None,
                    help="optional dir of extracted board shape JSONs")
    args = ap.parse_args()
    src = os.path.abspath(args.src)

    # (kind, shape, ops, unys, image, blob, spec) from the research repo
    base = "data/snapshot/bpumirror/bpumirror"
    fp = "data/fp16"
    checks = [
        ("binary", "bin1024", ["mul"] * 4, None,
         base + "/cap_img.bin", base + "/cap_before.bin", base + "/cap_spec.txt"),
        ("binary", "bin64", ["add"] * 4, None,
         fp + "/q1_add32_i.bin", fp + "/q1_add32_b.bin", fp + "/q1_add32_s.txt"),
        ("binary", "bin256", ["add"] * 4, None,
         fp + "/q1_add256_i.bin", fp + "/q1_add256_b.bin", fp + "/q1_add256_s.txt"),
        ("unary560", "un1024", ["exp"] * 4, None,
         base + "/img_exp.bin", base + "/exp_before.bin", base + "/exp_spec.txt"),
        ("unary528", "un1024", ["neg"] * 4, None,
         base + "/img_neg.bin", base + "/bl_neg.bin", base + "/exp_spec.txt"),
        ("736", "bin1024", ["mul"] * 4, ["rec"] * 4,
         base + "/imgdiv.bin", base + "/bd.bin", base + "/cap_spec.txt"),
        ("f16.unary560", "f16un64", ["exp"] * 4, None,
         fp + "/expf16_i.bin", fp + "/expf16_b.bin", fp + "/s_expf16.txt"),
    ]
    bad_total = 0
    for kind, shape, ops, unys, ip, bp, sp in checks:
        full = [os.path.join(src, p) for p in (ip, bp, sp)]
        if not all(os.path.exists(p) for p in full):
            print("SKIP %-8s %-8s (capture not present)" % (kind, shape))
            continue
        cap = extract_capture(*full)
        ours = G.build_image(kind, shape, ops, unys)
        bad, parts = compare(kind, ours, cap)
        bad_total += bad
        print("%-12s %-8s %s  total=%d %s" % (
            kind, shape, " ".join(parts), bad, "OK" if bad == 0 else "FAIL"))

    # Optional extra board shape JSONs (new buckets captured during development)
    if args.extra_shapes and os.path.isdir(args.extra_shapes):
        interp = {
            "binary": ("binary", ["add"] * 4, None),
            "unary560": ("unary560", ["exp"] * 4, None),
            "unary528": ("unary528", ["neg"] * 4, None),
            "736": ("736", ["mul"] * 4, ["rec"] * 4),
            "f16.binary": ("f16.binary", ["mul"] * 4, None),
            "f16.unary560": ("f16.unary560", ["exp"] * 4, None),
        }
        for p in sorted(glob.glob(os.path.join(args.extra_shapes, "*.json"))):
            key = os.path.basename(p)[:-5]
            if key not in SHAPES:
                continue
            d = json.load(open(p))
            cls = SHAPES[key]["cls"]
            if cls == "bin":
                # captures are add (bin8..512), except bin1024 which is mul
                ops = ["mul"] * 4 if key == "bin1024" else ["add"] * 4
                kind, unys = "binary", None
            elif cls == "un":
                kind, ops, unys = "unary560", ["exp"] * 4, None
            else:
                kind, ops, unys = "f16.unary560", ["exp"] * 4, None
            if key == "bin1024" or key in ("bin64", "bin256", "un1024", "f16un64"):
                continue  # already checked above from the research repo
            ours = G.build_image(kind, key, ops, unys)
            text = d["text"]
            cmd = d["cmd"]
            ro = d["rodata"]
            tpl = d["tpl"]
            # normalize capture text/cmd to our layout
            tb = bytearray(bytes.fromhex(text))
            for i in range(len(tb) // 8):
                imm, opw = struct.unpack_from("<II", tb, i * 8)
                if opw == 0xF8C10001 and (imm & 0xF0000000) == 0x10000000:
                    struct.pack_into("<I", tb, i * 8, 0x10000000 | (G.CMD_OFF >> 4))
            cb = bytearray(bytes.fromhex(cmd))
            for k in range(32):
                reg, val = struct.unpack_from("<II", cb, k * 8)
                if reg == 0xF0003048:
                    struct.pack_into("<I", cb, k * 8 + 4, 0x10000000 | (G.TPL_OFF >> 4))
                elif reg == 0xF000401C:
                    struct.pack_into("<I", cb, k * 8 + 4, 0x01000000 | (G.TPL_OFF >> 8))
            ro_b = bytes.fromhex(ro)
            tpl_b = bytes.fromhex(tpl)
            diffs = [
                sum(1 for x, y in zip(ours[G.TEXT_OFF:G.TEXT_OFF + len(tb)], tb) if x != y),
                sum(1 for x, y in zip(ours[G.CMD_OFF:G.CMD_OFF + 256], cb) if x != y),
                sum(1 for x, y in zip(ours[G.RODATA_OFF:G.RODATA_OFF + len(ro_b)], ro_b) if x != y),
                sum(1 for x, y in zip(ours[G.TPL_OFF:G.TPL_OFF + len(tpl_b)], tpl_b) if x != y),
            ]
            bad = max(diffs)
            bad_total += bad
            print("%-12s %-8s text=%d cmd=%d rodata=%d template=%d  total=%d %s" % (
                kind, key, diffs[0], diffs[1], diffs[2], diffs[3], bad,
                "OK" if bad == 0 else "FAIL"))

    print("oracle_check:", "PASS (all byte-identical)" if bad_total == 0 else "FAIL")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
