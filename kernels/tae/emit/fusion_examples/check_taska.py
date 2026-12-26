#!/usr/bin/env python3
"""Compare taskA board dumps against the split flows and a CPU reference.

Pure-python (no numpy).   Usage: python3 check_taska.py OUT_ROOT
"""
import math
import os
import struct
import sys

EPS = 1e-6


def find(flow, name, root):
    d = os.path.join(root, flow)
    for fn in sorted(os.listdir(d)):
        if fn.endswith("_" + name + ".bin"):
            return os.path.join(d, fn)
    raise KeyError("%s/%s" % (flow, name))


def load_f16(flow, name, n, root):
    b = open(find(flow, name, root), "rb").read()[:2 * n]
    return list(struct.unpack("<%de" % n, b))


def load_f32(flow, name, n, root):
    b = open(find(flow, name, root), "rb").read()[:4 * n]
    return list(struct.unpack("<%df" % n, b))


def load_bits(flow, name, n, root):
    b = open(find(flow, name, root), "rb").read()[:2 * n]
    return struct.unpack("<%dH" % n, b)


def load_bytes(flow, name, nbytes, root):
    return open(find(flow, name, root), "rb").read()[:nbytes]


def cmp_f16(tag, a, b):
    """Compare two f16 value lists: exact bit matches + relL2/maxabs."""
    global OK
    aa = struct.pack("<%de" % len(a), *a)
    bb = struct.pack("<%de" % len(b), *b)
    ab = struct.unpack("<%dH" % len(a), aa)
    bbl = struct.unpack("<%dH" % len(b), bb)
    eq = sum(1 for x, y in zip(ab, bbl) if x == y) if len(a) == len(b) else -1
    good = eq == len(a)
    OK = OK and good
    print("  %-52s exact=%4d/%-4d %s" %
          (tag, eq, len(a), "PASS" if good else "DIFF"))
    return good


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def rel(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / (den + 1e-30))


def maxabs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


OK = True


def cmp_exact(tag, ba, bb):
    global OK
    eq = sum(1 for x, y in zip(ba, bb) if x == y)
    good = eq == len(ba)
    OK = OK and good
    print("  %-52s exact=%4d/%-4d %s" %
          (tag, eq, len(ba), "PASS" if good else "DIFF"))
    return good


def qknorm_rope_cpu(q, tbl, kind):
    """f32 rmsnorm(eps=1e-6) -> f16 round -> f16 rope (rotate_half)."""
    cos = tbl[0:128]
    sin = tbl[128:256]
    w = tbl[256:384] if kind == "q" else tbl[384:512]
    out = []
    for h in range(len(q) // 128):
        x = q[h * 128:(h + 1) * 128]
        ms = sum(v * v for v in x) / 128.0
        rms = math.sqrt(ms + EPS)
        hh = [f16(v / rms * w[i]) for i, v in enumerate(x)]
        rot = [-hh[64 + i] if i < 64 else hh[i - 64] for i in range(128)]
        for i in range(128):
            a = f16(hh[i] * cos[i])
            b = f16(rot[i] * sin[i])
            out.append(f16(a + b))
    return out


def main():
    global OK
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/taska_out/out"
    names = (("q", 2048), ("k", 1024), ("v", 1024), ("qr", 2048),
             ("kr", 1024))
    qa = {}
    qb = {}
    for nm, n in names:
        qa[nm] = load_f16("taskA", nm, n, root)
        qb[nm] = load_bits("taskA", nm, n, root)

    print("== exact: taskA (1 task, 10 segs) vs split flows ==")
    for flow, label, nms in (
            ("flow1", "qkv->qknorm2", ("q", "k", "qr", "kr")),
            ("flow2", "qkv_mm->cast_qk", ("q", "k", "v", "qr", "kr")),
            ("flow3", "qkv_mm->cast3->qknorm2", ("q", "k", "qr", "kr"))):
        for nm in nms:
            n = dict(names)[nm]
            cmp_f16("taskA.%s vs %s.%s" % (nm, label, nm), qa[nm],
                    load_f16(flow, nm, n, root))
    for nm in ("q", "k", "v"):
        n = dict(names)[nm]
        cmp_f16("taskA.%s vs qkv.%s" % (nm, nm), qa[nm],
                load_f16("qkv", nm, n, root))
    # internal: quant + TAE output identical to standalone qkv_mm
    cmp_exact("taskA.q_f32 vs qkv_mm.q_f32",
              load_bytes("taskA", "q_f32", 8192, root),
              load_bytes("qkv_mm", "q_f32", 8192, root))
    cmp_exact("taskA.k_f32 vs qkv_mm.k_f32",
              load_bytes("taskA", "k_f32", 4096, root),
              load_bytes("qkv_mm", "k_f32", 4096, root))
    cmp_exact("taskA.Aq[0:1028] vs qkv_mm.Aq[0:1028]",
              load_bytes("taskA", "Aq", 1028, root),
              load_bytes("qkv_mm", "Aq", 1028, root))

    print("== CPU ref: casts  y = f16(f32_in * a_scale) ==")
    aq = open(find("taskA", "Aq", root), "rb").read()
    a_scale = struct.unpack("<f", aq[1024:1028])[0]
    for nm, n in (("q", 2048), ("k", 1024), ("v", 1024)):
        x = load_f32("taskA", nm + "_f32", n, root)
        got_bits = load_bits("taskA", nm, n, root)
        ref = [f16(v * a_scale) for v in x]
        got = qa[nm]
        rb = struct.pack("<%de" % n, *ref)
        gb = struct.pack("<%de" % n, *got)
        eq = sum(1 for a, b in zip(struct.unpack("<%dH" % n, rb),
                                   struct.unpack("<%dH" % n, gb)) if a == b)
        r = rel(got, ref)
        print("  cast %-2s a_scale=%.6g exact=%4d/%-4d relL2=%.3e maxabs=%.2e"
              % (nm, a_scale, eq, n, r, maxabs(got, ref)))
        OK = OK and r < 1e-3

    print("== CPU ref: qknorm+rope (f16 math, rotate_half) ==")
    tbl = list(struct.unpack("<512e",
                             open(find("taskA", "qk_table", root),
                                  "rb").read()[:1024]))
    for nm, kind in (("qr", "q"), ("kr", "k")):
        src = qa["q" if kind == "q" else "k"]
        ref = qknorm_rope_cpu(src, tbl, kind)
        got = qa[nm]
        r = rel(got, ref)
        good = r < 2e-3
        OK = OK and good
        print("  %s vs CPU ref: relL2=%.3e maxabs=%.3e  %s" %
              (nm, r, maxabs(got, ref), "PASS" if good else "FAIL"))
    print("RESULT:", "PASS" if OK else "CHECK/FAIL")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
