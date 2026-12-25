#!/usr/bin/env python3
"""Probe 1: validate custom template emission on board."""
import os, sys, struct, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A

OUT = os.path.join(HERE, "build", "probe1")
os.makedirs(OUT, exist_ok=True)
SHAPE = "bin256"          # 3 buffers x 1024B = 512 f16 each, 1 loop iteration
N = 512
sk = A.Skeleton("bin")

def body_std(op="mul"):
    b = []
    for s in range(4):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
        b.append(A.ld(s, 12 + s, 5, 0x40 * s))
        b.append(A.binop(op, 8 + s, 8 + s, 12 + s, slot=s, f16=True))
        b.append(A.st(s, 1, 8 + s, 0x40 * s))
    return b

def body_aa():
    b = []
    for s in range(4):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
        b.append(A.binop("mul", 8 + s, 8 + s, 8 + s, slot=s, f16=True))
        b.append(A.st(s, 1, 8 + s, 0x40 * s))
    return b

def body_exp():
    b = []
    for s in range(4):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
        b.append(A.unary("exp", 8 + s, 8 + s, slot=s, f16=True))
        b.append(A.st(s, 1, 8 + s, 0x40 * s))
    return b

def body_zero():
    # out = A*B + v6  (v6 should be 0)
    b = []
    for s in range(4):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
        b.append(A.ld(s, 12 + s, 5, 0x40 * s))
        b.append(A.binop("mul", 8 + s, 8 + s, 12 + s, slot=s, f16=True))
        b.append(A.binop("add", 8 + s, 8 + s, 6, slot=s, f16=True))
        b.append(A.st(s, 1, 8 + s, 0x40 * s))
    return b

def body_hi():
    # use high registers v16..v23
    b = []
    for s in range(4):
        b.append(A.ld(s, 16 + s, 1, 0x40 * s))
        b.append(A.ld(s, 20 + s, 5, 0x40 * s))
        b.append(A.binop("mul", 16 + s, 16 + s, 20 + s, slot=s, f16=True))
        b.append(A.st(s, 1, 16 + s, 0x40 * s))
    return b

def body_shuf(delta):
    b = []
    for s in range(4):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
        b.append((0x10000000 | (delta << 8) | (8 + s), 0x3a000e00 | (16 + s)))
        b.append(A.st(s, 1, 16 + s, 0x40 * s))
    return b

cases = {
    "mul": body_std("mul"),
    "aa": body_aa(),
    "exp": body_exp(),
    "zero": body_zero(),
    "hi": body_hi(),
}
for d in (0x04, 0x08, 0x10, 0x20, 0x40, 0x80):
    cases["shuf%02x" % d] = body_shuf(d)

# inputs
rng = np.random.default_rng(7)
a = (rng.standard_normal(N) * 0.5).astype(np.float16)
b = (rng.standard_normal(N) * 0.5).astype(np.float16)
# iota for shuffle probe: values 0..511 exactly representable
iota = np.arange(N, dtype=np.float16)
open(os.path.join(OUT, "in_a.bin"), "wb").write(a.tobytes())
open(os.path.join(OUT, "in_b.bin"), "wb").write(b.tobytes())
open(os.path.join(OUT, "in_iota.bin"), "wb").write(iota.tobytes())
open(os.path.join(OUT, "in_iota2.bin"), "wb").write(iota.tobytes())

lines = []
for name, body in cases.items():
    tpl = sk.words(sk.assemble(body))
    k = A.build_kernel(SHAPE, tpl)
    pack = os.path.join(OUT, name + ".pack")
    A.write_pack(pack, k)
    if name.startswith("shuf"):
        lines.append("%s %s %s %s" % (pack, os.path.join(OUT, name + ".out"),
                                      os.path.join(OUT, "in_iota.bin"),
                                      os.path.join(OUT, "in_iota2.bin")))
    else:
        lines.append("%s %s %s %s" % (pack, os.path.join(OUT, name + ".out"),
                                      os.path.join(OUT, "in_a.bin"),
                                      os.path.join(OUT, "in_b.bin")))
open(os.path.join(OUT, "batch.txt"), "w").write("\n".join(lines) + "\n")
print("wrote", len(cases), "packs to", OUT)

# expected
refs = {
    "mul": (a.astype(np.float32) * b.astype(np.float32)).astype(np.float16),
    "aa": (a.astype(np.float32) ** 2).astype(np.float16),
    "exp": np.exp(a.astype(np.float32)).astype(np.float16),
    "zero": (a.astype(np.float32) * b.astype(np.float32)).astype(np.float16),
    "hi": (a.astype(np.float32) * b.astype(np.float32)).astype(np.float16),
}
np.save(os.path.join(OUT, "refs.npy"), refs, allow_pickle=True)
