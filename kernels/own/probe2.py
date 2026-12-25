#!/usr/bin/env python3
"""Probe 2: unary config + shuffle opcode characterization."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A

OUT = os.path.join(HERE, "build", "probe2")
os.makedirs(OUT, exist_ok=True)

def body_unary(op="exp", shape_slots=4):
    b = []
    for s in range(shape_slots):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
        b.append(A.unary(op, 8 + s, 8 + s, slot=s, f16=True))
        b.append(A.st(s, 1, 8 + s, 0x40 * s))
    return b

def body_unary_un(op="exp"):
    # unary skeleton: base v3, body uses v6..v9
    b = []
    for s in range(4):
        b.append(A.ld(s, 6 + s, 3, 0x40 * s))
        b.append(A.unary(op, 6 + s, 6 + s, slot=s, f16=True))
        b.append(A.st(s, 3, 6 + s, 0x40 * s))
    return b

def body_shuf_bin(delta, opb2=0):
    b = []
    for s in range(4):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
        b.append((0x10000000 | (delta << 8) | (8 + s), (0x3a000000 | (opb2 << 16) | 0x0e00) | (16 + s)))
        b.append(A.st(s, 1, 16 + s, 0x40 * s))
    return b

# bin shape with f16-unary config block
f16cfg = A.cfg_block("f16un1024")
binpatch = {r: f16cfg[r] for r in f16cfg if 0xF0016000 <= r <= 0xF0016030}

cases = {}
skb = A.Skeleton("bin")
sku = A.Skeleton("unary")
N = 512
# exp in bin shape with f16 unary cfg
# exp in unary shape (f16un1024 -> 1024 f16, 2 iterations)
cases["exp_un"] = (A.build_kernel("f16un1024", sku.words(sku.assemble(body_unary_un("exp")))), "f16un1024")
cases["sqrt_un"] = (A.build_kernel("f16un1024", sku.words(sku.assemble(body_unary_un("sqrt")))), "f16un1024")
cases["rec_un"] = (A.build_kernel("f16un1024", sku.words(sku.assemble(body_unary_un("rec")))), "f16un1024")
# shuffle
for d in (0x04, 0x08, 0x10, 0x20, 0x40, 0x80):
    for b2 in (0,):
        nm = "shuf_%02x_b%d" % (d, b2)
        cases[nm] = (A.build_kernel("bin256", skb.words(skb.assemble(body_shuf_bin(d, b2)))), "bin")

rng = np.random.default_rng(11)
a = (rng.standard_normal(N) * 0.5).astype(np.float16)
b = (rng.standard_normal(N) * 0.5).astype(np.float16)
a1024 = np.arange(1024, dtype=np.float16)
open(os.path.join(OUT, "in_a.bin"), "wb").write(a.tobytes())
open(os.path.join(OUT, "in_b.bin"), "wb").write(b.tobytes())
open(os.path.join(OUT, "in_iota512.bin"), "wb").write(np.arange(N, dtype=np.float16).tobytes())
open(os.path.join(OUT, "in_iota1024.bin"), "wb").write(a1024.tobytes())

lines = []
for name, (k, kind) in cases.items():
    pack = os.path.join(OUT, name + ".pack")
    A.write_pack(pack, k)
    if kind == "bin":
        ins = [os.path.join(OUT, "in_iota512.bin")] if name.startswith("shuf") else [os.path.join(OUT, "in_a.bin"), os.path.join(OUT, "in_b.bin")]
    else:
        ins = [os.path.join(OUT, "in_iota1024.bin")] if "iota" in name else [os.path.join(OUT, "in_iota1024.bin")]
    lines.append(" ".join([pack, os.path.join(OUT, name + ".out")] + ins))
open(os.path.join(OUT, "batch.txt"), "w").write("\n".join(lines) + "\n")
print("wrote", len(cases), "packs")
