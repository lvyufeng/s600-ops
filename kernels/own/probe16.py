#!/usr/bin/env python3
"""Probe 16: silu_mul on packed bases (n=3072, n=49152)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe16"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def silu_mul_body():
    b = []
    b.append(A.unary("exp", 24, 6, slot=0, f16=True))          # one = exp(0)
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))     # a = gate
    for s in range(4): b.append(A.ld(s, 12+s, 5, 0x40*s))    # b = up
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.binop("sub", 16+s, 6, 8+s, slot=s, f16=True))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.unary("exp", 20+s, 16+s, slot=s, f16=True))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.binop("add", 16+s, 20+s, 24, slot=s, f16=True))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.unary("rec", 20+s, 16+s, slot=s, f16=True))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.binop("mul", 16+s, 8+s, 20+s, slot=s, f16=True))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.binop("mul", 8+s, 16+s, 12+s, slot=s, f16=True))
    b += [A.nop(s) for s in range(2)]
    for s in range(4): b.append(A.st(s, 1, 8+s, 0x40*s))
    return b

tpl = skb.words(skb.assemble(silu_mul_body()))
rng = np.random.default_rng(7)
lines = []
for n in (3072, 49152):
    bk = A.pick_packed_bucket(n)
    k = A.build_packed_kernel(bk, tpl)
    p = os.path.join(OUT, "silu_%d.pack" % n)
    A.write_pack(p, k)
    cap = k["bufs"][0][1] // 2
    a = np.zeros(cap, dtype=np.float16); b = np.zeros(cap, dtype=np.float16)
    a[:n] = (rng.standard_normal(n) * 1.5).astype(np.float16)
    b[:n] = (rng.standard_normal(n) * 1.5).astype(np.float16)
    open(os.path.join(OUT, "a_%d.bin" % n), "wb").write(a.tobytes())
    open(os.path.join(OUT, "b_%d.bin" % n), "wb").write(b.tobytes())
    af, bf = a[:n].astype(np.float32), b[:n].astype(np.float32)
    ref = (af / (1.0 + np.exp(-af)) * bf).astype(np.float16)
    np.save(os.path.join(OUT, "ref_%d.npy" % n), ref)
    lines.append("%s %s %s %s" % (p, os.path.join(OUT, "out_%d.bin" % n),
                                  os.path.join(OUT, "a_%d.bin" % n),
                                  os.path.join(OUT, "b_%d.bin" % n)))
    print("n", n, "bucket", bk, "img", len(k["image"]), "bufsize", k["bufs"][0][1], "patches", len(k["patches"]), "reloc", len(k["reloc"]))
open(os.path.join(OUT, "batch.txt"), "w").write("\n".join(lines) + "\n")
