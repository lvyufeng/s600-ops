#!/usr/bin/env python3
"""Probe 15: silu_mul_f16 custom kernel on bin256/bin1024."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe15"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def silu_mul_body():
    b = []
    # one = exp(0)
    b.append(A.unary("exp", 24, 6, slot=0, f16=True))
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))     # a = gate
    for s in range(4): b.append(A.ld(s, 12+s, 5, 0x40*s))    # b = up
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.binop("sub", 16+s, 6, 8+s, slot=s, f16=True))   # t1 = 0 - a
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.unary("exp", 20+s, 16+s, slot=s, f16=True))     # t2 = exp(-a)
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.binop("add", 16+s, 20+s, 24, slot=s, f16=True)) # t3 = 1 + e
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.unary("rec", 20+s, 16+s, slot=s, f16=True))     # t4 = 1/(1+e)
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.binop("mul", 16+s, 8+s, 20+s, slot=s, f16=True))# t5 = a*t4
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.binop("mul", 8+s, 16+s, 12+s, slot=s, f16=True))# out = t5*b
    b += [A.nop(s) for s in range(2)]
    for s in range(4): b.append(A.st(s, 1, 8+s, 0x40*s))
    return b

body = silu_mul_body()
print("body instrs:", len(body))
cases = {}
for shape, n in (("bin256", 512), ("bin1024", 2048), ("bin512", 1024)):
    cases["silu_mul_%s" % shape] = (A.build_kernel(shape, skb.words(skb.assemble(body))), n)
rng = np.random.default_rng(3)
for name, (k, n) in cases.items():
    p = os.path.join(OUT, name + ".pack")
    A.write_pack(p, k)
    a = (rng.standard_normal(n) * 1.5).astype(np.float16)
    b = (rng.standard_normal(n) * 1.5).astype(np.float16)
    open(os.path.join(OUT, name + "_a.bin"), "wb").write(a.tobytes())
    open(os.path.join(OUT, name + "_b.bin"), "wb").write(b.tobytes())
    ref = (a.astype(np.float32) / (1.0 + np.exp(-a.astype(np.float32))) * b.astype(np.float32)).astype(np.float16)
    np.save(os.path.join(OUT, name + "_ref.npy"), ref)
lines = []
for name, (k, n) in cases.items():
    lines.append("%s %s %s %s" % (os.path.join(OUT, name + ".pack"), os.path.join(OUT, name + ".out"),
                                  os.path.join(OUT, name + "_a.bin"), os.path.join(OUT, name + "_b.bin")))
open(os.path.join(OUT, "batch.txt"), "w").write("\n".join(lines) + "\n")
print("wrote", len(cases))
