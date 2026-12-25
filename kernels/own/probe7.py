#!/usr/bin/env python3
"""Probe 7: shuffle delta width / odd shift."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe7"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def shuf_body(imm_delta, opmode=0, opb2=0):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        imm = (0x10000000 | (imm_delta << 8) | (8+s)) & 0xFFFFFFFF
        op = 0x3a000e00 | (opb2 << 16) | (opmode << 12) | (16+s)
        b.append((imm, op))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

cases = {}
cases["d004"] = (A.build_kernel("bin256", skb.words(skb.assemble(shuf_body(0x04)))), "bin")
cases["d100"] = (A.build_kernel("bin256", skb.words(skb.assemble(shuf_body(0x100)))), "bin")
cases["d1fc"] = (A.build_kernel("bin256", skb.words(skb.assemble(shuf_body(0x1FC)))), "bin")
cases["d3fc"] = (A.build_kernel("bin256", skb.words(skb.assemble(shuf_body(0x3FC)))), "bin")
a = np.arange(512, dtype=np.float16)
b = (np.arange(512, dtype=np.float32) * 0.125 + 1.0).astype(np.float16)
open(os.path.join(OUT, "in_a.bin"), "wb").write(a.tobytes())
open(os.path.join(OUT, "in_b.bin"), "wb").write(b.tobytes())
for name, (k, kind) in cases.items():
    A.write_pack(os.path.join(OUT, name + ".pack"), k)
print("wrote", len(cases))
