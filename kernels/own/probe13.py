#!/usr/bin/env python3
"""Probe 12: shuffle b3 modes (index register?) for broadcast."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe13"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def shuf_body(imm_b3, delta, opb2=0):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        imm = ((imm_b3 << 24) | (delta << 8) | (8+s)) & 0xFFFFFFFF
        b.append((imm, 0x3a000e00 | (opb2 << 16) | (16+s)))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

cases = {}
for b3 in (0x00, 0x01, 0x02, 0x11, 0x20, 0x08, 0x18):
    cases["t3_%02x"%b3] = A.build_kernel("bin256", skb.words(skb.assemble(shuf_body(b3, 0x40))))
a = np.arange(512, dtype=np.float16)
open(os.path.join(OUT,"in_a.bin"),"wb").write(a.tobytes())
open(os.path.join(OUT,"in_b.bin"),"wb").write(a.tobytes())
for n,k in cases.items(): A.write_pack(os.path.join(OUT,n+".pack"), k)
print("wrote", len(cases))
