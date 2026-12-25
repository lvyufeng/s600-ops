#!/usr/bin/env python3
"""Probe 14: MOV bank b1 values (broadcast?), pair op into v16/v17."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe14"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def body_bank(b1, src=8):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        b.append(((0x15400000 | (b1 << 8) | (src+s)) & 0xFFFFFFFF, 0x200 | (16+s)))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

def body_pair():
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        b.append((0xc0110808 | (s*0), 0x30022c00 | (A.SLOTB[s]<<16) | (16+s)))
        b.append((0xc041e008, 0x30002c00 | (A.SLOTB[s]<<16) | (20+s)))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

cases = {}
for b1 in (0,1,2,3,6,7,8):
    cases["bank_%d"%b1] = A.build_kernel("bin256", skb.words(skb.assemble(body_bank(b1))))
a = np.arange(512, dtype=np.float16)
open(os.path.join(OUT,"in_a.bin"),"wb").write(a.tobytes())
open(os.path.join(OUT,"in_b.bin"),"wb").write(a.tobytes())
lines=[]
for n,k in cases.items():
    p=os.path.join(OUT,n+".pack"); A.write_pack(p,k)
    lines.append("%s %s %s %s"%(p, os.path.join(OUT,n+".out"), os.path.join(OUT,"in_a.bin"), os.path.join(OUT,"in_b.bin")))
open(os.path.join(OUT,"batch.txt"),"w").write("\n".join(lines)+"\n")
print("wrote",len(cases))
