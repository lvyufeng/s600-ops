#!/usr/bin/env python3
"""Probe 10: MOV bank0 (vector reg copy?) and MOV bank3 (in-place permute/broadcast?)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe10"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def body(ops_fn):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    b += ops_fn()
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

def f_movreg():
    # v16+s = v8+s  via imm=0x15400000 | src
    return [(0x15400000 | (8+s), 0x200 | (16+s)) for s in range(4)]

def f_mov3_inplace():
    ctrls = [0x00, 0x10, 0x01, 0x11]
    return [(0x15400300 | ctrls[s], 0x200 | (8+s)) for s in range(4)]

def f_mov3_to16():
    ctrls = [0x00, 0x10, 0x01, 0x11]
    return [(0x15400300 | ctrls[s], 0x200 | (16+s)) for s in range(4)]

cases = {"movreg": f_movreg, "mov3_in": f_mov3_inplace, "mov3_16": f_mov3_to16}
a = np.arange(512, dtype=np.float16)
open(os.path.join(OUT,"in_a.bin"),"wb").write(a.tobytes())
open(os.path.join(OUT,"in_b.bin"),"wb").write(a.tobytes())
for n,k in cases.items():
    A.write_pack(os.path.join(OUT,n+".pack"), A.build_kernel("bin256", skb.words(skb.assemble(body(k)))))
print("wrote",len(cases))
