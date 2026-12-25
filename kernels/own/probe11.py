#!/usr/bin/env python3
"""Probe 11: uniform register transport and scalar/const ALU operand."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe11"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def wrap(ops_fn):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    b += (ops_fn() if callable(ops_fn) else ops_fn)
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

def f_u2v():
    # v16 = ureg e0 (assumed read) ; first write ureg e0 from v8
    return [(0x15400008, 0x2e0), (0x154000e0, 0x200|16)]

def f_mov_imm_u():
    # ureg e1 = imm 0x3c ; v16 = ureg e1
    return [A.nop(0)]*4 + [(0x1540043c, 0x2e1), (0x154000e1, 0x200|16)]

def f_alu_const(rb):
    # v16 = v8 + const(rb)  (imm bit21)
    return [((0x200000 | (rb << 11) | 8), 0x40008000 | 16)]

def f_alu_imm16(rb):
    # variant: imm bit16 set, Rb field
    return [((0x10000 | (rb << 11) | 8), 0x40008000 | 16)]

cases = {"u2v": f_u2v(), "movimm": f_mov_imm_u()}
for rb in (0,1,2,3,12,0x20,0x30,0x3f):
    cases["c21_%02x"%rb] = f_alu_const(rb)
for rb in (0,1,8,12):
    cases["c16_%02x"%rb] = f_alu_imm16(rb)
a = np.arange(512, dtype=np.float16)
open(os.path.join(OUT,"in_a.bin"),"wb").write(a.tobytes())
open(os.path.join(OUT,"in_b.bin"),"wb").write(a.tobytes())
for n,k in cases.items():
    A.write_pack(os.path.join(OUT,n+".pack"), A.build_kernel("bin256", skb.words(skb.assemble(wrap(k)))))
print("wrote",len(cases))
