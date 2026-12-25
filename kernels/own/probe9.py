#!/usr/bin/env python3
"""Probe 9: CVT op field + f32 unary in bin shape."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe9"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def cvt_body(imm, op):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        b.append(((imm | (8+s)) & 0xFFFFFFFF, (op | (16+s)) & 0xFFFFFFFF))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

def fun_body(opname):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.unary(opname, 12+s, 8+s, slot=s, f16=False))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 12+s, 0x40*s))
    return b

cases = {
 "cvt_b0": cvt_body(0x32800000, 0x00000200),
 "cvt_b2": cvt_body(0x32800000, 0x00020200),
 "cvt_b1": cvt_body(0x32800000, 0x00000200 | (0x10<<16)),
}
for op in ("exp","rec","sqrt"):
    cases["f32_%s_bin"%op] = fun_body(op)
a = (np.arange(512, dtype=np.float32)/100.0-2.0).astype(np.float16)
af = np.arange(256, dtype=np.float32)/50.0-2.0
open(os.path.join(OUT,"in_a.bin"),"wb").write(a.tobytes())
open(os.path.join(OUT,"in_b.bin"),"wb").write(a.tobytes())
open(os.path.join(OUT,"in_f32.bin"),"wb").write(af.tobytes())
for n,k in cases.items():
    A.write_pack(os.path.join(OUT,n+".pack"), A.build_kernel("bin256", skb.words(skb.assemble(k))))
print("wrote",len(cases))
