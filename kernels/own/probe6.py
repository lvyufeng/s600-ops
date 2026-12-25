#!/usr/bin/env python3
"""Probe 6: shuffle op variants (up/xor?), MOV bank3, head-style 0x30022c00 pair."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe6"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def body_generic(ops_fn, pad=24):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(8)]
    b += ops_fn()
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    b += [A.nop(0)] * (pad - len(b))
    return b

def shuf_variant(opb1, delta=0x40):
    def f():
        out = []
        for s in range(4):
            out.append((0x10000000 | (delta << 8) | (8+s), (0x3a000e00 & ~0xFF00) | (opb1 << 8) | (16+s)))
        return out
    return f

def mov3_body():
    def f():
        out = []
        for s in range(4):
            out.append((0x15400300 | (s*0x10), 0x200 | (16+s)))  # MOV bank3 control 0x00,0x10,0x20,0x30?
        return out
    return f

def mov3_src_body():
    def f():
        out = []
        for s in range(4):
            out.append((0x15400300 | (0x00 + s), 0x200 | (16+s)))  # ctrl 0,1,2,3
        return out
    return f

def pair_body():
    def f():
        out = []
        for s in range(4):
            out.append((0xc0110800 | (8+s), 0x30022c00 | (s*0x10000)))  # b2=2 slot0? try slot
            out.append((0xc041e000 | (8+s), 0x30002c00 | (s*0x10000) | 1))
        return out
    return f

cases = {}
for b1 in (0x0c, 0x0d, 0x0f, 0x1e, 0x2e, 0x00):
    cases["shuf_b1_%02x" % b1] = (A.build_kernel("bin256", skb.words(skb.assemble(body_generic(shuf_variant(b1))))), "bin")
cases["mov3_10"] = (A.build_kernel("bin256", skb.words(skb.assemble(body_generic(mov3_body())))), "bin")
cases["mov3_01"] = (A.build_kernel("bin256", skb.words(skb.assemble(body_generic(mov3_src_body())))), "bin")
cases["pair"] = (A.build_kernel("bin256", skb.words(skb.assemble(body_generic(pair_body())))), "bin")

a = np.arange(512, dtype=np.float16)
b = (np.arange(512, dtype=np.float32) * 0.125 + 1.0).astype(np.float16)
open(os.path.join(OUT, "in_a.bin"), "wb").write(a.tobytes())
open(os.path.join(OUT, "in_b.bin"), "wb").write(b.tobytes())
for name, (k, kind) in cases.items():
    A.write_pack(os.path.join(OUT, name + ".pack"), k)
print("wrote", len(cases))
