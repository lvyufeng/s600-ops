#!/usr/bin/env python3
"""Probe 5: LD variant (0x40 vs 0x44), shuffle with latency, MOV-based broadcast candidates."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe5"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin")

def body_ldvar(variant=0x4000):
    # slot0: LD v8 normal from A[0]; LD v9 with variant op from same addr; ST v9
    b = [A.ld(0, 8, 1, 0)]
    b += [A.nop(s) for s in range(8)]
    b.append((0x00000001, (0x02 << 24) | variant | 9))
    b += [A.nop(s) for s in range(8)]
    b.append(A.st(0, 1, 9, 0))
    b += [A.nop(0)] * (20 - len(b))
    return b

def body_shuf(delta, opb2=0, dist=8):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(dist)]
    for s in range(4):
        b.append((0x10000000 | (delta << 8) | (8+s), (0x3a000e00 | (opb2 << 16)) | (16+s)))
    b += [A.nop(s) for s in range(dist)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

cases = {}
cases["ld40"] = (A.build_kernel("bin256", skb.words(skb.assemble(body_ldvar(0x4000)))), "bin")
cases["shuf20"] = (A.build_kernel("bin256", skb.words(skb.assemble(body_shuf(0x20)))), "bin")
cases["shuf40"] = (A.build_kernel("bin256", skb.words(skb.assemble(body_shuf(0x40)))), "bin")
cases["shuf20b2"] = (A.build_kernel("bin256", skb.words(skb.assemble(body_shuf(0x20, 2)))), "bin")

a = np.arange(512, dtype=np.float16)
b = (np.arange(512, dtype=np.float32) * 0.125 + 1.0).astype(np.float16)
open(os.path.join(OUT, "in_a.bin"), "wb").write(a.tobytes())
open(os.path.join(OUT, "in_b.bin"), "wb").write(b.tobytes())
for name, (k, kind) in cases.items():
    A.write_pack(os.path.join(OUT, name + ".pack"), k)
print("wrote", len(cases))
