#!/usr/bin/env python3
"""Probe 3: isolate unary execution: stock body, padded bodies, shift tests."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe3"); os.makedirs(OUT, exist_ok=True)

def un_body(fn, pad_to=16):
    b = []
    for s in range(4):
        b += fn(s)
    assert len(b) <= pad_to, len(b)
    b += [A.nop(0)] * (pad_to - len(b))
    return b

def std(s):
    return [A.ld(s, 6+s, 3, 0x40*s), A.unary("exp", 6+s, 6+s, slot=s), A.st(s, 3, 6+s, 0x40*s)]

sku = A.Skeleton("unary"); skb = A.Skeleton("bin")
N = 1024
cases = {}
# stock unary body (16 instr, k=0)
cases["un_stock"] = (A.build_kernel("f16un1024", sku.words(sku.assemble(list(sku.base[34:50])))), "f16un1024", 1)
# padded custom -> k=0
cases["un_exp16"] = (A.build_kernel("f16un1024", sku.words(sku.assemble(un_body(std, 16)))), "f16un1024", 1)
# custom with 20 instr (k=+4)
cases["un_exp20"] = (A.build_kernel("f16un1024", sku.words(sku.assemble(un_body(std, 20)))), "f16un1024", 1)
# bin shift: mul with 18 and 20 instr
def bin_body(pad_to):
    b = []
    for s in range(4):
        b += [A.ld(s, 8+s, 1, 0x40*s), A.ld(s, 12+s, 5, 0x40*s), A.binop("mul", 8+s, 8+s, 12+s, slot=s), A.st(s, 1, 8+s, 0x40*s)]
    b += [A.nop(0)] * (pad_to - len(b))
    return b
cases["bin_mul16"] = (A.build_kernel("bin256", skb.words(skb.assemble(bin_body(16)))), "bin", 2)
cases["bin_mul20"] = (A.build_kernel("bin256", skb.words(skb.assemble(bin_body(20)))), "bin", 2)
# unary: interleaved schedule like template (LD all, then unary, then ST) padded
b = []
for s in range(4): b.append(A.ld(s, 6+s, 3, 0x40*s))
for s in range(4): b.append(A.unary("exp", 6+s, 6+s, slot=s))
for s in range(4): b.append(A.st(s, 3, 6+s, 0x40*s))
b += [A.nop(0)] * (16 - len(b))
cases["un_exp_sched"] = (A.build_kernel("f16un1024", sku.words(sku.assemble(b))), "f16un1024", 1)

a = (np.arange(N, dtype=np.float32) / 100.0 - 5.0).astype(np.float16)
a512 = a[:512]
ab = (np.arange(512, dtype=np.float32) / 100.0 - 2.0).astype(np.float16)
bb = (np.arange(512, dtype=np.float32) / 200.0 + 0.5).astype(np.float16)
open(os.path.join(OUT, "in_a1024.bin"), "wb").write(a.tobytes())
open(os.path.join(OUT, "in_a512.bin"), "wb").write(ab.tobytes())
open(os.path.join(OUT, "in_b512.bin"), "wb").write(bb.tobytes())
lines = []
for name, (k, kind, nin) in cases.items():
    pack = os.path.join(OUT, name + ".pack"); A.write_pack(pack, k)
    if kind == "bin":
        ins = [os.path.join(OUT, "in_a512.bin"), os.path.join(OUT, "in_b512.bin")]
    else:
        ins = [os.path.join(OUT, "in_a1024.bin")]
    lines.append(" ".join([pack, os.path.join(OUT, name + ".out")] + ins))
open(os.path.join(OUT, "batch.txt"), "w").write("\n".join(lines) + "\n")
# dump the generated template for exp16 to verify words
t = sku.assemble(un_body(std, 16))
print("exp16 body:", [(hex(a), hex(b)) for a, b in t[34:50]])
print("wrote", len(cases))
