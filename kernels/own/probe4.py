#!/usr/bin/env python3
"""Probe 4: latency-scheduled unary, CVT f16->f32, f32 ALU."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
OUT = os.path.join(HERE, "build", "probe4"); os.makedirs(OUT, exist_ok=True)
skb = A.Skeleton("bin"); sku = A.Skeleton("unary")

def sched_un_bin(opname, f16=True):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.unary(opname, 12+s, 8+s, slot=s, f16=f16))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.st(s, 1, 12+s, 0x40*s))
    return b

def sched_un_un(opname, f16=True):
    b = []
    for s in range(4): b.append(A.ld(s, 6+s, 3, 0x40*s))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.unary(opname, 10+s, 6+s, slot=s, f16=f16))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.st(s, 3, 10+s, 0x40*s))
    return b

def sched_cvt(immhi=0x32800000, mode=0):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    b += [A.nop(s) for s in range(4)]
    for s in range(4):
        b.append(((immhi | (mode << 8) | (8+s)) & 0xFFFFFFFF, 0x00000200 | (A.SLOTB[s] << 16) | (16+s)))
    b += [A.nop(s) for s in range(8)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

def bin_f32(op):
    b = []
    for s in range(4): b.append(A.ld(s, 8+s, 1, 0x40*s))
    for s in range(4): b.append(A.ld(s, 12+s, 5, 0x40*s))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.binop(op, 16+s, 8+s, 12+s, slot=s, f16=False))
    b += [A.nop(s) for s in range(4)]
    for s in range(4): b.append(A.st(s, 1, 16+s, 0x40*s))
    return b

cases = {}
for op in ("exp", "rec", "sqrt"):
    cases["f16_%s_bin" % op] = (A.build_kernel("bin256", skb.words(skb.assemble(sched_un_bin(op)))), "bin")
    cases["f16_%s_un" % op] = (A.build_kernel("f16un1024", sku.words(sku.assemble(sched_un_un(op)))), "un")
for op in ("exp", "rec", "sqrt"):
    cases["f32_%s_un" % op] = (A.build_kernel("un256", sku.words(sku.assemble(sched_un_un(op, f16=False)))), "un32")
cases["cvt_lo"] = (A.build_kernel("bin256", skb.words(skb.assemble(sched_cvt()))), "bin")
cases["cvt_m1"] = (A.build_kernel("bin256", skb.words(skb.assemble(sched_cvt(0x32800000, 1)))), "bin")
cases["f32_mul_bin"] = (A.build_kernel("bin256", skb.words(skb.assemble(bin_f32("mul")))), "bin32")

# inputs
N = 1024
a = (np.arange(N, dtype=np.float32) / 100.0 - 5.0).astype(np.float16)   # [-5,5.23)
a512 = a[:512]; b512 = (np.arange(512, dtype=np.float32) / 200.0 + 0.5).astype(np.float16)
f32a = (np.arange(256, dtype=np.float32) / 50.0 - 2.0); f32b = (np.arange(256, dtype=np.float32) / 100.0 + 0.25)
open(os.path.join(OUT, "in_a1024.bin"), "wb").write(a.tobytes())
open(os.path.join(OUT, "in_a512.bin"), "wb").write(a512.tobytes())
open(os.path.join(OUT, "in_b512.bin"), "wb").write(b512.tobytes())
open(os.path.join(OUT, "in_f32a.bin"), "wb").write(f32a.tobytes())
open(os.path.join(OUT, "in_f32b.bin"), "wb").write(f32b.tobytes())
lines = []
for name, (k, kind) in cases.items():
    pack = os.path.join(OUT, name + ".pack"); A.write_pack(pack, k)
    if kind == "bin": ins = [os.path.join(OUT, "in_a512.bin"), os.path.join(OUT, "in_b512.bin")]
    elif kind == "un": ins = [os.path.join(OUT, "in_a1024.bin")]
    elif kind == "un32": ins = [os.path.join(OUT, "in_f32a.bin")]
    elif kind == "bin32": ins = [os.path.join(OUT, "in_f32a.bin"), os.path.join(OUT, "in_f32b.bin")]
    lines.append(" ".join([name, pack, os.path.join(OUT, name + ".out")] + ins))
open(os.path.join(OUT, "batch.txt"), "w").write("\n".join(lines) + "\n")
print("wrote", len(cases))
