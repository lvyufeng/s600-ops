#!/usr/bin/env python3
"""Prepare real layer inputs for a3qkv8s/a3qkv8s_k (static-ro QKV):
Aq3 (+ f32 s replicated x256 at offset 3K), W bcat [K, 2N], ro (/4096).

  python3 prep_a3qkv8s_in.py OUTDIR LAYER WEIGHTS_ROOT
    WEIGHTS_ROOT/norm/h_norm_lXX.bin            (f16 hidden after input norm)
    WEIGHTS_ROOT/qkv/layXX_{q0,q1,k,v}_{Whi,Wlo,scale}.bin
"""
import os, sys, struct, numpy as np
if len(sys.argv) < 4:
    raise SystemExit("usage: prep_a3qkv8s_in.py OUTDIR LAYER WEIGHTS_ROOT")
OUT = sys.argv[1]; LAY = int(sys.argv[2]); W = sys.argv[3]
os.makedirs(OUT, exist_ok=True)
h = np.fromfile(f"{W}/norm/h_norm_l{LAY:02d}.bin", dtype=np.float16).astype(np.float32)
amax = np.float32(np.abs(h).max()); s = np.float32(amax / np.float32(127.0))
y = h / s; hi = np.clip(np.rint(y), -127, 127).astype(np.int8)
res = y - hi.astype(np.float32); lo = np.clip(np.rint(res * np.float32(256.0)), -128, 127).astype(np.int8)
res2 = res * np.float32(256.0) - lo.astype(np.float32); a2 = np.clip(np.rint(res2 * np.float32(4.0)), -2, 2).astype(np.int8)
A = np.zeros((16, 1024), dtype=np.int8); A[0] = hi; A[1] = lo; A[2] = a2
Ab = bytearray(A.tobytes()); struct.pack_into('<256f', Ab, 3 * 1024, *([float(s)] * 256))
open(os.path.join(OUT, "Aq3.bin"), "wb").write(Ab)
for nm in ("q0", "q1", "k", "v"):
    whi = np.fromfile(f"{W}/qkv/lay{LAY:02d}_{nm}_Whi.bin", dtype=np.int8).reshape(1024, 1024)
    wlo = np.fromfile(f"{W}/qkv/lay{LAY:02d}_{nm}_Wlo.bin", dtype=np.int8).reshape(1024, 1024)
    bcat = np.concatenate([whi, wlo], axis=1).astype(np.int8)   # [K, 2N] row = [hi | lo]
    bcat.tofile(os.path.join(OUT, f"W{nm}.bin"))
    sB = np.fromfile(f"{W}/qkv/lay{LAY:02d}_{nm}_scale.bin", dtype=np.float32)
    ro = np.zeros((2048, 4), dtype=np.float32)
    ro[:, 1] = sB[np.arange(2048) % 1024] * np.float32(1.0 / 4096.0); ro[:, 2] = 1.0
    ro.tofile(os.path.join(OUT, f"ro_{nm}.bin"))
np.save(os.path.join(OUT, "ref_h.npy"), h)
print("prepared", OUT, "layer", LAY, "s=%.8g" % s)
