#!/usr/bin/env python3
"""Compare a3qkv8s/a3qkv8s_k harness dumps (b_<slot>_<name>.bin) against the
A3 formula and the f16 reference (ref_h.npy).

  python3 check_a3qkv8s.py OUTDIR LAYER [INDIR] [WEIGHTS_ROOT]
    OUTDIR      harness dump dir (b_*_q0/q1/k/v/Aq3/... .bin)
    INDIR       dir holding ref_h.npy (default: OUTDIR)
    WEIGHTS_ROOT dir with qkv/layXX_{q0,q1,k,v}_{Whi,Wlo,scale}.bin
                (or set A3_WEIGHTS_DIR)
"""
import os, sys, re, numpy as np
if len(sys.argv) < 3:
    raise SystemExit("usage: check_a3qkv8s.py OUTDIR LAYER [INDIR] [WEIGHTS_ROOT] (see docstring)")
root = sys.argv[1]; lay = int(sys.argv[2])
def load(n):
    for fn in os.listdir(root):
        m = re.match(r"^b_\d+_(.+)\.bin$", fn)
        if m and m.group(1) == n:
            return open(os.path.join(root, fn), "rb").read()
    raise KeyError(n)
def rel(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
Aq = np.frombuffer(load("Aq3"), dtype=np.uint8)[:16384]
A = Aq[:3072].view(np.int8).reshape(3, 1024).astype(np.int64)
assert (np.frombuffer(Aq[3072:4096].tobytes(), dtype=np.float32) == np.frombuffer(Aq[3072:3076].tobytes(), dtype=np.float32)[0]).all(), 'scale not replicated'
s = np.frombuffer(Aq[3072:3076].tobytes(), dtype=np.float32)[0]
sA = np.float32(s / np.float32(256.0))
indir = sys.argv[3] if len(sys.argv) > 3 else root
W = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("A3_WEIGHTS_DIR", "")
if not W:
    raise SystemExit("check_a3qkv8s.py: pass WEIGHTS_ROOT or set A3_WEIGHTS_DIR")
h = np.load(os.path.join(indir, "ref_h.npy")).astype(np.float64)
print("s=%.8g sA=%.8g" % (s, sA))
ok = True
for nm in ("q0", "q1", "k", "v"):
    whi = np.fromfile(f"{W}/qkv/lay{lay:02d}_{nm}_Whi.bin", dtype=np.int8).reshape(1024, 1024).astype(np.int64)
    wlo = np.fromfile(f"{W}/qkv/lay{lay:02d}_{nm}_Wlo.bin", dtype=np.int8).reshape(1024, 1024).astype(np.int64)
    sB = np.fromfile(f"{W}/qkv/lay{lay:02d}_{nm}_scale.bin", dtype=np.float32)
    sc = (sA * sB).astype(np.float64)
    o = {}
    for i, (W, name) in enumerate(((whi, "hi"), (wlo, "lo"))):
        for r in range(3):
            o[(r, name)] = (A[r] @ W) * sc
    yref = (65536.0 * o[(0, "hi")] + 256.0 * (o[(0, "lo")] + o[(1, "hi")]) + o[(1, "lo")]
            + 64.0 * o[(2, "hi")] + 0.25 * o[(2, "lo")])
    got16 = np.frombuffer(load(nm)[:2048], dtype=np.float16)
    rl = rel(got16.astype(np.float64), yref)
    ex = int((got16.view(np.uint16) == yref.astype(np.float16).view(np.uint16)).sum())
    xh = sA.astype(np.float64) * (256.0 * A[0] + A[1] + A[2] / 4.0)
    W = np.vstack([whi.T, wlo.T])  # not used
    Wr = (whi + wlo / 256.0).T.astype(np.float64)  # [N=1024, K=1024]?? whi is [K,N]
    Wr = (whi + wlo / 256.0).T  # [N, K]
    rl3 = rel(Wr @ xh, Wr @ h.astype(np.float64))
    good = rl < 5e-4 and rl3 < 1e-3; ok = ok and good
    print("  %-2s vs a3 static ref: relL2=%.3e exact=%d/1024 maxabs=%.4g %s | A3-quant proj err=%.3e" % (
        nm, rl, ex, float(np.abs(got16.astype(np.float32) - yref).max()), "PASS" if good else "FAIL", rl3))
print("RESULT:", "PASS" if ok else "CHECK")
