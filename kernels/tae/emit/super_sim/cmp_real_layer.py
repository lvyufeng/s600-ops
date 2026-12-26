#!/usr/bin/env python3
"""Compare tests/test_tae_real_layer.c dumps against gen_real_layer.py refs."""
import os, sys, json
import numpy as np
D = sys.argv[1]
meta = json.load(open(os.path.join(D, "gen_meta.json")))
BUF = meta["buf"]; names = {v: k for k, v in BUF.items()}
ok = True
for idx in [11, 12, 13, 14, 15, 16, 17]:
    name = names[idx]
    got = np.fromfile(os.path.join(D, "out_%d.bin" % idx), dtype=np.float32)
    ref = np.fromfile(os.path.join(D, "ref_%d.bin" % idx), dtype=np.float32)
    fp = np.fromfile(os.path.join(D, "fp32_%d.bin" % idx), dtype=np.float32)
    n = min(len(got), len(ref), len(fp))
    got, ref, fp = got[:n], ref[:n], fp[:n]
    e_k = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    e_f = float(np.linalg.norm(got - fp) / (np.linalg.norm(fp) + 1e-12))
    s = "*" if e_k > 1e-3 else " "
    print("%s %-4s buf%2d: |out-int8ref|/|ref|=%.3e  |out-fp32|/|fp32|=%.4f" %
          (s, name, idx, e_k, e_f))
    ok = ok and e_k < 1e-3
for idx, nm in [(20, "act16"), (22, "y16")]:
    got = np.fromfile(os.path.join(D, "out_%d.bin" % idx), dtype=np.float16).astype(np.float32)
    ref = np.fromfile(os.path.join(D, "ref_%d.bin" % idx), dtype=np.float32)
    n = min(len(got), len(ref))
    got, ref = got[:n], ref[:n]
    e = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    s = "*" if e > 5e-3 else " "
    print("%s %-4s buf%2d: |out-ref|/|ref|=%.4e" % (s, nm, idx, e))
    ok = ok and e < 5e-3
print("RESULT:", "PASS" if ok else "CHECK")
sys.exit(0 if ok else 1)
