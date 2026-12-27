#!/usr/bin/env python3
import os, sys, re
import numpy as np
def load(d, n):
    for fn in os.listdir(d):
        m = re.match(r"^b_\d+_(.+)\.bin$", fn)
        if m and m.group(1) == n:
            return open(os.path.join(d, fn), "rb").read()
    raise KeyError(n)
dump, ref = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
qk = np.frombuffer(load(dump, "qk_a"), dtype=np.int8).reshape(32, 128)
exp = np.frombuffer(open(os.path.join(ref, "exp_qk_a.bin"), "rb").read(), dtype=np.int8).reshape(32, 128)
nd = int(np.sum(qk != exp))
qn = np.frombuffer(load(dump, "qn")[:4096], dtype=np.uint8)
eqn = np.frombuffer(open(os.path.join(ref, "exp_qn.bin"), "rb").read(), dtype=np.uint8)
nqn = int(np.sum(qn != eqn))
try:
    kn = np.frombuffer(load(dump, "kn")[:2048], dtype=np.uint8)
    ekn = np.frombuffer(open(os.path.join(ref, "exp_kn.bin"), "rb").read(), dtype=np.uint8)
    nkn = int(np.sum(kn != ekn))
except KeyError:
    kn = np.zeros(2048, dtype=np.uint8); ekn = kn.copy(); nkn = 0
w = np.frombuffer(load(dump, "scales")[:4096], dtype=np.float32)
inv = np.load(os.path.join(ref, "exp_inv.npy"))
sc = np.array([w[256 * (h // 4) + 64 * ((h % 4) // 2) + 32 * (h % 2)] for h in range(16)], dtype=np.float32)
rinv = float(np.max(np.abs(sc - inv) / np.abs(inv)))
try:
    pq = np.frombuffer(load(dump, "params_qk"), dtype=np.float32)
    fq = np.load(os.path.join(ref, "exp_fq.npy"))
    fqd = np.array([pq[64 * h] for h in range(16)], dtype=np.float32)
    rfq = float(np.max(np.abs(fqd - fq) / np.abs(fq)))
    cok = bool(np.all(pq[1024:1088] == 65536.0) and np.all(pq[1088:1152] == 256.0))
except KeyError:
    rfq = 0.0; cok = True
qnf = np.frombuffer(load(dump, "qn")[:4096], dtype=np.float16).astype(np.float32)
eqf = eqn.view(np.float16).astype(np.float32)
kf = kn.view(np.float16).astype(np.float32); ekf = ekn.view(np.float16).astype(np.float32)
rqn = float(np.linalg.norm(qnf - eqf) / (np.linalg.norm(eqf) + 1e-30))
rkn = float(np.linalg.norm(kf - ekf) / (np.linalg.norm(ekf) + 1e-30))
ok = (nd <= 4 and nqn <= 8 and nkn <= 8 and rinv < 1e-5 and rfq < 1e-5 and cok and rqn < 1e-4 and rkn < 1e-4)
print("%s qk_a=%d/4096 qn_exact=%d/4096(relL2=%.1e) kn_exact=%d/2048(relL2=%.1e) inv_rel=%.2e fq_rel=%.2e consts=%s %s"
      % (tag, nd, nqn, rqn, nkn, rkn, rinv, rfq, cok, "PASS" if ok else "FAIL"))
