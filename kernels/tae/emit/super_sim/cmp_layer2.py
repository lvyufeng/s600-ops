#!/usr/bin/env python3
"""Compare board dumps for build_super_model.py --case layer2_real."""
import os, sys, json, struct
import numpy as np
D = sys.argv[1]
meta = json.load(open(os.path.join(D, "gen2_meta.json")))
B = meta["buf"]
ok = True


def rd(nm, dt):
    return np.fromfile(os.path.join(D, nm), dtype=dt)


print("== MLP outputs (post runtime a_scale; full 3072 for G/U) ==")
for nm, b, n in [("G", B["G"], 3072), ("U", B["U"], 3072), ("D", B["D"], 1024)]:
    got = rd("out_%d.bin" % b, np.float32)[:n]
    ref = rd("ref_%d.bin" % b, np.float32)[:n]
    fp = rd("fp32_%d.bin" % b, np.float32)[:n]
    ek = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    ef = float(np.linalg.norm(got - fp) / (np.linalg.norm(fp) + 1e-12))
    bad = (ek > 3e-3 and nm != "D")
    ok = ok and not bad
    print("%s %-2s buf%2d: |out-int8ref|/|ref|=%.3e  |out-fp32|/|fp32|=%.4f" %
          ("*" if bad else " ", nm, b, ek, ef))
print("== silu (packed 2048, f16) ==")
g = rd("out_%d.bin" % B["act16"], np.float16).astype(np.float32)[:3072]
r = rd("ref_%d.bin" % B["act16"], np.float32)[:3072]
e = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))
ok = ok and e < 5e-3
print("%s act16: |out-ref|/|ref|=%.4e" % ("*" if e >= 5e-3 else " ", e))
print("== quant segments ==")
for nm, b, dense, key in [("A_h2", B["A_h2"], 1024, "a3"),
                          ("A_act", B["A_act"], 3072, "a4")]:
    raw = open(os.path.join(D, "out_%d.bin" % b), "rb").read()
    got = np.frombuffer(raw, dtype=np.uint8)[:dense]
    ref = rd("qref_%d.bin" % b, np.int8).view(np.uint8)[:dense]
    neq = int(np.sum(got != ref))
    s_got = struct.unpack_from("<f", raw, dense)[0]
    s_exp = meta[key]
    bad = neq > max(8, dense // 100) or abs(s_got - s_exp) > 2e-3 * abs(s_exp)
    ok = ok and not bad
    print("%s %-5s buf%2d: dense diff=%d/%d  a_scale got=%.7g exp=%.7g" %
          ("*" if bad else " ", nm, b, neq, dense, s_got, s_exp))
# exact check of down mm + scale D: rebuild int8 ref from the DUMPED A_act
raw8 = open(os.path.join(D, "out_%d.bin" % B["A_act"]), "rb").read()
qa4d = np.frombuffer(raw8, dtype=np.int8)[:3072].astype(np.float32)
a4d = struct.unpack_from("<f", raw8, 3072)[0]
Wd = np.fromfile(os.path.join(D, "in_%d.bin" % 11), dtype=np.int8).reshape(3072, 1024).astype(np.float32)
ro = np.fromfile(os.path.join(D, "ro_down_proj.bin"), dtype=np.float32).reshape(1024, 4)
sw = ro[:, 1].copy()
y = (qa4d @ Wd) * sw * a4d
got = np.fromfile(os.path.join(D, "out_%d.bin" % B["D"]), dtype=np.float32)[:1024]
ed = float(np.linalg.norm(got - y) / (np.linalg.norm(y) + 1e-12))
# D vs python-chain int8 ref: relax (silu f16 rounding flips a few quant codes)
ek_ref = float(np.linalg.norm(got - np.fromfile(os.path.join(D, "ref_%d.bin" % B["D"]), dtype=np.float32)[:1024]) /
               (np.linalg.norm(np.fromfile(os.path.join(D, "ref_%d.bin" % B["D"]), dtype=np.float32)[:1024]) + 1e-12))
ok = ok and max(ek_ref, 0) < 1.5e-2 and ed < 1e-3
print("D  exact (from dumped A_act): |out-int8ref|/|ref|=%.3e  (vs python-chain ref %.3e)" % (ed, ek_ref))
print("RESULT:", "PASS" if ok else "CHECK")
sys.exit(0 if ok else 1)
