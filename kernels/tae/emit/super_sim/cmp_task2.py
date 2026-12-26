#!/usr/bin/env python3
"""Compare board dumps for build_super_model.py --case task2."""
import os, sys, json, struct
import numpy as np
D = sys.argv[1]
PH = os.environ.get("PLACEHOLDER_CAST", "") == "1"
meta = json.load(open(os.path.join(D, "gen_t2_meta.json")))
ok = True


def rd(nm, dt):
    return np.fromfile(os.path.join(D, nm), dtype=dt)


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


print("== Task2 outputs (real layer0, placeholder cast=%s) ==" %
      os.environ.get("PLACEHOLDER_CAST", "0"))
# G, U (full 3072 f32, runtime-scaled)
for nm, b, n in [("G", 17, 3072), ("U", 18, 3072)]:
    got = rd("out_%d.bin" % b, np.float32)[:n]
    ref = rd("ref_%s.bin" % nm, np.float32)[:n]
    fp = rd("fp32_%s.bin" % nm, np.float32)[:n]
    got = got * meta["sa3"]       # TAE output is raw; scale fused into cast
    e1, e2 = rel(got, ref), rel(got, fp)
    bad = e1 > 1.5e-2
    ok = ok and not bad
    print("%s %-2s: |out-int8ref|/|ref|=%.3e  |out-fp32|/|fp32|=%.4f" %
          ("*" if bad else " ", nm, e1, e2))
# silu output f16
got = rd("out_21.bin", np.float16).astype(np.float32)[:3072]
ref = rd("ref_ACT16.bin", np.float32)[:3072]
e = rel(got, ref)
bad = e > 5e-3
ok = ok and not bad
print("%s ACT16: |out-ref|/|ref|=%.3e" % ("*" if bad else " ", e))
# x1
got = rd("out_16.bin", np.float16).astype(np.float32)[:1024]
ref = rd("ref_x1.bin", np.float32)[:1024]
e = rel(got, ref)
bad = e > 3e-3
ok = ok and not bad
print("%s X1  : |out-ref|/|ref|=%.3e" % ("*" if bad else " ", e))
# D f32 (out_14, down mm + scale D; raw in placeholder mode)
got = rd("out_14.bin", np.float32)[:1024]
_meta = meta
ref = rd("ref_D.bin", np.float32)[:1024]
fp = rd("fp32_D.bin", np.float32)[:1024]
raw13 = open(os.path.join(D, "out_13.bin"), "rb").read()
qa = np.frombuffer(raw13, dtype=np.int8)[:3072].astype(np.float32)
sa = struct.unpack_from("<f", raw13, 3072)[0]
Wd = np.fromfile(os.path.join(D, "in_8.bin"), dtype=np.int8).reshape(3072, 1024).astype(np.float32)
ro = np.fromfile(os.path.join(D, "in_12.bin"), dtype=np.float32).reshape(1024, 4)
got_raw = got
got = got * sa                    # TAE output is raw; scale fused into cast
ed, ef = rel(got, ref), rel(got, fp)
# exact down check from dumped A_act (out_13)
y = (qa @ Wd) * ro[:, 1]          # raw down mm output (scale applied in cast)
got = got_raw
e_ex = rel(got, y)
bad = e_ex > 1e-3 or ed > 3e-2
ok = ok and not bad
print("%s D   : |out-fp32|/|fp32|=%.4f  vs python int8 ref %.3e  exact(from A_act) %.3e" %
      ("*" if bad else " ", ef, ed, e_ex))
# A_act dense + scale
refq = rd("ref_Aact.bin", np.int8).view(np.uint8)[:3072]
diff = int(np.sum(qa.astype(np.uint8) != refq))
bads = abs(sa - meta["sa4"]) > 2e-2 * meta["sa4"]
bad = diff > 64 or bads
ok = ok and not bad
print("%s A_act: dense diff=%d/3072  scale=%.6g exp=%.6g" % ("*" if bad else " ", diff, sa, meta["sa4"]))
# final state
got = rd("out_1.bin", np.float16).astype(np.float32)[:1024]
ref = rd("ref_x2.bin", np.float32)[:1024]
fp = rd("fp32_x2.bin", np.float32)[:1024]
e1, e2 = rel(got, ref), rel(got, fp)
bad = e1 > 1e-2
ok = ok and not bad
print("%s x2  : |out-ref|/|ref|=%.3e  |out-fp32|/|fp32|=%.4f" % ("*" if bad else " ", e1, e2))
got = rd("out_2.bin", np.float16).astype(np.float32)[:1024]
ref = rd("ref_hnext.bin", np.float32)[:1024]
fp = rd("fp32_hnext.bin", np.float32)[:1024]
e1, e2 = rel(got, ref), rel(got, fp)
bad = e1 > 1.5e-2
ok = ok and not bad
print("%s hnext: |out-ref|/|ref|=%.3e  |out-fp32|/|fp32|=%.4f" % ("*" if bad else " ", e1, e2))
# cast outputs (f16): G16/U16 from out_19/20, D16 from out_15 (O16 buffer reused)
for nm, ob, ref_in, n, tol in [("G16", 19, "in_19.bin", 3072, 1e-3),
                               ("U16", 20, "in_20.bin", 3072, 1e-3),
                               ("D16", 15, "in_22.bin", 1024, 1e-2)]:
    g16 = rd("out_%d.bin" % ob, np.float16)[:n]
    r16 = rd(ref_in, np.float16)[:n]
    neq = int(np.sum(g16.view(np.uint16) != r16.view(np.uint16)))
    e = rel(g16.astype(np.float32), r16.astype(np.float32))
    bad = e > tol
    ok = ok and not bad
    print("%s %-4s: f16 bit-diff %d/%d  relL2=%.3e" % ("*" if bad else " ", nm, neq, n, e))
print("RESULT:", "PASS" if ok else "CHECK")
sys.exit(0 if ok else 1)
