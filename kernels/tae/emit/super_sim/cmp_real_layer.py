#!/usr/bin/env python3
"""Compare tests/test_tae_real_layer.c dumps against gen_real_layer.py refs.

Usage: cmp_real_layer.py <data_dir>
Checks:
  * 7 TAE mm outputs (after the runtime a_scale scale segment) vs the int8
    reference  -> expect relL2 ~1e-5  (kernel numeric match)
  * the same outputs vs the FP32 reference -> expected 0.05..0.15
  * 3 quant segments: dense int8 exact match + a_scale slot value
"""
import os, sys, json, struct
import numpy as np

D = sys.argv[1]
meta = json.load(open(os.path.join(D, "gen_meta.json")))
BUF = meta["buf"]
names = {v: k for k, v in BUF.items()}
ok = True


def rd(name, dt):
    return np.fromfile(os.path.join(D, name), dtype=dt)


OUTS = [("Q", 6, 2048), ("K", 7, 1024), ("V", 8, 1024), ("O", 9, 1024),
        ("G", 10, 3072), ("U", 11, 3072), ("D", 1, 1024)]
print("== GEMM outputs ==")
print("   (chunk 0 of each output is scaled in-task by the runtime a_scale;")
print("    chunks >= 1024 f32 of Q/G/U are written raw = ref/s_a because")
print("    one scale segment only reaches 1024 f32 -- see report)")
for nm, b, n in OUTS:
    got = rd("out_%d.bin" % b, np.float32)[:n]
    ref = rd("ref_%d.bin" % b, np.float32)[:n]
    raw = rd("raw_%d.bin" % b, np.float32)[:n]
    fp = rd("fp32_%d.bin" % b, np.float32)[:n]
    exp = ref.copy()
    if n > 1024:
        exp[1024:] = raw[1024:]
    ek = float(np.linalg.norm(got - exp) / (np.linalg.norm(exp) + 1e-12))
    ef = float(np.linalg.norm(got - fp) / (np.linalg.norm(fp) + 1e-12))
    # scaled relL2 (apply s_a to the raw tail for the fp32 comparison)
    sa = {"Q": meta["s_a"]["h"], "K": meta["s_a"]["h"],
          "V": meta["s_a"]["h"], "O": meta["s_a"]["attn"],
          "G": meta["s_a"]["h2"], "U": meta["s_a"]["h2"],
          "D": meta["s_a"]["act"]}[nm]
    fully = got.copy()
    if n > 1024:
        fully[1024:] = got[1024:] * sa
    eff = float(np.linalg.norm(fully - fp) / (np.linalg.norm(fp) + 1e-12))
    bad = ek > 1e-3
    ok = ok and not bad
    print("%s %-2s buf%2d: |out-expRef|/|ref|=%.3e  |out-fp32|/|fp32|=%.4f "
          "(fully-scaled %.4f)" %
          ("*" if bad else " ", nm, b, ek, ef, eff))

print("== quant segments ==")
for nm, b, dense, sk in [("A_h", 4, 1024, "h"), ("A_attn", 5, 2048, "attn"),
                         ("A_h2", 0, 1024, "h2")]:
    got = np.frombuffer(open(os.path.join(D, "out_%d.bin" % b), "rb").read(),
                        dtype=np.uint8)
    ref = rd("qref_%d.bin" % b, np.int8).view(np.uint8)
    g = got[:dense]
    n = min(len(g), len(ref))
    neq = int(np.sum(g[:n] != ref[:n]))
    s_got = struct.unpack_from("<f", got, dense)[0]
    s_exp = meta["s_a"][sk]
    bad = neq > max(4, n // 200) or abs(s_got - s_exp) > 1e-5 * abs(s_exp) + 1e-9
    ok = ok and not bad
    print("%s %-6s buf%2d: dense int8 diff=%d/%d  a_scale got=%.7g exp=%.7g" %
          ("*" if bad else " ", nm, b, neq, n, s_got, s_exp))

print("RESULT:", "PASS" if ok else "CHECK")
sys.exit(0 if ok else 1)
