#!/usr/bin/env python3
"""build_qwen3_a3.py -- one-shot builder for the Qwen3-0.6B A3 full-device models.

Rebuilds the six model directories shipped in examples/qwen3_a3/models:
  p   a3qkv8s_k  Task-P'   A3 QKV projection (static-ro TAE + k qknorm)   [build_a3qkv8s.py]
  a1  a1q4b      Task-A1   qknorm q0/q1 + amax + repack -> QK4 qk_a/scales [build_taskA1_qk4.py]
  a2  a2qk4a     Task-A2   QK4 attention (softmax_i8 + 3-term PV)         [build_taskA_qk4.py]
  t1  a3_t1      Post-1    o-proj + residual + rmsnorm(postnorm)          [mk_a3_full.py]
  t2  a3_t2      Post-2    gate/up + SiLU (3 x 1024 chunks)               [mk_a3_full.py]
  t3  a3_t3      Post-3    down (3 chunks) + residual + rmsnorm(next)     [mk_a3_full.py]

Usage:
  python3 kernels/tae/emit/super_sim/build_qwen3_a3.py --out DIR [options]

Options:
  --out DIR            output directory (models go to DIR/<name>/; required)
  --models LIST        comma list of p,a1,a2,t1,t2,t3 or "all" (default all)
  --legacy             build the pre-async fallback set instead:
                       a3qkv8s (P' without k), a1q4 (A1 with k path), a2qk4
                       (attn_lo/attn_hi outputs); t1/t2/t3 are unchanged
  --weights DIR        optional: also emit T1/T2/T3 in_<buf>.bin weight +
                       reference fixtures (needs w_W*.bin, ref_attn.bin,
                       f16_ref_*.bin; legacy /tmp/a2real)
  --acts DIR           optional: also emit T2/T3 activation fixtures
                       (t1_5.bin, t1_9.bin, t2_23..25.bin; legacy /tmp/a3_out)
  --verify [DIR]       after building, compare every output file against the
                       reference model tree (default: examples/qwen3_a3/models)
                       and exit non-zero on any byte difference.

The model bytes do not depend on the weights: no external data is needed for
the default rebuild (the --weights/--acts fixtures only recreate the legacy
in_<buf>.bin sample inputs).
"""
import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.normpath(os.path.join(HERE, "..")),
           os.path.normpath(os.path.join(HERE, "..", "..", "..", "own")),
           os.path.normpath(os.path.join(HERE, "..", "..", "..", "vpu"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
DEFAULT_REF = os.path.join(REPO, "examples", "qwen3_a3", "models")

# model key -> (release dir, legacy dir)
MODELS = {
    "p": ("a3qkv8s_k", "a3qkv8s"),
    "a1": ("a1q4b", "a1q4"),
    "a2": ("a2qk4a", "a2qk4"),
    "t1": ("a3_t1", "a3_t1"),
    "t2": ("a3_t2", "a3_t2"),
    "t3": ("a3_t3", "a3_t3"),
}


def build(out_root, models, legacy=False, weights=None, acts=None):
    import build_a3qkv8s as BP
    import build_taskA1_qk4 as BA1
    import build_taskA_qk4 as BA2
    import mk_a3_full as BT
    os.makedirs(out_root, exist_ok=True)
    made = []
    for m in models:
        if m not in MODELS:
            raise SystemExit("unknown model %r (expected p,a1,a2,t1,t2,t3)" % (m,))
        rel, leg = MODELS[m]
        name = leg if legacy else rel
        out = os.path.join(out_root, name)
        if m == "p":
            BP.build(out, name="a3_qkv8s" if legacy else "a3_qkv8s_k",
                     with_k=not legacy)
        elif m == "a1":
            BA1.build(out_root, "a1q4" if legacy else "a1q4b")
        elif m == "a2":
            BA2.build(out, "a2qk4" if legacy else "a2qk4a")
        else:
            BT.build_models(out_root, (m,), weights, acts)
        made.append(name)
    return made


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(out_root, ref_root, names):
    ok = True
    for name in names:
        a = os.path.join(out_root, name)
        b = os.path.join(ref_root, name)
        if not os.path.isdir(b):
            print("VERIFY MISSING reference %s" % b)
            ok = False
            continue
        fa = sorted(os.listdir(a))
        fb = sorted(os.listdir(b))
        if fa != fb:
            print("VERIFY %s: file list differs: built=%s ref=%s" % (name, fa, fb))
            ok = False
        for f in fa:
            pa, pb = os.path.join(a, f), os.path.join(b, f)
            if not os.path.exists(pb):
                ok = False
                continue
            if sha256_file(pa) != sha256_file(pb):
                print("VERIFY %s/%s: MISMATCH" % (name, f))
                ok = False
        if ok:
            print("VERIFY %s: %d files byte-identical" % (name, len(fa)))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build the Qwen3-0.6B A3 full-device models (P', A1, A2, T1, T2, T3)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--models", default="all", help="p,a1,a2,t1,t2,t3 or all (default all)")
    ap.add_argument("--legacy", action="store_true",
                    help="build fallback variants a3qkv8s / a1q4 / a2qk4")
    ap.add_argument("--weights", default=None, help="optional weights dir for in_*.bin fixtures")
    ap.add_argument("--acts", default=None, help="optional activation fixture dir for T2/T3")
    ap.add_argument("--verify", nargs="?", const=DEFAULT_REF, default=None,
                    help="compare built files with a reference tree (default: shipped models)")
    a = ap.parse_args(argv)
    models = ([k.strip() for k in a.models.split(",") if k.strip()]
              if a.models != "all" else ["p", "a1", "a2", "t1", "t2", "t3"])
    names = build(a.out, models, legacy=a.legacy, weights=a.weights, acts=a.acts)
    if a.verify:
        # legacy builds are compared against the legacy fallback dirs only when
        # the reference tree actually has them; otherwise skip quietly.
        ref = a.verify
        check = []
        for m in models:
            rel, leg = MODELS[m]
            nm = leg if a.legacy else rel
            if os.path.isdir(os.path.join(ref, nm)):
                check.append(nm)
        if check:
            if not verify(a.out, ref, check):
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
