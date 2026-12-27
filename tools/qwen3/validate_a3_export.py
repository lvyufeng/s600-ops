#!/usr/bin/env python3
"""Validate an export directory produced by export_a3_weights.py.

Checks (all self-contained, no board paths):
  1. manifest.json exists and every listed file exists with matching sha256;
  2. w2 bcat/scale files are byte-identical to a fresh pure-NumPy conversion of
     the HF model weights (same code as the exporter);
  3. qkv Whi/Wlo/scale/ro_sA1/ro_div4096 files match the w2 bcat/scale slices;
  4. norm f16 files match the HF RMSNorm weights;
  5. qktab.bin matches the expected layout built from the HF q_norm/k_norm
     weights and the rope table recorded in the manifest;
  6. a3_sK/a3_sV have shape [28][8], are finite, and match bundled defaults
     when the manifest says they came from defaults.

Usage:
  python3 validate_a3_export.py --hf-model /path/Qwen3-0.6B --out <outdir>
  [--layers 0,13,27] [--skip-sha]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import export_a3_weights as E  # noqa: E402


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def eq_bytes(a, b):
    if len(a) != len(b):
        return False, "size %d != %d" % (len(a), len(b))
    return (a == b), ("0/%d bytes differ" % len(a) if a == b else
                      "bytes differ")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate A3 export directory")
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="",
                    help="subset of layers to recompute (default all in manifest)")
    ap.add_argument("--skip-sha", action="store_true",
                    help="skip full-file sha256 verification")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    mpath = out / "manifest.json"
    if not mpath.exists():
        raise SystemExit("missing %s" % mpath)
    man = json.load(open(mpath))
    errors = []
    warns = []

    listed = {r["path"]: r for r in man.get("files", [])}
    # ---- 1) file existence + sha256 ----
    if not args.skip_sha:
        bad = 0
        for rel, rec in listed.items():
            p = out / rel
            if not p.exists():
                errors.append("missing file %s" % rel)
                bad += 1
                continue
            if p.stat().st_size != rec["bytes"]:
                errors.append("%s: size %d != manifest %d" %
                              (rel, p.stat().st_size, rec["bytes"]))
                bad += 1
            elif sha256_file(p) != rec["sha256"]:
                errors.append("%s: sha256 mismatch" % rel)
                bad += 1
        print("[1] manifest sha256: %d files, %d error(s)" %
              (len(listed), bad))
    # expected per-stage file counts for a full export
    layers_in_manifest = man.get("layers", list(range(E.NLAY)))
    if args.layers:
        layers = E.parse_layers(args.layers)
    else:
        layers = list(layers_in_manifest)
    stages = man.get("stages", [])
    if "w2" in stages:
        want = set()
        for l in layers_in_manifest:
            for n, _, _, _ in E.PROJS:
                want.add("w2/lay%02d_%s_bcat.bin" % (l, n))
                want.add("w2/lay%02d_%s_scale.bin" % (l, n))
        miss = sorted(want - set(listed))
        if miss:
            errors.append("manifest missing %d w2 files, e.g. %s" %
                          (len(miss), miss[:3]))
    if "qkv" in stages:
        want = set()
        for l in layers_in_manifest:
            for nm in ("q0", "q1", "k", "v"):
                for sfx in ("Whi", "Wlo", "scale", "ro_sA1", "ro_div4096"):
                    want.add("qkv/lay%02d_%s_%s.bin" % (l, nm, sfx))
        miss = sorted(want - set(listed))
        if miss:
            errors.append("manifest missing %d qkv files, e.g. %s" %
                          (len(miss), miss[:3]))

    # ---- 2) w2 vs HF recomputation ----
    store, cfg, _ = E.open_model(args.hf_model)
    n_w2 = 0
    for l in layers:
        if "w2" not in stages:
            break
        for name, wname, K, N in E.PROJS:
            W = E.load_f16_tensor(store, "model.layers.%d.%s.weight" % (l, wname))
            bcat, scale = E.export_bcat_np(W, K, N)
            rb = (out / "w2" / ("lay%02d_%s_bcat.bin" % (l, name))).read_bytes()
            rs = (out / "w2" / ("lay%02d_%s_scale.bin" % (l, name))).read_bytes()
            ok1, m1 = eq_bytes(rb, bcat.tobytes())
            ok2, m2 = eq_bytes(rs, scale.tobytes())
            n_w2 += 1
            if not ok1:
                errors.append("w2 L%02d %s bcat: %s" % (l, name, m1))
            if not ok2:
                errors.append("w2 L%02d %s scale: %s" % (l, name, m2))
    if "w2" in stages:
        print("[2] w2 vs HF: %d layer-proj checked" % n_w2)

    # ---- 3) qkv vs w2 slices ----
    n_qkv = 0
    for l in layers:
        if "qkv" not in stages:
            break
        for name in ("q", "k", "v"):
            K = 1024
            N = 2048 if name == "q" else 1024
            bcat = np.fromfile(str(out / "w2" / ("lay%02d_%s_bcat.bin" % (l, name))),
                               dtype=np.int8).reshape(K, 2 * N)
            scale = np.fromfile(str(out / "w2" / ("lay%02d_%s_scale.bin" % (l, name))),
                                dtype=np.float32).reshape(N)
            hi, lo = bcat[:, :N], bcat[:, N:]
            if name == "q":
                slices = [("q0", hi[:, :1024], lo[:, :1024], scale[:1024]),
                          ("q1", hi[:, 1024:], lo[:, 1024:], scale[1024:])]
            else:
                slices = [(name, hi, lo, scale)]
            for nm, whi, wlo, s in slices:
                s = s.astype(np.float32)
                ro = np.zeros((1024, 4), dtype=np.float32)
                ro[:, 1] = s; ro[:, 2] = 1.0
                ro4 = np.zeros((1024, 4), dtype=np.float32)
                ro4[:, 1] = (s * np.float32(1.0 / 4096.0)).astype(np.float32)
                ro4[:, 2] = 1.0
                exp = {"Whi": whi.tobytes(), "Wlo": wlo.tobytes(),
                       "scale": s.tobytes(), "ro_sA1": ro.tobytes(),
                       "ro_div4096": ro4.tobytes()}
                for sfx, want_b in exp.items():
                    p = out / "qkv" / ("lay%02d_%s_%s.bin" % (l, nm, sfx))
                    got = p.read_bytes()
                    n_qkv += 1
                    ok, msg = eq_bytes(got, want_b)
                    if not ok:
                        errors.append("qkv L%02d %s %s: %s" % (l, nm, sfx, msg))
    if "qkv" in stages:
        print("[3] qkv vs w2 slices: %d files checked" % n_qkv)

    # ---- 4) norm ----
    n_norm = 0
    if "norm" in stages:
        for l in layers:
            for role, suffix in (("inputnorm", "input_layernorm.weight"),
                                 ("postnorm", "post_attention_layernorm.weight")):
                want = E.load_f16_tensor(
                    store, "model.layers.%d.%s" % (l, suffix)).reshape(-1).tobytes()
                got = (out / "norm" / ("lay%02d_%s.bin" % (l, role))).read_bytes()
                n_norm += 1
                ok, msg = eq_bytes(got, want)
                if not ok:
                    errors.append("norm L%02d %s: %s" % (l, role, msg))
        want = E.load_f16_tensor(store, "model.norm.weight").reshape(-1).tobytes()
        got = (out / "norm" / "final_norm.bin").read_bytes()
        n_norm += 1
        ok, msg = eq_bytes(got, want)
        if not ok:
            errors.append("norm final_norm: %s" % msg)
        print("[4] norm vs HF: %d files checked" % n_norm)

    # ---- 5) qktab ----
    if "qktab" in stages:
        p = out / "norm" / "qktab.bin"
        rope_src = man.get("fixed_tables", {}).get("qktab_rope", {}).get(
            "source_used", "")
        if "bundled" in rope_src and (E.DEFAULTS / "qktab_rope_cos.bin").exists():
            cos = np.fromfile(E.DEFAULTS / "qktab_rope_cos.bin", dtype="<f2").reshape(
                E.NPOS, E.HEAD_DIM)
            sin = np.fromfile(E.DEFAULTS / "qktab_rope_sin.bin", dtype="<f2").reshape(
                E.NPOS, E.HEAD_DIM)
        else:
            cos_h, sin_h = E.hf_rope_tables(store, cfg)
            cos, sin = cos_h, sin_h
        pad = np.zeros((E.NPOS, E.HEAD_DIM), dtype="<f2")
        exp = bytearray()
        for l in range(E.NLAY):
            wq = E.load_f16_tensor(
                store, "model.layers.%d.self_attn.q_norm.weight" % l).reshape(1, E.HEAD_DIM).astype("<f2")
            wk = E.load_f16_tensor(
                store, "model.layers.%d.self_attn.k_norm.weight" % l).reshape(1, E.HEAD_DIM).astype("<f2")
            for pos in range(E.NPOS):
                bq = np.concatenate([wq, cos[pos:pos + 1], sin[pos:pos + 1],
                                     pad[pos:pos + 1]], axis=1)
                bk = np.concatenate([wk, cos[pos:pos + 1], sin[pos:pos + 1],
                                     pad[pos:pos + 1]], axis=1)
                exp += np.concatenate([bq, bq], axis=1).tobytes()
                exp += np.concatenate([bk, bk], axis=1).tobytes()
        ok, msg = eq_bytes(p.read_bytes(), bytes(exp))
        if not ok:
            errors.append("qktab: %s" % msg)
        print("[5] qktab (%s): %s" %
              (rope_src or "unknown rope", "OK" if ok else msg))

    # ---- 6) sK/sV ----
    if "skv" in stages:
        for name in ("a3_sK.bin", "a3_sV.bin"):
            p = out / "norm" / name
            if not p.exists():
                warns.append("missing %s" % name)
                continue
            arr = np.fromfile(p, dtype="<f4")
            if arr.size != E.NLAY * E.N_KV or not np.all(np.isfinite(arr)):
                errors.append("%s: bad shape/content (%d values)" %
                              (name, arr.size))
            rec = listed.get("norm/" + name, {})
            src = rec.get("source", "")
            if "bundled fixed" in src and (E.DEFAULTS / name).exists():
                if p.read_bytes() != (E.DEFAULTS / name).read_bytes():
                    errors.append("%s differs from bundled default" % name)
            print("[6] %s: %d values, source=%s" %
                  (name, arr.size, src[:48]))
    if warns:
        for w in warns:
            print("WARN:", w)
    if errors:
        print("FAIL: %d error(s)" % len(errors))
        for e in errors[:20]:
            print("  -", e)
        return 1
    print("PASS: export at %s matches HF model, slices and manifest" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
