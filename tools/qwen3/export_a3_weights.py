#!/usr/bin/env python3
"""Export Qwen3-0.6B weights into the S600 A3 / Task-A F16-compatible layout.

Single entry point replacing the old multi-step scripts:

    python3 tools/qwen3/export_a3_weights.py \\
        --hf-model /path/to/Qwen3-0.6B --out /path/to/a3weights

Outputs (relative to --out):
  w2/layXX_{q,k,v,o,gate,up,down}_{bcat,scale}.bin
      W2 2-term Bcat layout, byte-identical to
      s600_tae_mm_f16_export_bcat(K,N,W,b_nk=1,...):
        bcat  int8[K, 2N]   row k = [Whi[k,0..N) | Wlo[k,0..N)]
        scale f32[N]       s[n] = max_k |W[k,n]| / 32512
        w ~= s[n] * (256 * Whi[k,n] + Wlo[k,n])
      The conversion is pure NumPy/PyTorch (same q_i8 round-half-away and
      FMA lo residual as the board C code); no board/runtime library needed.
  qkv/layXX_{q0,q1,k,v}_{Whi,Wlo,scale,ro_sA1,ro_div4096}.bin
      A3 Task-P' slices of q/k/v:
        Whi/Wlo int8[K=1024,N=1024] row-major [K][N]
        scale f32[1024] (sB per output row)
        ro_sA1 f32[1024,4]     ro[:,1]=sB,     ro[:,2]=1
        ro_div4096 f32[1024,4] ro[:,1]=sB/4096, ro[:,2]=1
      q0 = q_proj output rows 0..1023 (heads 0..7), q1 = rows 1024..2047.
  norm/final_norm.bin, norm/layXX_{input,post}norm.bin
      f16[1024] RMSNorm weights.
  norm/qktab.bin
      28 layers x 64 positions x (q_row 2048B + k_row 2048B); each row is
      [w128|cos128|sin128|pad128] f16 repeated twice (q_norm or k_norm).
  norm/a3_sK.bin, norm/a3_sV.bin
      Fixed per-layer per-KV-head 2-term K/V scale calibration (f32[28][8]).
      They depend on real attention activations, not just HF weights, so the
      release ships fixed calibrated defaults under tools/qwen3/defaults/;
      pass --calib-real REAL_ATTN_L24.bin to re-derive them, or --no-skv to
      skip.  See calibrate_a3_skv.py.
  manifest.json (+ w2/manifest.json, qkv/manifest.json)
      Version/source/parameters and per-file size + sha256.

Only HF transformers/torch/numpy (+ safetensors, a transformers dependency)
and files in this directory are used.  No /tmp or board paths are baked in.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULTS = HERE / "defaults"
VERSION = "1.0.0"
FORMAT = "qwen3_0.6b_a3_export_v1"

MODEL_TYPE = "qwen3"
NLAY = 28
HIDDEN = 1024
HEAD_DIM = 128
N_HEADS = 16
N_KV = 8
NPOS = 64

# (name, HF module path, K=in, N=out) -- order matches old a2_export_all.py
PROJS = [
    ("q", "self_attn.q_proj", 1024, 2048),
    ("k", "self_attn.k_proj", 1024, 1024),
    ("v", "self_attn.v_proj", 1024, 1024),
    ("o", "self_attn.o_proj", 2048, 1024),
    ("gate", "mlp.gate_proj", 1024, 3072),
    ("up", "mlp.up_proj", 1024, 3072),
    ("down", "mlp.down_proj", 3072, 1024),
]


# --------------------------------------------------------------------------
# Byte-identical NumPy port of the board W2 export (tae_mm_f16.c)
# --------------------------------------------------------------------------
def q_i8_f32(y):
    """C q_i8 / NEON tae_round_clamp_i32: round half away from zero, clamp."""
    y = np.asarray(y, dtype=np.float32)
    add = np.where(y < 0, np.float32(-0.5), np.float32(0.5)).astype(np.float32)
    r = (y + add).astype(np.float32)
    i = np.trunc(r).astype(np.int32)
    np.clip(i, -128, 127, out=i)
    i = np.where(np.isnan(r), 0, i)
    return i.astype(np.int8)


def export_bcat_np(w_f16, K=None, N=None):
    """Pure NumPy equivalent of s600_tae_mm_f16_export_bcat(K,N,W,b_nk=1).

    w_f16: float16/uint16 array [N, K] (HF linear weight [out, in]).
    Returns (bcat int8[K, 2N], scale float32[N]).
    """
    W = np.asarray(w_f16)
    if W.dtype != np.float16:
        W = W.astype(np.float16)
    if W.ndim != 2:
        raise ValueError("weight must be 2-D [N,K], got %r" % (W.shape,))
    Nw, Kw = W.shape
    if K is not None and (Kw != K or Nw != N):
        raise ValueError("weight shape %r does not match K=%d,N=%d" %
                         (W.shape, K, N))
    K, N = Kw, Nw
    X = W.astype(np.float32)                      # [N,K] host-converted f16
    amax = np.max(np.abs(X), axis=1).astype(np.float32)
    s = np.where(amax > np.float32(0.0),
                 (amax / np.float32(32512.0)).astype(np.float32),
                 np.float32(1.0)).astype(np.float32)
    inv = (np.float32(1.0) / (np.float32(256.0) * s)).astype(np.float32)
    inv256 = (inv * np.float32(256.0)).astype(np.float32)
    # qh = q_i8(x * inv);  lo residual is a single-rounding FMA on the board:
    #   r = fmaf(x, inv256, -(float)qh * 256.0f)
    # For float32 inputs the float64 product + exact add then one cast to
    # float32 reproduces the fused rounding (verified 0 byte diff vs board).
    qh = q_i8_f32((X * inv[:, None]).astype(np.float32))
    t = (qh.astype(np.float32) * np.float32(256.0)).astype(np.float32)
    r = (X.astype(np.float64) * inv256[:, None].astype(np.float64) -
         t.astype(np.float64)).astype(np.float32)
    ql = q_i8_f32(r)
    bcat = np.empty((K, 2 * N), dtype=np.int8)
    bcat[:, :N] = qh.T
    bcat[:, N:] = ql.T
    return bcat, s.astype(np.float32)


# --------------------------------------------------------------------------
# File / manifest helpers
# --------------------------------------------------------------------------
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Writer:
    def __init__(self, out_dir, existing_files=None):
        self.out = Path(out_dir)
        self.files = existing_files or {}   # rel path -> record

    def write(self, rel, data, kind, **extra):
        p = self.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, np.ndarray):
            raw = np.ascontiguousarray(data)
            b = raw.tobytes()
        elif isinstance(data, (bytes, bytearray, memoryview)):
            b = bytes(data)
        else:
            raise TypeError("unsupported data type %r" % (type(data),))
        with open(p, "wb") as f:
            f.write(b)
        rec = {"path": rel, "bytes": len(b), "sha256": sha256_bytes(b),
               "kind": kind}
        rec.update(extra)
        self.files[rel] = rec
        return p, rec


def load_f16_tensor(store, name):
    """Read a safetensors tensor as float16 bytes in C order."""
    import torch
    t = store.get_tensor(name)
    t = t.to(torch.float16).contiguous()
    return t.numpy()


def open_model(hf_model):
    """Return (store, config, source_info). Prefer raw safetensors."""
    hf = Path(hf_model)
    if hf.is_file():
        model_file = hf
        cdir = hf.parent
    else:
        cdir = hf
        model_file = cdir / "model.safetensors"
    cfg_path = cdir / "config.json"
    if not cfg_path.exists():
        raise SystemExit("missing config.json under %s" % cdir)
    cfg = json.load(open(cfg_path))
    if cfg.get("model_type") != MODEL_TYPE:
        raise SystemExit("expected model_type=%r, got %r (this exporter is for "
                         "Qwen3-0.6B)" % (MODEL_TYPE, cfg.get("model_type")))
    # Validate the fixed 0.6B geometry used by the kernel layouts.
    got = dict(layers=cfg.get("num_hidden_layers"),
               hidden=cfg.get("hidden_size"),
               heads=cfg.get("num_attention_heads"),
               kv_heads=cfg.get("num_key_value_heads"),
               head_dim=cfg.get("head_dim") or
               cfg.get("hidden_size", 0) // cfg.get("num_attention_heads", 1))
    exp = dict(layers=NLAY, hidden=HIDDEN, heads=N_HEADS, kv_heads=N_KV,
               head_dim=HEAD_DIM)
    if got != exp:
        raise SystemExit("unsupported Qwen3 geometry %r (expected %r)" %
                         (got, exp))
    store = None
    model_files = [model_file] if model_file.exists() else []
    if not model_files:
        model_files = sorted(cdir.glob("*.safetensors"))
    if model_files:
        try:
            from safetensors import safe_open
        except Exception as e:
            raise SystemExit("safetensors is required to read %s: %s" %
                             (model_files[0], e))
        # Multi-shard support: merge into a tiny dict-like accessor.
        handles = [safe_open(str(p), framework="pt", device="cpu")
                   for p in model_files]
        if len(handles) == 1:
            store = handles[0]
        else:
            class _Multi:
                def __init__(self, hs):
                    self.hs = hs
                def get_tensor(self, name):
                    for h in self.hs:
                        try:
                            return h.get_tensor(name)
                        except Exception:
                            pass
                    raise KeyError(name)
            store = _Multi(handles)
        src_files = [str(p) for p in model_files]
    else:
        # Fallback: load through transformers (slower, 1.5 GB).
        from transformers import AutoModelForCausalLM
        import torch
        m = AutoModelForCausalLM.from_pretrained(str(cdir), dtype=torch.float16)
        class _SD:
            def __init__(self, sd):
                self.sd = sd
            def get_tensor(self, name):
                return self.sd[name]
        store = _SD(m.state_dict())
        src_files = ["<transformers state_dict>"]
    return store, cfg, {"hf_model": str(hf_model),
                        "config": {k: cfg.get(k) for k in
                                   ("model_type", "num_hidden_layers",
                                    "hidden_size", "num_attention_heads",
                                    "num_key_value_heads", "head_dim",
                                    "rope_parameters")},
                        "files": src_files}


# --------------------------------------------------------------------------
# Stage: W2 (all 7 projections)
# --------------------------------------------------------------------------
def stage_w2(store, writer, layers, w2_manifest):
    for l in layers:
        t0 = time.perf_counter()
        recs = {}
        for name, wname, K, N in PROJS:
            W = load_f16_tensor(store, "model.layers.%d.%s.weight" % (l, wname))
            bcat, scale = export_bcat_np(W, K, N)
            rb = "w2/lay%02d_%s_bcat.bin" % (l, name)
            rs = "w2/lay%02d_%s_scale.bin" % (l, name)
            writer.write(rb, bcat, "w2_bcat", layer=l, proj=name, K=K, N=N,
                         formula="w ~= sB*(256*Whi+Wlo), bcat[k]=[Whi|Wlo]")
            writer.write(rs, scale, "w2_scale", layer=l, proj=name, N=N)
            recs[name] = {"K": K, "N": N, "bcat_bytes": int(bcat.nbytes),
                          "scale_bytes": int(scale.nbytes)}
        w2_manifest["layers"].append({"layer": l, "projs": recs})
        w2_manifest["elapsed_s"] = round(
            w2_manifest.get("elapsed_s", 0.0) + time.perf_counter() - t0, 4)
        print("[w2 ] layer %02d %.3fs" % (l, time.perf_counter() - t0),
              flush=True)


# --------------------------------------------------------------------------
# Stage: A3 QKV slices
# --------------------------------------------------------------------------
def stage_qkv(store, writer, layers, qkv_manifest, w2_manifest=None):
    for l in layers:
        t0 = time.perf_counter()
        q_rec = {}
        # q: [1024,4096] -> q0/q1; k/v: [1024,2048]
        for name, wname in (("q", "self_attn.q_proj"),
                            ("k", "self_attn.k_proj"),
                            ("v", "self_attn.v_proj")):
            K = 1024
            N = 2048 if name == "q" else 1024
            W = load_f16_tensor(store, "model.layers.%d.%s.weight" % (l, wname))
            bcat, scale = export_bcat_np(W, K, N)
            hi = bcat[:, :N]
            lo = bcat[:, N:]
            if name == "q":
                slices = [("q0", hi[:, :1024], lo[:, :1024], scale[:1024]),
                          ("q1", hi[:, 1024:], lo[:, 1024:], scale[1024:])]
            else:
                slices = [(name, hi, lo, scale)]
            for nm, whi, wlo, s in slices:
                whi = np.ascontiguousarray(whi)
                wlo = np.ascontiguousarray(wlo)
                s = np.ascontiguousarray(s.astype(np.float32))
                assert whi.shape == (1024, 1024) and wlo.shape == (1024, 1024)
                assert s.shape == (1024,)
                ro = np.zeros((1024, 4), dtype=np.float32)
                ro[:, 1] = s
                ro[:, 2] = 1.0
                ro4 = np.zeros((1024, 4), dtype=np.float32)
                ro4[:, 1] = (s * np.float32(1.0 / 4096.0)).astype(np.float32)
                ro4[:, 2] = 1.0
                base = "qkv/lay%02d_%s_" % (l, nm)
                writer.write(base + "Whi.bin", whi, "qkv_Whi", layer=l,
                             slice=nm, K=1024, N=1024)
                writer.write(base + "Wlo.bin", wlo, "qkv_Wlo", layer=l,
                             slice=nm, K=1024, N=1024)
                writer.write(base + "scale.bin", s, "qkv_scale", layer=l,
                             slice=nm, N=1024)
                writer.write(base + "ro_sA1.bin", ro, "qkv_ro", layer=l,
                             slice=nm, formula="ro[:,1]=sB, ro[:,2]=1")
                writer.write(base + "ro_div4096.bin", ro4, "qkv_ro",
                             layer=l, slice=nm,
                             formula="ro[:,1]=sB/4096, ro[:,2]=1")
                q_rec[nm] = {"Whi": base + "Whi.bin",
                             "Wlo": base + "Wlo.bin",
                             "scale": base + "scale.bin",
                             "ro_sA1": base + "ro_sA1.bin",
                             "ro_div4096": base + "ro_div4096.bin"}
        qkv_manifest["layers"].append({"layer": l, "slices": q_rec})
        qkv_manifest["elapsed_s"] = round(
            qkv_manifest.get("elapsed_s", 0.0) + time.perf_counter() - t0, 4)
        print("[qkv] layer %02d %.3fs" % (l, time.perf_counter() - t0),
              flush=True)


# --------------------------------------------------------------------------
# Stage: norm weights
# --------------------------------------------------------------------------
def stage_norm(store, writer, layers):
    for l in layers:
        for role, suffix in (
                ("inputnorm", "input_layernorm.weight"),
                ("postnorm", "post_attention_layernorm.weight")):
            t = load_f16_tensor(
                store, "model.layers.%d.%s" % (l, suffix)).reshape(-1)
            if t.size != HIDDEN:
                raise SystemExit("unexpected norm shape %r" % (t.shape,))
            writer.write("norm/lay%02d_%s.bin" % (l, role), t,
                         "norm_" + role, layer=l)
    t = load_f16_tensor(store, "model.norm.weight").reshape(-1)
    if t.size != HIDDEN:
        raise SystemExit("unexpected final norm shape %r" % (t.shape,))
    writer.write("norm/final_norm.bin", t, "norm_final")


# --------------------------------------------------------------------------
# Stage: qktab (rope + q_norm/k_norm, fixed 4-row block table)
# --------------------------------------------------------------------------
def hf_rope_tables(store, cfg, npos=NPOS, head_dim=HEAD_DIM):
    """Fallback: compute rope cos/sin from the HF config on CPU.

    Note: board reference qktab was produced with the flagos runtime's
    sin/cos; CPU torch may differ by <=1 f16 ulp.  The release bundles the
    exact 32 KB rope tables under defaults/ and uses them by default.
    """
    import torch
    rp = cfg.get("rope_parameters") or {}
    base = rp.get("rope_theta", cfg.get("rope_theta", 1000000.0))
    inv_freq = 1.0 / (float(base) **
                      (torch.arange(0, head_dim, 2, dtype=torch.float32) /
                       head_dim))
    pos = torch.arange(npos, dtype=torch.long)
    freqs = pos[:, None].float() * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(torch.float16).numpy().astype("<f2")
    sin = emb.sin().to(torch.float16).numpy().astype("<f2")
    return cos, sin


def stage_qktab(store, writer, cfg, layers, rope_from_hf=False):
    cos_path = DEFAULTS / "qktab_rope_cos.bin"
    sin_path = DEFAULTS / "qktab_rope_sin.bin"
    rope_src = "bundled defaults/qktab_rope_*.bin"
    if rope_from_hf or not (cos_path.exists() and sin_path.exists()):
        cos, sin = hf_rope_tables(store, cfg)
        rope_src = "computed from HF config on CPU (<=1 f16 ulp vs board)"
    else:
        cos = np.fromfile(cos_path, dtype="<f2").reshape(NPOS, HEAD_DIM)
        sin = np.fromfile(sin_path, dtype="<f2").reshape(NPOS, HEAD_DIM)
        rope_src = "bundled defaults/qktab_rope_{cos,sin}.bin (bit-exact board rope)"
    pad = np.zeros((NPOS, HEAD_DIM), dtype="<f2")
    out = bytearray()
    n_layers = NLAY
    for l in range(n_layers):
        wq = load_f16_tensor(store, "model.layers.%d.self_attn.q_norm.weight" % l)
        wk = load_f16_tensor(store, "model.layers.%d.self_attn.k_norm.weight" % l)
        wq = wq.reshape(1, HEAD_DIM).astype("<f2")
        wk = wk.reshape(1, HEAD_DIM).astype("<f2")
        for p in range(NPOS):
            bq = np.concatenate([wq, cos[p:p + 1], sin[p:p + 1], pad[p:p + 1]],
                                axis=1)          # [1, 512] f16
            bk = np.concatenate([wk, cos[p:p + 1], sin[p:p + 1], pad[p:p + 1]],
                                axis=1)
            qrow = np.concatenate([bq, bq], axis=1)  # 1024 f16 = 2048 B
            krow = np.concatenate([bk, bk], axis=1)
            out += qrow.tobytes()
            out += krow.tobytes()
    writer.write("norm/qktab.bin", bytes(out), "qktab",
                 rope_source=rope_src, layers=n_layers, npos=NPOS)
    return rope_src


# --------------------------------------------------------------------------
# Stage: fixed sK/sV calibration
# --------------------------------------------------------------------------
def stage_skv(writer, calib_real=None, write_defaults=True):
    """Write a3_sK.bin/a3_sV.bin.

    --calib-real REAL_ATTN_L24.bin recomputes them (see calibrate_a3_skv.py).
    Otherwise the bundled calibrated defaults are copied (they depend on real
    activations and cannot be derived from HF weights alone).
    """
    if calib_real:
        sys.path.insert(0, str(HERE))
        import calibrate_a3_skv as C
        sK, sV, meta = C.calibrate_from_real(calib_real)
        writer.write("norm/a3_sK.bin", sK, "a3_sK",
                     source="calibrated from %s" % calib_real, **meta)
        writer.write("norm/a3_sV.bin", sV, "a3_sV",
                     source="calibrated from %s" % calib_real, **meta)
        return
    if not write_defaults:
        print("[skv] skipped (--no-skv)", flush=True)
        return
    for name, desc in (
            ("a3_sK.bin", "fixed calibrated sK [28][8] f32"),
            ("a3_sV.bin", "fixed calibrated sV [28][8] f32")):
        src = DEFAULTS / name
        if not src.exists():
            print("[skv] WARNING: missing %s; a3_sK/sV not written" % src,
                  file=sys.stderr)
            continue
        data = src.read_bytes()
        writer.write("norm/" + name, data, name[:-4],
                     source="bundled fixed calibration (real-activation "
                            "derived; not derivable from HF weights alone)",
                     defaults_file="defaults/" + name,
                     sha256_defaults=sha256_bytes(data))
        print("[skv] %s <- defaults/%s (%d B)" % (name, name, len(data)),
              flush=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_layers(s):
    if not s:
        return list(range(NLAY))
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    for l in out:
        if l < 0 or l >= NLAY:
            raise SystemExit("layer %d out of range 0..%d" % (l, NLAY - 1))
    return sorted(set(out))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Export Qwen3-0.6B weights to S600 A3 Task-A layout")
    ap.add_argument("--hf-model", required=True,
                    help="HF model directory (or model.safetensors path)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--only", default="all",
                    help="comma list of stages: all,w2,qkv,norm,qktab,skv "
                         "(default: all)")
    ap.add_argument("--layers", default="",
                    help="debug: layers '0,13,27' or '0-27' (default all 28; "
                         "qktab/sK/sV remain full)")
    ap.add_argument("--calib-real", default=None,
                    help="real_attn_L24.bin to calibrate a3_sK/a3_sV "
                         "(default: ship bundled fixed defaults)")
    ap.add_argument("--no-skv", action="store_true",
                    help="do not write a3_sK/a3_sV")
    ap.add_argument("--rope-from-hf", action="store_true",
                    help="compute qktab rope tables from HF config on CPU "
                         "instead of bundled exact rope defaults")
    ap.add_argument("--no-source-sha", action="store_true",
                    help="skip sha256 of the HF safetensors file")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    layers = parse_layers(args.layers)
    stages = ([s.strip() for s in args.only.split(",") if s.strip()] or
              ["all"])
    if "all" in stages:
        stages = ["w2", "qkv", "norm", "qktab", "skv"]
    unknown = set(stages) - {"w2", "qkv", "norm", "qktab", "skv"}
    if unknown:
        raise SystemExit("unknown stage(s): %s" % ",".join(sorted(unknown)))

    t_all = time.perf_counter()
    store, cfg, source = open_model(args.hf_model)
    if not args.no_source_sha:
        # Hash the HF weight file(s) for provenance (may be ~2 s for 1.5 GB).
        shas = []
        for p in source["files"]:
            if os.path.isfile(p):
                shas.append({"file": os.path.basename(p), "sha256": sha256_file(p)})
        if shas:
            source["safetensors_sha256"] = shas

    # Merge an existing manifest if incrementally exporting stages into an
    # existing output directory.
    mpath = out / "manifest.json"
    old_files = {}
    if mpath.exists():
        try:
            old = json.load(open(mpath))
            old_files = {r["path"]: r for r in old.get("files", [])
                         if "path" in r}
        except Exception:
            old_files = {}
    writer = Writer(out, old_files)

    w2_manifest = {"format": "a2_w2_bcat_v1", "version": VERSION,
                   "src": str(out / "w2"), "projs": [
                       {"name": n, "hf_module": w, "K": K, "N": N}
                       for n, w, K, N in PROJS],
                   "bcat_layout": "int8[K, 2N], row k = [Whi[k,0..N) | "
                                  "Wlo[k,0..N)], w ~= sB*(256*Whi+Wlo)",
                   "layers": []}
    qkv_manifest = {"format": "a3_qkv_w2_v1", "version": VERSION,
                    "src": str(out / "w2"), "dst": str(out / "qkv"),
                    "slice_layout": "Whi/Wlo int8[K=1024,N=1024] row-major "
                                    "[K][N]; out[n]=sum_k A[k]*W[k,n]; "
                                    "w=sB*(256*Whi+Wlo)",
                    "q_split": "q0=output rows 0..1023, q1=1024..2047",
                    "layers": []}
    notes = []

    if "w2" in stages:
        print("== stage w2: %d layer(s) ==" % len(layers), flush=True)
        stage_w2(store, writer, layers, w2_manifest)
        w2_manifest["layers"] = sorted(w2_manifest["layers"],
                                       key=lambda x: x["layer"])
        (out / "w2").mkdir(exist_ok=True)
        with open(out / "w2" / "manifest.json", "w") as f:
            json.dump(w2_manifest, f, indent=1)
    if "qkv" in stages:
        print("== stage qkv: %d layer(s) ==" % len(layers), flush=True)
        stage_qkv(store, writer, layers, qkv_manifest)
        qkv_manifest["layers"] = sorted(qkv_manifest["layers"],
                                        key=lambda x: x["layer"])
        (out / "qkv").mkdir(exist_ok=True)
        with open(out / "qkv" / "manifest.json", "w") as f:
            json.dump(qkv_manifest, f, indent=1)
    if "norm" in stages:
        print("== stage norm: %d layer(s) ==" % len(layers), flush=True)
        stage_norm(store, writer, layers)
    rope_src = None
    if "qktab" in stages:
        print("== stage qktab ==", flush=True)
        rope_src = stage_qktab(store, writer, cfg, layers,
                               rope_from_hf=args.rope_from_hf)
        print("[qktab] rope: %s" % rope_src, flush=True)
    if "skv" in stages:
        print("== stage skv ==", flush=True)
        stage_skv(writer, calib_real=args.calib_real,
                  write_defaults=not args.no_skv)

    elapsed = time.perf_counter() - t_all
    files = [writer.files[k] for k in sorted(writer.files)]
    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "generated_by": "tools/qwen3/export_a3_weights.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime()),
        "source": source,
        "layers": layers,
        "stages": stages,
        "geometry": {"layers": NLAY, "hidden": HIDDEN, "heads": N_HEADS,
                     "kv_heads": N_KV, "head_dim": HEAD_DIM, "max_pos": NPOS},
        "files": files,
        "summary": {
            "n_files": len(files),
            "total_bytes": sum(r["bytes"] for r in files),
            "w2_bytes": sum(r["bytes"] for r in files
                            if r["kind"].startswith("w2_")),
            "qkv_bytes": sum(r["bytes"] for r in files
                             if r["kind"].startswith("qkv_")),
            "norm_bytes": sum(r["bytes"] for r in files
                              if r["kind"].startswith("norm_") or
                              r["kind"] in ("qktab", "a3_sK", "a3_sV")),
            "elapsed_s": round(elapsed, 3),
            "peak_rss_mb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                1),
        },
        "fixed_tables": {
            "a3_sK.bin": {
                "defaults_path": "defaults/a3_sK.bin",
                "sha256": sha256_file(DEFAULTS / "a3_sK.bin")
                if (DEFAULTS / "a3_sK.bin").exists() else None,
                "note": "fixed per-layer per-KV-head sK calibration; derived "
                        "from real attention activations, not HF weights "
                        "alone; shipped as a fixed release table",
            },
            "a3_sV.bin": {
                "defaults_path": "defaults/a3_sV.bin",
                "sha256": sha256_file(DEFAULTS / "a3_sV.bin")
                if (DEFAULTS / "a3_sV.bin").exists() else None,
                "note": "fixed per-layer per-KV-head sV calibration; derived "
                        "from real attention activations, not HF weights "
                        "alone; shipped as a fixed release table",
            },
            "qktab_rope": {
                "defaults_path": "defaults/qktab_rope_{cos,sin}.bin",
                "note": "32 KB fixed rope cos/sin table used for bit-exact "
                        "qktab; with --rope-from-hf qktab is derived from HF "
                        "config on CPU (<=1 f16 ulp vs board flagos sin/cos)",
                "source_used": rope_src or "not generated in this run",
            },
        },
        "notes": notes,
    }
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    s = manifest["summary"]
    print("DONE -> %s  files=%d total=%.1f MB elapsed=%.2fs peak_rss=%.1f MB" %
          (out, s["n_files"], s["total_bytes"] / 1e6, s["elapsed_s"],
           s["peak_rss_mb"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
