#!/usr/bin/env python3
"""Regenerate examples/qwen3_a3/MANIFEST.json (sha256 of every shipped file,
model summary, source commit, rebuild command, weight layout notes).

  python3 examples/qwen3_a3/tools/make_manifest.py [--check]

--check: fail (exit 1) if MANIFEST.json is missing entries or sha256 differs.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(PKG, "..", ".."))
MODELS_DIR = os.path.join(PKG, "models")

MODEL_INFO = {
    "a3qkv8s_k": {
        "role": "Task-P' (A3 QKV projection + k qknorm)",
        "builder": "build_qwen3_a3.py --models p  (build_a3qkv8s.py --k)",
        "segments": 17, "buffers": 19, "gpr": 25,
        "image_bytes": 225280, "blob_bytes": 4328,
        "outputs": ["q0", "q1", "k", "v", "kn"],
        "inputs": ["Aq3 (int8 hi/lo/a2 rows + f32 s x256 at 3K)",
                   "Wq0/Wq1/Wk/Wv (bcat int8 [1024,2048])",
                   "ro_q0/ro_q1/ro_k/ro_v (f32 [2048][4], ro[1]=sB/4096)",
                   "ktab (f16 rope table 2048 B)"],
        "board_ms": 0.3525,
        "notes": "static-ro; alias 6 5 16384 (ALIAS = C + 16384); outs.txt 13..18",
    },
    "a1q4b": {
        "role": "Task-A1 (qknorm q0/q1 -> concat -> amax/scales -> repack -> QK4 qk_a)",
        "builder": "build_qwen3_a3.py --models a1  (build_taskA1_qk4.py a1q4b)",
        "segments": 7, "buffers": 10, "gpr": 17,
        "image_bytes": 159744, "blob_bytes": 3080,
        "inputs": ["q0", "q1 (f16[8][128] 2 KB each)", "qtab (2 KB)"],
        "outputs": ["qk_a (4096 B QK4 layout)", "scales (4096 B: 16 f32 inv)",
                    "qn (4096 B f16)"],
        "board_ms": 0.2996,
        "notes": "no k path (kn comes from P'); params_qk is host-built from scales+sK",
    },
    "a2qk4a": {
        "role": "Task-A2 (QK4 attention: softmax_i8 + 3-term PV, single attn out)",
        "builder": "build_qwen3_a3.py --models a2  (build_taskA_qk4.py --variant a2qk4a)",
        "segments": 8, "buffers": 15, "gpr": 17,
        "image_bytes": 122880, "blob_bytes": 3704,
        "inputs": ["qk_a (4096 B)", "qk_b (163840 B, 20-slot QK4)",
                   "pv_b (196608 B, 24-slot)", "params_qk (16 KB)",
                   "sm_param (16 KB)", "sv (16 KB)"],
        "outputs": ["attn (4096 B = [heads0..7 f16][heads8..15 f16] = T1 ATT layout)"],
        "board_ms": 0.27,
        "notes": "alias 14 6 12288 16384 (c_pv_hi) + alias 11 8 2048 4096 (attn_hi = attn+2048); "
                 "hi-segment guard stores touch attn+4096..6143 -> bind attn to an ATT slot >= 6 KB (8 KB slot)",
    },
    "a3_t1": {
        "role": "Post-1 (o-proj + residual + rmsnorm * postnorm)",
        "builder": "build_qwen3_a3.py --models t1  (mk_a3_full.py --models t1)",
        "image_bytes": 180224, "blob_bytes": 3392,
        "notes": "alias 12 3 16384 (ALIAS = CW + 16384); TAE (16,2048,2048)",
    },
    "a3_t2": {
        "role": "Post-2 (gate/up + SiLU, 3 x 1024 out chunks)",
        "builder": "build_qwen3_a3.py --models t2  (mk_a3_full.py --models t2)",
        "image_bytes": 294912, "blob_bytes": 5264,
        "notes": "alias 14 13 16384 (ALIAS = CW + 16384); TAE (16,1024,2048) x6",
    },
    "a3_t3": {
        "role": "Post-3 (down 3 chunks + residual + rmsnorm * next inputnorm/final_norm)",
        "builder": "build_qwen3_a3.py --models t3  (mk_a3_full.py --models t3)",
        "image_bytes": 315392, "blob_bytes": 4800,
        "notes": "alias 7 6 16384 (ALIAS = CW + 16384); TAE (16,1024,2048) x3",
    },
}

FIXTURE_INFO = {
    "qktab.bin": {
        "role": "compact rope/qknorm tables for P' (pos 0..63), all 28 layers",
        "layout": "28 x 64 x [qtab 2048 B (f16 1024, 2 blocks) | ktab 2048 B]",
        "bytes": 7340032, "source": "exported by tools/qwen3/export_a3_weights.py",
    },
    "a3_sK.bin": {
        "role": "calibrated per-layer K scale (8 KV heads, f32)",
        "layout": "f32[28][8]", "bytes": 896, "source": "real-activation calibration (tools/qwen3/calibrate_a3_skv.py); fixed defaults in tools/qwen3/defaults/",
    },
    "a3_sV.bin": {
        "role": "calibrated per-layer V scale (8 KV heads, f32)",
        "layout": "f32[28][8]", "bytes": 896, "source": "real-activation calibration (tools/qwen3/calibrate_a3_skv.py); fixed defaults in tools/qwen3/defaults/",
    },
}

LEGACY = {
    "a3qkv8s": "legacy P' without k qknorm (build with --legacy; pair with a1q4)",
    "a1q4": "legacy A1 with k qknorm path (pair with a3qkv8s)",
    "a2qk4": "legacy A2 with attn_lo/attn_hi outputs and host ATT copy",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", REPO] + list(args),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def build_manifest():
    models = {}
    for name in sorted(MODEL_INFO):
        d = os.path.join(MODELS_DIR, name)
        info = dict(MODEL_INFO[name])
        files = {}
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if os.path.isfile(p):
                files[f] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
        info["files"] = files
        info["dir"] = "models/" + name
        models[name] = info
    fixtures = {}
    for name in sorted(FIXTURE_INFO):
        p = os.path.join(MODELS_DIR, name)
        info = dict(FIXTURE_INFO[name])
        info["dir"] = "models/" + name
        if os.path.exists(p):
            info["bytes"] = os.path.getsize(p)
            info["sha256"] = sha256(p)
        fixtures[name] = info
    return {
        "package": "qwen3_a3",
        "description": "Qwen3-0.6B single-layer decode (A3 full-device) super-task models "
                       "for the S600 BPU: P' (A3 QKV) -> A1 -> A2 (QK4 attention) -> T1/T2/T3 (post)",
        "source_commit": git("rev-parse", "HEAD"),
        "source_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "build_command": "python3 kernels/tae/emit/super_sim/build_qwen3_a3.py --out <dir> --models all "
                         "# re-run with --verify to compare against models/ byte-for-byte",
        "descriptors": {
            "qk4_desc.json": "QK 4-term compact TAE descriptor (generated by super_sim/qk4_extract.py from "
                             "kernels/tae/ir_bmm/bmm64_m1_k128_n64.ir)",
            "bmm_seg_desc.json": "compact PV_c / QK TAE descriptors (generated by super_sim/bmm_seg_extract.py "
                                 "from src/tae/tae_bmm_i8_data.c)",
        },
        "models": models,
        "fixtures": fixtures,
        "legacy_variants": LEGACY,
        "weight_layout": {
            "note": "The model files do not contain weights; FD loads them at init from a weights root "
                    "(FLAGOS_S600_A3_WEIGHTS) exported from the HuggingFace Qwen3-0.6B f16 checkpoint.",
            "models_dir_env": {
                "FLAGOS_S600_A3_MODELS": "<this models/ directory> (or per-task _P_DIR/_A1_DIR/_A2_DIR/_T1_DIR/_T2_DIR/_T3_DIR)",
                "FLAGOS_S600_A3_QKTAB": "default $FLAGOS_S600_A3_MODELS/qktab.bin",
                "FLAGOS_S600_A3_SK": "default $FLAGOS_S600_A3_NORM_WEIGHTS/a3_sK.bin (copy from models/ or set env)",
                "FLAGOS_S600_A3_SV": "default $FLAGOS_S600_A3_NORM_WEIGHTS/a3_sV.bin",
            },
            "weights_root_subdirs": {
                "qkv/": "layXX_{q0,q1,k,v}_{Whi,Wlo,scale}.bin : Whi/Wlo int8[1024][1024] (2-term, w = sB*(256*Whi+Wlo)), scale f32[1024]",
                "w2/": "layXX_{o,gate,up,down}_{bcat,scale}.bin : bcat int8[K,2N] rows [k] = [Whi(n) | Wlo(n)], scale f32[N] (o: K=2048,N=1024; gate/up: K=1024,N=3072; down: K=3072,N=1024)",
                "norm/": "layXX_postnorm.bin, layXX_inputnorm.bin, final_norm.bin (f16[1024] 2 KB each) + a3_sK.bin/a3_sV.bin",
            },
            "runtime_env": {
                "FLAGOS_S600_A3": "1 (enable the full-device A3 path)",
                "FLAGOS_S600_A3_ASYNC": "1 (default; 0 = synchronous fallback)",
                "FLAGOS_S600_A3_LOAD": "real (default) | fixture",
                "FLAGOS_S600_A3_NLAYERS": "28 (or fewer for smoke tests)",
                "FLAGOS_S600_A3_NORM_WEIGHTS": "optional override for the norm/ directory",
            },
        },
        "limitations": [
            "decode only, batch 1, single BPU core; no prefill / no batch > 1",
            "attention length L <= 64 tokens (qk_b is a 20-slot 64-column QK4 layout, pv_b a 24-slot 64-row PV layout); "
            "L > 64 needs a chunked online-softmax A2 variant",
            "Qwen3-0.6B geometry only: 28 layers, hidden 1024, 16 Q heads / 8 KV heads, head_dim 128, rope positions 0..63",
            "FP16 KV cache is kept outside the A3 pipeline (FD host writer quantizes K/V per layer); "
            "the shipped qktab.bin / a3_sK.bin / a3_sV.bin are calibrated for Qwen3-0.6B on the reference prompt",
            "the 2-term int8 A3/PV pipeline is a numerics trade-off: layer attention relL2 ~1.2e-3, "
            "28-layer drift X2 max ~5.2e-3 (see docs/dev/a3/)",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    man = build_manifest()
    path = os.path.join(PKG, "MANIFEST.json")
    if a.check:
        if not os.path.exists(path):
            print("MANIFEST.json missing")
            return 1
        old = json.load(open(path))
        if old != man:
            print("MANIFEST.json out of date")
            return 1
        print("MANIFEST.json up to date (%d models, %d fixtures)" % (
            len(man["models"]), len(man["fixtures"])))
        return 0
    with open(path, "w") as f:
        json.dump(man, f, indent=1, sort_keys=False)
        f.write("\n")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
