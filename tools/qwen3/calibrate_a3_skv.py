#!/usr/bin/env python3
"""Re-derive the fixed A3 2-term K/V scales sK/sV from a real attention dump.

The shipped `norm/a3_sK.bin` / `norm/a3_sV.bin` are fixed calibration tables
(28 layers x 8 KV heads, float32) computed from real activations of Qwen3-0.6B
(real_attn_L24.bin, L=24, 28 layers, post-qknorm/post-rope K/V).  They cannot
be derived from HF weights alone.  This script reproduces them:

    python3 calibrate_a3_skv.py --real-attn /path/real_attn_L24.bin \
        [--out DIR]

If --out is given, writes DIR/a3_sK.bin and DIR/a3_sV.bin (and prints the
sha256 of each).  The format matches the board reference
norm/a3_sK.bin|a3_sV.bin (and tools/qwen3/defaults/):

    magic=0x41543431, L, nlayers (three little-endian int32)
    per layer: qn f16[16*128], K f16[L*8*128], V f16[L*8*128]
    sK[layer,g] = max_{pos,d} |K[pos,g,d]| / 32512  (0 -> 1.0)
    sV[layer,g] = max_{pos,d} |V[pos,g,d]| / 32512  (0 -> 1.0)

Usage in the main exporter: `export_a3_weights.py --calib-real <file>` calls
calibrate_from_real() and writes the same files.
"""
import argparse
import hashlib
import os
import struct
import sys

import numpy as np

MAGIC = 0x41543431
D = 128
G = 8
H = 16
S_MAX = np.float32(32512.0)


def calibrate_from_real(path):
    path = os.fspath(path)
    with open(path, "rb") as f:
        hdr = f.read(12)
        if len(hdr) != 12:
            raise ValueError("%s: short header" % path)
        magic, L, nlay = struct.unpack("<iii", hdr)
        if magic != MAGIC:
            raise ValueError("%s: bad magic 0x%08x (expected 0x%08x)" %
                             (path, magic & 0xFFFFFFFF, MAGIC))
        if L <= 0 or nlay <= 0:
            raise ValueError("%s: bad L=%d nlay=%d" % (path, L, nlay))
        qn_el = H * D
        kv_el = L * G * D
        layer_el = qn_el + 2 * kv_el
        sK = np.zeros((nlay, G), dtype=np.float32)
        sV = np.zeros((nlay, G), dtype=np.float32)
        sK_min = np.full((nlay, G), np.inf, dtype=np.float32)
        sV_min = np.full((nlay, G), np.inf, dtype=np.float32)
        for lay in range(nlay):
            f.seek(12 + lay * layer_el * 2 + qn_el * 2)
            K = np.frombuffer(f.read(kv_el * 2), dtype="<f2").astype(np.float32)
            V = np.frombuffer(f.read(kv_el * 2), dtype="<f2").astype(np.float32)
            if K.size != kv_el or V.size != kv_el:
                raise ValueError("%s: truncated layer %d" % (path, lay))
            K = K.reshape(L, G, D)
            V = V.reshape(L, G, D)
            mk = np.max(np.abs(K), axis=(0, 2)).astype(np.float32)
            mv = np.max(np.abs(V), axis=(0, 2)).astype(np.float32)
            sK[lay] = np.where(mk > 0, (mk / S_MAX).astype(np.float32),
                               np.float32(1.0))
            sV[lay] = np.where(mv > 0, (mv / S_MAX).astype(np.float32),
                               np.float32(1.0))
            sK_min[lay] = sK[lay]
            sV_min[lay] = sV[lay]
    meta = {"real_attn": path, "L": int(L), "layers": int(nlay),
            "formula": "max_abs(K or V over pos,d) / 32512 (zero -> 1.0)"}
    return sK, sV, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Calibrate A3 a3_sK/a3_sV")
    ap.add_argument("--real-attn", required=True,
                    help="real_attn_L24.bin (28 layers, L=24)")
    ap.add_argument("--out", default=None,
                    help="directory to write a3_sK.bin/a3_sV.bin")
    args = ap.parse_args(argv)
    sK, sV, meta = calibrate_from_real(args.real_attn)
    print("calibrated %d layers x %d KV heads from L=%d" %
          (sK.shape[0], sK.shape[1], meta["L"]))
    print("sK[0][:4]=", sK[0][:4], " sV[0][:4]=", sV[0][:4])
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for name, arr in (("a3_sK.bin", sK), ("a3_sV.bin", sV)):
            b = arr.astype("<f4").tobytes()
            p = os.path.join(args.out, name)
            open(p, "wb").write(b)
            print("%s -> %s (%d B) sha256=%s" %
                  (name, p, len(b), hashlib.sha256(b).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
