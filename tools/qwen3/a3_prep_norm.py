#!/usr/bin/env python3
"""Deprecated thin wrapper: export norm/qktab/sK/sV.

The old script hardcoded board paths (the board model path and
the board token fixture) and generated per-token h_norm/x
fixtures for smoke tests.  The release exporter takes all paths as arguments
and no longer ships fixture dumps.

Use:
    python3 tools/qwen3/export_a3_weights.py --hf-model <dir> --out <dir>
This wrapper forwards to `--only norm,qktab,skv`.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="norm/qktab/sK/sV wrapper")
    ap.add_argument("--hf-model", default=os.environ.get("A3_HF_MODEL"),
                    help="HF Qwen3-0.6B directory")
    ap.add_argument("--out", default=os.environ.get("A3_OUT"),
                    help="output directory")
    ap.add_argument("--layers", default="", help="debug layer subset, e.g. 0 or 0-3")
    ap.add_argument("--calib-real", default=None,
                    help="optional real_attn_L24.bin to recalibrate sK/sV")
    ap.add_argument("--no-source-sha", action="store_true")
    args = ap.parse_args()
    if not args.hf_model or not args.out:
        ap.error("--hf-model and --out are required")
    cmd = [sys.executable, str(HERE / "export_a3_weights.py"),
           "--hf-model", args.hf_model, "--out", args.out,
           "--only", "norm,qktab,skv"]
    if args.layers:
        cmd += ["--layers", args.layers]
    if args.calib_real:
        cmd += ["--calib-real", args.calib_real]
    if args.no_source_sha:
        cmd += ["--no-source-sha"]
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
