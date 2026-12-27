#!/usr/bin/env python3
"""Deprecated thin wrapper: export only A3 qkv slices.

Use the single entry point instead:
    python3 tools/qwen3/export_a3_weights.py --hf-model <dir> --out <dir>
This wrapper is kept for compatibility and forwards to `--only qkv`.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="A3 QKV-only wrapper")
    ap.add_argument("--hf-model", "--model-dir", dest="hf_model",
                    default=os.environ.get("A3_HF_MODEL"),
                    help="HF Qwen3-0.6B directory")
    ap.add_argument("--out", default=os.environ.get("A3_OUT"),
                    help="output directory")
    ap.add_argument("--layers", default="", help="debug layer subset, e.g. 0 or 0-3")
    ap.add_argument("--no-source-sha", action="store_true")
    args = ap.parse_args()
    if not args.hf_model or not args.out:
        ap.error("--hf-model and --out are required")
    cmd = [sys.executable, str(HERE / "export_a3_weights.py"),
           "--hf-model", args.hf_model, "--out", args.out,
           "--only", "qkv"]
    if args.layers:
        cmd += ["--layers", args.layers]
    if args.no_source_sha:
        cmd += ["--no-source-sha"]
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
