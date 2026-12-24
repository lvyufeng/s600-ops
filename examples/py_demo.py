#!/usr/bin/env python3
"""examples/py_demo.py — run the mul_1x1024 capture through the ctypes binding.

Usage (on the board, from the s600-ops repo root after `make`):
    python3 examples/py_demo.py [blob img spec] [iters]

Defaults: /tmp/cap_before.bin /tmp/cap_img.bin /tmp/cap_spec.txt 500
"""
import struct
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

import s600ops  # noqa: E402


def main():
    argv = sys.argv[1:]
    if len(argv) in (0, 3, 4):
        blob_p, img_p, spec_p = (
            argv[:3]
            if argv
            else ("/tmp/cap_before.bin", "/tmp/cap_img.bin", "/tmp/cap_spec.txt")
        )
        iters = int(argv[3]) if len(argv) == 4 else 500
    else:
        print(__doc__)
        return 2

    blob = Path(blob_p).read_bytes()
    image = Path(img_p).read_bytes()
    spec = Path(spec_p).read_text()
    bufs, patches, meta = s600ops.parse_spec(spec)
    print(
        "capture: blob=%d B image=%d B  spec: nbuf=%d n=%d img_size=%d patches=%d"
        % (len(blob), len(image), meta["nbuf"], meta["n"], meta["img_size"], len(patches))
    )

    kernel = s600ops.Kernel.from_files(blob_p, img_p, spec_p)

    # Build deterministic inputs (same pattern as tests/test_runtime.c).
    in_sizes = [
        int(size) for idx, size, usage in sorted(bufs) if usage == s600ops.S600_USAGE_IN
    ]
    out_size = kernel.output_size()
    inputs = []
    floats = []
    for ord_, size in enumerate(in_sizes):
        n = size // 4
        scale = 0.073 if ord_ == 0 else 0.041
        vals = [(((i * 37 + ord_ * 11) % 101) - 50.0) * scale for i in range(n)]
        floats.append(vals)
        inputs.append(struct.pack("<%df" % n, *vals))
    if out_size == 0:
        print("spec has no OUT buffer")
        return 1

    with s600ops.open() as ctx:
        t0 = time.monotonic()
        out, t_us = ctx.run(kernel, inputs, out_size)
        w1 = (time.monotonic() - t0) * 1e3
        print("run   1st: wall=%.1f ms process=%.1f us  out_size=%d"
              % (w1, t_us, out_size))
        t0 = time.monotonic()
        out_again, t_us2 = ctx.run(kernel, inputs, out_size)
        w2 = (time.monotonic() - t0) * 1e3
        print("run   2nd: wall=%.1f ms process=%.1f us  same_out=%s"
              % (w2, t_us2, out_again == out))

        nout = out_size // 4
        got = struct.unpack("<%df" % nout, out)
        a, b = floats[0], floats[1]
        max_err = 0.0
        for i in range(nout):
            ref = (a[i] if i < len(a) else 0.0) * (b[i] if i < len(b) else 0.0)
            e = abs(got[i] - ref)
            if e > max_err:
                max_err = e
        print(
            "verify vs CPU a*b: max_abs_err=%g  out[0..3]=%s"
            % (max_err, " ".join("%g" % v for v in got[:4]))
        )

        out2, avg_us = ctx.bench(kernel, inputs, out_size, iters=iters)
        print(
            "bench iters=%d avg=%.1f us  bench_out==run_out: %s"
            % (iters, avg_us, out2 == out)
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
