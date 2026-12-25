#!!/usr/bin/env python3
"""Build super-task probe directories (kernels/tae/emit/super_emit.py).

Usage:
  python3 kernels/tae/emit/build_super_model.py --case base --out /tmp/super/base
  python3 kernels/tae/emit/build_super_model.py --case relabel --a-reg 7 --out DIR
  python3 kernels/tae/emit/build_super_model.py --case two --out DIR
  python3 kernels/tae/emit/build_super_model.py --case two_diff --out DIR
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from super_emit import SuperEmitter  # noqa: E402

STOCK = {"A": 2, "B": 4, "ro": 5, "C": 6}


def write_case(out, ker, segs):
    ker.write(out)
    with open(os.path.join(out, "segs.txt"), "w") as f:
        f.write("nseg %d\n" % len(segs))
        for M, K, N, a, b, c in segs:
            f.write("seg %d %d %d %d %d %d\n" % (M, K, N, a, b, c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="1,1024,1024")
    ap.add_argument("--a-reg", type=int, default=7)
    ap.add_argument("--b-reg", type=int, default=8)
    ap.add_argument("--c-reg", type=int, default=9)
    ap.add_argument("--ro-reg", type=int, default=5)
    args = ap.parse_args()
    shape = tuple(int(x) for x in args.shape.split(","))
    se = SuperEmitter()
    out = args.out
    os.makedirs(out, exist_ok=True)

    if args.case == "base":
        segs = [{"shape": shape, "a": 1, "b": 0, "c": 2, "cluster": 0}]
        ker = se.emit(segs, name="super_base")
        write_case(out, ker, [(shape[0], shape[1], shape[2], 1, 0, 2)])
    elif args.case == "relabel":
        cr = [{"A": args.a_reg, "B": args.b_reg, "ro": args.ro_reg,
               "C": args.c_reg}]
        segs = [{"shape": shape, "a": 1, "b": 0, "c": 2, "cluster": 0}]
        ker = se.emit(segs, name="super_relabel", cluster_regs=cr)
        write_case(out, ker, [(shape[0], shape[1], shape[2], 1, 0, 2)])
    elif args.case == "two":
        # two independent matmuls: cluster0 uses bufs (A=1,B=0,C=2),
        # cluster1 uses (A=4,B=3,C=5)
        cr = [dict(STOCK),
              {"A": args.a_reg, "B": args.b_reg, "ro": 5, "C": args.c_reg}]
        segs = [
            {"shape": shape, "a": 1, "b": 0, "c": 2, "cluster": 0},
            {"shape": shape, "a": 4, "b": 3, "c": 5, "cluster": 1},
        ]
        ker = se.emit(segs, name="super_two", cluster_regs=cr)
        write_case(out, ker, [(shape[0], shape[1], shape[2], 1, 0, 2),
                              (shape[0], shape[1], shape[2], 4, 3, 5)])
    else:
        raise SystemExit("unknown case %r" % args.case)
    print("case %s -> %s: image=%d blob=%d patches=%d bufs=%s" %
          (args.case, out, len(ker.image), len(ker.blob), len(ker.patches),
           ker.bufs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
