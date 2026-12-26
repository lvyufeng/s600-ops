#!/usr/bin/env python3
"""Build super-task probe directories (kernels/tae/emit/super_emit.py).

Cases:
  base       : single TAE segment (sanity)
  relabel    : single TAE segment with custom GPR numbers
  two        : two TAE segments with independent A/B/C (one task)
  vpuadd     : single own VPU f32 add segment (sanity for the VPU path)
  sandwich   : TAE mm -> own VPU f32 add -> TAE mm in one task

Usage:
  python3 kernels/tae/emit/build_super_model.py --case two --out /tmp/super/two
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from super_emit import SuperEmitter  # noqa: E402


def build_f32_add_template():
    """own VPU f32 binary add body (bin skeleton, out = a + b, 1024 f32)."""
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_asm as A  # noqa: E402
    import rmsnorm_gen as R  # noqa: E402
    sk = A.Skeleton("bin")
    e = R.B()
    for s in range(4):
        off = 0x40 * s
        e.em(R.LD(0, 8, 1, off), 8)
        e.em(R.LD(0, 9, 5, off), 8)
        e.em(A.binop("add", 10, 8, 9, slot=0, f16=False), 8)
        e.em(R.ST(0, 1, 10, off), 8)
    return sk.words(sk.assemble(e.b))


def build_silu_template():
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_kernels as OK  # noqa: E402
    return OK.SILU_TPL


def build_rmsnorm_template(d=1024, cross=True):
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_asm as A  # noqa: E402
    import rmsnorm_gen as R  # noqa: E402
    sk = A.Skeleton("bin")
    return sk.words(sk.assemble(R.gen_body_f32(d, cross)))


def build_quant_template(k=1024, fixed=True):
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_quant as OQ  # noqa: E402
    import own_asm as A  # noqa: E402
    body = OQ.build_body(k, 1, 2048, fixed=fixed)
    sk = A.Skeleton("bin")
    return sk.words(sk.assemble(body))


def write_case(out, ker, plan):
    ker.write(out)
    with open(os.path.join(out, "segs.txt"), "w") as f:
        for line in plan:
            f.write(line + "\n")


def tae_seg(shape, a, b, c, gpr, ro_key=None):
    s = {"dtype": "tae", "shape": shape,
         "gpr": gpr, "buf": {"A": a, "B": b, "C": c}}
    if ro_key is not None:
        s["ro_key"] = ro_key
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="1,1024,1024")
    ap.add_argument("--a-reg", type=int, default=7)
    ap.add_argument("--b-reg", type=int, default=4)
    ap.add_argument("--c-reg", type=int, default=6)
    ap.add_argument("--ro-reg", type=int, default=5)
    ap.add_argument("--data", default="")
    args = ap.parse_args()
    shape = tuple(int(x) for x in args.shape.split(","))
    se = SuperEmitter()
    out = args.out
    os.makedirs(out, exist_ok=True)
    M, K, N = shape

    if args.case == "base":
        segs = [tae_seg(shape, 1, 0, 2, {"A": 2, "B": 4, "ro": 5, "C": 6})]
        ker = se.emit(segs, name="super_base")
        plan = ["nseg 1", "tae %d %d %d 1 0 2" % (M, K, N)]
    elif args.case == "relabel":
        segs = [tae_seg(shape, 1, 0, 2,
                        {"A": args.a_reg, "B": args.b_reg,
                         "ro": args.ro_reg, "C": args.c_reg})]
        ker = se.emit(segs, name="super_relabel")
        plan = ["nseg 1", "tae %d %d %d 1 0 2" % (M, K, N)]
    elif args.case == "two":
        segs = [
            tae_seg(shape, 1, 0, 2, {"A": 2, "B": 4, "ro": 5, "C": 6}),
            tae_seg(shape, 4, 3, 5, {"A": 7, "B": 8, "ro": 5, "C": 9}),
        ]
        ker = se.emit(segs, name="super_two")
        plan = ["nseg 2",
                "tae %d %d %d 1 0 2" % (M, K, N),
                "tae %d %d %d 4 3 5" % (M, K, N)]
    elif args.case == "vpuadd":
        tpl = build_f32_add_template()
        segs = [{"dtype": "vpu", "shape_key": "bin1024",
                 "template_bytes": tpl,
                 "gpr": {"b0": 2, "b1": 4, "b2": 6, "ro": 5},
                 "buf": {"b0": 0, "b1": 1, "b2": 2}}]
        ker = se.emit(segs, name="super_vpuadd")
        plan = ["nseg 1", "vadd 1024 0 1 2"]
    elif args.case == "sandwich":
        # tae: A0=1 B0=0 C0=2 ; vadd: a=2 (C0) b=3 (bias) c=4 (C1)
        # tae: A1=5 B1=6 C1out=7
        tpl = build_f32_add_template()
        segs = [
            tae_seg(shape, 1, 0, 2, {"A": 2, "B": 4, "ro": 5, "C": 6}),
            {"dtype": "vpu", "shape_key": "bin1024", "template_bytes": tpl,
             "gpr": {"b0": 10, "b1": 11, "b2": 12, "ro": 13},
             "buf": {"b0": 2, "b1": 3, "b2": 4}},
            tae_seg(shape, 5, 6, 7,
                    {"A": 14, "B": 15, "ro": 5, "C": 16}),
        ]
        ker = se.emit(segs, name="super_sandwich")
        plan = ["nseg 3",
                "tae %d %d %d 1 0 2" % (M, K, N),
                "vadd %d 2 3 4" % N,
                "tae %d %d %d 5 6 7" % (M, K, N)]
    elif args.case in ("layer", "layer_no_vpu"):
        # Qwen3-0.6B decode layer skeleton in ONE task:
        #   QKV tae mm -> [attn placeholder] -> O tae mm
        #   -> gate/up tae mm -> silu_mul(VPU) -> rmsnorm(VPU)
        #   -> down tae mm
        # Buffers 0..22 as documented in REPORT_SUPER.md; GPR regs:
        #   buffer i -> reg 7+i ; ro(N=1024)=2, ro(N=2048)=4, ro(N=3072)=5,
        #   VPU bin512 ro=6.
        def breg(i):
            return 7 + i

        def tae(sh, a, b, c, ro):
            return {"dtype": "tae", "shape": sh,
                    "gpr": {"A": breg(a), "B": breg(b), "C": breg(c),
                            "ro": ro},
                    "buf": {"A": a, "B": b, "C": c},
                    "ro_key": ("tae_ro", sh[2], 0.0, 1.0, 1.0, 0.0)}

        segs = [
            tae((1, 1024, 2048), 0, 1, 11, 4),   # Q
            tae((1, 1024, 1024), 0, 2, 12, 2),   # K
            tae((1, 1024, 1024), 0, 3, 13, 2),   # V
            tae((1, 2048, 1024), 4, 5, 14, 2),   # O (attn out placeholder)
            tae((1, 1024, 3072), 6, 7, 15, 5),   # gate
            tae((1, 1024, 3072), 6, 8, 16, 5),   # up
            tae((1, 3072, 1024), 9, 10, 17, 2),  # down
        ]
        if args.case == "layer":
            segs += [
                {"dtype": "vpu", "shape_key": "bin512",
                 "template_bytes": build_silu_template(),
                 "gpr": {"b0": breg(18), "b1": breg(19), "b2": breg(20),
                         "ro": 6},
                 "buf": {"b0": 18, "b1": 19, "b2": 20},
                 "ro_key": ("vpu", "bin512")},
                {"dtype": "vpu", "shape_key": "bin512",
                 "template_bytes": build_rmsnorm_template(),
                 "gpr": {"b0": breg(20), "b1": breg(21), "b2": breg(22),
                         "ro": 6},
                 "buf": {"b0": 20, "b1": 21, "b2": 22},
                 "ro_key": ("vpu", "bin512")},
            ]
        ker = se.emit(segs, name="super_" + args.case)
        plan = ["nseg %d" % len(segs),
                "tae 1 1024 2048 0 1 11",
                "tae 1 1024 1024 0 2 12",
                "tae 1 1024 1024 0 3 13",
                "tae 1 2048 1024 4 5 14",
                "tae 1 1024 3072 6 7 15",
                "tae 1 1024 3072 6 8 16",
                "tae 1 3072 1024 9 10 17"]
        if args.case == "layer":
            plan += ["silu 1024 18 19 20", "rms 1024 20 21 22"]
    elif args.case == "layer2":
        # Connected chain: silu_mul -> rmsnorm -> f16->i8 quant -> gate/up mm
        # (plus QKV/O/down TAE mm), all in one task.
        # buf 6 (A_h2) = 2048 B: quant dense int8 (1024) + guard; gates/up read
        # its first 1024 bytes as int8 A.  buf 23 = quant fixed-scale B buffer
        # (word63 = 1/scale).
        def breg(i):
            return 7 + i

        def tae(sh, a, b, c, ro):
            return {"dtype": "tae", "shape": sh,
                    "gpr": {"A": breg(a), "B": breg(b), "C": breg(c),
                            "ro": ro},
                    "buf": {"A": a, "B": b, "C": c},
                    "ro_key": ("tae_ro", sh[2], 0.0, 1.0, 1.0, 0.0)}

        segs = [
            tae((1, 1024, 2048), 0, 1, 11, 4),   # Q
            tae((1, 1024, 1024), 0, 2, 12, 2),   # K
            tae((1, 1024, 1024), 0, 3, 13, 2),   # V
            tae((1, 2048, 1024), 4, 5, 14, 2),   # O
            {"dtype": "vpu", "shape_key": "bin512",
             "template_bytes": build_silu_template(),
             "gpr": {"b0": breg(18), "b1": breg(19), "b2": breg(20),
                     "ro": 6},
             "buf": {"b0": 18, "b1": 19, "b2": 20},
             "ro_key": ("vpu", "bin512")},
            {"dtype": "vpu", "shape_key": "bin512",
             "template_bytes": build_rmsnorm_template(),
             "gpr": {"b0": breg(20), "b1": breg(21), "b2": breg(22),
                     "ro": 6},
             "buf": {"b0": 20, "b1": 21, "b2": 22},
             "ro_key": ("vpu", "bin512")},
            {"dtype": "vpu", "shape_key": "bin512",
             "template_bytes": build_quant_template(1024),
             "gpr": {"b0": breg(22), "b1": breg(23), "b2": breg(6),
                     "ro": 6},
             "buf": {"b0": 22, "b1": 23, "b2": 6},
             "ro_key": ("vpu", "bin512")},
            tae((1, 1024, 3072), 6, 7, 15, 5),   # gate (A from quant)
            tae((1, 1024, 3072), 6, 8, 16, 5),   # up   (A from quant)
            tae((1, 3072, 1024), 9, 10, 17, 2),  # down
        ]
        ker = se.emit(segs, name="super_layer2")
        plan = ["nseg 10",
                "tae 1 1024 2048 0 1 11",
                "tae 1 1024 1024 0 2 12",
                "tae 1 1024 1024 0 3 13",
                "tae 1 2048 1024 4 5 14",
                "silu 1024 18 19 20",
                "rms 1024 20 21 22",
                "quant 1024 22 23 6 0.01",
                "tae 1 1024 3072 6 7 15",
                "tae 1 1024 3072 6 8 16",
                "tae 1 3072 1024 9 10 17"]
    elif args.case == "layer_real":
        # Real-weight layer0: 7 TAE int8 mm (real weights + activations filled
        # by tests/test_tae_real_layer.c from files) + own VPU silu + rmsnorm.
        # rodata is merged per output width N: one region per class
        # (N=1024: k/v/o/down, N=2048: q, N=3072: gate/up), each record
        # (0, s_c, 1, 0) where s_c = s_w[c]*s_a(class) from gen_real_layer.py.
        # GPR budget: 23 buffers + 3 ro + 1 VPU ro + special = 28 <= 29.
        import json
        if not args.data:
            raise SystemExit("--data DIR required (gen_real_layer.py output)")
        ro = {}
        for N in (1024, 2048, 3072):
            b = open(os.path.join(args.data, "ro_%d.bin" % N), "rb").read()
            assert len(b) == N * 4, (N, len(b))
            ro[N] = b

        def breg(i):
            return 7 + i

        def tae(sh, a, b, c, ro_reg):
            return {"dtype": "tae", "shape": sh,
                    "gpr": {"A": breg(a), "B": breg(b), "C": breg(c),
                            "ro": ro_reg},
                    "buf": {"A": a, "B": b, "C": c},
                    "ro_bytes": ro[sh[2]],
                    "ro_key": ("tae_ro_N", sh[2])}

        segs = [
            tae((1, 1024, 2048), 3, 0, 11, 4),    # Q:  A_h(3)  x Wq(0) -> Q(11)
            tae((1, 1024, 1024), 3, 1, 12, 2),    # K
            tae((1, 1024, 1024), 3, 2, 13, 2),    # V
            tae((1, 2048, 1024), 5, 4, 14, 2),    # O:  A_attn(5) x Wo(4) -> O(14)
            tae((1, 1024, 3072), 8, 6, 15, 5),    # gate: A_h2(8) x Wg(6) -> G(15)
            tae((1, 1024, 3072), 8, 7, 16, 5),    # up
            tae((1, 3072, 1024), 10, 9, 17, 2),   # down: A_act(10) x Wd(9) -> D(17)
            {"dtype": "vpu", "shape_key": "bin512",
             "template_bytes": build_silu_template(),
             "gpr": {"b0": breg(18), "b1": breg(19), "b2": breg(20),
                     "ro": 6},
             "buf": {"b0": 18, "b1": 19, "b2": 20},
             "ro_key": ("vpu", "bin512")},
            {"dtype": "vpu", "shape_key": "bin512",
             "template_bytes": build_rmsnorm_template(),
             "gpr": {"b0": breg(20), "b1": breg(21), "b2": breg(22),
                     "ro": 6},
             "buf": {"b0": 20, "b1": 21, "b2": 22},
             "ro_key": ("vpu", "bin512")},
        ]
        ker = se.emit(segs, name="super_layer_real")
        plan = ["nseg 9"]
    else:
        raise SystemExit("unknown case %r" % args.case)
    write_case(out, ker, plan)
    print("case %s -> %s: image=%d blob=%d patches=%d relocs=%d bufs=%s" %
          (args.case, out, len(ker.image), len(ker.blob), len(ker.patches),
           len(ker.relocs), ker.bufs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
