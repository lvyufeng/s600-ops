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


def build_quant_template(k=1024, fixed=True, bucket=None, write_scale=False):
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_quant as OQ  # noqa: E402
    import own_asm as A  # noqa: E402
    if bucket is None:
        bucket = 2048 if k <= 1024 else 4096
    body = OQ.build_body(k, 1, bucket, fixed=fixed,
                         write_scale=write_scale)
    sk = A.Skeleton("bin")
    return sk.words(sk.assemble(body))


def build_amax_template(k=1024, bucket=None):
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_quant as OQ  # noqa: E402
    import own_asm as A  # noqa: E402
    if bucket is None:
        bucket = 2048 if k <= 1024 else 4096
    body = OQ.build_body(k, 1, bucket, fixed=False, amax_only=True)
    sk = A.Skeleton("bin")
    return sk.words(sk.assemble(body))


def build_scale_template(scale_off_words):
    """own VPU f32 in-place scale: out = in * s, s read from B buffer at
    word (63 + scale_off_words) (word 63 = the own_quant a_scale slot when
    scale_off_words = K/4 - 63).  Processes 1024 f32 (4 vectors per call,
    bin1024 shape).  One segment can only reach the first 1024 f32 of a
    buffer: a larger buffer needs a separate buffer view / GPR per chunk (or
    the scale fused into the next VPU op)."""
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_asm as A  # noqa: E402
    import own_quant as Q  # noqa: E402
    import rmsnorm_gen as R  # noqa: E402
    sk = A.Skeleton("bin")
    e = R.B()
    e.em(Q.I(Q.ISUB, 20, 6, 6), 4)               # v20 = 0
    e.em(Q.IC(Q.IADD, 17, 20, Q.U_M1, 0), 4)     # -1
    Q.shl(e, 17, 10, gap=2)                      # 0xFFFFFC00
    e.em(Q.I(Q.IAND, 30, 1, 17, 0), 4)           # v30 = call_base
    e.em(Q.I(Q.ISUB, 17, 5, 30, 0), 4)           # v17 = B base + 4*lane
    e.em(Q.LD(0, 8, 17, scale_off_words), 8)     # lane63 = scale word
    e.em(Q.SH(16, 8, 0x80, 1), 6)
    e.em(Q.SH(27, 16, 0x80, 1), 8)               # v27 = broadcast scale
    for sl in range(4):
        off = 0x40 * sl
        e.em(Q.LD(0, 8 + sl, 1, off), 8)
        e.em(A.binop("mul", 8 + sl, 8 + sl, 27, slot=0, f16=False), 8)
        e.em(Q.ST(0, 1, 8 + sl, off), 8)
    return sk.words(sk.assemble(e.b))


def build_cast_template(scale_off_words=None, gap_after_prologue=8,
                        input_bytes=4096):
    """own VPU f32 [*scale] -> f16 cast (bin1024 / packed3072).

    Per ACU call: reads 2 KB of input f32 (two 1 KB chunks) using stride-2
    lane addresses (v28 = 2*call_base + 8*lane; v29 = v28 + 1024) for the
    even/odd f32 pairs, converts + packs two f16 per 32-bit word (CVT32,
    shl16, OR), and port-STs 1 KB to C at call_base.

    Board-verified VPU constraints:
      * LD immediate is limited to 255 words; offsets 256/384 (0x100/0x180)
        wrap/read wrong data.  Use v29 = v28 + 1024 instead.
      * Port ST window is 1 KB per call; stores use 0/64/128/192 words.
      * Do NOT interleave LD and port-ST in the same call: with LD j=0,1
        followed by ST then LD j=2,3, the j>=2 loads silently read wrong
        data.  Emit all 8 LDs first, then the 4 convert/store blocks.
      * Calls with call_base >= input_bytes/2 are tail calls; clamp their
        input base to 0 so they never read past the input.  Their C slices
        are garbage; allocate output buffer >= input_bytes bytes (only the
        first input_bytes/2 bytes are valid f16).

    scale_off_words=None: pure cast.  Otherwise out = (float16)(in * scale),
    with scale from B-buffer word offset (own_quant a_scale slot:
    k_slot//4 - 63).
    """
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_asm as A  # noqa: E402
    import own_quant as Q  # noqa: E402
    import rmsnorm_gen as R  # noqa: E402
    sk = A.Skeleton("bin")
    e = R.B()
    e.em(Q.I(Q.ISUB, 20, 6, 6), 4)               # v20 = 0

    def _bint(dst, val):
        """dst = val using only the default U[7]==1 (no U-reg patch)."""
        e.em(Q.I(Q.IADD, dst, 20, 20), 4)
        for ch in bin(val)[2:]:
            e.em(Q.IC(Q.ISHL, dst, dst, Q.U_S1), 4)
            if ch == "1":
                e.em(Q.IC(Q.IADD, dst, dst, Q.U_S1), 4)

    # call_base = v1 & ~0x3FF (broadcast to all lanes)
    e.em(Q.IC(Q.IADD, 17, 20, Q.U_M1, 0), 4)     # -1
    Q.shl(e, 17, 10, gap=2)                      # 0xFFFFFC00
    e.em(Q.I(Q.IAND, 22, 1, 17, 0), 4)           # v22 = call_base
    # valid-call clamp: cb = call_base if call_base < input_bytes/2 else 0
    limit = input_bytes // 2
    _bint(21, limit - 1)
    e.em(Q.I(Q.ISUB, 23, 21, 22, 0), 4)          # t = limit-1 - call_base
    e.em(Q.IC(Q.IASHR, 23, 23, Q.U_S3F, 0), 4)   # mask = t>>31
    e.em(Q.IC(Q.IXOR, 23, 23, Q.U_M1, 0), 4)     # ~mask
    e.em(Q.I(Q.IAND, 24, 22, 23, 0), 4)          # v24 = cb (clamped)
    e.em(Q.I(Q.ISUB, 25, 1, 22, 0), 4)           # v25 = 4*lane
    e.em(Q.I(Q.IADD, 26, 24, 24, 0), 4)          # 2*cb
    e.em(Q.I(Q.IADD, 28, 26, 25, 0), 6)          # 2*cb + 4*lane
    e.em(Q.I(Q.IADD, 28, 28, 25, 0), 6)          # v28 = 2*cb + 8*lane
    _bint(26, 1024)
    e.em(Q.I(Q.IADD, 29, 28, 26, 0), 8)          # v29 = v28 + 1024
    if scale_off_words is not None:
        # v5 = B_base + call_base + 4*lane -> v17 = B_base + 4*lane
        e.em(Q.I(Q.ISUB, 17, 5, 22, 0), 4)
        e.em(Q.LD(0, 8, 17, scale_off_words), 8)
        e.em(Q.SH(16, 8, 0x80, 1), 6)
        e.em(Q.SH(27, 16, 0x80, 1), 8)           # v27 = broadcast scale
    # all loads first (see VPU constraint above)
    e.em(Q.LD(0, 8, 28, 0), 8)
    e.em(Q.LD(0, 9, 28, 1), 8)
    e.em(Q.LD(0, 10, 28, 128), 8)
    e.em(Q.LD(0, 11, 28, 129), 8)
    e.em(Q.LD(0, 12, 29, 0), 8)
    e.em(Q.LD(0, 13, 29, 1), 8)
    e.em(Q.LD(0, 14, 29, 128), 8)
    e.em(Q.LD(0, 15, 29, 129), 8)
    if scale_off_words is not None:
        for r in range(8, 16):
            e.em(A.binop("mul", r, r, 27, slot=0, f16=False), 8)
    for j in range(4):
        src_e = 8 + 2 * j
        src_o = 9 + 2 * j
        R.cvt(e, R.CVT32, 16, src_e, gap=8)
        R.cvt(e, R.CVT32, 17, src_o, gap=8)
        R.em_shl16(e, 17)
        e.em(Q.I(Q.IOR, 16, 16, 17, 0), 4)
        e.em(Q.ST(0, 1, 16, 64 * j), 8)
    return sk.words(sk.assemble(e.b))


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
    elif args.case == "task2":
        # ===== full Task2 (layer non-attention supertask) =================
        # Buffer map (final interface; names printed to bufnames.json):
        #   FD-visible:
        #   0 attn (4096, in) f16[2048] attention output (pre o_proj)
        #   1 x    (2048, in/out) residual stream (state[0:2048])
        #   2 h    (2048, out)  rmsnorm output; FD binds state+2048
        #   3 post_ln_w (2048,in)  4 next_in_ln_w (2048,in)
        #   5 Wo 6 Wg 7 Wu 8 Wd (int8 B[k][n]; in)
        #   9 ro_o(16K) 10 ro_g(48K) 11 ro_u(48K) 12 ro_d(16K) (in, per-chan)
        #   internal: 13 Aq(12K) 14 Of32(4K) 15 O16(4K) 16 X1(2K)
        #             17 G(12K) 18 U(12K) 19 G16(12K) 20 U16(12K) 21 ACT16(8K)
        import json as _json
        if not args.data:
            raise SystemExit("--data DIR required (gen_real_task2.py output)")
        D = args.data
        PH = os.environ.get("PLACEHOLDER_CAST", "") == "1"
        NAMES = ["attn", "x", "h", "post_ln_w", "next_in_ln_w",
                 "Wo", "Wg", "Wu", "Wd", "ro_o", "ro_g", "ro_u", "ro_d",
                 "Aq", "O_f32", "O16", "X1", "G", "U", "G16", "U16", "ACT16"]
        if PH:
            NAMES = NAMES + ["D16_ph"]                 # placeholder-only buf 22
        R = {i: i + 4 for i in range(len(NAMES))}      # buffers -> GPR 4..
        R_RO_B512 = 4 + len(NAMES)                     # VPU ro GPRs
        R_RO_B1024, R_RO_PK2048, R_RO_PK3072 = (R_RO_B512 + 1,
                                                R_RO_B512 + 2,
                                                R_RO_B512 + 3)
        ATT, X, H, POSTW, NEXTW = 0, 1, 2, 3, 4
        WO, WG, WU, WD, RO_O, RO_G, RO_U, RO_D = 5, 6, 7, 8, 9, 10, 11, 12
        AQ, OF32, O16, X1, G, U, G16, U16, ACT16 = 13, 14, 15, 16, 17, 18, 19, 20, 21

        def vpu(shape, tpl, gpr_roles, buf, ro_reg, ro_key, packed=None):
            d = {"dtype": "vpu" if packed is None else "vpu_packed",
                 "shape_key": shape, "template_bytes": tpl,
                 "gpr": gpr_roles, "buf": buf, "ro_key": ro_key}
            if packed is not None:
                d["packed_base"] = "binary.mul"
                d["packed_bucket"] = packed
                d.pop("shape_key", None)
            return d

        def quant(k, bucket, shape, xb, ob, rreg, packed=None):
            # Split dynamic quant into two VPU segments:
            #   1) amax: computes inv/scale, writes inv broadcast to out[0..63]
            #      (word63=inv) and scale to out[K..]; no dense quant.
            #   2) fixed: quantizes with inv read from B word63, then reads
            #      scale from B word K/4 and rewrites the scale slot.
            rk = ("vpu", shape) if packed is None else ("pk", packed)
            amax = vpu(shape, build_amax_template(k, bucket=bucket),
                       {"b0": R[xb], "b1": R[xb], "b2": R[ob],
                        "ro": rreg},
                       {"b0": xb, "b1": xb, "b2": ob}, rreg, rk,
                       packed=packed)
            fixed = vpu(shape, build_quant_template(
                            k, fixed=True, bucket=bucket, write_scale=True),
                        {"b0": R[xb], "b1": R[ob], "b2": R[ob],
                         "ro": rreg},
                        {"b0": xb, "b1": ob, "b2": ob}, rreg, rk,
                        packed=packed)
            return [amax, fixed]

        def tae(shape, ab, wb, cb, rb):
            return {"dtype": "tae", "shape": shape,
                    "gpr": {"A": R[ab], "B": R[wb], "C": R[cb],
                            "ro": R[rb]},
                    "buf": {"A": ab, "B": wb, "C": cb},
                    "ro_buf": rb}

        def cast(f32b, outb, k_slot, packed=None):
            tp = build_cast_template(
                k_slot // 4 - 63,
                input_bytes=12288 if packed is not None else 4096)
            if packed is None:
                return vpu("bin1024", tp,
                           {"b0": R[f32b], "b1": R[AQ], "b2": R[outb],
                            "ro": R_RO_B1024},
                           {"b0": f32b, "b1": AQ, "b2": outb},
                           R_RO_B1024, ("vpu", "bin1024"))
            return vpu(None, tp,
                       {"b0": R[f32b], "b1": R[AQ], "b2": R[outb],
                        "ro": R_RO_PK3072},
                       {"b0": f32b, "b1": AQ, "b2": outb},
                       R_RO_PK3072, ("pk", 3072), packed=3072)

        def addnorm(a, b, out, wbuf):
            own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
            if own_dir not in sys.path:
                sys.path.insert(0, own_dir)
            import own_asm as A  # noqa: E402
            import rmsnorm_gen as RG  # noqa: E402
            import own_add as OA  # noqa: E402
            sk = A.Skeleton("bin")
            add_tpl = sk.words(sk.assemble(OA.gen_body_add()))
            rms_tpl = sk.words(sk.assemble(RG.gen_body_f32_row2(1024)))
            return [
                vpu("bin512", add_tpl,
                    {"b0": R[a], "b1": R[b], "b2": R[out], "ro": R_RO_B512},
                    {"b0": a, "b1": b, "b2": out}, R_RO_B512,
                    ("vpu", "bin512")),
                vpu("bin512", rms_tpl,
                    {"b0": R[out], "b1": R[wbuf], "b2": R[H],
                     "ro": R_RO_B512},
                    {"b0": out, "b1": wbuf, "b2": H}, R_RO_B512,
                    ("vpu", "bin512")),
            ]

        def silu():
            own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
            if own_dir not in sys.path:
                sys.path.insert(0, own_dir)
            import own_kernels as OK  # noqa: E402
            return vpu(None, OK.SILU_TPL,
                       {"b0": R[G16], "b1": R[U16], "b2": R[ACT16],
                        "ro": R_RO_PK2048},
                       {"b0": G16, "b1": U16, "b2": ACT16}, R_RO_PK2048,
                       ("pk", 2048), packed=2048)

        # Logical groups: a quant group expands to two VPU segments (amax +
        # fixed), so T2_ONLY/T2_STOP indices keep their historical meaning
        # (0..15) independent of the split.
        groups = []
        groups.append(quant(2048, 4096, "bin1024", ATT, AQ, R_RO_B1024))
        groups.append([tae((1, 2048, 1024), AQ, WO, OF32, RO_O)])
        if not PH:
            groups.append([cast(OF32, O16, 2048)])
        groups.append(addnorm(X, O16, X1, POSTW))
        groups.append(quant(1024, 2048, "bin512", H, AQ, R_RO_B512))
        groups.append([tae((1, 1024, 3072), AQ, WG, G, RO_G)])
        groups.append([tae((1, 1024, 3072), AQ, WU, U, RO_U)])
        if not PH:
            groups.append([cast(G, G16, 1024, packed=3072)])
            groups.append([cast(U, U16, 1024, packed=3072)])
        groups.append([silu()])
        groups.append(quant(3072, 8192, "packed", ACT16, AQ, R_RO_PK2048,
                            packed=2048))
        groups.append([tae((1, 3072, 1024), AQ, WD, OF32, RO_D)])
        if not PH:
            groups.append([cast(OF32, O16, 3072)])
        d16buf = 22 if PH else O16
        groups.append(addnorm(X1, d16buf, X, NEXTW))
        _stop = os.environ.get("T2_STOP", "")
        _only = os.environ.get("T2_ONLY", "")
        if _only:
            _keep = set(int(x) for x in _only.split(","))
            groups = [g for i, g in enumerate(groups) if i in _keep]
        if _stop:
            groups = groups[:int(_stop)]
        segs = [s for g in groups for s in g]
        ker = se.emit(segs, name="super_task2"
                      + ("_ph" if PH else ""))
        plan = ["nseg %d" % len(segs), "placeholder_cast %d" % (1 if PH else 0)]
        # buffer names + final meta/bufnames.json
        bn = {}
        for idx, size, usage in ker.bufs:
            bn[str(idx)] = {"name": NAMES[idx] if idx < len(NAMES)
                            else "buf%d" % idx,
                            "size": size, "usage": usage}
        with open(os.path.join(out, "bufnames.json"), "w") as f:
            _json.dump({"kernel": "super_task2",
                        "placeholder_cast": bool(PH),
                        "buffers": bn}, f, indent=1)
        with open(os.path.join(out, "meta.txt"), "a") as f:
            for idx, size, usage in ker.bufs:
                f.write("bufname %d %s\n" %
                        (idx, NAMES[idx] if idx < len(NAMES) else "buf%d" % idx))
    elif args.case == "addnorm":
        # standalone test of add (f16, bin512) + rmsnorm (f16 I/O f32 math, bin512)
        # buffers: 0 x, 1 res, 2 w, 3 x1(out of add), 4 h(out of rmsnorm)
        own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
        if own_dir not in sys.path:
            sys.path.insert(0, own_dir)
        import own_asm as A  # noqa: E402
        import rmsnorm_gen as R  # noqa: E402
        import own_add as OA  # noqa: E402

        sk = A.Skeleton("bin")
        add_tpl = sk.words(sk.assemble(OA.gen_body_add()))
        rms_tpl = sk.words(sk.assemble(R.gen_body_f32_row2(1024)))
        R0, R1, R2, R3, R4, RRO, RRO2 = 6, 7, 8, 9, 10, 11, 12
        segs = [
            {"dtype": "vpu", "shape_key": "bin512", "template_bytes": add_tpl,
             "gpr": {"b0": R0, "b1": R1, "b2": R3, "ro": RRO},
             "buf": {"b0": 0, "b1": 1, "b2": 3}, "ro_key": ("vpu", "bin512")},
            {"dtype": "vpu", "shape_key": "bin512", "template_bytes": rms_tpl,
             "gpr": {"b0": R3, "b1": R2, "b2": R4, "ro": RRO2},
             "buf": {"b0": 3, "b1": 2, "b2": 4}, "ro_key": ("vpu", "bin512")},
        ]
        ker = se.emit(segs, name="super_addnorm")
        plan = ["nseg 2"]
    elif args.case in ("cast", "cast3072"):
        # standalone f32*scale -> f16 cast test
        # bins: 0 = input f32, 1 = scale-slot buffer (slot at word k_slot/4),
        #       2 = f16 output (padded buffer)
        if args.case == "cast":
            k_slot, n_in = 1024, 1024
            s_off = (k_slot // 4 - 63) if os.environ.get("CAST_SCALE") else None
            spec = {"dtype": "vpu", "shape_key": "bin1024",
                    "template_bytes": build_cast_template(s_off, input_bytes=4096)}
            bufsz = {"b0": 4096, "b1": 4096, "b2": 4096}
            ro_key = ("vpu", "bin1024")
        else:
            k_slot, n_in = 1024, 3072
            spec = {"dtype": "vpu_packed", "packed_base": "binary.mul",
                    "packed_bucket": 3072,
                    "template_bytes": build_cast_template((k_slot // 4 - 63) if os.environ.get("CAST_SCALE") else None, input_bytes=12288)}
            bufsz = {"b0": 12288, "b1": 12288, "b2": 12288}
            ro_key = ("pk", 3072)
        R0, R1, R2, RRO = 2, 5, 6, 4
        spec.update({"gpr": {"b0": R0, "b1": R1, "b2": R2, "ro": RRO},
                     "buf": {"b0": 0, "b1": 1, "b2": 2},
                     "ro_key": ro_key})
        ker = se.emit([spec], name="super_" + args.case)
        plan = ["nseg 1"]
    elif args.case == "layer_real":
        # Real-weight layer0 single task (per-channel int8 weights + per-row
        # dynamic int8 activations + runtime a_scale multiply in VPU):
        #   3x own_quant per-row (h K=1024, attn K=2048, h2 K=1024)
        #   7x TAE int8 mm with real per-channel rodata (one region each)
        #   12x own VPU f32 in-place scale chunks (Q 2, K 1, V 1, O 1,
        #        G 3, U 3, D 1) reading a_scale from the quant output slot
        # GPR budget: 12 buffers + 7 weights + 7 TAE ro + 2 VPU ro (bin512
        # for the K=1024 quants, bin1024 for K=2048 quant + scale) + special
        # = 29 regs (2, 4..31) exactly.  Buffer reuse: x_h -> A_h2, x_attn -> D.
        import json
        if not args.data:
            raise SystemExit("--data DIR required (gen_real_layer.py output)")
        D = args.data
        BUF = {"x_h": 0, "x_attn": 1, "x_h2": 2, "A_act": 3, "A_h": 4,
               "A_attn": 5, "Q": 6, "K": 7, "V": 8, "O": 9, "G": 10, "U": 11}
        WREG = {"q_proj": 12, "k_proj": 13, "v_proj": 14, "o_proj": 15,
                "gate_proj": 16, "up_proj": 17, "down_proj": 18}
        ROREG = {"q_proj": 5, "k_proj": 6, "v_proj": 7, "o_proj": 8,
                 "gate_proj": 9, "up_proj": 10, "down_proj": 11}
        BREG = {v: 19 + v for v in BUF.values()}
        R_BIN512, R_BIN1024 = 2, 4
        ro = {}
        for p in WREG:
            b = open(os.path.join(D, "ro_%s.bin" % p), "rb").read()
            ro[p] = b
        segs = []

        def quant(k, bucket, shape, xbuf, outbuf):
            return {"dtype": "vpu", "shape_key": shape,
                    "template_bytes": build_quant_template(k, fixed=False,
                                                           bucket=bucket),
                    "gpr": {"b0": BREG[xbuf], "b1": BREG[xbuf],
                            "b2": BREG[outbuf],
                            "ro": R_BIN512 if shape == "bin512" else R_BIN1024},
                    "buf": {"b0": xbuf, "b1": xbuf, "b2": outbuf},
                    "ro_key": ("vpu", shape)}

        def tae(shape, abuf, proj, cbuf):
            return {"dtype": "tae", "shape": shape,
                    "gpr": {"A": BREG[abuf], "B": WREG[proj],
                            "C": BREG[cbuf], "ro": ROREG[proj]},
                    "buf": {"A": abuf, "B": WREG[proj], "C": cbuf},
                    "ro_bytes": ro[proj], "ro_key": ("tae_ro", proj)}

        def scale(dst, srcA, k_slot):
            # in-place scale of the first 1024 f32 of dst buffer; scale s_a
            # read from srcA's a_scale slot (word k_slot/4).
            soff = k_slot // 4 - 63
            return {"dtype": "vpu", "shape_key": "bin1024",
                    "template_bytes": build_scale_template(soff),
                    "gpr": {"b0": BREG[dst], "b1": BREG[srcA],
                            "b2": BREG[dst], "ro": R_BIN1024},
                    "buf": {"b0": dst, "b1": srcA, "b2": dst},
                    "ro_key": ("vpu", "bin1024"), "_is_scale": True}

        # 1. quant h -> A_h ; 2-4. Q,K,V mm ; 5. scale Q,K,V (s_a1)
        segs.append(quant(1024, 2048, "bin512", BUF["x_h"], BUF["A_h"]))
        segs.append(tae((1, 1024, 2048), BUF["A_h"], "q_proj", BUF["Q"]))
        segs.append(tae((1, 1024, 1024), BUF["A_h"], "k_proj", BUF["K"]))
        segs.append(tae((1, 1024, 1024), BUF["A_h"], "v_proj", BUF["V"]))
        segs.append(scale(BUF["Q"], BUF["A_h"], 1024))   # Q[0:1024]
        segs.append(scale(BUF["K"], BUF["A_h"], 1024))
        segs.append(scale(BUF["V"], BUF["A_h"], 1024))
        # 6. quant attn -> A_attn ; 7. O mm ; 8. scale O (s_a2)
        segs.append(quant(2048, 4096, "bin1024", BUF["x_attn"],
                          BUF["A_attn"]))
        segs.append(tae((1, 2048, 1024), BUF["A_attn"], "o_proj", BUF["O"]))
        segs.append(scale(BUF["O"], BUF["A_attn"], 2048))
        # 9. quant h2 -> A_h2 (reuses x_h buf) ; 10-11. gate,up mm ;
        # 12. scale G,U (s_a3)
        segs.append(quant(1024, 2048, "bin512", BUF["x_h2"], BUF["x_h"]))
        segs.append(tae((1, 1024, 3072), BUF["x_h"], "gate_proj", BUF["G"]))
        segs.append(tae((1, 1024, 3072), BUF["x_h"], "up_proj", BUF["U"]))
        segs.append(scale(BUF["G"], BUF["x_h"], 1024))   # G[0:1024]
        segs.append(scale(BUF["U"], BUF["x_h"], 1024))   # U[0:1024]
        # 13. down mm (A_act external) -> D (reuses x_attn buf) ; 14. scale D
        segs.append(tae((1, 3072, 1024), BUF["A_act"], "down_proj",
                        BUF["x_attn"]))
        segs.append(scale(BUF["x_attn"], BUF["A_act"], 3072))
        if os.environ.get("SKIP_SCALE"):
            segs = [s for s in segs if not s.get("_is_scale")]
        ker = se.emit(segs, name="super_layer_real")
        # weight buffers are plain buffers filled from w_<proj>.bin: map the
        # weight GPRs (12..18) to buffer indices; emit() assigned buffer idx
        # from "B" roles; rename plan for the C probe (files use same idx).
        plan = ["nseg %d" % len(segs)]
        # names for the test: buf -> file mapping is by index; write mapping
        names = {v: k for k, v in BUF.items()}
        for p, r in WREG.items():
            names[r] = "W_" + p
        with open(os.path.join(D, "bufnames.json"), "w") as fh:
            json.dump(names, fh, indent=1)
    elif args.case == "layer2_real":
        # Task2-MLP chain with REAL layer0 weights (gen_real_layer2.py data):
        #   quant(h2) K=1024 per-row -> gate/up mm (real per-channel ro)
        #   -> scale G/U FULL 3072 f32 (packed binary.mul bucket 3072)
        #   -> silu f16 (packed bucket 2048, real G16/U16 inputs)
        #   -> quant(act) K=3072 per-row (packed bucket 2048)
        #   -> down mm -> scale D (bin1024)
        # Buffer map (indices chosen to match gen_real_layer2.py):
        #   0 x_h2(f16) 1 A_h2(int8+slot) 2 G(f32 12KB) 3 U(f32 12KB) 4 D(f32)
        #   5 G16(f16) 6 U16(f16) 7 act16(f16) 8 A_act(int8+slot)
        #   9 Wg 10 Wu 11 Wd (weights)
        import json
        if not args.data:
            raise SystemExit("--data DIR required (gen_real_layer2.py output)")
        D = args.data
        BUF = {"x_h2": 0, "A_h2": 1, "G": 2, "U": 3, "D": 4, "G16": 5,
               "U16": 6, "act16": 7, "A_act": 8}
        WREG = {"gate": 9, "up": 10, "down": 11}
        ROREG = {"gate": 12, "up": 13, "down": 14}
        R_BIN512, R_BIN1024 = 15, 16      # VPU rodata GPRs
        R_PK2048, R_PK3072 = 17, 18
        BREG = {v: 19 + v for v in BUF.values()}
        ro = {}
        for nm, fn in (("gate", "gate_proj"), ("up", "up_proj"),
                       ("down", "down_proj")):
            ro[nm] = open(os.path.join(D, "ro_%s.bin" % fn), "rb").read()

        segs = []

        def quant(k, bucket, shape, xbuf, outbuf, ro_reg, packed=None):
            tp = build_quant_template(k, fixed=False, bucket=bucket)
            d = {"dtype": "vpu", "shape_key": shape,
                 "template_bytes": tp,
                 "gpr": {"b0": BREG[xbuf], "b1": BREG[xbuf],
                         "b2": BREG[outbuf], "ro": ro_reg},
                 "buf": {"b0": xbuf, "b1": xbuf, "b2": outbuf}}
            if packed:
                d["dtype"] = "vpu_packed"
                d["packed_base"] = "binary.mul"
                d["packed_bucket"] = packed
                d["ro_key"] = ("pk", packed)
            else:
                d["ro_key"] = ("vpu", shape)
            return d

        def tae(shape, abuf, wreg, cbuf, rreg):
            nm = {9: "gate", 10: "up", 11: "down"}[wreg]
            return {"dtype": "tae", "shape": shape,
                    "gpr": {"A": BREG[abuf], "B": WREG[nm],
                            "C": BREG[cbuf], "ro": ROREG[nm]},
                    "buf": {"A": abuf, "B": WREG[nm], "C": cbuf},
                    "ro_bytes": ro[nm], "ro_key": ("tae_ro", nm)}

        def scale(dst, srcA, k_slot):
            soff = k_slot // 4 - 63
            return {"dtype": "vpu", "shape_key": "bin1024",
                    "template_bytes": build_scale_template(soff),
                    "gpr": {"b0": BREG[dst], "b1": BREG[srcA],
                            "b2": BREG[dst], "ro": R_BIN1024},
                    "buf": {"b0": dst, "b1": srcA, "b2": dst},
                    "ro_key": ("vpu", "bin1024")}

        def pscale(dst, srcA, k_slot):
            # full-buffer scale on packed binary.mul bucket 3072 (12 KB)
            soff = k_slot // 4 - 63
            return {"dtype": "vpu_packed", "packed_base": "binary.mul",
                    "packed_bucket": 3072,
                    "template_bytes": build_scale_template(soff),
                    "gpr": {"b0": BREG[dst], "b1": BREG[srcA],
                            "b2": BREG[dst], "ro": R_PK3072},
                    "buf": {"b0": dst, "b1": srcA, "b2": dst},
                    "ro_key": ("pk", 3072)}

        def silu(g16, u16, out16):
            own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
            if own_dir not in sys.path:
                sys.path.insert(0, own_dir)
            import own_kernels as OK  # noqa: E402
            return {"dtype": "vpu_packed", "packed_base": "binary.mul",
                    "packed_bucket": 2048,
                    "template_bytes": OK.SILU_TPL,
                    "gpr": {"b0": BREG[g16], "b1": BREG[u16],
                            "b2": BREG[out16], "ro": R_PK2048},
                    "buf": {"b0": g16, "b1": u16, "b2": out16},
                    "ro_key": ("pk", 2048)}

        segs.append(quant(1024, 2048, "bin512", BUF["x_h2"], BUF["A_h2"],
                          R_BIN512))
        segs.append(tae((1, 1024, 3072), BUF["A_h2"], 9, BUF["G"], 12))
        segs.append(tae((1, 1024, 3072), BUF["A_h2"], 10, BUF["U"], 13))
        segs.append(pscale(BUF["G"], BUF["A_h2"], 1024))
        segs.append(pscale(BUF["U"], BUF["A_h2"], 1024))
        segs.append(silu(BUF["G16"], BUF["U16"], BUF["act16"]))
        segs.append(quant(3072, 8192, "packed", BUF["act16"], BUF["A_act"],
                          R_PK2048, packed=2048))
        segs.append(tae((1, 3072, 1024), BUF["A_act"], 11, BUF["D"], 14))
        segs.append(scale(BUF["D"], BUF["A_act"], 3072))
        ker = se.emit(segs, name="super_layer2")
        plan = ["nseg %d" % len(segs)]
    else:
        raise SystemExit("unknown case %r" % args.case)
    write_case(out, ker, plan)
    print("case %s -> %s: image=%d blob=%d patches=%d relocs=%d bufs=%s" %
          (args.case, out, len(ker.image), len(ker.blob), len(ker.patches),
           len(ker.relocs), ker.bufs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
