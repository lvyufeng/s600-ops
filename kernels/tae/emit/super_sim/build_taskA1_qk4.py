#!/usr/bin/env python3
"""build_taskA1_qk4.py -- Task-A1 (QK4 attention input) super-task builder.

Variants (same templates; A1 consumes the P' outputs q0/q1[/k] and writes the
QK4-layout quantized query input, the per-head inverse scales and kn):

  --variant a1q4b (default, release model a1q4b)  7 segs / 10 bufs / 17 GPR
      qknorm q0/q1 -> qn0/qn1 (bin512); concat -> qn (bin1024);
      amax -> scales(inv) (packed 2048, original loader); repack_hi/lo ->
      TH/TL (bin1024); copy_qk4 -> qk_a (QK4 layout, bin1024).
      Inputs : q0, q1 (f16[8][128] 2 KB each), qtab (2 KB rope table).
      Outputs: qk_a (4096 B QK4: A[p] = hi head h(p), A[16+p] = lo head h(p),
               h(p) = 2p (p<8) / 2(p-8)+1), scales (4096 B: 16 f32 inv,
               sQ = 1/inv), qn (4 KB f16).
      kn is NOT produced here: the release P' (a3qkv8s_k) emits kn so that the
      host can build qk_b while A1 runs (see examples/qwen3_a3/README.md).

  --variant a1q4  (legacy/fallback)   8 segs / 13 bufs / 20 GPR
      same as a1q4b plus the k path: qknorm k -> kn (2 KB).
      Inputs : q0, q1, k (2 KB each), qtab, ktab (2 KB each).
      Outputs: qk_a, kn, scales, qn (same meaning).

params_qk is NOT written by either variant: the host builds it from scales
(sQ = 1/inv) and sK: f[h] = sQ[h]*sK[h//2]*(1/sqrt(128)) at words 64h..64h+63,
plus the constants 65536.0 (words 1024..1087) and 256.0 (words 1088..1151).

Layouts: see build_taskA_qk4.py / examples/qwen3_a3/README.md.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
OWN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "own"))
for p in (HERE, EMIT, OWN):
    if p not in sys.path:
        sys.path.insert(0, p)
import super_emit as se
import own_asm as A
import rmsnorm_gen as RG
import own_quant as Q
import own_qknorm as QK
import build_repack as RPK
from own_multiadd import (B, I, IC, LD, ST, U_S1, U_M1, U_S80,
                          IADD, ISUB, IAND, IOR, IXOR, IMIN, IMAX, IASHR,
                          f32op, f32un, em_shr16)
from own_multiadd import U_S3F
def _bint(e, dst, val):
    e.em(I(IADD, dst, 20, 20), 4)
    for ch in bin(val)[2:]:
        e.em(IC(Q.ISHL, dst, dst, Q.U_S1), 4)
        if ch == "1":
            e.em(IC(IADD, dst, dst, Q.U_S1), 4)


def _prologue(e):
    e.em(I(ISUB, 20, 6, 6), 4)                    # v20 = 0
    e.em(IC(IADD, 17, 20, U_M1, 0), 4)
    Q.shl(e, 17, 10, gap=2)                       # ~0x3FF
    e.em(I(IAND, 22, 1, 17, 0), 4)                # v22 = cb
    e.em(I(ISUB, 25, 1, 22, 0), 4)                # v25 = 4*lane


def concat_tpl():
    """bin1024: b0=qn0, b1=qn1 -> b2=qn (4 calls).  c<2 from qn0, c>=2 qn1."""
    sk = A.Skeleton("bin")
    e = B()
    _prologue(e)
    _bint(e, 26, 0x800)
    e.em(I(IAND, 23, 22, 26, 0), 4)               # v23 = cb & 0x800
    e.em(I(ISUB, 27, 1, 23, 0), 4)                # v27 = baseA = v1 - t
    # m = -1 iff t != 0 ; baseB = (v5 - cb) + max(cb - 2048, 0)
    e.em(A.mov3(29, 23, 0), 2)
    Q.shl(e, 29, 20, gap=2)                       # sign bit
    e.em(IC(IASHR, 26, 29, U_S3F, 0), 4)          # v26 = m
    e.em(IC(IXOR, 24, 26, U_M1), 4)               # v24 = ~m
    e.em(I(ISUB, 28, 5, 22, 0), 4)                # v28 = v5 - cb
    _bint(e, 17, 2048)
    e.em(I(ISUB, 16, 22, 17, 0), 4)               # cb - 2048
    e.em(I(IMAX, 16, 16, 20, 0), 4)               # max(..., 0)
    e.em(I(IADD, 28, 28, 16, 0), 4)               # v28 = baseB
    e.gap(8)
    for j in range(4):
        e.em(LD(0, 8 + j, 27, 64 * j), 8)
        e.em(LD(0, 12 + j, 28, 64 * j), 8)
    for j in range(4):
        e.em(I(IAND, 8 + j, 8 + j, 24, 0), 4)
        e.em(I(IAND, 12 + j, 12 + j, 26, 0), 4)
        e.em(I(IOR, 8 + j, 8 + j, 12 + j, 0), 4)
    e.gap(16)
    for j in range(4):
        e.em(ST(0, 1, 8 + j, 64 * j), 8)
    return sk.words(sk.assemble(e.b))


def amax_tpl():
    """packed bucket 2048 (8 calls, only 0..3 used; 4..7 write scales[4096:8192] guard): qn -> scales (per-head inv = 32512/amax).

    v9..v12 = inv for heads 4c..4c+3; out1 = [inv0 x32, inv1 x32],
    out2 = [inv2 x32, inv3 x32] at word offsets 0/64 of the call window.
    """
    sk = A.Skeleton("bin")
    e = B()
    _prologue(e)
    # constants
    RG.build_const_pair(e, 8, 0x3C00, [9, 10, 11, 12, 13, 14, 15, 16, 17])
    e.gap(6)
    RG.cvt(e, RG.CVT16, 24, 8, gap=8)             # v24 = 1.0
    e.em(A.mov3(23, 24, 0), 2)
    for _ in range(7):
        f32op(e, 'add', 23, 23, 23, gap=6)        # 128
    f32op(e, 'sub', 23, 23, 24, gap=8)            # 127
    for _ in range(8):
        f32op(e, 'add', 23, 23, 23, gap=6)        # 32512
    f32op(e, 'add', 19, 24, 24, gap=6)            # v19 = 2.0
    # abs mask 0x7fff7fff in v18
    e.em(IC(IADD, 18, 20, U_S80, 0), 4)
    Q.shl(e, 18, 8, gap=2)
    e.em(IC(ISUB, 18, 18, U_S1, 0), 4)
    e.em(A.mov3(8, 18, 0), 2)
    Q.shl(e, 8, 16, gap=2)
    e.em(I(IOR, 18, 18, 8, 0), 6)
    # lane masks: v27 = -1 for lanes 32..63, v26 = ~v27
    e.em(A.mov3(27, 25, 0), 2)
    Q.shl(e, 27, 24, gap=2)
    e.em(IC(IASHR, 27, 27, U_S3F, 0), 4)
    e.em(IC(IXOR, 26, 27, U_M1), 4)
    e.gap(8)
    for j in range(4):
        e.em(LD(0, 8, 1, 64 * j), 10)             # head 4c+j
        e.em(I(IAND, 8, 8, 18, 0), 5)             # abs f16
        RG.cvt(e, RG.CVT16, 16, 8, gap=8)         # f32 even
        em_shr16(e, 8)
        RG.cvt(e, RG.CVT16, 17, 8, gap=8)         # f32 odd
        f32op(e, 'max', 16, 16, 17, gap=6)
        for code in (0x80, 0x40, 0x20, 0x10, 0x08):
            e.em(RG.SH(29, 16, code, 0), 6)
            f32op(e, 'max', 16, 16, 29, gap=6)
        e.em(RG.SH(29, 16, 0x00, 1), 6)
        f32op(e, 'max', 16, 16, 29, gap=8)        # v16 = amax (lane 0)
        # lane-0 -> all-lane broadcast via B-window scratch (B not written
        # back; b1=TH unused by this segment).  Two SH(0x80,half=1) splat
        # lane 63 to every lane.
        e.em(ST(0, 5, 16, 0x200 + 63), 16)
        e.em(LD(0, 29, 5, 0x200), 8)
        e.em(RG.SH(16, 29, 0x80, 1), 6)
        e.em(RG.SH(16, 16, 0x80, 1), 8)
        f32un(e, 'rec', 14, 16, gap=20)
        f32op(e, 'mul', 15, 16, 14, gap=8)        # a*rec
        f32op(e, 'sub', 15, 19, 15, gap=10)       # 2 - a*rec
        f32op(e, 'mul', 14, 14, 15, gap=8)        # rec'
        f32op(e, 'mul', 15, 23, 14, gap=10)       # inv = 32512*rec'
        e.em(IC(ISUB, 13, 16, U_S1, 0), 6)        # bits(amax)-1
        e.em(IC(IASHR, 13, 13, U_S3F, 0), 6)      # -1 iff amax==0
        e.em(IC(IXOR, 12, 13, U_M1), 6)           # valid mask
        e.em(I(IAND, 15, 15, 12, 0), 6)
        e.em(I(IAND, 13, 13, 24, 0), 6)           # zero -> 1.0
        e.em(I(IOR, 9 + j, 15, 13, 0), 8)         # inv_j -> v9+j
    # select [inv0|inv1] and [inv2|inv3]
    e.em(I(IAND, 13, 9, 26, 0), 4)
    e.em(I(IAND, 14, 10, 27, 0), 4)
    e.em(I(IOR, 13, 13, 14, 0), 4)
    e.em(I(IAND, 14, 11, 26, 0), 4)
    e.em(I(IAND, 15, 12, 27, 0), 4)
    e.em(I(IOR, 14, 14, 15, 0), 4)
    e.gap(20)
    e.em(ST(0, 1, 13, 0), 8)
    e.em(ST(0, 1, 14, 64), 8)
    return sk.words(sk.assemble(e.b))




def copy_qk4_tpl():
    """bin1024: b0=TH, b1=TL -> b2=qk_a (QK4 slot order), 4 calls.
    window c: slots 8c..8c+7: head h = 2j + (c&1) (hi if c<2 else lo).
    TH/TL: head h at word 256*(h//4)+32*(h%4); row j word
      off D_j = 256*(j//2)+64*(j%2); +32*(c&1).
    ST_j (j=0..5) at word 32j, final ST at 192: [row j | row j+1]."""
    e = B()
    e.em(I(ISUB, 20, 2, 2), 4)
    e.em(IC(IADD, 23, 20, U_M1), 4)
    e.gap(6)
    Q.shl(e, 23, 10, gap=6)
    e.em(I(IAND, 22, 1, 23), 6)                   # v22 = cb
    e.em(I(ISUB, 21, 1, 22), 6)                   # v21 = 4*lane
    e.em(A.mov3(23, 22, 0), 2)
    Q.shr(e, 23, 10, gap=6)                       # c
    e.em(IC(IAND, 24, 23, U_S1, 0), 6)            # par
    Q.shl(e, 24, 7, gap=6)                        # 128*par bytes
    Q.shr(e, 23, 1, gap=6)                        # islo
    e.em(I(IADD, 25, 21, 24, 0), 6)               # v25 = A_lo
    _bint(e, 28, 128)
    e.em(I(ISUB, 26, 25, 28, 0), 6)               # v26 = A_hi
    e.em(I(ISUB, 27, 5, 22, 0), 6)                # v5 - cb
    e.em(I(IADD, 27, 27, 24, 0), 6)               # v27 = B_lo
    e.em(I(ISUB, 28, 27, 28, 0), 6)               # v28 = B_hi
    # masks: v30 = mhi, v29 = mlo ; islo mask
    e.em(A.mov3(30, 21, 0), 2)
    Q.shl(e, 30, 24, gap=6)
    e.em(IC(IASHR, 30, 30, U_S3F, 0), 6)          # mhi
    e.em(IC(IXOR, 29, 30, U_M1), 6)               # mlo
    e.em(I(ISUB, 15, 20, 23, 0), 6)               # islo mask (0 or -1), v15 temp
    e.em(I(IAND, 24, 29, 15, 0), 6)               # m_lo_TL
    e.em(IC(IXOR, 29, 29, 0), 6) if False else None
    e.em(IC(IXOR, 23, 29, 0), 6) if False else None
    # v29 = mlo ^ m_lo_TL ; keep m_lo_TL in v23
    e.em(A.mov3(23, 24, 0), 2)
    e.em(I(IXOR, 29, 29, 23, 0), 6)               # v29 = m_lo_TH
    e.em(I(IAND, 24, 30, 15, 0), 6)               # m_hi_TL -> v24
    e.em(I(IXOR, 30, 30, 24, 0), 6)               # v30 = m_hi_TH
    # v23 = m_lo_TL, v24 = m_hi_TL, v29 = m_lo_TH, v30 = m_hi_TH
    D = [0, 64, 256, 320, 512, 576, 768, 832]
    e.gap(8)
    for j in range(7):
        dr = 8 + j
        e.em(LD(0, 15, 25, D[j]), 8)
        e.em(LD(0, 16, 26, D[j + 1]), 8)
        e.em(LD(0, 17, 27, D[j]), 8)
        e.em(LD(0, 18, 28, D[j + 1]), 8)
        e.em(I(IAND, 15, 15, 29, 0), 6)
        e.em(I(IAND, 16, 16, 30, 0), 6)
        e.em(I(IAND, 17, 17, 23, 0), 6)
        e.em(I(IAND, 18, 18, 24, 0), 6)
        e.em(I(IOR, 15, 15, 16, 0), 6)
        e.em(I(IOR, 17, 17, 18, 0), 6)
        e.em(I(IOR, dr, 15, 17, 0), 8)
    e.gap(20)
    for j in range(6):
        e.em(ST(0, 1, 8 + j, 32 * j), 8)
    e.em(ST(0, 1, 14, 192), 8)
    sk = A.Skeleton("bin")
    return sk.words(sk.assemble(e.b))


BUFS = [
    ("q0", 2048, 1), ("q1", 2048, 1), ("k", 2048, 1),
    ("qtab", 2048, 1), ("ktab", 2048, 1),
    ("qn0", 2048, 2), ("qn1", 2048, 2), ("kn", 2048, 2),
    ("qn", 4096, 2), ("scales", 4096, 2),
    ("TH", 4096, 2), ("TL", 4096, 2), ("qk_a", 4096, 2),
]


def build(out_root, case="a1q4b"):
    """Build A1 variant ``a1q4b`` (no k path) or ``a1q4`` (with k path).
    Output goes to <out_root>/<case>."""
    if case not in ("a1q4b", "a1q4"):
        raise SystemExit("unknown A1 variant %r (expected a1q4b or a1q4)" % (case,))
    no_k = (case == "a1q4b")
    bufs = [b for b in BUFS if not (no_k and b[0] in ("k", "ktab", "kn"))]
    bi = {n: i for i, (n, _s, _u) in enumerate(bufs)}
    reg = {n: 4 + i for i, (n, _s, _u) in enumerate(bufs)}
    nreg = 4 + len(bufs)
    r_b512, r_b1024 = nreg, nreg + 1
    em = se.SuperEmitter()
    tpl_qk = A.Skeleton("bin").words(
        A.Skeleton("bin").assemble(QK.gen_body_qknorm()))
    tpl_concat = concat_tpl()
    tpl_amax = amax_tpl()
    tpl_hi = RPK.repack_tpl('hi')
    tpl_lo = RPK.repack_tpl('lo')
    tpl_cp = copy_qk4_tpl()
    segs = []
    klist = [("q0", "qtab", "qn0"), ("q1", "qtab", "qn1")]
    if not no_k:
        klist.append(("k", "ktab", "kn"))
    for xb, tb, ob in klist:
        segs.append({"dtype": "vpu", "shape_key": "bin512",
                     "template_bytes": tpl_qk,
                     "gpr": {"b0": reg[xb], "b1": reg[tb], "b2": reg[ob],
                             "ro": r_b512},
                     "buf": {"b0": bi[xb], "b1": bi[tb], "b2": bi[ob]},
                     "ro_key": ("vpu", "bin512")})
    segs.append({"dtype": "vpu", "shape_key": "bin1024",
                 "template_bytes": tpl_concat,
                 "gpr": {"b0": reg["qn0"], "b1": reg["qn1"],
                         "b2": reg["qn"], "ro": r_b1024},
                 "buf": {"b0": bi["qn0"], "b1": bi["qn1"], "b2": bi["qn"]},
                 "ro_key": ("vpu", "bin1024")})
    segs.append({"dtype": "vpu_packed", "packed_base": "binary.mul",
                 "packed_bucket": 2048, "template_bytes": tpl_amax,
                 "gpr": {"b0": reg["qn"], "b1": reg["TH"],
                         "b2": reg["scales"], "ro": r_b512 + 2},
                 "buf": {"b0": bi["qn"], "b1": bi["TH"], "b2": bi["scales"]},
                 "ro_key": ("pk", 2048)})
    for tpl, ob in ((tpl_hi, "TH"), (tpl_lo, "TL")):
        segs.append({"dtype": "vpu", "shape_key": "bin1024",
                     "template_bytes": tpl,
                     "gpr": {"b0": reg["qn"], "b1": reg["scales"],
                             "b2": reg[ob], "ro": r_b1024},
                     "buf": {"b0": bi["qn"], "b1": bi["scales"], "b2": bi[ob]},
                     "ro_key": ("vpu", "bin1024")})
    segs.append({"dtype": "vpu", "shape_key": "bin1024",
                 "template_bytes": tpl_cp,
                 "gpr": {"b0": reg["TH"], "b1": reg["TL"],
                         "b2": reg["qk_a"], "ro": r_b1024},
                 "buf": {"b0": bi["TH"], "b1": bi["TL"], "b2": bi["qk_a"]},
                 "ro_key": ("vpu", "bin1024")})
    d = os.path.join(out_root, case)
    ker = em.emit(segs, name="a3_%s" % case)
    os.makedirs(d, exist_ok=True)
    ker.write(d)
    have = {}
    with open(os.path.join(d, "meta.txt")) as f:
        for line in f:
            t = line.split()
            if len(t) >= 4 and t[0] == "buf":
                have[int(t[1])] = (int(t[2]), int(t[3]))
    with open(os.path.join(d, "bufroles.txt"), "w") as f:
        for i, (nm, sz, us) in enumerate(bufs):
            ms = have.get(i, (sz, us))[0]
            f.write("%d %s %d %d\n" % (i, nm, ms, us))
    maxreg = max(x for s in segs for k2, x in s["gpr"].items())
    print("%-5s segs=%-2d bufs=%-2d gpr_entries=%-2d (maxreg=%d) image=%-7d "
          "blob=%-5d relocs=%d" % (case, len(segs), len(bufs), maxreg + 1,
                                   maxreg, len(ker.image), len(ker.blob),
                                   len(ker.relocs)))
    return d


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build the QK4 attention Task-A1 model")
    ap.add_argument("out", nargs="?", default=None,
                    help="output root (model goes to OUT/<variant>; default models/)")
    ap.add_argument("variant", nargs="?", default=None,
                    help="a1q4b or a1q4 (legacy alias: any other value -> default)")
    ap.add_argument("--variant", dest="variant_opt", choices=("a1q4b", "a1q4"), default=None)
    a = ap.parse_args(argv)
    v = a.variant_opt or a.variant or "a1q4b"
    if v not in ("a1q4b", "a1q4"):
        v = "a1q4b"
    out = a.out or os.path.join(HERE, "models")
    build(out, v)


if __name__ == "__main__":
    main()
