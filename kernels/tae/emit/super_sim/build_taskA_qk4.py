#!/usr/bin/env python3
"""build_taskA_qk4.py -- Task-A2 (QK4 attention) super-task builder.

Two layouts are produced from the same 8 segments (the templates differ only
in where the combined PV output is written):

  --variant a2qk4a (default, release model a2qk4a)
      out[8]  attn    4096 B : [heads 0..7 f16 2048 B][heads 8..15 f16 2048 B]
                               = the T1 ATT layout, written in place through
                               the attn_hi alias (= attn + 2048)
      alias.txt:  alias 14 6 12288 16384   (c_pv_hi = c_pv + 12288)
                  alias 11 8 2048 4096     (attn_hi = attn + 2048)
      The combine_pv(8) call's guard stores (calls k=2,3) land at
      attn+4096..6143: the shared ATT slot must be >= 6 KB (8 KB slot used).
  --variant a2qk4  (legacy fallback)
      out[8] attn_lo 16 KB (heads 0..7 f16 in the first 2048 B)
      out[11] attn_hi 16 KB (heads 8..15 f16 in the first 2048 B)
      alias.txt:  alias 14 6 12288 16384

QK is a 4-term compact TAE (bmm64_m1_k128_n64, 64 batch slots:
QhKh, QhKl, QlKh, QlKl); PV is the 3-term compact TAE (pv_c).
All VPU segments use the captured packed ``binary.mul`` bucket 4096
(bs=16 KB, 16 calls of 1 KB) 3-buffer layout: arg2 = A-in (b0),
arg4 = B-in (b1), arg5 = A-out (b2).  Address model (verified on the board):
  * A stream: L1 base 0; per call the 1 KB window [cb, cb+1024) with
    cb = 1024*k is loaded from the A-in buffer and written back to the A-out
    buffer; v1 = cb + 4*lane.
  * B stream: L1 base 0x4000; v5 = 0x4000 + cb + 4*lane, so a B-buffer offset
    X is addressed as ``v5 - cb + X``.
  * Computed LD/ST address registers hold absolute L1 offsets.  Only stores
    inside the current call's 1 KB window reach the A-out buffer!  Therefore
    every segment writes its outputs with v1-relative word offsets (or a
    computed register that is v1 + small delta) and uses a predicate to make
    non-matching calls store outside the window (offset +8192 -> lost/guard).

Layouts (buffers, see bufroles.txt in the output dir):
  c_qk      f32 [64][64]  = 16384 B  QK4 blocks: b0=t0(QhKh), b1=t1(QhKl),
            b2=t3(QlKl), b3=t2(QlKh); p(h)=(h>>1)+((h&1)<<3), slot=16*b+p
  qk_a      int8 [32][128] = 4096 B  Qhi[0..15], Qlo[0..15]; p->h: even p<8->2p,
            p>=8->2(p-8)+1
  qk_b      int8 [20][128][64] = 163840 B  0..7 Khi0..7, 8 Khi0, 9 Khi7,
            10..17 Klo0..7, 18 Klo0, 19 Klo1
  scores    f32 [16][256] = 16384 B  (cols 0..63 valid, 64..255 = 0)
  probs_i8  per head 1024 B: [hi 256B][s_row 256B][lo 256B][pad]
  a_pv      int8 [48][64] = 3072 B   slot p = c_map[h][t] (PV compact perm)
  c_pv      f32 [48][128] = 24576 B  split in two 12 KB halves (c_pv_lo/hi)
  attn      f16 [16][128] = 4096 B   (a2qk4a; a2qk4: attn_lo/attn_hi 16 KB x2)

Descriptors (vendored, generated from the IR by qk4_extract.py /
bmm_seg_extract.py): qk4_desc.json (qk_c4) and bmm_seg_desc.json (pv_c).
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
OWN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "own"))
for p in (HERE, EMIT, OWN):
    if p not in sys.path:
        sys.path.insert(0, p)
import struct  # noqa: E402
import json  # noqa: E402
import super_emit as se  # noqa: E402
import bmm_seg_extract as BX  # noqa: E402
import own_asm as A  # noqa: E402
import rmsnorm_gen as RG  # noqa: E402
import own_quant as Q  # noqa: E402
import own_softmax as SM  # noqa: E402

CMAP = {0: [2, 3, 0], 1: [4, 5, 1], 2: [8, 9, 6], 3: [10, 11, 7],
        4: [14, 15, 12], 5: [16, 17, 13], 6: [20, 21, 18], 7: [22, 23, 19],
        8: [26, 27, 24], 9: [28, 29, 25], 10: [32, 33, 30], 11: [34, 35, 31],
        12: [38, 39, 36], 13: [40, 41, 37], 14: [44, 45, 42], 15: [46, 47, 43]}
INV = {}
for _h in range(16):
    for _t in range(3):
        INV[CMAP[_h][_t]] = (_h, _t)



class GapB(RG.B):
    """B emitter with a 4-NOP gap after every real instruction (used by the
    pack gather path, where the address/result dependency chain needs more
    than one slot to settle on hardware)."""
    def em(self, instr, gap=4):
        self.b.append(instr)
        self.gap(4)

class TightB(RG.B):
    """B emitter with a single NOP slot per real instruction (like the
    production own_softmax EM helper).  The default RG.B.em(gap=N) inserts N
    NOPs after every op, which inflated the long pack/combine_pv templates
    to 4–5k instructions; a single slot is enough for the in-order pipeline
    (verified by own_softmax, 1.4k instrs working) and keeps the template
    within the fetch/loop limits."""
    def em(self, instr, gap=1):
        self.b.append(instr)
        self.gap(1)

# --------------------------------------------------------------------------
# small instruction helpers (Q.I: reg-reg, Q.IC: reg-imm, in-place shifts)
# --------------------------------------------------------------------------
def BINT(e, d, val, gap=4):
    """d = val (non-negative int) from zero register v20 (v20 must be 0)."""
    e.em(Q.I(Q.IADD, d, 20, 20, 0), 4)
    for ch in bin(val)[2:]:
        e.em(Q.IC(Q.ISHL, d, d, Q.U_S1, 0), 4)
        if ch == "1":
            e.em(Q.IC(Q.IADD, d, d, Q.U_S1, 0), 4)


def SHL(e, a, n, gap=4):
    Q.shl(e, a, n, gap=gap)


def SHR(e, a, n, gap=4):
    Q.shr(e, a, n, gap=gap)


def ADD(e, d, a, b, gap=4):
    e.em(Q.I(Q.IADD, d, a, b, 0), gap)


def SUB(e, d, a, b, gap=4):
    e.em(Q.I(Q.ISUB, d, a, b, 0), gap)


def XOR(e, d, a, b, gap=2):
    e.em(Q.I(Q.IXOR, d, a, b, 0), gap)


def IMIN(e, d, a, b, gap=2):
    e.em(Q.I(RG.IMIN, d, a, b, 0), gap)


def IMAX(e, d, a, b, gap=2):
    e.em(Q.I(RG.IMAX, d, a, b, 0), gap)


def fmul(e, d, a, b, gap=6):
    e.em(A.binop("mul", d, a, b, slot=0, f16=False), gap)


def fadd(e, d, a, b, gap=6):
    e.em(A.binop("add", d, a, b, slot=0, f16=False), gap)


def prologue(e):
    """v20 = 0; v22 = call base (v1 & ~0x3FF); v25 = 4*lane; v21 = k = cb>>10."""
    SUB(e, 20, 6, 6, 4)                       # v20 = 0
    e.em(Q.IC(Q.IADD, 17, 20, Q.U_M1, 0), 4)  # v17 = -1
    Q.shl(e, 17, 10, gap=2)                   # -1024 = ~0x3FF
    e.em(Q.I(Q.IAND, 22, 1, 17, 0), 4)        # v22 = cb = v1 & ~0x3FF
    SUB(e, 25, 1, 22, 4)                      # v25 = 4*lane
    e.em(Q.I(Q.IADD, 21, 22, 20, 0), 2)
    SHR(e, 21, 10, gap=4)                     # v21 = cb>>10


def pred_store_base(e, w, off=8192):
    """v31 = v1 + (k == w ? 0 : off).  Non-matching calls store outside the
    1 KB window (lost / guard), matching call k == w writes its window."""
    e.em(Q.IC(Q.IADD, 15, 20, Q.U_S1, 0), 4)  # v15 = 1
    e.em(Q.IC(Q.IADD, 16, 20, Q.U_M1, 0), 4)  # v16 = -1
    BINT(e, 17, w)                            # v17 = w
    SUB(e, 18, 21, 17, 4)                     # t = k - w
    IMIN(e, 18, 18, 15, 4)
    IMAX(e, 18, 18, 16, 4)                    # clamp to [-1, 1]
    SUB(e, 19, 20, 18, 4)                     # -t
    IMAX(e, 18, 18, 19, 4)                    # |t| in {0,1}
    SHL(e, 18, 13, gap=2)                     # 0 or 8192
    ADD(e, 31, 1, 18, gap=4)                  # v31 = v1 + off


# --------------------------------------------------------------------------
# 1) combine_qk: C compact [48][64] f32 -> scores [16][256] f32
#    row k = (C[perm(k)]*65536 + (C[16+perm(k)] + C[32+perm(k)])*256) * f[k]
# --------------------------------------------------------------------------
def tpl_combine_qk():
    """QK 4-term combine: one call per head (k=0..15), 1 KB scores row.
    New QK4 layout: p(h) = (h>>1) + (h&1)*8; C slots per head:
      C0 (QhKh)=p, C1 (QhKl)=16+p, C3 (QlKl)=32+p, C2 (QlKh)=48+p.
      scores[h] = (65536*C0 + 256*(C1+C2) + C3) * f[h]
    """
    sk = A.Skeleton("bin")
    e = RG.B()
    prologue(e)
    # p = (k >> 1) + ((k & 1) << 3)
    e.em(Q.I(Q.IADD, 14, 21, 20, 0), 4)       # v14 = k
    SHR(e, 14, 1, gap=4)                      # k >> 1
    e.em(Q.IC(Q.IAND, 15, 21, Q.U_S1, 0), 4)  # k & 1
    SHL(e, 15, 3, gap=4)                      # (k&1)*8
    ADD(e, 14, 14, 15, gap=4)                 # v14 = p
    # C slot absolute L1 addresses (256 B per slot) + lane offset v25
    e.em(Q.I(Q.IADD, 23, 14, 20, 0), 4)
    SHL(e, 23, 8, gap=2)                      # p*256
    ADD(e, 23, 23, 25, gap=4)                 # v23 = C0 addr
    BINT(e, 19, 4096)
    ADD(e, 24, 23, 19, gap=4)                 # v24 = C1 addr
    BINT(e, 27, 12288)
    ADD(e, 27, 23, 27, gap=4)                 # v27 = C2 addr
    BINT(e, 28, 8192)
    ADD(e, 28, 23, 28, gap=4)                 # v28 = C3 addr
    # f[h] address in params_qk (B stream)
    ADD(e, 15, 21, 20, gap=2)
    SHL(e, 15, 8, gap=2)                      # 256k
    ADD(e, 15, 15, 5, gap=4)
    SUB(e, 15, 15, 22, gap=4)                 # v15 = f addr
    BINT(e, 16, 4096)
    ADD(e, 16, 16, 5, gap=4)
    SUB(e, 16, 16, 22, gap=4)                 # v16 = 65536 addr
    BINT(e, 17, 256)
    ADD(e, 26, 16, 17, gap=4)                 # v26 = 256 addr
    # all loads before stores
    e.em(RG.LD(0, 8, 23, 0), 10)              # C0
    e.em(RG.LD(0, 9, 24, 0), 10)              # C1
    e.em(RG.LD(0, 10, 27, 0), 10)             # C2
    e.em(RG.LD(0, 11, 28, 0), 10)             # C3
    e.em(RG.LD(0, 12, 15, 0), 10)             # f
    e.em(RG.LD(0, 13, 16, 0), 10)             # 65536
    e.em(RG.LD(0, 14, 26, 0), 10)             # 256
    e.em(A.mov3(18, 8, 0), 4)                 # v18 = C0
    fadd(e, 8, 9, 10)                         # C1 + C2
    fmul(e, 8, 8, 14)                         # * 256
    fmul(e, 18, 18, 13)                       # C0 * 65536
    fadd(e, 18, 18, 8)
    fadd(e, 18, 18, 11)                       # + C3
    fmul(e, 18, 18, 12, gap=8)                # * f
    e.em(RG.ST(0, 1, 18, 0), 8)
    e.em(RG.ST(0, 1, 20, 64), 8)
    e.em(RG.ST(0, 1, 20, 128), 8)
    e.em(RG.ST(0, 1, 20, 192), 8)
    return sk.words(sk.assemble(e.b))


# --------------------------------------------------------------------------
# 2) softmax i8: production own_softmax template (16x256, 16 KB pass)
# --------------------------------------------------------------------------
def tpl_softmax_i8():
    sk = A.Skeleton("bin")
    return sk.words(sk.assemble(SM.gen_body(16, 256, 16384, i8=True)))


# --------------------------------------------------------------------------
# 3) pack: probs_i8 (16 KB) -> a_pv [48][64] int8 (3072 B = 3 windows of 1 KB)
#    one segment: call k writes its own 1 KB window (16 slots 16k..16k+15).
#    Per window the global slot p = 16k+s maps to chunk (head h, hi/lo):
#      g = p/6, j = p%6:  j=0 -> (2g, lo), j=1 -> (2g+1, lo),
#      j=2,3 -> (2g, hi), j=4,5 -> (2g+1, hi)
#    k is clamped to <=2 (calls 3..15 just rewrite guard windows 3..15 with
#    window-2 content; a_pv buffer is 16 KB).  Store s writes the 256 B
#    vector (chunk in words 0..15) at word offset 16*s: increasing s makes
#    every slot get its own chunk while earlier junk is overwritten; spills
#    beyond the 1 KB window are dropped.
# --------------------------------------------------------------------------
def tpl_pack(dbg=False, nslots=16):
    """probs_i8 -> a_pv, one 1KB A window per call (slots 16k..16k+15).

    Each slot is a 64B chunk from probs_i8.  ST always writes 256B, and on
    this VPU a store followed by a load from another 1KB window is
    unreliable, so we do FOUR gather loads (one per group of 4 slots) before
    ANY store, then FOUR aligned 256B stores at word offsets 0/64/128/192
    (they tile the 1KB window exactly; no store crosses the window).
    A gather LD reads one 32-bit word per lane, so to build a 256B vector
    holding slots 4g..4g+3 we compute the base chunk address of each slot
    and select the base for lanes [16j,16j+16) (mask), then add
    4*(lane%16) and issue a single LD.
    """
    sk = A.Skeleton("bin")
    e = TightB()
    prologue(e)
    BINT(e, 16, 43691)                        # magic for /6 (>>18)
    # Setup: v13 = base p = 16*k_eff.  v27 = 1, v20 = 0.
    e.em(Q.IC(Q.IADD, 27, 20, Q.U_S1, 0), 4)  # v27 = 1
    ADD(e, 27, 27, 27, gap=4)                 # v27 = 2
    e.em(Q.I(Q.IADD, 14, 21, 20, 0), 4)
    IMIN(e, 14, 14, 27, 4)                    # v14 = k_eff
    SHL(e, 14, 4, gap=4)                      # 16*k_eff
    e.em(Q.I(Q.IADD, 13, 14, 20, 0), 4)       # v13 = base p
    ADD(e, 27, 20, 20, gap=4)
    e.em(Q.IC(Q.IADD, 27, 20, Q.U_S1, 0), 4)  # v27 = 1

    # Lane-group masks M[g] (-1 for lanes 16g..16g+15, else 0).
    # q0/q1 = bits of lane/16 = bits 6/7 of 4*lane (v25).
    e.em(Q.I(Q.IADD, 18, 25, 20, 0), 4)
    SHR(e, 18, 6, gap=4)
    e.em(Q.I(Q.IAND, 18, 18, 27, 0), 4)       # q0
    e.em(Q.I(Q.IADD, 19, 25, 20, 0), 4)
    SHR(e, 19, 7, gap=4)
    e.em(Q.I(Q.IAND, 19, 19, 27, 0), 4)       # q1
    M = [8, 9, 12, 14]
    for g in range(4):
        g0, g1 = g & 1, (g >> 1) & 1
        e.em(Q.I(Q.IADD, 17, 18, 20, 0), 4)
        if not g0:
            XOR(e, 17, 17, 27, gap=4)         # 1 - q0
        SUB(e, 17, 20, 17, gap=4)             # 0 / -1
        e.em(Q.I(Q.IADD, 26, 19, 20, 0), 4)
        if not g1:
            XOR(e, 26, 26, 27, gap=4)         # 1 - q1
        SUB(e, 26, 20, 26, gap=4)
        e.em(Q.I(Q.IAND, M[g], 17, 26, 0), 4) # M[g] = -1 iff group == g

    def compute_base():
        """v11 = chunk base byte address for p in v10 (no lane term).
        Scratch: v17, v18, v19, v31.  Preserves v8/v9/v12/v14 and D regs."""
        # v17 = g = (p * 43691) >> 18
        e.em(Q.I(RG.IMUL, 17, 10, 16, 0), 4)
        SHR(e, 17, 18, gap=4)
        e.em(Q.I(Q.IADD, 11, 17, 20, 0), 4)
        SHL(e, 11, 11, gap=4)                 # 2048g
        # v18 = j = p - 6g
        e.em(Q.I(Q.IADD, 18, 17, 20, 0), 4)
        SHL(e, 18, 2, gap=4)                  # 4g
        e.em(Q.I(Q.IADD, 19, 17, 20, 0), 4)
        SHL(e, 19, 1, gap=4)                  # 2g
        ADD(e, 18, 18, 19, gap=4)             # 6g
        SUB(e, 18, 10, 18, gap=4)             # j
        # lo = (j <= 1)
        SUB(e, 19, 27, 18, gap=4)             # 1 - j
        SHR(e, 19, 31, gap=4)                 # 1 iff j>=2
        SUB(e, 19, 27, 19, gap=4)             # lo
        SHL(e, 19, 9, gap=4)                  # 512*lo
        ADD(e, 11, 11, 19, gap=4)
        # eq1 = (j == 1)
        SUB(e, 31, 18, 27, gap=4)             # j - 1
        SUB(e, 17, 20, 31, gap=4)             # -(j-1)
        IMAX(e, 31, 31, 17, gap=4)
        IMIN(e, 31, 31, 27, gap=4)            # 0/1
        SUB(e, 17, 27, 31, gap=4)             # eq1
        SHL(e, 17, 10, gap=4)                 # 1024*eq1
        ADD(e, 11, 11, 17, gap=4)
        # ge4 = (j >= 4)
        e.em(Q.IC(Q.IADD, 31, 20, Q.U_S1, 0), 4)
        SHL(e, 31, 2, gap=4)                  # 4
        SUB(e, 31, 18, 31, gap=4)             # j - 4
        SHR(e, 31, 31, gap=4)                 # 1 iff j<4
        SUB(e, 31, 27, 31, gap=4)             # ge4
        SHL(e, 31, 10, gap=4)                 # 1024*ge4
        ADD(e, 11, 11, 31, gap=4)

    D = [21, 22, 23, 24]
    # Sources live in the B stream (probs_i8 is bound as B-in, dummy as
    # A-in) so A-window stores from other calls cannot race with these
    # gather loads: B L1 is 0x4000..0x7FFF and is read-only here.
    BINT(e, 29, 0x4000)
    # Phase 1: four gather loads, no store yet.
    for g in range(4):
        SUB(e, 15, 20, 20, gap=4)             # v15 = 0
        for j in range(4):
            s = 4 * g + j
            if s >= nslots:
                continue
            BINT(e, 10, s)
            ADD(e, 10, 13, 10, gap=4)         # v10 = base + s
            compute_base()                    # v11 = base
            e.em(Q.I(Q.IAND, 26, 11, M[j], 0), 4)
            ADD(e, 15, 15, 26, gap=4)
        # add 4*(lane % 16): (4*lane) & 0x3C
        BINT(e, 28, 0x3C)
        e.em(Q.I(Q.IAND, 28, 25, 28, 0), 4)
        ADD(e, 15, 15, 28, gap=4)
        ADD(e, 15, 15, 29, gap=4)             # + B L1 base 0x4000
        e.em(RG.LD(0, D[g], 15, 0), 10)
        e.gap(8)                              # LD latency before v15 reuse
    # Phase 2: four aligned 256B stores tile the 1KB window exactly.
    for g in range(4):
        e.em(RG.ST(0, 1, D[g], 64 * g), 8)
    return sk.words(sk.assemble(e.b))


# --------------------------------------------------------------------------
# 3b) params_pv (online pscale update): reads s_row from probs_i8 (B stream)
#     and sV from the per-call A window (buffer 9 "sv" layout below), and
#     writes params_pv (buffer 7):
#       f[h] (64 f32 words) = s_row[h] * sV[h//2]   for h=0..15
#       word 1024..1087 = 65536.0 ; word 1088..1151 = 256.0
#     Every call writes only its own 1 KB window:
#       k=0..3 -> heads 4k..4k+3 at word offsets 0/64/128/192
#       k=4    -> constants at word offsets 0 (65536) and 64 (256)
#       k>4    -> same 4 stores land in unused windows 5..15
#     All 6 LDs (2 sV + 4 s_row) are issued before any ST.
#     sv buffer 9 layout (bytes): window k=0..3 has 64 copies of sV[2k] at
#     offset 1024*k and 64 copies of sV[2k+1] at 1024*k+256.
# --------------------------------------------------------------------------
def tpl_params_pv():
    sk = A.Skeleton("bin")
    e = TightB()
    prologue(e)                                # v20=0, v22=cb, v25=4lane, v21=k
    # v23 = k_eff = min(k, 3)
    BINT(e, 27, 3)
    IMIN(e, 23, 21, 27, gap=4)
    # v17 = mask4 (-1 iff k == 4), v19 = ~mask4
    BINT(e, 27, 4)
    SUB(e, 24, 21, 27, gap=4)                  # k - 4
    SUB(e, 26, 20, 24, gap=4)
    IMAX(e, 24, 24, 26, gap=4)                 # |k-4|
    BINT(e, 27, 1)
    IMIN(e, 24, 24, 27, gap=4)                 # 0/1
    SUB(e, 17, 24, 27, gap=4)                  # -1iff k==4
    e.em(Q.IC(Q.IADD, 26, 20, Q.U_M1, 0), 4)   # -1
    XOR(e, 19, 17, 26, gap=4)                  # ~mask4
    # --- all LDs first ---
    e.em(RG.LD(0, 8, 1, 0), 10)                # v8 = sV[2k]  (A cb+4lane)
    BINT(e, 26, 256)
    ADD(e, 26, 1, 26, gap=4)
    e.em(RG.LD(0, 9, 26, 0), 10)               # v9 = sV[2k+1]
    for j in range(4):
        e.em(Q.I(Q.IADD, 24, 23, 20, 0), 4)    # v24 = k_eff
        SHL(e, 24, 2, gap=4)                   # 4*k_eff
        if j:
            BINT(e, 27, j)
            ADD(e, 24, 24, 27, gap=4)          # h = 4*k_eff + j
        SHL(e, 24, 10, gap=4)                  # h*1024
        BINT(e, 28, 0x4100)                    # 0x4000 + 256
        ADD(e, 14, 28, 25, gap=4)              # + 4lane
        ADD(e, 14, 14, 24, gap=4)
        e.em(RG.LD(0, 10 + j, 14, 0), 10)      # s_row[h]
    # --- constants / select / stores (no more LD) ---
    BINT(e, 15, 0x47800000)                    # f32 65536.0
    BINT(e, 16, 0x43800000)                    # f32 256.0
    fmul(e, 10, 10, 8, gap=8)                  # fp0 = srow0 * sV[2k]
    fmul(e, 11, 11, 8, gap=8)                  # fp1
    fmul(e, 12, 12, 9, gap=8)                  # fp2 = srow2 * sV[2k+1]
    fmul(e, 13, 13, 9, gap=8)                  # fp3
    # j0: select(const65536, fp0, mask4)
    XOR(e, 14, 15, 10, gap=4)
    e.em(Q.I(Q.IAND, 14, 14, 17, 0), 4)
    XOR(e, 10, 14, 10, gap=4)
    # j1: select(const256, fp1, mask4)
    XOR(e, 14, 16, 11, gap=4)
    e.em(Q.I(Q.IAND, 14, 14, 17, 0), 4)
    XOR(e, 11, 14, 11, gap=4)
    # j2/j3: const 0 -> fp & ~mask4
    e.em(Q.I(Q.IAND, 12, 12, 19, 0), 4)
    e.em(Q.I(Q.IAND, 13, 13, 19, 0), 4)
    for j in range(4):
        e.em(RG.ST(0, 1, 10 + j, 64 * j), 8)
    return sk.words(sk.assemble(e.b))


# --------------------------------------------------------------------------
# 4) combine_pv: half H0 in {0, 8}: call k = 0,1 writes rows
#    H0+4*k .. H0+4*k+3 (4 vectors at v1 word offsets 0/64/128/192);
#    calls k>=2 rewrite rows H0+4..H0+7 into guard windows (private buffer).
#    h = H0 + 4*min(k,1) + j; out_h = (C[p0]*65536+(C[p1]+C[p2])*256)*f[h]
#    slots via c_map (p2=6g+b, p0=6g+2+2b, p1=6g+3+2b); c_pv half offset:
#    H0=8 -> local slots = c_map - 24 (since 6*4 = 24).
# --------------------------------------------------------------------------
def tpl_combine_pv(H0, heads=None):
    sk = A.Skeleton("bin")
    e = TightB()
    prologue(e)
    # v14 = 8*lane
    e.em(Q.I(Q.IADD, 14, 25, 20, 0), 4)
    SHL(e, 14, 1, gap=4)
    # v17 = v5 - cb (B base for this call); consts 65536/256
    SUB(e, 17, 5, 22, gap=4)
    BINT(e, 18, 4096)
    ADD(e, 23, 17, 18, gap=4)
    BINT(e, 18, 256)
    ADD(e, 24, 23, 18, gap=4)
    e.em(RG.LD(0, 16, 23, 0), 10)             # v16 = 65536.0
    e.em(RG.LD(0, 29, 24, 0), 10)             # v29 = 256.0
    # v15 = k_eff = min(k, 1)
    e.em(Q.IC(Q.IADD, 15, 20, Q.U_S1, 0), 4)  # v15 = 1
    e15 = 15
    ADD(e, 28, 21, 20, gap=4)
    IMIN(e, 28, 28, 15, gap=4)                # v28 = k_eff
    SHL(e, 28, 2, gap=4)                      # 4*k_eff
    # spare constant 512 in v23, 1024 in v24 (const addrs no longer needed)
    e.em(Q.IC(Q.IADD, 23, 20, Q.U_S1, 0), 4)
    SHL(e, 23, 9, gap=4)                      # v23 = 512
    e.em(Q.IC(Q.IADD, 24, 20, Q.U_S1, 0), 4)
    SHL(e, 24, 10, gap=4)                     # v24 = 1024
    outs = []
    for j in (range(4) if heads is None else heads):
        # h = H0 + 4*k_eff + j
        BINT(e, 30, H0 + j)
        ADD(e, 30, 28, 30, gap=4)             # v30 = h
        # g = h>>1, b = h&1
        ADD(e, 26, 30, 20, gap=4)
        SHR(e, 26, 1, gap=4)                  # v26 = g
        ADD(e, 27, 30, 20, gap=4)
        e.em(Q.IC(Q.IAND, 27, 27, Q.U_S1, 0), 4)   # v27 = b
        if H0:
            # g' = g - 4  (c_pv_hi local slots)
            e.em(Q.IC(Q.IADD, 31, 20, Q.U_S1, 0), 4)
            SHL(e, 31, 2, gap=4)              # 4
            SUB(e, 26, 26, 31, gap=4)
        # v31 = 3072*g' ; v23 = 512 ; v24 = 1024 (temporarily saved?)
        e.em(Q.I(Q.IADD, 31, 26, 20, 0), 4)
        SHL(e, 31, 10, gap=4)
        e.em(Q.I(Q.IADD, 15, 26, 20, 0), 4)
        SHL(e, 15, 11, gap=4)
        ADD(e, 31, 31, 15, gap=4)             # v31 = 3072g'
        # v26 = 512*b
        e.em(Q.I(Q.IADD, 26, 27, 20, 0), 4)
        SHL(e, 26, 9, gap=4)
        # A2 = 3072g' + 512b + 8lane
        ADD(e, 26, 31, 26, gap=4)
        ADD(e, 26, 26, 14, gap=4)             # v26 = A2
        # A0 = A2 + 1024 + 512b  -> v31 (v24 holds 1024, keep it)
        e.em(Q.I(Q.IADD, 15, 27, 20, 0), 4)
        SHL(e, 15, 9, gap=4)                  # v15 = 512b
        ADD(e, 15, 15, 24, gap=4)             # 1024 + 512b
        ADD(e, 31, 26, 15, gap=4)             # v31 = A0
        # A1 = A0 + 512  -> v19
        ADD(e, 19, 31, 23, gap=4)             # v19 = A1
        e.em(RG.LD(0, 8, 31, 0), 10)          # o0 even
        e.em(RG.LD(0, 9, 31, 1), 10)          # o0 odd
        e.em(RG.LD(0, 10, 19, 0), 10)         # o1 even
        e.em(RG.LD(0, 11, 19, 1), 10)         # o1 odd
        e.em(RG.LD(0, 12, 26, 0), 10)         # o2 even
        e.em(RG.LD(0, 13, 26, 1), 10)         # o2 odd
        # factor: B offset 256*h
        SHL(e, 30, 8, gap=4)
        ADD(e, 30, 17, 30, gap=4)
        e.em(RG.LD(0, 15, 30, 0), 10)         # v15 = factor
        fadd(e, 18, 10, 12)
        fmul(e, 18, 18, 29)
        fmul(e, 8, 8, 16)
        fadd(e, 18, 18, 8)
        fmul(e, 18, 18, 15, gap=8)
        fadd(e, 19, 11, 13)
        fmul(e, 19, 19, 29)
        fmul(e, 9, 9, 16)
        fadd(e, 19, 19, 9)
        fmul(e, 19, 19, 15, gap=8)
        RG.cvt(e, RG.CVT32, 18, 18, gap=8)
        RG.cvt(e, RG.CVT32, 19, 19, gap=8)
        RG.em_shl16(e, 19)
        e.em(Q.I(Q.IOR, 18, 18, 19, 0), 4)
        if not (os.environ.get('PV_NOSTORE0') and j == 0):
            # Keep the converted result in a register that the remaining
            # heads do not touch; all stores are issued after the loop.  A
            # store to the call window followed immediately by another
            # head's LDs corrupts the lower half of those loads on hardware
            # (observed: with head j=0 ST present, head j=1's first 64
            # outputs became garbage), so separate the ST phase from LD.
            outreg = {0: 21, 1: 22, 2: 25, 3: 18}[j]
            if outreg != 18:
                e.em(A.mov3(outreg, 18, 0), 4)
            outs.append((j, outreg))
    for j, outreg in outs:
        e.em(RG.ST(0, 1, outreg, 64 * j), 8)
    return sk.words(sk.assemble(e.b))



# buffer order is identical in both variants (only attn_lo/hi vs attn/attn_hi
# differ in size/usage and in the alias lines, see build()).
# --------------------------------------------------------------------------
# packed 4096 loader: the captured binary.mul/4096 program uses arg ids
# {2:A-in, 4:B-in, 5:out} and carries no rodata; the shape also has two 16 KB
# scratch roles d0/d1.  (The generic loader in super_emit maps arg4 to "ro"
# and is only used by the combine-only consumers T1/T2/T3 and P', where the
# B input of comb_f32 is dead; Task-A2 uses both inputs, so it installs this
# loader for its own emit; the override is scoped to BmmSuperEmitter so the
# other models (P', T1/T2/T3), which are emitted by plain SuperEmitter, keep
# the generic loader.)
# --------------------------------------------------------------------------
def load_vpu_packed2(self, base_op, base_bucket, template_bytes):
    import struct as _st
    own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "..", "own"))
    if own_dir not in sys.path:
        sys.path.insert(0, own_dir)
    import own_asm as OA
    import vpu_progs as _VP
    progs = _VP.PROGS[base_op]
    v = progs["buckets"][base_bucket]
    img = OA.lz4_decompress(progs["img_lz4"], progs["img_total"])
    sl = bytes(img[v["off"]:v["off"] + v["img_len"]])
    cmds = OA._find_cmds(sl)
    cs = cmds[0]
    old_tpl = (_st.unpack_from("<I", sl, cs + 0x14)[0] & 0x0FFFFFFF) << 4
    words = _st.unpack_from("<%dI" % ((old_tpl - 0x1000) // 4), sl, 0x1000)
    fill = 0x3F800000
    ff = next((i for i, w in enumerate(words) if w == fill), None)
    if ff is None:
        nz = [i for i, w in enumerate(words) if w != 0]
        text_end = 0x1000 + ((nz[-1] + 1 + 3) // 4) * 16 if nz else 0x1000
        text_end = min(text_end, old_tpl)
    else:
        text_end = 0x1000 + ff * 4
    text = sl[0x1000:text_end]
    if len(text) % 16:
        raise SystemExit("packed text not 16B aligned: %d" % len(text))
    ro = sl[text_end:old_tpl]
    cmd = sl[cs:cs + 0x100]
    bufsz = [int(x[1]) for x in v["bufs"]]
    if base_bucket >= 4096:
        args_map = {2: "b0", 4: "b1", 5: "b2"}
        ro = b""
        buf_sizes = {"b0": bufsz[0], "b1": bufsz[1], "b2": bufsz[2],
                     "d0": 16384, "d1": 16384}
    else:
        args_map = {2: "b0", 4: "ro", 5: "b1", 6: "b2"}
        buf_sizes = {"b0": bufsz[0], "b1": bufsz[1], "b2": bufsz[2]}
    return {
        "kind": "vpu", "shape_key": "packed:%s:%d" % (base_op, base_bucket),
        "text": text, "text_bytes": len(text),
        "cmd": cmd, "tpl": bytes(template_bytes),
        "ro": {"bytes": ro, "size": len(ro), "rec": None, "N": 0},
        "ro_size": len(ro),
        "buf_sizes": buf_sizes,
        "args": args_map,
        "packet_reloc": [],
    }


BX.BmmSuperEmitter.load_vpu_packed = load_vpu_packed2


ALL_BUFS = [
    ("c_qk", 16384, 2), ("params_qk", 16384, 1), ("scores", 16384, 2),
    ("sm_param", 16384, 1), ("probs_i8", 16384, 2), ("a_pv", 16384, 2),
    ("c_pv", 24576, 2), ("params_pv", 16384, 2), ("attn", 4096, 2),
    ("sv", 16384, 1), ("qk_a", 4096, 1), ("attn_hi", 4096, 0),
    ("qk_b", 163840, 1), ("pv_b", 196608, 1),
    # caller-side aliases (usage 0 = no alloc/fill):
    #   c_pv_hi = c_pv + 12288 ; attn_hi = attn + 2048
    ("c_pv_hi", 16384, 0),
]
R = {i: 4 + i for i in range(len(ALL_BUFS))}


def write_bufroles(out, bufs):
    with open(os.path.join(out, "bufroles.txt"), "w") as f:
        for i, (nm, sz, us) in enumerate(bufs):
            f.write("%d %s %d %d\n" % (i, nm, sz, us))


def load_compact_raw():
    """Load PV_c (bmm_seg_desc.json) and the QK 4-term segment (qk4_desc.json).
    Both default to files vendored next to this script (env BMM_DESC / QK4_DESC
    override for experiments)."""
    desc_path = os.environ.get("BMM_DESC", os.path.join(HERE, "bmm_seg_desc.json"))
    desc = json.load(open(desc_path))
    segs = desc["segments"]
    raw = {}
    pv = segs["pv_c"]
    raw[tuple(pv["shape"])] = BX.seg_to_raw(pv)
    qk4_path = os.environ.get("QK4_DESC", os.path.join(HERE, "qk4_desc.json"))
    qk4 = json.load(open(qk4_path))["segments"]["qk_c4"]
    raw[(1, 128, 64, 4)] = BX.seg_to_raw(qk4)
    return raw


def build(out_root, variant="a2qk4a"):
    if variant not in ("a2qk4a", "a2qk4"):
        raise SystemExit("unknown variant %r (expected a2qk4a or a2qk4)" % (variant,))
    raw = load_compact_raw()
    em = BX.BmmSuperEmitter(raw)

    def big(tpl, b0, b1, b2, bucket=4096):
        return {"dtype": "vpu_packed", "packed_base": "binary.mul",
                "packed_bucket": bucket, "template_bytes": tpl,
                "gpr": {"b0": R[b0], "b1": R[b1], "b2": R[b2],
                        "d0": R[0], "d1": R[1]},
                "buf": {"b0": b0, "b1": b1, "b2": b2, "d0": 0, "d1": 1}}

    # TAE GPRs are distinct registers from the VPU b0/b1/b2 set; rodata lives
    # in the image block so it only needs a GPR slot in the TAE setup.
    qk_shape = (1, 128, 64, 4)
    qk_tae = {"dtype": "tae", "shape": qk_shape,
              "gpr": {"A": R[10], "B": R[12], "C": R[0], "ro": 19},
              "buf": {"A": 10, "B": 12, "C": 0}}
    pv_tae = {"dtype": "tae", "shape": (1, 64, 128),
              "gpr": {"A": R[5], "B": R[13], "C": R[6], "ro": 20},
              "buf": {"A": 5, "B": 13, "C": 6}}

    segs = [
        qk_tae,                                            # qk_a, qk_b -> c_qk
        big(tpl_combine_qk(), 0, 1, 2),                    # c_qk, params_qk -> scores
        big(tpl_softmax_i8(), 3, 2, 4),                    # sm_param, scores -> probs_i8
        big(tpl_params_pv(), 9, 4, 7),                     # sv, probs_i8 -> params_pv (online pscale)
        big(tpl_pack(False, 16), 9, 4, 5),                 # sv, probs_i8 -> a_pv
        pv_tae,                                            # a_pv, pv_b -> c_pv
        big(tpl_combine_pv(0, None), 6, 7, 8),             # c_pv[0:24] -> attn (lo)
        big(tpl_combine_pv(8, None), 14, 7, 11),           # c_pv_hi -> attn_hi
    ]
    ker = em.emit(segs, name="a2_taskA_qk4a" if variant == "a2qk4a" else "a2_taskA_full")
    os.makedirs(out_root, exist_ok=True)
    ker.write(out_root)
    if variant == "a2qk4a":
        bufs = ALL_BUFS
        alias = "alias 14 6 12288 16384\nalias 11 8 2048 4096\n"
    else:
        bufs = [(nm, 16384 if nm in ("attn", "attn_hi") else sz,
                 2 if nm in ("attn", "attn_hi") else us)
                for (nm, sz, us) in ALL_BUFS]
        bufs = [(("attn_lo" if nm == "attn" else nm), sz, us) for (nm, sz, us) in bufs]
        alias = "alias 14 6 12288 16384\n"
    write_bufroles(out_root, bufs)
    with open(os.path.join(out_root, "alias.txt"), "w") as f:
        f.write(alias)
    print("a2_%s -> %s segs=%d image=%d blob=%d relocs=%d bufs=%s" % (
        variant, out_root, len(segs), len(ker.image), len(ker.blob),
        len(ker.relocs), ker.bufs))
    return out_root


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build the QK4 attention Task-A2 model")
    ap.add_argument("out", nargs="?", default=None,
                    help="output model directory (default: models/a2qk4a)")
    ap.add_argument("--variant", choices=("a2qk4a", "a2qk4"), default="a2qk4a")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(HERE, "models", "a2qk4a" if a.variant == "a2qk4a" else "a2qk4")
    build(out, a.variant)


if __name__ == "__main__":
    main()
