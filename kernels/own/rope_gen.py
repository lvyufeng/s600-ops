#!/usr/bin/env python3
"""rope_f16 body generator (own kernel, f32 math).

Per 128-f16 row:  y = x*cos + rotate_half(x)*sin,
  rotate_half(x) = concat(-x[64:128], x[0:64])   (standard HF rotate_half).
x is loaded as f16, converted to two f32 registers (even f16 lanes E and odd
lanes O); cos/sin are supplied by the host as **f32** in even/odd-deinterleaved
order, 64 values each:
  row block (one 1024 B B-buffer block per 4 rows):
    [ cos_even[64] f32 | cos_odd[64] f32 | sin_even[64] f32 | sin_odd[64] f32 ]
  cos_even[j] = cos[2j], cos_odd[j] = cos[2j+1]  (same for sin), where cos/sin
  are the 128-length per-head-dim RoPE tables (i.e. host pre-expands the 64
  frequencies to 128, then deinterleaves).
Rotation in f32: a 64-word f32 register holds x[0,2,...,126] in words 0..63,
so the halves (first 64 f16 vs last 64 f16) are words 0..31 / 32..63.
Swap halves via ST at W / ST at W+0x40 / LD at W+0x20, then XOR a sign mask
on the low 32 words (negate the low half) -> [-x2 | x1] = rotate_half.
Masks from v1 (word j = 4j): ISHR(v1,7) = [0x32,1x32]; half-mask = XOR ~0.
All arithmetic f32; only one f16 rounding at output.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
from rmsnorm_gen import (B, I, IC, LD, ST, CVT16, CVT32, cvt, em_shr16,
                         em_shl16, f32op, f32un, U_S7, U_S3F, U_S2, U_M1,
                         U_S80, ISUB, ISHR, ISHL, IXOR, IAND, IOR, IADD)  # noqa: E402

U_S1 = 7                    # U[7] = 1 -> shift by 1
SCRW = 0x3C00               # scratch: bytes 0xF000.. (per call +0x400)


def f32_swap_rot(e, tmp, src, signmask):
    """tmp = rotate_half(src) for a 64-word f32 register (swap halves, negate
    the low half)."""
    e.em(ST(0, 1, src, SCRW), 4)
    e.em(ST(0, 1, src, SCRW + 0x40), 4)
    e.gap(16)
    e.em(LD(0, tmp, 1, SCRW + 0x20), 8)
    e.em(I(IXOR, tmp, tmp, signmask), 6)


def gen_body_rope():
    e = B()
    # zero reg (unused but keep convention)
    e.em(I(ISUB, 20, 2, 2), 4)
    # half mask: v30 = v1 >> 7 = [0 x32, 1 x32]; hmn = 0 - v30 =
    # [0 x32, -1 x32]; hm = ~hmn = [-1 x32, 0 x32]  (v31)
    e.em(IC(ISHR, 30, 1, U_S7), 4)
    e.em(IC(IAND, 30, 30, U_S1), 4)          # & 1 (invariant of call offset)
    e.em(I(ISUB, 10, 20, 30), 4)             # hmn = 0 - v30
    e.em(IC(ISUB, 11, 20, U_S1), 4)          # U[7] = 1 -> -1
    e.em(I(IXOR, 31, 10, 11), 4)             # hm  (v31)
    # sign mask: 0x80000000 in the low 32 words (f32 sign bit)
    e.em(IC(IADD, 11, 20, U_S80), 4)         # 0x80
    e.em(IC(ISHL, 12, 11, U_S7), 4)          # 0x4000
    e.em(IC(ISHL, 12, 12, U_S7), 4)          # 0x200000
    e.em(IC(ISHL, 12, 12, U_S7), 4)          # 0x10000000
    e.em(IC(ISHL, 12, 12, U_S2), 4)          # 0x40000000
    e.em(IC(ISHL, 12, 12, U_S1), 4)          # 0x80000000
    e.em(I(IAND, 12, 12, 31), 6)             # signmask_lo (v12)
    # load cos/sin (f32) once per call: block layout in B (stream 5)
    e.em(LD(0, 20, 5, 0x00), 8)              # cos_even
    e.em(LD(0, 21, 5, 0x40), 8)              # cos_odd
    e.em(LD(0, 22, 5, 0x80), 8)              # sin_even
    e.em(LD(0, 23, 5, 0xC0), 8)              # sin_odd
    for r in range(4):
        off = 0x40 * r
        e.em(LD(0, 8, 1, off), 8)            # X f16
        e.em(A.mov3(9, 8, 0), 4)
        cvt(e, CVT16, 16, 8)                 # E = even lanes
        em_shr16(e, 9)
        cvt(e, CVT16, 17, 9)                 # O = odd lanes
        # rotate E -> v18, rotate O -> v19
        e.em(ST(0, 1, 16, SCRW), 4)
        e.em(ST(0, 1, 16, SCRW + 0x40), 4)
        e.gap(16)
        e.em(LD(0, 18, 1, SCRW + 0x20), 8)
        e.em(I(IXOR, 18, 18, 12), 8)
        e.em(ST(0, 1, 17, SCRW), 4)
        e.em(ST(0, 1, 17, SCRW + 0x40), 4)
        e.gap(16)
        e.em(LD(0, 19, 1, SCRW + 0x20), 8)
        e.em(I(IXOR, 19, 19, 12), 8)
        # y_e = E*cos_e + E_rot*sin_e ; y_o = O*cos_o + O_rot*sin_o
        f32op(e, 'mul', 24, 16, 20)
        f32op(e, 'mul', 25, 18, 22)
        f32op(e, 'add', 24, 24, 25)
        f32op(e, 'mul', 26, 17, 21)
        f32op(e, 'mul', 27, 19, 23)
        f32op(e, 'add', 26, 26, 27)
        # pack two f32 regs -> one 128-f16 reg
        cvt(e, CVT32, 28, 24)
        cvt(e, CVT32, 29, 26)
        em_shl16(e, 29)
        e.em(I(IOR, 28, 28, 29), 6)
        e.em(ST(0, 1, 28, off), 8)
    return e.b


def build_rope_kernel(rows, shape):
    import rmsnorm_gen as R
    sk = A.Skeleton('bin')
    body = gen_body_rope()
    tpl = sk.words(sk.assemble(body))
    k = R.build_kernel_big(shape, tpl)
    k['rows'] = rows
    k['d'] = 128
    k['name'] = 'own.rope.d128.r%d' % rows
    return k


# ---------------------------------------------------------------------------
# f16-op variant: matches ATen f16 eager semantics exactly
#   y = f16( f16(x*cos) + f16(rotate_half(x)*sin) )
# Each op is correctly-rounded f16 (same as torch's f16 elementwise ops).
# buf1 = f16 tables instead of f32: per 4-row block (1024 B):
#   [ cos[0..127] f16 (256 B) | sin[0..127] f16 (256 B) | 512 B pad ]
# ---------------------------------------------------------------------------
def gen_body_rope_f16():
    e = B()
    e.em(I(ISUB, 10, 2, 2), 4)               # v10 = 0
    # half mask hm (v14) = [-1 x32, 0 x32] from v1 bit 7 (call-invariant)
    e.em(IC(ISHR, 11, 1, U_S7), 4)
    e.em(IC(IAND, 11, 11, U_S1), 4)
    e.em(I(ISUB, 12, 10, 11), 4)             # hmn = 0 - t
    e.em(IC(ISUB, 13, 10, U_S1), 4)          # -1
    e.em(I(IXOR, 14, 12, 13), 4)             # hm
    # sign mask: 0x80008000 in the low 32 words (both f16 sign bits)
    e.em(IC(IADD, 12, 10, U_S80), 4)         # 0x80
    e.em(IC(ISHL, 12, 12, U_S7), 4)          # 0x4000
    e.em(IC(ISHL, 12, 12, U_S1), 4)          # 0x8000
    e.em(IC(ISHL, 13, 12, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S2), 4)          # 0x8000 << 16
    e.em(I(IOR, 12, 12, 13), 4)              # 0x80008000
    e.em(I(IAND, 12, 12, 14), 6)             # signmask_lo (v12)
    # cos/sin f16 tables (64 words = 128 f16 each)
    e.em(LD(0, 20, 5, 0x00), 8)
    e.em(LD(0, 21, 5, 0x40), 8)
    for r in range(4):
        off = 0x40 * r
        e.em(LD(0, 8, 1, off), 8)
        e.em(ST(0, 1, 8, SCRW), 4)
        e.em(ST(0, 1, 8, SCRW + 0x40), 4)
        e.gap(16)
        e.em(LD(0, 22, 1, SCRW + 0x20), 8)   # [x2 | x1]
        e.em(I(IXOR, 22, 22, 12), 8)         # rotate_half = [-x2 | x1]
        e.em(A.binop('mul', 16, 8, 20, slot=0, f16=True), 6)
        e.em(A.binop('mul', 17, 22, 21, slot=0, f16=True), 6)
        e.em(A.binop('add', 16, 16, 17, slot=0, f16=True), 6)
        e.em(ST(0, 1, 16, off), 8)
    return e.b


def build_rope_f16_kernel(rows, shape):
    import rmsnorm_gen as R
    sk = A.Skeleton('bin')
    body = gen_body_rope_f16()
    tpl = sk.words(sk.assemble(body))
    k = R.build_kernel_big(shape, tpl)
    k['rows'] = rows
    k['d'] = 128
    k['name'] = 'own.rope_f16.d128.r%d' % rows
    return k
