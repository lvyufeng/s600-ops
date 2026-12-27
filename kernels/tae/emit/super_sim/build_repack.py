#!/usr/bin/env python3
"""build_repack.py -- qn (f16 heads) + scales(inv) -> QK4 hi/lo int8 rows.

Library module used by build_taskA1_qk4.py (A1): repack_tpl('hi') -> TH and
repack_tpl('lo') -> TL, bin1024 shape (4 calls).  The QK4 slot order is
produced by copy_qk4_tpl() in build_taskA1_qk4.py.

  inputs : b0 = qn (f16[16][128] = 4096 B)
           b1 = scales (f32 inv per head, amax_tpl layout: word 256c+... )
  output : b2 = TH or TL (f16-row hi/lo int8, same layout as qn: head h at
           word 256*(h//4)+32*(h%4); row j word offset D_j = 256*(j//2)+64*(j%2))
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for p in (HERE, os.path.join(ROOT, "kernels", "tae", "emit"),
          os.path.join(ROOT, "kernels", "vpu"), os.path.join(ROOT, "kernels", "own")):
    if p not in sys.path:
        sys.path.insert(0, p)
import own_asm as A
from own_multiadd import (B, I, IC, LD, ST, CVT16, U_S1, U_M1, U_S80,
                          ISUB, IADD, IAND, IXOR, IOR, IASHR, f32op, cvt,
                          em_shr16)
from own_quant import shl, shr, build_const_pair
import super_emit as se



def pack4(e, r0, r1, r2, r3, out, tmp):
    """f32 -> s8 (RNI sat) + pack 4 vectors -> 64 words (256 int8), as own_quant."""
    for r in (r0, r1, r2, r3):
        e.em(((0x07000000 | r) & 0xffffffff, (0x00000200 | r) & 0xffffffff), 6)
    e.em(((0x08000000 | (r1 << 11) | r0) & 0xffffffff, (0x00000600 | out) & 0xffffffff), 6)
    e.em(((0x42000000 | (r2 << 11) | out) & 0xffffffff, (0x00000600 | tmp) & 0xffffffff), 6)
    e.em(((0x22000000 | (r3 << 11) | tmp) & 0xffffffff, (0x00080600 | out) & 0xffffffff), 6)


def _consts(e, need127=True):
    """v20=0; v25=M(1.5*2^31); v28=2^-8; v26=127, v27=-127 if need127."""
    e.em(I(ISUB, 20, 2, 2), 4)
    build_const_pair(e, 8, 0x3E00, [9, 10, 11, 12, 13, 14, 15, 16, 17])
    e.gap(6)
    cvt(e, CVT16, 25, 8)
    for _ in range(31):
        f32op(e, 'add', 25, 25, 25, gap=4)
    build_const_pair(e, 8, 0x1C00, [9, 10, 11, 12, 13, 14, 15, 16, 17])
    e.gap(6)
    cvt(e, CVT16, 28, 8)
    if need127:
        build_const_pair(e, 8, 0x3C00, [9, 10, 11, 12, 13, 14, 15, 16, 17])
        e.gap(6)
        cvt(e, CVT16, 26, 8)
        e.em(A.mov3(27, 26, 0), 2)
        for _ in range(7):
            f32op(e, 'add', 26, 26, 26, gap=4)
        f32op(e, 'sub', 26, 26, 27, gap=6)         # v26 = 127
        f32op(e, 'sub', 27, 20, 26, gap=8)         # v27 = -127


def _addrs(e):
    """v21 = 4*lane ; v29 = v1 + 4*lane (block base)."""
    e.em(IC(IADD, 23, 20, U_M1), 4)
    e.gap(6)
    shl(e, 23, 10, gap=6)                          # ~0x3FF
    e.em(I(IAND, 22, 1, 23), 6)                    # cb (call base, unused here)
    e.em(I(ISUB, 21, 1, 22), 6)                    # 4*lane
    e.em(I(IADD, 29, 1, 21), 6)                    # v29 = v1 + 4*lane


def _quads(e, even, odd):
    """CVT16 raw even/odd words -> quads v16..v19 (elements 4m+0..3)."""
    cvt(e, CVT16, 16, even)
    e.em(A.mov3(14, even, 0), 2)
    em_shr16(e, 14)
    cvt(e, CVT16, 17, 14)
    cvt(e, CVT16, 18, odd)
    e.em(A.mov3(14, odd, 0), 2)
    em_shr16(e, 14)
    cvt(e, CVT16, 19, 14)


def repack_tpl(mode):
    """bin1024, 4 calls x 2 blocks: qn + scales -> TH (mode='hi') or TL ('lo').

    per call c: qn window bytes 1024c.. = heads 4c..4c+3 = blocks 2c, 2c+1
    scales: LD from B (v5) at word 256c + lane + 64k
    output: ST(0, 1, data, 64k) -> word 256c + lane + 64k (rows in order)
    ALL LDs issued before any ST.
    """
    e = B()
    _consts(e, need127=(mode == 'lo'))
    _addrs(e)
    e.gap(8)
    # all LDs first: block0 (v8 even, v9 odd, v12 scale), block1 (v10,v11,v13)
    e.em(LD(0, 8, 29, 0), 8)
    e.em(LD(1, 9, 29, 1), 8)
    e.em(LD(0, 10, 29, 128), 8)
    e.em(LD(1, 11, 29, 129), 8)
    e.em(LD(0, 12, 5, 0), 8)
    e.em(LD(0, 13, 5, 64), 8)
    e.gap(16)
    for k, (even, odd, scale) in enumerate(((8, 9, 12), (10, 11, 13))):
        _quads(e, even, odd)
        for r in (16, 17, 18, 19):
            f32op(e, 'mul', r, r, scale, gap=8)    # y = x * inv
        if mode == 'hi':
            for r in (16, 17, 18, 19):
                f32op(e, 'mul', r, r, 28, gap=8)   # y * 2^-8
        else:
            for r in (16, 17, 18, 19):
                f32op(e, 'add', 14, r, 25, gap=8)  # y + M
                f32op(e, 'sub', 14, 14, 25, gap=8)  # hi256
                f32op(e, 'sub', r, r, 14, gap=8)   # lo = y - hi256
                f32op(e, 'max', r, r, 27, gap=8)
                f32op(e, 'min', r, r, 26, gap=8)
        pack4(e, 16, 17, 18, 19, 14, 15)
        e.gap(20)
        e.em(ST(0, 1, 14, 64 * k), 8)
    sk = A.Skeleton("bin")
    return sk.words(sk.assemble(e.b))


if __name__ == "__main__":
    raise SystemExit("build_repack.py is a library module (repack_tpl('hi'|'lo') is used by "
                     "build_taskA1_qk4.py); import it instead of running it.")
