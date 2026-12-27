#!/usr/bin/env python3
"""Per-call 2-term activation quant (v2): info_tpl + quant_tpl.

Layout (one 8 KB bucket = packed binary.mul 2048 words, 8 calls x 1KB):
    A input buffer b0:  f16 x[K] at bytes [0..2K)  (read only)
    C output buffer b2:
      [0      .. K)      hi dense int8[K]     (Ahi, TAE A row 0)
      [K      .. 2K)     lo dense int8[K]     (Alo, TAE A row 1)
      [2K     .. 2K+256) scale slot: word0 = f32 s = amax/127 (0 -> 1)
    B buffer b1: scratch only (>= 16 KB)
B buffer: scratch only (>= 8 KB).  info_tpl leaves inv in B word63
(B[252..255]); quant_tpl reads it back.  Inactive calls write B scratch.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, 'kernels', 'own'))
sys.path.insert(0, os.path.join(REPO, 'kernels', 'vpu'))
import own_asm as A
from own_multiadd import (B, I, IC, SH, LD, ST, CVT16, U_M1, U_S80, U_S1,
                          U_S2, U_S3F, IADD, ISUB, ISHL, ISHR, IASHR,
                          IAND, IOR, IXOR, f32op, f32un)
from own_quant import shl, shr, shr16, shl16, add_small_const, build_const_pair

BUCKET = {1024: 2048, 2048: 2048, 3072: 2048}
SCR = 0x1C00


def _call_bits(e, K, single):
    e.em(IC(IADD, 17, 20, U_M1, 0), 4)
    shl(e, 17, 10, gap=2)
    e.em(I(IAND, 30, 1, 17, 0), 4)            # v30 = call_base
    e.em(I(ISUB, 31, 1, 30, 0), 6)            # v31 = 4*lane
    e.em(A.mov3(16, 1, 0), 2)
    shr(e, 16, 10, gap=2)                     # v16 = c
    if single:
        e.em(IC(IASHR, 8, 16, U_S3F, 0), 4)
        e.em(IC(IXOR, 8, 8, U_M1, 0), 4)      # -1 iff c==0
    else:
        ncalls = (2 * K + 1023) // 1024
        add_small_const(e, 8, ncalls - 1)
        e.em(I(ISUB, 8, 8, 16, 0), 4)
        e.em(IC(IASHR, 8, 8, U_S3F, 0), 4)
        e.em(IC(IXOR, 8, 8, U_M1, 0), 4)      # -1 iff c<ncalls
    e.em(A.mov3(18, 8, 0), 2)                 # v18 = mask
    e.em(IC(IXOR, 14, 8, U_M1, 0), 4)         # v14 = ~mask


def _sel(e, active_reg, off, dst, t=15, t2=16):
    """dst = ((active_reg + off) & v18) | ((B + SCR + v31 + off) & v14)"""
    add_small_const(e, t, off)
    e.em(I(IADD, t, t, active_reg, 0), 4)
    add_small_const(e, t2, SCR + off)
    e.em(I(IADD, t2, t2, 5, 0), 4)
    e.em(I(IADD, t2, t2, 31, 0), 4)
    e.em(I(IAND, t, t, 18, 0), 4)
    e.em(I(IAND, t2, t2, 14, 0), 4)
    e.em(I(IOR, dst, t, t2, 0), 6)


def _consts_info(e):
    e.em(I(ISUB, 20, 6, 6), 4)                # v20=0
    build_const_pair(e, 8, 0x3800, [10, 11, 12, 13, 14, 15, 16, 17, 18])
    e.gap(6)
    e.em((CVT16 | 8, 0x200 | 8), 6)           # v8=0.5
    f32op(e, 'add', 9, 8, 8, gap=6)           # v9=1.0
    e.em(A.mov3(10, 9, 0), 4)
    for _ in range(7):
        f32op(e, 'add', 10, 10, 10, gap=6)    # 128
    f32op(e, 'sub', 23, 10, 9, gap=8)         # v23=127
    f32un(e, 'rec', 25, 23, gap=16)           # v25=1/127
    f32op(e, 'add', 22, 9, 9, gap=6)          # v22=2.0


def _consts_quant(e):
    e.em(I(ISUB, 20, 6, 6), 4)
    build_const_pair(e, 8, 0x3800, [10, 11, 12, 13, 14, 15, 16, 17, 18])
    e.gap(6)
    e.em((CVT16 | 8, 0x200 | 8), 6)           # v8=0.5
    f32op(e, 'add', 9, 8, 8, gap=6)           # v9=1.0
    f32op(e, 'add', 21, 9, 8, gap=6)          # 1.5
    for _ in range(23):
        f32op(e, 'add', 21, 21, 21, gap=6)    # v21=12582912
    e.em(A.mov3(22, 9, 0), 2)
    for _ in range(8):
        f32op(e, 'add', 22, 22, 22, gap=6)    # v22=256
    f32op(e, 'add', 19, 9, 9, gap=6)          # v19=2.0
    f32op(e, 'add', 19, 19, 19, gap=6)        # v19=4.0


def build_info(K):
    e = B()
    _consts_info(e)
    _call_bits(e, K, single=True)
    # read addr v29 = B row base + 4lane = v5 - call_base (input lives in B)
    e.em(I(ISUB, 29, 5, 30, 0), 6)
    # scale slot addr v24 = (4K + 4lane) active | scratch
    _sel(e, 31, 3 * K, 24)
    # inv broadcast block addr v28 = (2K+256+4lane) active | scratch
    _sel(e, 31, 3 * K + 256, 28)
    # abs mask 0x7fff7fff in v27
    e.em(IC(IADD, 27, 20, U_S80, 0), 4)
    shl(e, 27, 8, gap=2)
    e.em(IC(ISUB, 27, 27, U_S1, 0), 4)
    e.em(A.mov3(8, 27, 0), 2)
    shl(e, 8, 16, gap=2)
    e.em(I(IOR, 27, 27, 8, 0), 6)
    e.em(A.mov3(19, 20, 0), 2)                # running max
    for i in range(K // 128):
        e.em(LD(0, 8, 29, 64 * i), 6)
        e.em(I(IAND, 8, 8, 27, 0), 4)
        e.em(A.binop('max', 19, 19, 8, f16=True), 6)
    for code in (0x80, 0x40, 0x20, 0x10, 0x08):
        e.em(SH(17, 19, code, 0), 6)
        e.em(A.binop('max', 19, 19, 17, f16=True), 6)
    e.em(SH(17, 19, 0x00, 1), 6)
    e.em(A.binop('max', 19, 19, 17, f16=True), 6)
    e.em(A.mov3(17, 19, 0), 2); shr16(e, 17, gap=2)
    e.em(A.mov3(8, 19, 0), 2); shl16(e, 8, gap=2)
    e.em(I(IOR, 17, 17, 8, 0), 6)
    e.em(A.binop('max', 19, 19, 17, f16=True), 6)
    e.em((CVT16 | 19, 0x200 | 8), 8)          # v8=amax f32
    f32un(e, 'rec', 10, 8, gap=16)
    f32op(e, 'mul', 11, 8, 10, gap=6)         # a*rec
    f32op(e, 'sub', 11, 22, 11, gap=8)        # 2 - a*rec
    f32op(e, 'mul', 10, 10, 11, gap=6)        # rec'
    f32op(e, 'mul', 10, 10, 23, gap=6)        # inv = 127*rec'
    f32op(e, 'mul', 11, 8, 25, gap=6)         # scale = amax/127
    # zero row -> inv/scale = 1
    e.em(IC(ISUB, 12, 8, U_S1, 0), 4)
    e.em(IC(IASHR, 12, 12, U_S3F, 0), 4)
    e.em(IC(IXOR, 12, 12, U_M1, 0), 4)
    e.em(IC(IXOR, 13, 12, U_M1, 0), 4)
    e.em(A.mov3(16, 9, 0), 2)
    e.em(I(IAND, 10, 10, 12, 0), 4)
    e.em(I(IAND, 16, 16, 13, 0), 4)
    e.em(I(IOR, 10, 10, 16, 0), 6)
    e.em(A.mov3(16, 9, 0), 2)
    e.em(I(IAND, 11, 11, 12, 0), 4)
    e.em(I(IAND, 16, 16, 13, 0), 4)
    e.em(I(IOR, 11, 11, 16, 0), 6)
    # broadcast lane0's inv (v10) and scale (v11) via B scratch:
    # ST lane l -> word W+l; LD lane63 reads word W+63 = lane0's value;
    # two SH 0x80 splat lane63 to all lanes.
    e.em(ST(0, 5, 10, 0x200 + 63), 16)
    e.em(LD(0, 12, 5, 0x200), 8)
    e.em(SH(13, 12, 0x80, 1), 6)
    e.em(SH(12, 13, 0x80, 1), 8)
    e.em(A.mov3(10, 12, 0), 4)
    e.em(ST(0, 5, 11, 0x240 + 63), 16)
    e.em(LD(0, 12, 5, 0x240), 8)
    e.em(SH(13, 12, 0x80, 1), 6)
    e.em(SH(12, 13, 0x80, 1), 8)
    e.em(A.mov3(11, 12, 0), 4)
    e.em(ST(0, 28, 10, 0), 8)                 # inv block [2K+256..2K+512)
    e.em(ST(0, 24, 11, 0), 8)                 # scale slot [2K..2K+256)
    return e.b


def build_quant(K):
    e = B()
    _consts_quant(e)
    _call_bits(e, K, single=False)
    # v23 = call_base >> 1 = c*512 (hi/lo byte offset within rows)
    e.em(IC(ISHR, 23, 30, U_S1, 0), 4)
    e.em(I(IADD, 24, 23, 31, 0), 4)           # v24 = c*512 + 4*lane
    # input address from B window: active = v5 + v31 = Bbase+cb+8lane;
    # inactive = Bbase+SCR+8lane (Bbase+4lane = v5 - v30)
    e.em(I(IADD, 15, 5, 31, 0), 4)            # active
    e.em(I(ISUB, 16, 5, 30, 0), 4)            # Bbase+4lane
    add_small_const(e, 17, SCR)
    e.em(I(IADD, 16, 16, 17, 0), 4)
    e.em(I(IADD, 16, 16, 31, 0), 4)
    e.em(I(IADD, 16, 16, 31, 0), 4)           # Bbase+SCR+8lane
    e.em(I(IAND, 15, 15, 18, 0), 4)
    e.em(I(IAND, 16, 16, 14, 0), 4)
    e.em(I(IOR, 28, 15, 16, 0), 6)
    # hi/lo output addresses (v26 / v25)
    _sel(e, 24, 0, 26)
    _sel(e, 24, K, 25)
    _sel(e, 24, 2 * K, 18)                    # a2 output addr (v18 mask no longer needed)
    # inv is replicated in A window at [2K+256 .. 2K+512): LD all lanes
    add_small_const(e, 15, 3 * K + 256)
    e.em(I(IADD, 15, 15, 31, 0), 4)
    e.em(LD(0, 27, 15, 0), 8)
    # second block input address = first + 512 B (avoid LD imm 128)
    add_small_const(e, 29, 512)
    e.em(I(IADD, 29, 29, 28, 0), 6)
    for b in range(2):
        areg = 28 if b == 0 else 29
        e.em(LD(0, 8, areg, 0), 4)
        e.em(LD(1, 9, areg, 1), 6)
        e.em((CVT16 | 8, 0x200 | 10), 6)
        e.em(A.mov3(11, 8, 0), 2); shr16(e, 11, gap=2)
        e.em((CVT16 | 11, 0x200 | 11), 6)
        e.em((CVT16 | 9, 0x200 | 12), 6)
        e.em(A.mov3(13, 9, 0), 2); shr16(e, 13, gap=2)
        e.em((CVT16 | 13, 0x200 | 13), 6)
        e.gap(4)
        for r in (10, 11, 12, 13):
            f32op(e, 'mul', r, r, 27, gap=6)
        for k, r in enumerate((10, 11, 12, 13)):
            t = 14 + k
            f32op(e, 'add', t, r, 21, gap=6)
            f32op(e, 'sub', t, t, 21, gap=6)
            f32op(e, 'sub', r, r, t, gap=6)
        for t in (14, 15, 16, 17):
            e.em(((0x07000000 | t) & 0xffffffff, (0x00000200 | t) & 0xffffffff), 6)
        e.em(((0x08000000 | (15 << 11) | 14) & 0xffffffff, (0x00000600 | 8) & 0xffffffff), 6)
        e.em(((0x42000000 | (16 << 11) | 8) & 0xffffffff, (0x00000600 | 9) & 0xffffffff), 6)
        e.em(((0x22000000 | (17 << 11) | 9) & 0xffffffff, (0x00080600 | 8) & 0xffffffff), 6)
        e.em(ST(0, 26, 8, 64 * b), 8)
        # lo: r=res*256 -> t=RN(r), r=res2
        for r in (10, 11, 12, 13):
            f32op(e, 'mul', r, r, 22, gap=6)
        for k, r in enumerate((10, 11, 12, 13)):
            t = 14 + k
            f32op(e, 'add', t, r, 21, gap=6)
            f32op(e, 'sub', t, t, 21, gap=6)
            f32op(e, 'sub', r, r, t, gap=6)
        for t in (14, 15, 16, 17):
            e.em(((0x07000000 | t) & 0xffffffff, (0x00000200 | t) & 0xffffffff), 6)
        e.em(((0x08000000 | (15 << 11) | 14) & 0xffffffff, (0x00000600 | 8) & 0xffffffff), 6)
        e.em(((0x42000000 | (16 << 11) | 8) & 0xffffffff, (0x00000600 | 9) & 0xffffffff), 6)
        e.em(((0x22000000 | (17 << 11) | 9) & 0xffffffff, (0x00080600 | 8) & 0xffffffff), 6)
        e.em(ST(0, 25, 8, 64 * b), 8)
        # a2 = RN(4*res2) in t14..17
        for r in (10, 11, 12, 13):
            f32op(e, 'mul', r, r, 19, gap=6)
        for k, r in enumerate((10, 11, 12, 13)):
            t = 14 + k
            f32op(e, 'add', t, r, 21, gap=6)
            f32op(e, 'sub', t, t, 21, gap=6)
        for t in (14, 15, 16, 17):
            e.em(((0x07000000 | t) & 0xffffffff, (0x00000200 | t) & 0xffffffff), 6)
        e.em(((0x08000000 | (15 << 11) | 14) & 0xffffffff, (0x00000600 | 8) & 0xffffffff), 6)
        e.em(((0x42000000 | (16 << 11) | 8) & 0xffffffff, (0x00000600 | 9) & 0xffffffff), 6)
        e.em(((0x22000000 | (17 << 11) | 9) & 0xffffffff, (0x00080600 | 8) & 0xffffffff), 6)
        e.em(ST(0, 18, 8, 64 * b), 8)
    return e.b


def templates(K):
    sk = A.Skeleton('bin')
    return (sk.words(sk.assemble(build_info(K))),
            sk.words(sk.assemble(build_quant(K))))


if __name__ == '__main__':
    for K in (1024, 2048, 3072):
        ib, qb = build_info(K), build_quant(K)
        ti, tq = templates(K)
        print(K, 'bucket', BUCKET[K] * 4, 'info', len(ib), len(ti),
              'quant', len(qb), len(tq))


def build_kernels(K):
    """Standalone VPU kernels (packed shape) for info and quant steps."""
    import own_multiadd as M
    ti, tq = templates(K)
    ki = M.build_packed_kernel_ext(BUCKET[K], ti)
    kq = M.build_packed_kernel_ext(BUCKET[K], tq)
    ki['name'] = 'own.a2.info.K%d' % K
    kq['name'] = 'own.a2.quant.K%d' % K
    return ki, kq
