#!/usr/bin/env python3
"""Emit src/own/own_softmax.c -- fused causal-masked f32 row softmax.

One own VPU task per (T, kv_len-padded) matrix:
  scores_dev : f32 [T, Lpad] row-major, Lpad = next_pow2(kv_len) in {64..2048}
  probs_dev  : f32 [T, Lpad] row-major
  param_dev  : same size as scores/probs; per-16KiB-pass header words at
               pass_end - 1024 bytes, encoding
                 header = ((kv_len - 1) << 16) | ((past + pass_row_base) & 0xffff)

The kernel reads scores from B (buf1), reads the per-pass header from A
(buf0 = param), and writes probs to A (out buffer).  A pass's header sits in
the last 1 KiB chunk of the pass; calls 0..14 read it before call 15
overwrites that chunk with its output.  (The ACU executes the template's
calls in ascending order within a pass.)

Causal mask: allowed iff c <= past + r (and c < kv_len).  Masked scores are
set to -2^100 (finite, exp -> 0), so a valid row's max is always finite.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
import rmsnorm_gen as R  # noqa: E402
import own_multiadd as M  # noqa: E402
from rmsnorm_gen import (B, I, IC, SH, LD, ST, f32op, f32un, cvt,
                         CVT16, build_const_pair, U_S7, U_S3F, U_S2,
                         U_M1, U_S80, IADD, IMAX, IMIN, IMUL, ISUB, IAND, IOR,
                         IXOR, IASHR, ISHL, ISHR)
U_S1 = 7  # U[7] == 1

SCR = 0x3000  # word offset; per-call scratch bytes 0xC000+call_base .. +0x1FC


def EM(e, instr, gap=1):
    e.b.append(instr)
    e.gap(1)



def shift_right(e, dst, src, n, tmp=None):
    """dst = src >> n for non-negative src, using U shift-by-7/2/1."""
    cur = src
    first = True
    while n >= 7:
        d = dst if first else dst
        EM(e, IC(ISHR, d, cur, U_S7), 4)
        cur = d
        first = False
        n -= 7
    while n >= 2:
        EM(e, IC(ISHR, dst, cur, U_S2), 4)
        cur = dst
        first = False
        n -= 2
    while n >= 1:
        EM(e, IC(ISHR, dst, cur, U_S1), 4)
        cur = dst
        first = False
        n -= 1
    if first:
        # n == 0
        if dst != src:
            EM(e, I(IADD, dst, src, 8), 4)


def build_int(e, dst, val):
    """dst = val (non-negative < 2^31) via MSB-first shifts/adds."""
    EM(e, I(ISUB, dst, 2, 2), 4)
    bits = bin(val)[2:]
    for ch in bits:
        EM(e, IC(ISHL, dst, dst, U_S1), 4)
        if ch == '1':
            EM(e, IC(IADD, dst, dst, U_S1), 4)



def build_const_pair_z(e, dst, val16, scratch, zero_reg=8):
    """Same as rmsnorm_gen.build_const_pair but uses zero_reg as 0 instead
    of hard-coded v20 (which holds a data vector in gen_keep_row)."""
    r = scratch
    e.em(IC(IADD, r[0], zero_reg, U_S80), 4)
    e.em(IC(ISHL, r[2], r[0], U_S2), 4)
    e.em(IC(ISHL, r[4], r[2], U_S2), 4)
    e.em(IC(ISHL, r[6], r[4], U_S2), 4)
    e.em(I(IADD, r[1], r[0], r[0]), 4)
    e.em(I(IADD, r[3], r[2], r[2]), 4)
    e.em(I(IADD, r[5], r[4], r[4]), 4)
    sel = [k for k in range(7) if val16 & (0x80 << k)]
    assert sel and sum(0x80 << k for k in sel) == val16, hex(val16)
    cur = r[sel[0]]
    for k in sel[1:]:
        e.em(I(IADD, r[8], cur, r[k]), 4)
        cur = r[8]
    e.em(IC(ISHL, r[7], cur, U_S7), 4)
    e.em(IC(ISHL, r[7], r[7], U_S7), 4)
    e.em(IC(ISHL, r[7], r[7], U_S2), 4)
    e.em(I(IADD, dst, cur, r[7]), 4)



def mask_score(e, vscore, vcol, vthr, vmaskF, vtmp0, vtmp1, vtmp2):
    """vscore = vscore + (col > thr ? -2^100 : 0).  Clobbers temps."""
    # d = col - thr ; masked = (d-1)>=0 ? -1 : 0
    EM(e, I(ISUB, vtmp0, vcol, vthr), 4)
    EM(e, IC(ISUB, vtmp1, vtmp0, U_S1), 4)
    EM(e, IC(IASHR, vtmp1, vtmp1, U_S3F), 4)     # -1 if d <= 0 (allowed)
    EM(e, IC(IXOR, vtmp2, vtmp1, U_M1), 4)       # -1 if masked
    EM(e, I(IAND, vtmp0, vmaskF, vtmp2), 4)      # mask bits or 0
    f32op(e, 'add', vscore, vscore, vtmp0, gap=8)


def reduce_lanes(e, op, v, tmp):
    for code in (0x80, 0x40, 0x20, 0x10, 0x08):
        EM(e, SH(tmp, v, code, 0), 6)
        f32op(e, op, v, v, tmp)
    EM(e, SH(tmp, v, 0x00, 1), 6)
    f32op(e, op, v, v, tmp)


def reduce_lanes_st(e, op, v, tmp):
    """In-place lane reduce using only v and tmp (same as reduce_lanes)."""
    for code in (0x80, 0x40, 0x20, 0x10, 0x08):
        EM(e, SH(tmp, v, code, 0), 6)
        f32op(e, op, v, v, tmp)
    EM(e, SH(tmp, v, 0x00, 1), 6)
    f32op(e, op, v, v, tmp)


def broadcast_lane0(e, v, tmp, dst):
    EM(e, ST(0, 1, v, SCR + 63), 16)
    EM(e, LD(0, tmp, 1, SCR), 8)
    EM(e, SH(dst, tmp, 0x80, 1), 6)
    EM(e, SH(dst, dst, 0x80, 1), 8)


def gen_setup(e, T, Lpad, pass_size):
    """Emit common prologue; leaves:
       v7  = -2^100 f32 (mask value)
       v8  = 0
       v9  = lane index 0..63
       v10 = 64
       v17 = 1024
       v16 = B absolute row base address vector (B_base + row_off + 4l)
       v18 = row_off (call_base & row_mask)
       v12 = threshold (min(allowed, kv_len-1)) for this call's row
       v13 = kv_len - 1
       v14 = row local index within pass
    """
    R_bytes = Lpad * 4
    log2R = R_bytes.bit_length() - 1
    row_mask = (pass_size - R_bytes) if pass_size > R_bytes else 0
    header_off = pass_size - 1024

    EM(e, I(ISUB, 20, 2, 2), 4)                 # v20 = 0
    build_const_pair(e, 21, 0x3800, [22, 23, 24, 25, 26, 27, 28, 29, 30])
    cvt(e, CVT16, 21, 21)                      # f32 0.5
    f32op(e, 'add', 21, 21, 21)                # f32 1.0
    f32op(e, 'add', 21, 21, 21)                # f32 2.0
    f32op(e, 'mul', 23, 21, 21)                # 4
    f32op(e, 'mul', 24, 23, 23)                # 16
    f32op(e, 'mul', 25, 24, 24)                # 256
    f32op(e, 'mul', 26, 25, 25)                # 2^16
    f32op(e, 'mul', 27, 26, 26)                # 2^32
    f32op(e, 'mul', 28, 27, 27)                # 2^64
    f32op(e, 'mul', 29, 28, 27)                # 2^96
    f32op(e, 'mul', 29, 29, 24)                # 2^100
    f32op(e, 'sub', 28, 20, 29)                # v28 = -2^100 mask constant (v7 reserved; v28 safe)
    EM(e, I(ISUB, 8, 2, 2), 4)                  # v8 = 0
    # v10 = 64
    EM(e, IC(IADD, 10, 8, U_S80), 4)            # 128
    EM(e, IC(ISHR, 10, 10, U_S1), 4)            # 64
    # v17 = 1024
    EM(e, IC(IADD, 17, 8, U_S1), 4)             # 1
    EM(e, IC(ISHL, 17, 17, U_S7), 4)            # 128
    EM(e, IC(ISHL, 17, 17, U_S2), 4)            # 512
    EM(e, I(IADD, 17, 17, 17), 4)               # 1024
    # v18 = call_base = v1 & 0xFFFFFC00
    EM(e, IC(IADD, 20, 8, U_M1), 4)             # -1
    EM(e, IC(ISHL, 20, 20, U_S7), 4)
    EM(e, IC(ISHL, 20, 20, U_S2), 4)
    EM(e, I(IADD, 20, 20, 20), 4)               # 0xFFFFFC00
    EM(e, I(IAND, 18, 1, 20), 4)                # call_base
    EM(e, I(ISUB, 9, 1, 18), 4)                 # 4*lane
    EM(e, IC(ISHR, 9, 9, U_S2), 4)              # lane 0..63
    # ---- read pass header from A input (param) ----
    build_int(e, 21, header_off)               # v21 = header_off bytes
    EM(e, I(ISUB, 20, 1, 18), 4)                # A_base + 4*lane
    EM(e, IC(IADD, 24, 8, U_S1), 4)             # v24 = 1
    EM(e, IC(IADD, 25, 8, U_S1), 4)             # v25 = 1
    EM(e, IC(IADD, 26, 8, U_S1), 4)             # v26 = 1
    EM(e, I(IADD, 20, 20, 21), 4)               # A index for header word
    EM(e, LD(0, 22, 20, 0), 8)                  # v22 = header
    EM(e, I(IMUL, 24, 22, 24), 8)               # force ALU read of loaded v22
    broadcast_lane0(e, 24, 27, 30)             # v30 = header broadcast
    # v13 = header >> 16 = kv_len - 1 (already clamped)
    EM(e, IC(ISHR, 21, 30, U_S7), 4)
    EM(e, IC(ISHR, 21, 21, U_S7), 4)
    EM(e, IC(ISHR, 21, 21, U_S2), 4)
    EM(e, I(IADD, 13, 21, 8), 4)               # v13 = kv_len - 1
    # low16 mask -> allowed0
    EM(e, IC(IADD, 22, 8, U_M1), 4)
    EM(e, IC(ISHR, 22, 22, U_S7), 4)
    EM(e, IC(ISHR, 22, 22, U_S7), 4)
    EM(e, IC(ISHR, 22, 22, U_S2), 4)            # 0xFFFF
    EM(e, I(IAND, 23, 30, 22), 4)               # allowed0
    # row_off = call_base & row_mask
    build_int(e, 21, row_mask)
    EM(e, I(IAND, 18, 18, 21), 4)               # v18 = row_off
    # row_local = row_off >> log2R
    if log2R == 0:
        EM(e, I(IADD, 19, 8, 8), 4)             # 0
    else:
        shift_right(e, 19, 18, log2R)
    EM(e, I(IADD, 23, 23, 19), 4)               # allowed0 + row_local
    EM(e, I(IMIN, 12, 23, 13), 4)               # v12 = min(allowed, kv_len-1)
    # row B address = B_base + row_off + 4*lane = v5 - call_base + row_off
    EM(e, IC(ISHL, 20, 9, U_S2), 4)             # 4*lane
    EM(e, I(ISUB, 20, 1, 20), 4)                # call_base
    EM(e, I(ISUB, 16, 5, 20), 4)                # B_base + 4*lane
    EM(e, I(IADD, 16, 16, 18), 4)               # + row_off
    EM(e, I(IADD, 14, 19, 8), 4)                # v14 = row_local copy



# PRMT chain that packs 4 x s8 (one per 4-byte word, byte 0 of each) into a
# dense 64-word int8 vector in the order [w0,w1,w2,w3] of word j:
#   lo=s0,hi=s1 -> 0x08000000; P12; D
# After the chain, byte k of word j is s[k] of word j.
PRMT_P01 = 0x08000000
PRMT_P012 = 0x42000000
PRMT_D = 0x22000000


def emit_s8_vec4(e, s, t1, t2):
    """Pack 4 s8 vectors s[0..3] (byte0 of each word) into one dense
    int8 vector t1; t1 = 64 words = 256 bytes in column order
    4*j+0..3 -> s0[j], s1[j], s2[j], s3[j].  s[] are preserved."""
    e.em(((PRMT_P01 | (s[1] << 11) | s[0]) & 0xffffffff,
          (0x00000600 | t1) & 0xffffffff), 8)
    e.em(((PRMT_P012 | (s[2] << 11) | t1) & 0xffffffff,
          (0x00000600 | t2) & 0xffffffff), 8)
    e.em(((PRMT_D | (s[3] << 11) | t2) & 0xffffffff,
          (0x00080600 | t1) & 0xffffffff), 8)



def gen_keep_row(e, NV, word_off, vthr, vA_off, i8=False):
    """Process one row of NV 64-f32 vectors located at B word offset
    word_off relative to v5, writing to A at word offset vA_off (same).
    Uses v7 maskF, v8 zero, v9 lane, v10 64.
    Keeps vectors in v20..v23, uses v24..v31 as temps.
    """
    regs = [20, 21, 22, 23][:NV]
    # load + mask + max
    if not i8:
        EM(e, I(IADD, 11, 9, 8), 4)             # v11 = col = lane
        for j in range(NV):
            EM(e, LD(0, regs[j], 5, word_off + 0x40 * j), 8)
            mask_score(e, regs[j], 11, vthr, 28, 24, 25, 26)
            if j == 0:
                EM(e, A.mov3(14, regs[j], 0), 4)
            else:
                f32op(e, 'max', 14, 14, regs[j])
            EM(e, I(IADD, 11, 11, 10), 4)
    else:
        # i8: strided load so vector k lane j holds column 4*j+k; after the
        # same-lane PRMT pack the dense output bytes are in column order.
        EM(e, IC(ISHL, 11, 9, U_S2), 4)         # v11 = 4*lane
        EM(e, I(ISUB, 18, 5, 11), 4)            # B row base (lane-constant)
        EM(e, IC(ISHL, 19, 11, U_S2), 4)        # 16*lane
        EM(e, I(IADD, 18, 18, 19), 4)           # B row base + 16*lane
        for j in range(NV):
            EM(e, LD(0, regs[j], 18, j), 8)
            mask_score(e, regs[j], 11, vthr, 28, 24, 25, 26)
            if j == 0:
                EM(e, A.mov3(14, regs[j], 0), 4)
            else:
                f32op(e, 'max', 14, 14, regs[j])
            EM(e, IC(IADD, 11, 11, U_S1), 4)
    reduce_lanes(e, 'max', 14, 27)
    broadcast_lane0(e, 14, 27, 30)
    EM(e, A.mov3(14, 30, 0), 4)
    # exp + sum
    EM(e, I(IADD, 15, 8, 8), 4)                 # sum = 0
    for j in range(NV):
        f32op(e, 'sub', regs[j], regs[j], 14)
        f32un(e, 'exp', regs[j], regs[j], 16)
        if j == 0:
            EM(e, A.mov3(15, regs[j], 0), 4)
        else:
            f32op(e, 'add', 15, 15, regs[j])
    reduce_lanes(e, 'add', 15, 27)
    f32un(e, 'rec', 15, 15, 16)
    broadcast_lane0(e, 15, 27, 30)
    EM(e, A.mov3(15, 30, 0), 4)
    if not i8:
        # normalize + store (f32)
        for j in range(NV):
            f32op(e, 'mul', regs[j], regs[j], 15)
            EM(e, ST(0, 1, regs[j], vA_off + 0x40 * j), 8)
        return
    # ---- 2-term per-row int8 output (Lpad=256, NV==4) ----
    # Exponents in regs[] (max = 1, masked = 0).  Kernels outputs a sparse
    # 1 KiB block per row (row stride Lpad*4):
    #   [0..255]   hi dense int8   (u8-ish s8)
    #   [256..511] lo dense int8
    #   [512..767] prob_scale f32 repeated in every word (read +512)
    # with s_row = max_prob/32512 = inv_sum/32512,
    #   hi = round(exp*127), lo = round((exp*127 - hi)*256),
    #   reconstruction = s_row * (256*hi + lo).
    # Constants: v31=128, v29=1.0 ->127(v27), v26=1/256,
    #            v25=2^23 (magic round), v29=s_row.
    # Constants (v20..v23 are data; v15=inv_sum; v28=mask; v30=header).
    build_const_pair_z(e, 29, 0x3800, [11, 12, 14, 16, 17, 18, 19, 24, 25])
    cvt(e, CVT16, 29, 29)                        # v29 = 0.5
    EM(e, A.mov3(26, 29, 0), 4)                  # v26 = 0.5
    f32op(e, 'mul', 26, 26, 26)                  # 0.25
    f32op(e, 'mul', 26, 26, 26)                  # 2^-4
    f32op(e, 'mul', 26, 26, 26)                  # 2^-8 = 1/256
    f32op(e, 'add', 29, 29, 29)                  # v29 = 1.0
    EM(e, A.mov3(31, 29, 0), 4)
    for _ in range(7):
        f32op(e, 'add', 31, 31, 31)              # v31 = 128.0
    f32op(e, 'sub', 27, 31, 29)                  # v27 = 127.0
    # magic = 2^23 via squaring: 2,4,16,256,65536,*128
    f32op(e, 'add', 25, 29, 29)                  # 2
    f32op(e, 'mul', 24, 25, 25)                  # 4
    f32op(e, 'mul', 16, 24, 24)                  # 16
    f32op(e, 'mul', 17, 16, 16)                  # 256
    f32op(e, 'mul', 18, 17, 17)                  # 65536
    f32op(e, 'mul', 25, 18, 31)                  # 2^23
    f32un(e, 'rec', 29, 27, 16)                  # v29 = 1/127
    f32op(e, 'mul', 29, 15, 29)                  # inv_sum / 127
    f32op(e, 'mul', 29, 29, 26)                  # s_row = inv_sum/32512
    EM(e, A.mov3(26, 17, 0), 4)                  # v26 = 256.0
    lo_regs = [24, 14, 16, 17]
    for j in range(NV):
        f32op(e, 'mul', 11, regs[j], 27, 12)     # r = e*127
        f32op(e, 'add', 12, 11, 25, 12)          # r+magic
        f32op(e, 'sub', 12, 12, 25, 12)          # hi_f = round(r)
        f32op(e, 'sub', 11, 11, 12, 12)          # r-hi
        f32op(e, 'mul', 11, 11, 26, 12)          # lo_f = (r-hi)*256
        e.em(((0x07000000 | 12) & 0xffffffff,
              (0x00000200 | regs[j]) & 0xffffffff), 8)   # hi s8 -> regs[j]
        e.em(((0x07000000 | 11) & 0xffffffff,
              (0x00000200 | lo_regs[j]) & 0xffffffff), 8)   # lo s8 -> lo_regs[j]
    emit_s8_vec4(e, regs, 11, 12)
    EM(e, ST(0, 1, 11, vA_off), 8)               # hi dense 256B
    EM(e, ST(0, 1, 29, vA_off + 0x40), 8)        # s_row at +256B (+256..511)


    emit_s8_vec4(e, lo_regs, 11, 12)
    EM(e, ST(0, 1, 11, vA_off + 0x80), 8)        # lo dense 256B at +512B


def gen_body(T, Lpad, pass_size, i8=False):
    R_bytes = Lpad * 4
    e = B()
    gen_setup(e, T, Lpad, pass_size)
    build_int(e, 21, 16384 - 1024)             # v21 = header_off (keep v12)
    if R_bytes < 1024:
        # small-row mode: each call has RPC = 1024/R bytes rows, NV vectors
        RPC = 1024 // R_bytes
        NV = R_bytes // 256
        EM(e, IC(ISHL, 20, 9, U_S2), 4)         # 4*lane
        EM(e, I(ISUB, 20, 1, 20), 4)            # call_base = call_idx*1024
        shift_right(e, 24, 20, 10)              # v24 = call_idx (runtime)
        # allowed0 = header & 0xFFFF = past + token(pass row 0).
        EM(e, IC(IADD, 22, 8, U_M1), 4)
        EM(e, IC(ISHR, 22, 22, U_S7), 4)
        EM(e, IC(ISHR, 22, 22, U_S7), 4)
        EM(e, IC(ISHR, 22, 22, U_S2), 4)
        EM(e, I(IAND, 22, 30, 22), 4)           # v22 = allowed0
        for r in range(RPC):
            # predicate: active = (call_idx == r) ? -1 : 0
            if r == 0:
                EM(e, I(IADD, 25, 24, 8), 4)
            else:
                build_int(e, 26, 0x10000 - r)
                EM(e, I(IADD, 25, 24, 26), 4)
            EM(e, I(ISUB, 26, 8, 25), 4)        # -x
            EM(e, I(IOR, 26, 25, 26), 4)
            EM(e, IC(ISHR, 26, 26, U_S7), 4)
            EM(e, IC(ISHR, 26, 26, U_S7), 4)
            EM(e, IC(ISHR, 26, 26, U_S2), 4)    # 0/1
            EM(e, I(ISUB, 26, 8, 26), 4)        # 0/-1
            # threshold = token = allowed0 + r (clamped by kv-1)
            if r == 0:
                EM(e, I(IADD, 12, 22, 8), 4)
            else:
                build_int(e, 27, r)
                EM(e, I(IADD, 12, 22, 27), 4)
            EM(e, I(IMIN, 12, 12, 13), 4)
            # inactive -> -1 (all masked)
            EM(e, I(IADD, 27, 26, 8), 4)        # 0(active) or 1(inactive)
            EM(e, I(ISUB, 27, 8, 27), 4)        # 0 or -1
            EM(e, I(IOR, 12, 12, 27), 4)
            gen_keep_row(e, NV, r * (R_bytes // 4), 12, r * (R_bytes // 4), i8=i8)
        return e.b
    # multi-chunk mode (R_bytes >= 1024)
    C = R_bytes // 1024
    if C == 1:
        gen_keep_row(e, 4, 0, 12, 0, i8=i8)
        return e.b
    # C > 1: 3 passes over the row
    # Pass 1: max
    EM(e, A.mov3(14, 28, 0), 4)                 # v14 = maskF
    EM(e, I(IADD, 11, 9, 8), 4)                 # v11 = col = lane
    EM(e, I(IADD, 19, 16, 8), 4)                # v19 = scan addr
    for c in range(C):
        for j in range(4):
            EM(e, LD(0, 20, 19, 0x40 * j), 8)
            mask_score(e, 20, 11, 12, 28, 24, 25, 26)
            f32op(e, 'max', 14, 14, 20)
            EM(e, I(IADD, 11, 11, 10), 4)       # col += 64
        EM(e, I(IADD, 19, 19, 17), 4)           # addr += 1024
    reduce_lanes(e, 'max', 14, 27)
    broadcast_lane0(e, 14, 27, 30)
    EM(e, A.mov3(14, 30, 0), 4)
    # Pass 2: sum of exp(score - max)
    EM(e, I(IADD, 15, 8, 8), 4)                 # sum = 0
    EM(e, I(IADD, 11, 9, 8), 4)
    EM(e, I(IADD, 19, 16, 8), 4)
    for c in range(C):
        for j in range(4):
            EM(e, LD(0, 20, 19, 0x40 * j), 8)
            mask_score(e, 20, 11, 12, 28, 24, 25, 26)
            f32op(e, 'sub', 20, 20, 14)
            f32un(e, 'exp', 20, 20, 16)
            f32op(e, 'add', 15, 15, 20)
            EM(e, I(IADD, 11, 11, 10), 4)
        EM(e, I(IADD, 19, 19, 17), 4)
    reduce_lanes(e, 'add', 15, 27)
    f32un(e, 'rec', 15, 15, 16)
    broadcast_lane0(e, 15, 27, 30)
    EM(e, A.mov3(15, 30, 0), 4)
    # Pass 3: own chunk (B call-relative v5 -> A call-relative v1)
    # own chunk offset within the row = call_base & (R_bytes - 1), where
    # call_base = v1 - 4*lane.  col_base = offset >> 2.
    build_int(e, 21, R_bytes - 1)
    EM(e, IC(ISHL, 20, 9, U_S2), 4)             # 4*lane
    EM(e, I(ISUB, 20, 1, 20), 4)                # call_base
    EM(e, I(IAND, 20, 20, 21), 4)               # chunk offset within row
    EM(e, IC(ISHR, 20, 20, U_S2), 4)            # col_base = offset / 4
    EM(e, I(IADD, 11, 9, 20), 4)                # col = lane + own_col_base
    for j in range(4):
        EM(e, LD(0, 20, 5, 0x40 * j), 8)
        mask_score(e, 20, 11, 12, 28, 24, 25, 26)
        f32op(e, 'sub', 20, 20, 14)
        f32un(e, 'exp', 20, 20, 16)
        f32op(e, 'mul', 20, 20, 15)
        EM(e, ST(0, 1, 20, 0x40 * j), 8)
        EM(e, I(IADD, 11, 11, 10), 4)
    return e.b


# (T, Lpad, kind): kind 'bin<NN>' or 'packed<bucket>'
# For Lpad >= 1024 we slice the T=16 rows so each task's buffer stays
# <= 32 KiB (packed bucket 8192, 2 passes of 16 KiB); see wrapper.
CONFIGS = [
    # legacy per-head kernels (ordered first: own_sm_pick(T,Lpad) returns one)
    (16, 256, ('packed', 4096)),
    (16, 512, ('packed', 8192)),
    (16, 1024, ('packed', 8192)),
    (16, 2048, ('packed', 8192)),
    (1, 2048, ('packed', 2048)),
    # head-batched kernels: one 96 KiB task = 6 x 16 KiB passes
    (96, 256, ('packed', 24576)),
    (48, 512, ('packed', 24576)),
    (24, 1024, ('packed', 24576)),
    (12, 2048, ('packed', 24576)),
    # head-batched remainders (64 KiB bucket = 4 passes)
    (64, 256, ('packed', 16384)),
    (16, 1024, ('packed', 16384)),
]

# Head-batched int8-output variants (Lpad=256 only so far; one 16 KiB pass
# per task, so each call is exactly one C=1 row -> NV=4 vectors).
CONFIGS_I8 = [
    (96, 256, ('packed', 24576)),
    (64, 256, ('packed', 16384)),
    (16, 256, ('packed', 4096)),
]


def build(T, Lpad, kind, i8=False):
    if i8 and Lpad != 256:
        raise ValueError('i8 softmax only implemented for Lpad=256 (C=1)')
    if kind[0] == 'bin':
        shape = kind[1]
        R_bytes = Lpad * 4
        bs = T * R_bytes
        # derive pass_size from shape buffer
        pass_size = A.T.SHAPES[shape]['buf_size']
        assert pass_size == bs, (shape, pass_size, bs)
        sk = A.Skeleton('bin')
        tpl = sk.words(sk.assemble(gen_body(T, Lpad, pass_size, i8=i8)))
        k = R.build_kernel_big(shape, tpl, ro_off=0xC000) if A.TPL_OFF + len(tpl) > 0x8000 else R.build_kernel_big(shape, tpl)
    else:
        bucket = kind[1]
        bs = {2048: 8192, 4096: 16384, 8192: 32768, 16384: 65536, 24576: 98304}[bucket]
        pass_size = min(bs, 16384)
        sk = A.Skeleton('bin')
        tpl = sk.words(sk.assemble(gen_body(T, Lpad, pass_size, i8=i8)))
        k = M.build_packed_kernel_ext(bucket, tpl)
    k['T'] = T
    k['Lpad'] = Lpad
    k['bs'] = k['bufs'][0][1]
    k['i8'] = 1 if i8 else 0
    k['tag'] = 't%d_l%d_b%d%s' % (T, Lpad, k['bs'], '_i8' if i8 else '')
    k['name'] = 'own.softmax.%s.t%d.l%d.b%d' % ('i8' if i8 else 'f32', T, Lpad, k['bs'])
    return k


def emit_c(path):
    progs = []
    for T, Lpad, kind in CONFIGS:
        k = build(T, Lpad, kind)
        progs.append(k)
    for T, Lpad, kind in CONFIGS_I8:
        k = build(T, Lpad, kind, i8=True)
        progs.append(k)
    L = []
    L.append('/* Generated by kernels/own/own_softmax.py -- do not edit. */')
    L.append('#include "s600own_softmax.h"')
    L.append('#include <stdint.h>')
    L.append('#include <string.h>')
    L.append('#include "s600vpu.h"')
    L.append('')
    for k in progs:
        tag = k['tag']
        L.append('static const uint8_t own_sm_img_%s[%du] = {' % (tag, len(k['image'])))
        for i in range(0, len(k['image']), 16):
            L.append('    ' + ','.join('0x%02x' % b for b in k['image'][i:i+16]) + ',')
        L.append('};')
        L.append('static const uint8_t own_sm_blob_%s[%du] = {' % (tag, len(k['blob'])))
        for i in range(0, len(k['blob']), 16):
            L.append('    ' + ','.join('0x%02x' % b for b in k['blob'][i:i+16]) + ',')
        L.append('};')
        L.append('static const s600_buf_desc_t own_sm_bufs_%s[%du] = {' % (tag, len(k['bufs'])))
        for b in k['bufs']:
            L.append('    { %d, %du, %d },' % (b[0], b[1], b[2]))
        L.append('};')
        L.append('static const s600_patch_t own_sm_patches_%s[%du] = {' % (tag, len(k['patches'])))
        for p in k['patches']:
            L.append('    { %d, %d, %d, %d },' % p)
        L.append('};')
        L.append('static const s600_reloc_t own_sm_reloc_%s[%du] = {' % (tag, len(k['reloc'])))
        for r in k['reloc']:
            L.append('    { %du, %d },' % r)
        L.append('};')
        L.append('')
    L.append('typedef struct {')
    L.append('    int T, Lpad;')
    L.append('    size_t bs;')
    L.append('    int i8;')
    L.append('    const char *name;')
    L.append('    const uint8_t *image;')
    L.append('    size_t image_len;')
    L.append('    const uint8_t *blob;')
    L.append('    size_t blob_len;')
    L.append('    const s600_buf_desc_t *bufs;')
    L.append('    size_t nbufs;')
    L.append('    const s600_patch_t *patches;')
    L.append('    size_t npatches;')
    L.append('    const s600_reloc_t *reloc;')
    L.append('    size_t nreloc;')
    L.append('} own_sm_prog_t;')
    L.append('static const own_sm_prog_t own_sm_progs[] = {')
    for k in progs:
        tag = k['tag']
        L.append('    { %d, %d, %du, %d, "%s", own_sm_img_%s, %du, own_sm_blob_%s, %du,' % (k['T'], k['Lpad'], k['bs'], k['i8'], k['name'], tag, len(k['image']), tag, len(k['blob'])))
        L.append('      own_sm_bufs_%s, %du, own_sm_patches_%s, %du, own_sm_reloc_%s, %du },' % (tag, len(k['bufs']), tag, len(k['patches']), tag, len(k['reloc'])))
    L.append('};')
    L.append('')
    L.append('static const own_sm_prog_t *own_sm_pick(int T, int Lpad)')
    L.append('{')
    L.append('    size_t i;')
    L.append('    for (i = 0; i < sizeof(own_sm_progs)/sizeof(own_sm_progs[0]); ++i)')
    L.append('        if (own_sm_progs[i].T == T && own_sm_progs[i].Lpad == Lpad) return &own_sm_progs[i];')
    L.append('    return NULL;')
    L.append('}')
    L.append('')
    L.append('static const own_sm_prog_t *own_sm_pick_bs(int Lpad, size_t bs, int i8)')
    L.append('{')
    L.append('    size_t i;')
    L.append('    for (i = 0; i < sizeof(own_sm_progs)/sizeof(own_sm_progs[0]); ++i)')
    L.append('        if (own_sm_progs[i].i8 == (i8 ? 1 : 0) && own_sm_progs[i].Lpad == Lpad && own_sm_progs[i].bs == bs) return &own_sm_progs[i];')
    L.append('    return NULL;')
    L.append('}')
    L.append('')
    L.append('int s600_own_softmax_pad_len(int kv_len)')
    L.append('{')
    L.append('    int p = 256;')
    L.append('    if (kv_len <= 0) return 0;')
    L.append('    if (kv_len > 2048) return 0;')
    L.append('    while (p < kv_len) p <<= 1;')
    L.append('    return p;')
    L.append('}')
    L.append('')
    L.append('int s600_own_softmax_make(int T, int kv_len, s600_kernel_t *out, uint8_t *img)')
    L.append('{')
    L.append('    int Lpad = (T == 1) ? 2048 : s600_own_softmax_pad_len(kv_len);')
    L.append('    const own_sm_prog_t *p = own_sm_pick(T, Lpad);')
    L.append('    if (!p || !out || !img) return -1;')
    L.append('    memset(img, 0, S600_VPU_IMAGE_LEN);')
    L.append('    memcpy(img, p->image, p->image_len);')
    L.append('    memset(out, 0, sizeof(*out));')
    L.append('    out->name = p->name;')
    L.append('    out->blob = p->blob;')
    L.append('    out->blob_len = p->blob_len;')
    L.append('    out->image = img;')
    L.append('    out->image_len = p->image_len;')
    L.append('    out->bufs = p->bufs;')
    L.append('    out->nbufs = p->nbufs;')
    L.append('    out->patches = p->patches;')
    L.append('    out->npatches = p->npatches;')
    L.append('    out->reloc = p->reloc;')
    L.append('    out->nreloc = p->nreloc;')
    L.append('    return 0;')
    L.append('}')
    L.append('')
    # fill_param and run/available are emitted from a static wrapper below
    wrap = open(os.path.join(HERE, 'own_softmax_wrap.inc')).read()
    L.append(wrap)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')
    return len(progs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emit-c', default=os.path.join(HERE, '..', '..', 'src', 'own', 'own_softmax.c'))
    a = ap.parse_args()
    n = emit_c(a.emit_c)
    print('emitted %d softmax variants -> %s' % (n, a.emit_c))


if __name__ == '__main__':
    main()
