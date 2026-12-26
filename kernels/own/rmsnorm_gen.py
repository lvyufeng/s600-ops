#!/usr/bin/env python3
"""rmsnorm_f16 VPU body generator (own kernel, no hbdk).

  y[i] = x[i] * rstd * w[i],  rstd = 1 / sqrt(mean(x^2) + eps)
all f16 (f16x2 lanes).  D in {128, 256, 512, 1024}.

Primitives (see REPORT.md):
  * SHUFFLE_D16_dn_imm: word-granular shift with per-32-word-half clamp,
    imm=(0x10<<24)|(half<<8)|(b1<<8)|src, op=0x3a000e00|dst.
    b1 = 0x08,0x10,0x20,0x40,0x80 -> shifts 1,2,4,8,16 words.
    half=0: each half shifts within itself; half=1: both halves read the
    high half (out[j] = in[32 + min((j%32)+shift, 31)]).
  * broadcast word0: ST reg to [base]+(W+63), LD from [base]+W -> word0 lands
    at word63; two SH(...,0x80,half=1) broadcast word63 to all 64 words.
  * int ALU opcodes: add 00 max 08 min 0c mul 10 sub 14 and 42 or 44 xor 46
    ashr 4a shl 4c shr 4e ; imm bit21 = U[idx] const operand (32-bit word).
    f16x2 ops use bit29 + b1=0x80|nib.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402

SLOTB = A.SLOTB
IADD, IMAX, IMIN, IMUL, ISUB, IAND, IOR, IXOR, IASHR, ISHL, ISHR = (
    0x00, 0x08, 0x0C, 0x10, 0x14, 0x42, 0x44, 0x46, 0x4A, 0x4C, 0x4E)
# U[] (shape cmd 0xF0016000+4k) indices for bin shapes
U_ZERO, U_S7, U_S3F, U_S2, U_M1, U_S80 = 0, 1, 2, 3, 11, 12
U_S1 = 7                     # U[7] == 1 (default U-reg table)

EPS_F16 = 0x0400          # 2^-14 (smallest normal f16) ~6.1e-5
INVD = {128: 0x2000,      # 2^-7
        256: 0x1C00,      # 2^-8
        512: 0x1800,      # 2^-9
        1024: 0x1400}     # 2^-10


def I(code, dst, ra, rb, slot=0):
    return (((rb << 11) | ra) & 0xFFFFFFFF,
            (0x40000000 | (SLOTB[slot] << 16) | (code << 8) | dst) & 0xFFFFFFFF)


def IC(code, dst, ra, uidx, slot=0):
    return ((0x00200000 | (uidx << 11) | ra) & 0xFFFFFFFF,
            (0x40000000 | (SLOTB[slot] << 16) | (code << 8) | dst) & 0xFFFFFFFF)


def SH(dst, src, b1, half=0):
    imm = (0x10 << 24) | ((0x100 if half else 0) << 8) | (b1 << 8) | src
    return (imm & 0xFFFFFFFF, (0x3A000E00 | dst) & 0xFFFFFFFF)


def LD(slot, dst, addr, off=0):
    return ((((off & 0xFFFF) << 16) | addr) & 0xFFFFFFFF,
            ((SLOTB[slot] << 24) | 0x4400 | dst) & 0xFFFFFFFF)


def ST(slot, addr, src, off=0):
    return ((((off & 0xFFFF) << 16) | src) & 0xFFFFFFFF,
            (0x4600 | addr) & 0xFFFFFFFF)


class B:
    def __init__(self):
        self.b = []

    def raw(self, instr):
        self.b.append(instr)

    def gap(self, n):
        for i in range(n):
            self.b.append(A.nop(i % 4))

    def em(self, instr, gap=4):
        self.b.append(instr)
        self.gap(gap)


def build_const_pair(e, dst, val16, scratch):
    """emit int-ops building f16x2 word {val16,val16} in dst.

    Uses scratch[0..8]; val16 must be representable as sum of 0x80<<k.
    """
    r = scratch
    e.em(IC(IADD, r[0], 20, U_S80), 4)         # 0x80
    e.em(IC(ISHL, r[2], r[0], U_S2), 4)        # 0x200
    e.em(IC(ISHL, r[4], r[2], U_S2), 4)        # 0x800
    e.em(IC(ISHL, r[6], r[4], U_S2), 4)        # 0x2000
    e.em(I(IADD, r[1], r[0], r[0]), 4)         # 0x100
    e.em(I(IADD, r[3], r[2], r[2]), 4)         # 0x400
    e.em(I(IADD, r[5], r[4], r[4]), 4)         # 0x1000
    sel = [k for k in range(7) if val16 & (0x80 << k)]
    assert sel and sum(0x80 << k for k in sel) == val16, hex(val16)
    cur = r[sel[0]]
    for k in sel[1:]:
        e.em(I(IADD, r[8], cur, r[k]), 4)
        cur = r[8]
    e.em(IC(ISHL, r[7], cur, U_S7), 4)
    e.em(IC(ISHL, r[7], r[7], U_S7), 4)
    e.em(IC(ISHL, r[7], r[7], U_S2), 4)        # <<16
    e.em(I(IADD, dst, cur, r[7]), 4)


def gen_body(D, cross_call, scale_mode='A'):
    nch = D // 128
    assert nch in (1, 2, 4, 8), nch
    e = B()
    SCR = [16, 17, 18, 19, 21, 22, 23, 26, 27]   # 9 scratch regs (const build)

    # address word offsets.
    # single-call: A base = 0, B base = byte 0x4000 = word 0x1000.
    # 2-call (D=1024): same code must address the whole row from call 2 whose
    # A/B stream bases are +0x400 bytes; word_off is a signed 16-bit word
    # offset added to the stream base modulo 64KB, so 0xFF00+0x40*k lands on
    # row word 0x40*k in call 2 and on 0xFC00+... / 0x000+... in call 1.
    if cross_call:
        off_x = lambda k: (0xFF00 + 0x40 * k) & 0xFFFF
        off_w = lambda k: (0xFF00 + 0x40 * k) & 0xFFFF
        SCRW = 0x3E00                     # broadcast scratch (high L1, safe)
    else:
        off_x = lambda k: 0x40 * k
        off_w = lambda k: 0x40 * k
        SCRW = 0x3E00                     # broadcast scratch (high L1, safe)

    # ---- zero reg + constants
    e.em(I(ISUB, 20, 2, 2), 4)                       # v20 = 0 (ALU zero)
    build_const_pair(e, 25, EPS_F16, SCR)            # v25 = eps word
    build_const_pair(e, 24, INVD[D], SCR)            # v24 = 1/D word
    if cross_call:
        # mask = ashr(v1<<21, 0x3f): v1 word0 = 0 (call1) / 0x400 (call2)
        e.em(IC(ISHL, 21, 1, U_S7), 4)
        e.em(IC(ISHL, 21, 21, U_S7), 4)
        e.em(IC(ISHL, 21, 21, U_S7), 4)
        e.em(IC(IASHR, 22, 21, U_S3F), 4)            # v22 = mask 0 / -1
        e.em(IC(IXOR, 23, 22, U_M1), 4)              # v23 = ~mask
        e.em(A.mov3(21, 22, 0), 4)                   # v21 = mask
        e.em(A.mov3(22, 23, 0), 4)                   # v22 = notmask
        mask_r, nmask_r = 21, 22
    else:
        mask_r = nmask_r = None

    # ---- sum of squares over all chunks -> v28 (word0 pair)
    acc = None
    for g in range(0, nch, 4):
        m = min(4, nch - g)
        for s in range(m):
            e.raw(LD(s, 8 + s, 1, off_x(g + s)))
        e.gap(8)
        for s in range(m):
            e.raw(A.binop('mul', 16 + s, 8 + s, 8 + s, slot=s, f16=True))
        e.gap(4)
        if m == 1:
            comb = 16
        elif m == 2:
            e.em(A.binop('add', 16, 16, 17, slot=0, f16=True), 4)
            comb = 16
        else:
            e.raw(A.binop('add', 16, 16, 17, slot=0, f16=True))
            e.raw(A.binop('add', 18, 18, 19, slot=1, f16=True))
            e.gap(4)
            e.em(A.binop('add', 16, 16, 18, slot=0, f16=True), 4)
            comb = 16
        if acc is None:
            if comb != 28:
                e.em(A.mov3(28, comb, 0), 4)
            acc = 28
        else:
            e.em(A.binop('add', acc, acc, comb, slot=0, f16=True), 4)

    # ---- tree reduce v28 across words (shift 16,8,4,2,1) + block1 add
    for code in (0x80, 0x40, 0x20, 0x10, 0x08):
        e.em(SH(29, acc, code, 0), 6)
        e.em(A.binop('add', acc, acc, 29, slot=0, f16=True), 4)
    e.em(SH(29, acc, 0x00, 1), 6)                    # word0 = word32
    e.em(A.binop('add', acc, acc, 29, slot=0, f16=True), 4)

    # ---- horizontal add of the two f16 lanes in each word: swap halves
    e.em(IC(ISHR, 29, acc, U_S7), 0)
    e.em(IC(ISHL, 30, acc, U_S7), 0)
    e.gap(2)
    e.em(IC(ISHR, 29, 29, U_S7), 0)
    e.em(IC(ISHL, 30, 30, U_S7), 0)
    e.gap(2)
    e.em(IC(ISHR, 29, 29, U_S2), 0)
    e.em(IC(ISHL, 30, 30, U_S2), 0)
    e.gap(4)
    e.em(I(IOR, 29, 29, 30), 4)                      # swapped word
    e.em(A.binop('add', acc, acc, 29, slot=0, f16=True), 4)  # word0 = total
    e.gap(4)

    # ---- rstd = rec(sqrt(mean + eps))
    e.em(A.binop('mul', acc, acc, 24, slot=0, f16=True), 4)
    e.em(A.binop('add', acc, acc, 25, slot=0, f16=True), 4)
    e.em(A.unary('sqrt', acc, acc, slot=0, f16=True), 12)
    e.em(A.unary('rec', acc, acc, slot=0, f16=True), 12)

    # ---- broadcast word0 -> all lanes: ST at [1]+(W+63), LD [1]+W, 2x SH16
    e.em(ST(0, 1, acc, SCRW + 63), 16)
    e.em(LD(0, 29, 1, SCRW), 8)
    e.em(SH(30, 29, 0x80, 1), 6)
    e.em(SH(30, 30, 0x80, 1), 8)

    # ---- scale: y = (x * rstd) * w  (group of 4); cross-call: select x in call1
    for g in range(0, nch, 4):
        m = min(4, nch - g)
        if scale_mode == 'A':
            for s in range(m):
                e.raw(LD(s, 8 + s, 1, off_x(g + s)))
                e.raw(LD(s, 12 + s, 5, off_w(g + s)))
        elif scale_mode == 'B':
            for s in range(m):
                e.raw(LD(s, 8 + s, 1, off_x(g + s)))
            for s in range(m):
                e.raw(LD(s, 12 + s, 5, off_w(g + s)))
        else:
            for s in range(m):
                e.raw(LD(s, 8 + s, 1, off_x(g + s)))
                e.raw(LD(s, 12 + s, 5, off_w(g + s)))
        e.gap(8 if scale_mode != 'C' else 16)
        for s in range(m):
            e.raw(A.binop('mul', 16 + s, 8 + s, 30, slot=s, f16=True))
        e.gap(4)
        for s in range(m):
            e.raw(A.binop('mul', 16 + s, 16 + s, 12 + s, slot=s, f16=True))
        e.gap(4)
        if cross_call:
            for s in range(m):
                e.raw(I(IAND, 16 + s, 16 + s, mask_r))
            for s in range(m):
                e.raw(I(IAND, 8 + s, 8 + s, nmask_r))
            e.gap(4)
            for s in range(m):
                e.raw(I(IOR, 16 + s, 16 + s, 8 + s))
            e.gap(4)
        for s in range(m):
            e.raw(ST(s, 1, 16 + s, off_x(g + s)))
        e.gap(8)
    return e.b


def build_kernel_big(shape, tpl, ro_off=0x8000):
    """build_kernel with the template allowed to extend past RODATA_OFF."""
    import struct
    sh = A.T.SHAPES[shape]
    assert A.TPL_OFF + len(tpl) <= ro_off
    ro = A.G.build_rodata(sh)
    assert ro_off + len(ro) <= A.IMG_LEN, (hex(ro_off), len(ro))
    text = A.G.build_acu_text(sh["text"], A.CMD_OFF)
    cmd = A.G.build_cmd(sh["cmd"], A.TPL_OFF)
    img = bytearray(A.IMG_LEN)
    img[A.TEXT_OFF:A.TEXT_OFF + len(text)] = text
    img[A.CMD_OFF:A.CMD_OFF + len(cmd)] = cmd
    img[A.TPL_OFF:A.TPL_OFF + len(tpl)] = tpl
    img[ro_off:ro_off + len(ro)] = ro
    reloc = []
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", text, i * 8)
        if opw == 0xF8C10001 and (imm >> 28) == 1:
            reloc.append((A.TEXT_OFF + i * 8, 0))
    for i in range(len(cmd) // 8):
        reg, _v = struct.unpack_from("<II", cmd, i * 8)
        if reg == 0xF0003048:
            reloc.append((A.CMD_OFF + i * 8 + 4, 0))
        elif reg == 0xF000401C:
            reloc.append((A.CMD_OFF + i * 8 + 4, 1))
    reloc.sort()
    blob, patches = A.G.build_blob(
        nbuf=sh["nbuf"], buf_size=sh["buf_size"],
        text_delta=A.TEXT_OFF, rodata_delta=ro_off,
        text_size=len(sh["text"]), rodata_size=sh["ro_words"] * 4)
    bufs = [(i, sh["buf_size"], 2 if i == sh["nbuf"] - 1 else 1)
            for i in range(sh["nbuf"])]
    return dict(image=bytes(img), blob=blob, patches=patches, reloc=reloc,
                bufs=bufs, shape=shape, n=sh["n"])


def build_rmsnorm_kernel(D, shape):
    sk = A.Skeleton('bin')
    cross = (D == 1024)
    body = gen_body(D, cross)
    tpl = sk.words(sk.assemble(body))
    k = build_kernel_big(shape, tpl)
    k['cap'] = D
    k['name'] = 'own.rmsnorm.%d' % D
    return k


if __name__ == '__main__':
    import json
    OUT = os.path.join(HERE, 'build', 'rmsnorm_p')
    os.makedirs(OUT, exist_ok=True)
    SHAPES = {128: 'bin256', 512: 'bin256', 1024: 'bin512'}
    names = []
    for D, sh in SHAPES.items():
        k = build_rmsnorm_kernel(D, sh)
        nm = 'rms%d' % D
        A.write_pack(os.path.join(OUT, nm + '.pack'), k)
        names.append((nm, D, sh, len(k['image'])))
        print(nm, 'shape', sh, 'img', len(k['image']))
    with open(os.path.join(OUT, 'batch.txt'), 'w') as f:
        for nm, D, sh, _ in names:
            f.write('%s/%s.pack %s/%s.out %s/%s_x.bin %s/%s_w.bin\n'
                    % (OUT, nm, OUT, nm, OUT, nm, OUT, nm))


# ---------------------------------------------------------------------------
# multi-row D=128 body: each ACU call processes 4 rows (one row per chunk of
# 128 f16 = 0x40 words).  Row r is entirely inside chunk r, so the body is
# call-agnostic: it works for rows=4 (bin256, 1 call), rows=8 (bin512, 2
# calls, base +0x400B per call = next 4 rows) and rows=16 (bin1024, 4 calls).
# ---------------------------------------------------------------------------
def gen_body_rows128():
    e = B()
    SCR = [16, 17, 18, 19, 21, 22, 23, 26, 27]
    e.em(I(ISUB, 20, 2, 2), 4)                       # v20 = 0
    build_const_pair(e, 25, EPS_F16, SCR)            # v25 = eps
    build_const_pair(e, 24, INVD[128], SCR)          # v24 = 1/128
    # load the 4 rows of x
    for s in range(4):
        e.raw(LD(s, 8 + s, 1, 0x40 * s))
    e.gap(8)
    # squares: v16+s = x_s^2
    for s in range(4):
        e.raw(A.binop('mul', 16 + s, 8 + s, 8 + s, slot=s, f16=True))
    e.gap(4)
    for r in range(4):
        acc = 16 + r
        # tree reduce across words
        for code in (0x80, 0x40, 0x20, 0x10, 0x08):
            e.em(SH(29, acc, code, 0), 6)
            e.em(A.binop('add', acc, acc, 29, slot=0, f16=True), 4)
        e.em(SH(29, acc, 0x00, 1), 6)
        e.em(A.binop('add', acc, acc, 29, slot=0, f16=True), 4)
        # horizontal add of the two f16 lanes
        e.em(IC(ISHR, 29, acc, U_S7), 0)
        e.em(IC(ISHL, 30, acc, U_S7), 0)
        e.gap(2)
        e.em(IC(ISHR, 29, 29, U_S7), 0)
        e.em(IC(ISHL, 30, 30, U_S7), 0)
        e.gap(2)
        e.em(IC(ISHR, 29, 29, U_S2), 0)
        e.em(IC(ISHL, 30, 30, U_S2), 0)
        e.gap(4)
        e.em(I(IOR, 29, 29, 30), 4)
        e.em(A.binop('add', acc, acc, 29, slot=0, f16=True), 4)
        e.gap(4)
        # rstd = rec(sqrt(mean + eps))
        e.em(A.binop('mul', acc, acc, 24, slot=0, f16=True), 4)
        e.em(A.binop('add', acc, acc, 25, slot=0, f16=True), 4)
        e.em(A.unary('sqrt', acc, acc, slot=0, f16=True), 12)
        e.em(A.unary('rec', acc, acc, slot=0, f16=True), 12)
        # broadcast word0 -> all 64 words in v30
        e.em(ST(0, 1, acc, 0x3E00 + 63), 16)
        e.em(LD(0, 29, 1, 0x3E00), 8)
        e.em(SH(30, 29, 0x80, 1), 6)
        e.em(SH(30, 30, 0x80, 1), 8)
        # scale row r: v16 = (x_r * rstd) * w_r
        e.raw(LD(0, 12, 5, 0x40 * r))
        e.gap(8)
        e.em(A.binop('mul', 16, 8 + r, 30, slot=0, f16=True), 4)
        e.em(A.binop('mul', 16, 16, 12, slot=0, f16=True), 4)
        e.em(ST(0, 1, 16, 0x40 * r), 8)
    return e.b


def build_rmsnorm_rows_kernel(rows, shape):
    sk = A.Skeleton('bin')
    body = gen_body_rows128()
    tpl = sk.words(sk.assemble(body))
    k = build_kernel_big(shape, tpl)
    k['d'] = 128
    k['rows'] = rows
    k['cap'] = 128 * rows
    k['name'] = 'own.rmsnorm.d128.r%d' % rows
    return k


# ---------------------------------------------------------------------------
# f32-accumulating rmsnorm: sum(x^2), mean, +eps=1e-6, sqrt, rec and the
# weight multiply all in f32; only one f16 rounding on output (matches
# torch's f32 RMSNorm closely).  CVT_FP16_FP32 converts the *even* f16 lanes
# of a register to 64 f32 words; odd lanes are reached by shifting the f16
# word right 16 bits first.  CVT_FP32_FP16 puts the f16 result in the low
# half of each word; the odd result is shifted left 16 and ORed in.
# ---------------------------------------------------------------------------
CVT16 = 0x32800000      # imm base: f16 (even lanes) -> f32
CVT32 = 0x2B000000      # imm base: f32 -> f16 (low half of each word)


def f32op(e, op, dst, ra, rb, gap=6):
    e.em(A.binop(op, dst, ra, rb, slot=0, f16=False), gap)


def f32un(e, op, dst, src, gap=16):
    e.em(A.unary(op, dst, src, slot=0, f16=False), gap)


def cvt(e, base, dst, src, gap=8):
    e.em(((base | src) & 0xFFFFFFFF, (0x200 | dst) & 0xFFFFFFFF), gap)


def em_shr16(e, reg):
    """reg >>= 16 (per 32-bit word, logical)."""
    e.em(IC(ISHR, reg, reg, U_S7), 2)
    e.em(IC(ISHR, reg, reg, U_S7), 2)
    e.em(IC(ISHR, reg, reg, U_S2), 2)


def em_shl16(e, reg):
    e.em(IC(ISHL, reg, reg, U_S7), 2)
    e.em(IC(ISHL, reg, reg, U_S7), 2)
    e.em(IC(ISHL, reg, reg, U_S2), 2)


def f32_consts(e, D):
    """Build f32 1/D (v26) and eps=1e-6 (v27).  Clobbers v12..v19, v20..v25,
    v28..v31 (and needs v2/v20 for the f16 constant helper)."""
    e.em(I(ISUB, 20, 2, 2), 4)                       # v20 = 0
    build_const_pair(e, 24, 0x3800, [16, 17, 18, 19, 21, 22, 23, 26, 27])  # 0.5 f16x2
    cvt(e, CVT16, 12, 24)                            # v12 = f32 0.5
    f32op(e, 'mul', 13, 12, 12)                      # h2  = 2^-2
    f32op(e, 'mul', 14, 13, 13)                      # h4
    f32op(e, 'mul', 15, 14, 14)                      # h8
    f32op(e, 'mul', 16, 15, 15)                      # h16
    f32op(e, 'mul', 17, 16, 14)                      # h20 = 2^-20
    f32op(e, 'add', 18, 12, 12)                      # one = 1.0
    # 1/D
    if D == 128:
        f32op(e, 'mul', 19, 14, 13)                  # 2^-6
        f32op(e, 'mul', 26, 19, 12)                  # 2^-7
    elif D == 256:
        e.em(A.mov3(26, 15, 0), 4)
    elif D == 512:
        f32op(e, 'mul', 26, 15, 12)                  # 2^-9
    else:
        f32op(e, 'mul', 26, 15, 13)                  # 2^-10
    # eps = f32(1e-6) = 2^-20 * (1 + 2^-5 + 2^-6 + 2^-10 + 2^-11 + 2^-13
    #   + 2^-14 + 2^-15 + 2^-16 + ...)  (mantissa 0x0637bd; terms <= 2^-16
    #   kept -> eps = 1.0000001e-6, relative error < 1e-6)
    f32op(e, 'mul', 19, 13, 12)                      # h3  = 2^-3
    f32op(e, 'mul', 22, 14, 12)                      # h5
    f32op(e, 'add', 28, 18, 22)                      # 1 + h5
    f32op(e, 'mul', 22, 14, 13)                      # h6
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 23, 15, 13)                      # h10
    f32op(e, 'add', 28, 28, 23)
    f32op(e, 'mul', 22, 23, 12)                      # h11
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 22, 15, 14)                      # h12
    f32op(e, 'mul', 22, 22, 12)                      # h13
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 22, 15, 14)                      # h12
    f32op(e, 'mul', 22, 22, 13)                      # h14
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 23, 15, 14)                      # h12
    f32op(e, 'mul', 23, 23, 19)                      # h15 = h12*h3
    f32op(e, 'add', 28, 28, 23)
    f32op(e, 'add', 28, 28, 16)                      # + h16
    f32op(e, 'mul', 27, 17, 28)                      # eps


def f32_mask(e):
    """cross-call mask into v24 (mask, -1 in call2) / v25 (~mask)."""
    e.em(IC(ISHL, 29, 1, U_S7), 4)
    e.em(IC(ISHL, 29, 29, U_S7), 4)
    e.em(IC(ISHL, 29, 29, U_S7), 4)
    e.em(IC(IASHR, 30, 29, U_S3F), 4)
    e.em(IC(IXOR, 29, 30, U_M1), 4)
    e.em(A.mov3(24, 30, 0), 4)
    e.em(A.mov3(25, 29, 0), 4)


def f32_row_sum(e, off, addr=1):
    """v28 = sum_{i<128} x[i]^2 (f32) for the row at stream-A word off."""
    e.em(LD(0, 8, addr, off), 8)
    cvt(e, CVT16, 16, 8)                     # E = even lanes
    em_shr16(e, 8)                           # x >>= 16
    cvt(e, CVT16, 17, 8)                     # O = odd lanes
    f32op(e, 'mul', 16, 16, 16)
    f32op(e, 'mul', 17, 17, 17)
    f32op(e, 'add', 16, 16, 17)


def f32_accum(e, first):
    if first:
        e.em(A.mov3(28, 16, 0), 4)
    else:
        f32op(e, 'add', 28, 28, 16)


def f32_reduce_rstd(e, D, scrw=0x3E00):
    """v28 word0 sum -> v30 = broadcast f32 rstd (all 64 words)."""
    for code in (0x80, 0x40, 0x20, 0x10, 0x08):
        e.em(SH(29, 28, code, 0), 6)
        f32op(e, 'add', 28, 28, 29)
    e.em(SH(29, 28, 0x00, 1), 6)
    f32op(e, 'add', 28, 28, 29)
    f32op(e, 'mul', 28, 28, 26)              # mean
    f32op(e, 'add', 28, 28, 27)              # mean + eps
    f32un(e, 'sqrt', 28, 28, 16)
    f32un(e, 'rec', 28, 28, 16)
    e.em(ST(0, 1, 28, scrw + 63), 16)
    e.em(LD(0, 29, 1, scrw), 8)
    e.em(SH(30, 29, 0x80, 1), 6)
    e.em(SH(30, 30, 0x80, 1), 8)


def f32_scale_row(e, off_x, off_w, cross, keep_x_reg=None):
    """v20 = packed f16 y for one row; v30 holds f32 rstd broadcast."""
    e.em(LD(0, 8, 1, off_x), 8)
    if cross:
        e.em(A.mov3(10, 8, 0), 4)            # keep x f16 for select
    cvt(e, CVT16, 16, 8)                     # E_x
    em_shr16(e, 8)
    cvt(e, CVT16, 17, 8)                     # O_x
    e.em(LD(0, 9, 5, off_w), 8)
    cvt(e, CVT16, 18, 9)                     # E_w
    em_shr16(e, 9)
    cvt(e, CVT16, 19, 9)                     # O_w
    f32op(e, 'mul', 16, 16, 30)
    f32op(e, 'mul', 16, 16, 18)
    f32op(e, 'mul', 17, 17, 30)
    f32op(e, 'mul', 17, 17, 19)
    cvt(e, CVT32, 20, 16)                    # even -> low half
    cvt(e, CVT32, 21, 17)                    # odd  -> low half
    em_shl16(e, 21)
    e.em(I(IOR, 20, 20, 21), 4)
    if cross:
        e.em(I(IAND, 20, 20, 24), 4)
        e.em(I(IAND, 10, 10, 25), 4)
        e.em(I(IOR, 20, 20, 10), 6)
    e.em(ST(0, 1, 20, off_x), 8)


def gen_body_f32(D, cross_call):
    nch = D // 128
    e = B()
    f32_consts(e, D)
    if cross_call:
        f32_mask(e)
    off = (lambda k: (0xFF00 + 0x40 * k) & 0xFFFF) if cross_call \
        else (lambda k: 0x40 * k)
    # sum of squares (serial over chunks)
    for k in range(nch):
        f32_row_sum(e, off(k))
        f32_accum(e, k == 0)
    f32_reduce_rstd(e, D)
    # scale
    for k in range(nch):
        f32_scale_row(e, off(k), off(k), cross_call)
    return e.b


def _shl_n(e, reg, n, gap=2):
    """reg <<= n using default U shifts (7 at U[1], 2 at U[3], 1 at U[7])."""
    for step, uidx in ((7, 1), (2, 3), (1, 7)):
        while n >= step:
            e.em(IC(ISHL, reg, reg, uidx, 0), gap)
            n -= step


def f32_scale_calc(e, ax, bx, off, outreg):
    """Packed f16 y = x*rstd*w for one 128-element chunk; uses v8..v10,16..21."""
    e.em(LD(0, 8, ax, off), 8)
    cvt(e, CVT16, 16, 8)
    em_shr16(e, 8)
    cvt(e, CVT16, 17, 8)
    e.em(LD(0, 9, bx, off), 8)
    cvt(e, CVT16, 18, 9)
    em_shr16(e, 9)
    cvt(e, CVT16, 19, 9)
    f32op(e, 'mul', 16, 16, 30)
    f32op(e, 'mul', 16, 16, 18)
    f32op(e, 'mul', 17, 17, 30)
    f32op(e, 'mul', 17, 17, 19)
    cvt(e, CVT32, outreg, 16)
    cvt(e, CVT32, 21, 17)
    em_shl16(e, 21)
    e.em(I(IOR, outreg, outreg, 21), 4)


def gen_body_f32_row2(D=1024):
    """Safe 2-call (bin512) rmsnorm for D=1024 f16 with NO out-of-buffer I/O.

    Every call computes the full row from L1 bases p0/q0 = stream base + 4*lane
    (v1 - call_base, v5 - call_base) and p1/q1 = p0+1024, i.e. all loads stay
    inside [0, 2048) of the declared A/B buffers.  It then writes only its own
    1 KB half (call0 = first half, call1 = second half) via the normal C port
    store at off 0..192 words, so no ST wraps into the other call's slice.
    """
    assert D == 1024
    e = B()
    f32_consts(e, D)
    f32_mask(e)                                 # v24 = 0/-1 (odd call), v25 = ~v24
    # call_base = v1 & ~0x3FF (broadcast), p0=4*lane, q0=4*lane, p1/q1=+1024
    e.em(IC(IADD, 22, 20, U_M1, 0), 4)          # v22 = -1
    _shl_n(e, 22, 10)                           # 0xFFFFFC00
    e.em(I(IAND, 23, 1, 22, 0), 4)              # v23 = call_base
    e.em(I(ISUB, 22, 1, 23, 0), 6)              # v22 = p0 (A base + 4*lane)
    e.em(I(ISUB, 23, 5, 23, 0), 6)              # v23 = q0 (B base + 4*lane)
    e.em(IC(IADD, 14, 20, U_S1, 0), 4)          # v14 = 1
    _shl_n(e, 14, 10)                           # v14 = 1024
    e.em(I(IADD, 15, 23, 14, 0), 6)             # v15 = q1 = q0 + 1024
    e.em(I(IADD, 14, 22, 14, 0), 6)             # v14 = p1 = p0 + 1024
    # sum of squares over all 8 chunks (first half p0/q0, second p1/q1)
    for k in range(4):
        f32_row_sum(e, 0x40 * k, addr=22)
        f32_accum(e, k == 0)
    for k in range(4):
        f32_row_sum(e, 0x40 * k, addr=14)
        f32_accum(e, False)
    f32_reduce_rstd(e, D)                       # v30 = rstd broadcast
    # scale: compute both global halves, select this call's half, store 1 KB
    for k in range(4):
        f32_scale_calc(e, 22, 23, 0x40 * k, 12)  # y0 (global first half)
        f32_scale_calc(e, 14, 15, 0x40 * k, 13)  # y1 (global second half)
        e.em(I(IAND, 20, 12, 25, 0), 4)          # y0 & ~mask (keep on call0)
        e.em(I(IAND, 21, 13, 24, 0), 4)          # y1 & mask  (keep on call1)
        e.em(I(IOR, 20, 20, 21, 0), 6)
        e.em(ST(0, 1, 20, 0x40 * k), 8)
    return e.b


def gen_body_rows128_f32():
    """D=128, 4 rows per ACU call (row r at word off 0x40*r)."""
    e = B()
    f32_consts(e, 128)
    for r in range(4):
        f32_row_sum(e, 0x40 * r)
        f32_accum(e, True)
        f32_reduce_rstd(e, 128)
        f32_scale_row(e, 0x40 * r, 0x40 * r, False)
    return e.b


def build_rmsnorm_f32_kernel(D, shape):
    sk = A.Skeleton('bin')
    body = gen_body_f32(D, D == 1024)
    tpl = sk.words(sk.assemble(body))
    k = build_kernel_big(shape, tpl)
    k['d'] = D
    k['rows'] = 1
    k['cap'] = D
    k['name'] = 'own.rmsnorm.f32.d%d' % D
    return k


def build_rmsnorm_rows128_f32_kernel(rows, shape):
    sk = A.Skeleton('bin')
    body = gen_body_rows128_f32()
    tpl = sk.words(sk.assemble(body))
    k = build_kernel_big(shape, tpl)
    k['d'] = 128
    k['rows'] = rows
    k['cap'] = 128 * rows
    k['name'] = 'own.rmsnorm.f32.d128.r%d' % rows
    return k
