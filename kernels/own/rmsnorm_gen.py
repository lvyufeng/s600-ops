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
