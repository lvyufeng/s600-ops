#!/usr/bin/env python3
"""own_multiadd.py -- multi-row f16 residual add (D=1024) and (experimental)
fused add+RMSNorm for S600 own VPU kernels.

Emits src/own/own_multiadd.c.

Multi-row add:
  h[r][i] = f16(x[r][i] + residual[r][i])   (bit-exact f16 add)
  D = 1024 f16 = 2048 B per row.  Every buffer is rows*2048 B:
    buf0 = x (in)  buf1 = residual (in)  buf2 = h (out)
  rows = 1  -> bin512  (2048 B/buf, 2 chunks)
  rows = 2  -> bin1024 (4096 B/buf, 4 chunks)
  rows = 4  -> packed binary.mul bucket 2048 ( 8192 B/buf)
  rows = 8  -> packed binary.mul bucket 4096 (16384 B/buf)
  rows = 16 -> packed binary.mul bucket 8192 (32768 B/buf)
  rows = 32 -> packed binary.mul bucket 16384 (65536 B/buf)
  The body processes one 1024 B block per template iteration (4 x 64-word
  slots), so the same body works on all shapes / packed bases.

This file is self-contained: only own_asm is imported (not any file that
the `isa` developer may be editing concurrently).
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402

# ---------------------------------------------------------------- primitives
SLOTB = A.SLOTB
IADD, IMAX, IMIN, IMUL, ISUB, IAND, IOR, IXOR, IASHR, ISHL, ISHR = (
    0x00, 0x08, 0x0C, 0x10, 0x14, 0x42, 0x44, 0x46, 0x4A, 0x4C, 0x4E)
U_ZERO, U_S7, U_S3F, U_S2, U_M1, U_S80 = 0, 1, 2, 3, 11, 12
U_S1 = 7
U_S4000 = 10
U_0F00 = 4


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


def build_kernel_big(shape, tpl, ro_off=0x8000):
    """Copy of rmsnorm_gen.build_kernel_big (self-contained)."""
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


CVT16 = 0x32800000          # f16 (even lanes) -> f32
CVT32 = 0x2B000000          # f32 -> f16 (low half of each word)


def em_shr16(e, reg):
    e.em(IC(ISHR, reg, reg, U_S7), 2)
    e.em(IC(ISHR, reg, reg, U_S7), 2)
    e.em(IC(ISHR, reg, reg, U_S2), 2)


def em_shl16(e, reg):
    e.em(IC(ISHL, reg, reg, U_S7), 2)
    e.em(IC(ISHL, reg, reg, U_S7), 2)
    e.em(IC(ISHL, reg, reg, U_S2), 2)


def f32op(e, op, dst, ra, rb, gap=6):
    e.em(A.binop(op, dst, ra, rb, slot=0, f16=False), gap)


def f32un(e, op, dst, src, gap=16):
    e.em(A.unary(op, dst, src, slot=0, f16=False), gap)


def cvt(e, base, dst, src, gap=8):
    e.em(((base | src) & 0xFFFFFFFF, (0x200 | dst) & 0xFFFFFFFF), gap)


def build_const_pair(e, dst, val16, scratch):
    """f16x2 constant helper copied from rmsnorm_gen (val16 replicated)."""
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


def f32_consts(e, D):
    """Build v26 = f32 1/D and v27 = f32 eps 1e-6 (full 64-word vectors).
    Copy of rmsnorm_gen.f32_consts; leaves v20 = 0, clobbers v12..v19,
    v21..v25, v28..v31."""
    e.em(I(ISUB, 20, 2, 2), 4)                       # v20 = 0
    build_const_pair(e, 24, 0x3800, [16, 17, 18, 19, 21, 22, 23, 26, 27])
    cvt(e, CVT16, 12, 24)                            # f32 0.5
    f32op(e, 'mul', 13, 12, 12)                      # 2^-2
    f32op(e, 'mul', 14, 13, 13)                      # 2^-4
    f32op(e, 'mul', 15, 14, 14)                      # 2^-8
    f32op(e, 'mul', 16, 15, 15)                      # 2^-16
    f32op(e, 'mul', 17, 16, 14)                      # 2^-20
    f32op(e, 'add', 18, 12, 12)                      # 1.0
    if D == 128:
        f32op(e, 'mul', 19, 14, 13)
        f32op(e, 'mul', 26, 19, 12)
    elif D == 256:
        e.em(A.mov3(26, 15, 0), 4)
    elif D == 512:
        f32op(e, 'mul', 26, 15, 12)
    else:
        f32op(e, 'mul', 26, 15, 13)                  # 2^-10
    f32op(e, 'mul', 19, 13, 12)                      # h3
    f32op(e, 'mul', 22, 14, 12)                      # h5
    f32op(e, 'add', 28, 18, 22)
    f32op(e, 'mul', 22, 14, 13)                      # h6
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 23, 15, 13)                      # h10
    f32op(e, 'add', 28, 28, 23)
    f32op(e, 'mul', 22, 23, 12)                      # h11
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 22, 15, 14)
    f32op(e, 'mul', 22, 22, 12)                      # h13
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 22, 15, 14)
    f32op(e, 'mul', 22, 22, 13)                      # h14
    f32op(e, 'add', 28, 28, 22)
    f32op(e, 'mul', 23, 15, 14)
    f32op(e, 'mul', 23, 23, 19)                      # h15
    f32op(e, 'add', 28, 28, 23)
    f32op(e, 'add', 28, 28, 16)                      # + h16
    f32op(e, 'mul', 27, 17, 28)                      # eps


# ===========================================================================
# 1. multi-row f16 add
# ===========================================================================
def gen_body_add():
    """4 x 64-word slots = 1024 B per template iteration."""
    e = B()
    for s in range(4):
        off = 0x40 * s
        # issue the two loads back-to-back, then add/store; slots are
        # independent so 4 slots hide the LD/ALU/ST latencies acceptably.
        e.raw(LD(s, 8 + s, 1, off))        # x chunk (A stream)
        e.raw(LD(s, 12 + s, 5, off))       # residual chunk (B stream)
    e.gap(10)
    for s in range(4):
        e.raw(A.binop('add', 16 + s, 8 + s, 12 + s, slot=s, f16=True))
    e.gap(10)
    for s in range(4):
        e.raw(ST(s, 1, 16 + s, 0x40 * s))
    e.gap(8)
    return e.b


ADD_TPL = A.Skeleton('bin').words(A.Skeleton('bin').assemble(gen_body_add()))

ADD_BUCKETS = [
    (1, ("shape", "bin512")),
    (2, ("shape", "bin1024")),
    (4, ("packed", 2048)),
    (8, ("packed", 4096)),
    (16, ("packed", 8192)),
    (32, ("packed", 16384)),
]


def build_add_rows_kernel(rows, spec):
    kind, arg = spec
    if kind == "shape":
        k = build_kernel_big(arg, ADD_TPL)
    else:
        k = A.build_packed_kernel(arg, ADD_TPL)
    k["rows"] = rows
    k["d"] = 1024
    k["name"] = "own.add_rows.r%d" % rows
    k["kind"] = "add"
    return k


# ===========================================================================
# 2. fused add + RMSNorm (rows=1/2/4/8/16, D=1024) -- self-contained per call
# ===========================================================================
# Per-row layout (4096 B per row; buffers are rows*4096 B):
#   buf0: per row [ x (1024 f16 = 2048 B) | residual (1024 f16 = 2048 B) ]
#   buf1: w (2048 B) repeated 2*rows times (w_lo, w_hi alternating)
#   buf2: per row [ h (1024 f16 = 2048 B) | y (1024 f16 = 2048 B) ]
# rows=1: bin1024 (4 calls); rows=2/4/8/16: packed binary.mul buckets
# 2048/4096/8192/16384.  Buffers >16 KB are processed in 16 KB passes
# (16 chunks = 4 rows) by the ACU; within each pass v1 resets to 0 and v5
# to 0x4000 (A base=0, B base=0x4000).
#
# Each ACU call recomputes the WHOLE row: it reads all four input chunks
# from absolute L1 addresses (row base + 0/0x100/0x200/0x300 words) and
# computes h0=x0+r0, h1=x1+r1, so there is NO cross-call L1 handoff at all.
# Call k writes its own A chunk (offset 0):
#   k%4=0 (even, phase h): h_lo   k%4=1 (odd, phase h): h_hi
#   k%4=2 (even, phase y): y_lo   k%4=3 (odd, phase y): y_hi
# where the target half is selected by call parity (v1 bit10), h vs y by
# call%4>=2 (v1 bit11), and the row inside the 16 KB pass by v1&0xF000.
def build_kernel_custom(shape, tpl, ro_off=0x9000, img_len=0xC000):
    sh = A.T.SHAPES[shape]
    assert A.TPL_OFF + len(tpl) <= ro_off, (hex(A.TPL_OFF + len(tpl)), hex(ro_off))
    ro = A.G.build_rodata(sh)
    assert ro_off + len(ro) <= img_len, (hex(ro_off), len(ro), hex(img_len))
    text = A.G.build_acu_text(sh["text"], A.CMD_OFF)
    cmd = A.G.build_cmd(sh["cmd"], A.TPL_OFF)
    img = bytearray(img_len)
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


def build_packed_kernel_ext(base_bucket, tpl, base_op="binary.mul"):
    """Append the template after the captured image (extend image_len).
    Used for the rows=2/4/8/16 fused add_rmsnorm: the captured images of
    buckets 2048/4096/8192/16384 have only ~1.5-3.8 KB of free space,
    less than the 15.3 KB template.  All captured text/cmd/blob offsets
    stay valid; cmd template-PC fields are repointed to the new template
    offset."""
    import vpu_progs as P
    b = P.PROGS[base_op]
    v = b["buckets"][base_bucket]
    img = bytearray(A.lz4_decompress(b["img_lz4"], b["img_total"]))
    sl = bytearray(img[v["off"]:v["off"] + v["img_len"]])
    cmds = A._find_cmds(sl)
    assert cmds, "no cmd found"
    new_off = (len(sl) + 0xFF) & ~0xFF
    new_len = (new_off + len(tpl) + 0xFF) & ~0xFF
    if new_len > 0x28000:
        raise RuntimeError("image too large: %#x" % new_len)
    sl.extend(bytearray(new_len - len(sl)))
    for cs in cmds:
        struct.pack_into("<I", sl, cs + 0x14, 0x10000000 | (new_off >> 4))
        struct.pack_into("<I", sl, cs + 0x24, 0x01000000 | (new_off >> 8))
    sl[new_off:new_off + len(tpl)] = tpl
    bufs = [tuple(x) for x in v["bufs"]]
    assert len(bufs) == 3, bufs
    return dict(image=bytes(sl), blob=v["blob"], patches=v["patches"],
                reloc=v["reloc"], bufs=bufs, base=(base_op, base_bucket),
                n=base_bucket * 2)


def gen_body_add_rmsnorm():
    """One body for rows=1/2/4/8/16 (D=1024).

    Large packed buckets (buffer > 16 KB) are processed by the ACU in
    16 KB passes / 16 chunks each; within every pass the A stream base v1
    resets to 0 and the B stream base v5 resets to 0x4000 (L1 A base = 0,
    B base = 0x4000; verified by L1 probe).  A pass therefore holds exactly
    4 rows (4 * 4096 B) at L1 0..0x3FFF, so the row offset inside the row
    is always `v1_base & 0xF000` (0, 0x1000, 0x2000, 0x3000) regardless of
    the global row / pass index.  This body does not need to know the pass
    index at all: absolute L1 reads use row_offset, and output stores use
    v1 call-relative (the ACU drains each pass to its own slice of buf2).
    """
    e = B()
    # v26 = 1/1024 f32, v27 = eps f32; v20 = 0
    f32_consts(e, 1024)
    # v17 = absolute L1 word-address vector (word j at byte 4j):
    # broadcast v1 word0 with the shuffle trick then subtract from v1.
    # Broadcast scratch offsets relative to v1 (call-relative).  The low
    # address range 0x2000..0x3FFF turned out to be unsafe (a board run with
    # SCRV=0x800/WB=0x880 produced wrong rstd), so use high L1.  For every
    # pass, call base is 0..0x3C00 (16 chunks), B occupies 0x4000..0x7FFF;
    # SCRV slots are call_base+0xC000 (0xC000..0xFDF8, disjoint per chunk)
    # and WB slots are row*0x1000 + 0xC200..0xC3F8 (rows 0..3), no overlap.
    SCRV = 0x3000
    e.em(ST(0, 1, 1, SCRV + 63), 16)
    e.em(LD(0, 29, 1, SCRV), 8)
    e.em(SH(30, 29, 0x80, 1), 6)
    e.em(SH(30, 30, 0x80, 1), 8)
    e.em(I(ISUB, 17, 1, 30), 6)              # v17[j] = 4j
    # Row offset inside the 4-row (16 KB) pass = v30 & 0xF000:
    #   v20 = 0; v20 += 0xf00; <<2; <<2 -> 0xF000; & v30; v17 += v20
    e.em(I(ISUB, 20, 2, 2), 4)               # v20 = 0
    e.em(IC(IADD, 20, 20, U_0F00), 4)        # 0xf00
    e.em(IC(ISHL, 20, 20, U_S2), 4)          # 0x3c00
    e.em(IC(ISHL, 20, 20, U_S2), 4)          # 0xf000
    e.em(I(IAND, 20, 30, 20), 4)             # 0/0x1000/0x2000/0x3000
    e.em(I(IADD, 17, 17, 20), 6)             # v17 = row_base_addr + 4j
    # phase mask v10 = (call>=2) ? -1 : 0  (bit 11 of v1 word0 = 0x400*call)
    e.em(IC(ISHL, 10, 1, U_S7), 4)
    e.em(IC(ISHL, 10, 10, U_S7), 4)
    e.em(IC(ISHL, 10, 10, U_S2), 4)
    e.em(IC(ISHL, 10, 10, U_S2), 4)
    e.em(IC(ISHL, 10, 10, U_S2), 4)          # << 20
    e.em(IC(IASHR, 10, 10, U_S3F), 4)        # sign fill
    # odd mask v11 = (call&1) ? -1 : 0 (bit 10)
    e.em(IC(ISHL, 11, 1, U_S7), 4)
    e.em(IC(ISHL, 11, 11, U_S7), 4)
    e.em(IC(ISHL, 11, 11, U_S7), 4)          # << 21
    e.em(IC(IASHR, 11, 11, U_S3F), 4)
    e.em(IC(IXOR, 12, 11, U_M1), 4)          # even mask = ~odd

    h0 = [8, 9, 13, 14]
    h1 = [15, 16, 18, 19]
    tmp = [21, 22, 23, 24]
    # h0 = x0 + r0 ; h1 = x1 + r1  (absolute L1 chunks 0,2 and 1,3)
    for j in range(4):
        e.raw(LD(j & 3, h0[j], 17, 0x000 + 0x40 * j))
    for j in range(4):
        e.raw(LD(j & 3, tmp[j], 17, 0x200 + 0x40 * j))
    e.gap(10)
    for j in range(4):
        e.raw(A.binop('add', h0[j], h0[j], tmp[j], slot=j, f16=True))
    e.gap(10)
    for j in range(4):
        e.raw(LD(j & 3, h1[j], 17, 0x100 + 0x40 * j))
    for j in range(4):
        e.raw(LD(j & 3, tmp[j], 17, 0x300 + 0x40 * j))
    e.gap(10)
    for j in range(4):
        e.raw(A.binop('add', h1[j], h1[j], tmp[j], slot=j, f16=True))
    e.gap(10)
    # sum of squares over h0 + h1 (f32); h regs are f16-rounded sums
    first = True
    for h in h0 + h1:
        e.em(A.mov3(20, h, 0), 4)
        cvt(e, CVT16, 22, h)                 # E
        em_shr16(e, 20)
        cvt(e, CVT16, 23, 20)                # O
        f32op(e, 'mul', 22, 22, 22)
        f32op(e, 'mul', 23, 23, 23)
        f32op(e, 'add', 22, 22, 23)
        if first:
            e.em(A.mov3(28, 22, 0), 4)
            first = False
        else:
            f32op(e, 'add', 28, 28, 22)
    for code in (0x80, 0x40, 0x20, 0x10, 0x08):
        e.em(SH(29, 28, code, 0), 6)
        f32op(e, 'add', 28, 28, 29)
    e.em(SH(29, 28, 0x00, 1), 6)
    f32op(e, 'add', 28, 28, 29)
    f32op(e, 'mul', 28, 28, 26)              # mean
    f32op(e, 'add', 28, 28, 27)              # + eps
    f32un(e, 'sqrt', 28, 28, 16)
    f32un(e, 'rec', 28, 28, 16)
    # broadcast word0 -> v30 using absolute scratch (row_base + 0xC200)
    WB = 0x3080
    e.em(ST(0, 17, 28, WB + 63), 16)
    e.em(LD(0, 29, 17, WB), 8)
    e.em(SH(30, 29, 0x80, 1), 6)
    e.em(SH(30, 30, 0x80, 1), 8)
    # per 128-f16 chunk: select target h half, compute y = h*rstd*w, select
    # h vs y by phase, store to this call's A chunk.
    for j in range(4):
        off = 0x40 * j
        e.em(I(IAND, 21, h0[j], 12), 4)      # h0 & even
        e.em(I(IAND, 25, h1[j], 11), 4)      # h1 & odd
        e.em(I(IOR, 21, 21, 25), 4)          # v21 = h_sel
        e.em(LD(0, 24, 5, off), 8)           # w chunk (call-relative B)
        e.em(A.mov3(20, 21, 0), 4)
        cvt(e, CVT16, 22, 21)                # E_h
        em_shr16(e, 20)
        cvt(e, CVT16, 23, 20)                # O_h
        e.em(A.mov3(20, 24, 0), 4)
        cvt(e, CVT16, 29, 24)                # E_w
        em_shr16(e, 20)
        cvt(e, CVT16, 31, 20)                # O_w
        f32op(e, 'mul', 22, 22, 30, gap=8)
        f32op(e, 'mul', 23, 23, 30, gap=8)
        f32op(e, 'mul', 22, 22, 29, gap=8)
        f32op(e, 'mul', 23, 23, 31, gap=8)
        cvt(e, CVT32, 24, 22)
        cvt(e, CVT32, 25, 23)
        em_shl16(e, 25)
        e.em(I(IOR, 24, 24, 25), 6)          # v24 = y f16
        e.em(I(IXOR, 25, 21, 24), 4)
        e.em(I(IAND, 25, 25, 10), 4)
        e.em(I(IXOR, 21, 21, 25), 4)         # v21 = phase ? y : h_sel
        e.em(ST(0, 1, 21, off), 8)
    return e.b


_ARM_BUCKET = {1: None, 2: 2048, 4: 4096, 8: 8192, 16: 16384}


def build_add_rmsnorm_kernel(rows):
    assert rows in _ARM_BUCKET
    sk = A.Skeleton('bin')
    body = gen_body_add_rmsnorm()
    tpl = sk.words(sk.assemble(body))
    if rows == 1:
        k = build_kernel_custom("bin1024", tpl, ro_off=0x9000, img_len=0xC000)
    else:
        k = build_packed_kernel_ext(_ARM_BUCKET[rows], tpl)
    k["rows"] = rows
    k["d"] = 1024
    k["name"] = "own.add_rmsnorm.r%d" % rows
    k["kind"] = "arm"
    k["nbody"] = len(body)
    k["tpl_len"] = len(tpl)
    return k


# ===========================================================================
# emit
# ===========================================================================
def emit_prog_tables(progs, L, carr, pfx):
    for k in progs:
        tag = k["tag"]
        carr("uint8_t", "%s_img_%s" % (pfx, tag), list(k["image"]), lambda x: "0x%02x" % x)
        carr("uint8_t", "%s_blob_%s" % (pfx, tag), list(k["blob"]), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t %s_bufs_%s[%d] = {" % (pfx, tag, len(k["bufs"])))
        for (idx, size, usage) in k["bufs"]:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        if k["patches"]:
            L.append("static const s600_patch_t %s_patches_%s[%d] = {" % (pfx, tag, len(k["patches"])))
            for (kind, off, buf, delta) in k["patches"]:
                L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
            L.append("};")
        else:
            L.append("#define %s_patches_%s NULL" % (pfx, tag))
        if k["reloc"]:
            L.append("static const s600_reloc_t %s_reloc_%s[%d] = {" % (pfx, tag, len(k["reloc"])))
            for (off, kind) in k["reloc"]:
                L.append("    { %du, %du }," % (off, kind))
            L.append("};")
        else:
            L.append("#define %s_reloc_%s NULL" % (pfx, tag))
        L.append("")


def emit_c(path):
    add_progs = []
    for rows, spec in ADD_BUCKETS:
        k = build_add_rows_kernel(rows, spec)
        k["tag"] = "r%d" % rows
        add_progs.append(k)
    arm_progs = []
    for r in (1, 2, 4, 8, 16):
        arm = build_add_rmsnorm_kernel(r)
        arm["tag"] = "r%d" % r
        arm_progs.append(arm)

    L = []
    L.append("/* Generated by kernels/own/own_multiadd.py -- do not edit by hand.")
    L.append(" * Multi-row f16 residual add (D=1024) and fused add+RMSNorm.")
    L.append(" * Self-reversed encoding; no hbdk / hbm / x86 data. */")
    L.append('#include "s600own_multiadd.h"')
    L.append('#include "s600ops.h"')
    L.append('#include "s600vpu.h"')
    L.append('#include <string.h>')
    L.append("")

    def carr(ctype, name, items, fmt):
        L.append("static const %s %s[%d] = {" % (ctype, name, len(items)))
        line = "    "
        for it in items:
            s = fmt(it) + ", "
            if len(line) + len(s) > 84:
                L.append(line.rstrip())
                line = "    "
            line += s
        if line.strip():
            L.append(line.rstrip())
        L.append("};")

    emit_prog_tables(add_progs, L, carr, "own_madd")
    emit_prog_tables(arm_progs, L, carr, "own_arm")

    L.append("typedef struct {")
    L.append("    int rows;")
    L.append("    const char *name;")
    L.append("    const uint8_t *image;")
    L.append("    size_t image_len;")
    L.append("    const uint8_t *blob;")
    L.append("    size_t blob_len;")
    L.append("    const s600_buf_desc_t *bufs;")
    L.append("    size_t nbufs;")
    L.append("    const s600_patch_t *patches;")
    L.append("    size_t npatches;")
    L.append("    const s600_reloc_t *reloc;")
    L.append("    size_t nreloc;")
    L.append("} own_madd_prog_t;")
    L.append("")
    L.append("static const own_madd_prog_t own_madd_progs[] = {")
    for k in add_progs:
        tag = k["tag"]
        L.append('    { %d, "%s", own_madd_img_%s, %du, own_madd_blob_%s, %du,'
                 % (k["rows"], k["name"], tag, len(k["image"]), tag, len(k["blob"])))
        L.append("      own_madd_bufs_%s, %du, own_madd_patches_%s, %du, own_madd_reloc_%s, %du },"
                 % (tag, len(k["bufs"]), tag, len(k["patches"]), tag, len(k["reloc"])))
    L.append("};")
    L.append("")
    L.append("static const own_madd_prog_t *own_madd_pick(int rows)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(own_madd_progs) / sizeof(own_madd_progs[0]); ++i)")
    L.append("        if (own_madd_progs[i].rows == rows) return &own_madd_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_add_rows_bufsize(int rows)")
    L.append("{")
    L.append("    const own_madd_prog_t *p = own_madd_pick(rows);")
    L.append("    return p ? (size_t)p->bufs[0].size : 0;")
    L.append("}")
    L.append("")
    L.append("int s600_own_add_rows_make(int rows, s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    const own_madd_prog_t *p = own_madd_pick(rows);")
    L.append("    if (!p || !out || !img) return -1;")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, p->image, p->image_len);")
    L.append("    memset(out, 0, sizeof(*out));")
    L.append("    out->name = p->name;")
    L.append("    out->blob = p->blob;")
    L.append("    out->blob_len = p->blob_len;")
    L.append("    out->image = img;")
    L.append("    out->image_len = p->image_len;")
    L.append("    out->bufs = p->bufs;")
    L.append("    out->nbufs = p->nbufs;")
    L.append("    out->patches = p->patches;")
    L.append("    out->npatches = p->npatches;")
    L.append("    out->reloc = p->reloc;")
    L.append("    out->nreloc = p->nreloc;")
    L.append("    return 0;")
    L.append("}")
    L.append("")
    L.append("int s600_own_add_rows(int rows, s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    return s600_own_add_rows_make(rows, out, img);")
    L.append("}")
    L.append("")
    # fused add_rmsnorm table / API
    L.append("static const own_madd_prog_t own_arm_progs[] = {")
    for k in arm_progs:
        tag = k["tag"]
        L.append('    { %d, "%s", own_arm_img_%s, %du, own_arm_blob_%s, %du,'
                 % (k["rows"], k["name"], tag, len(k["image"]), tag, len(k["blob"])))
        L.append("      own_arm_bufs_%s, %du, own_arm_patches_%s, %du, own_arm_reloc_%s, %du },"
                 % (tag, len(k["bufs"]), tag, len(k["patches"]), tag, len(k["reloc"])))
    L.append("};")
    L.append("")
    L.append("static const own_madd_prog_t *own_arm_pick(int rows)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(own_arm_progs) / sizeof(own_arm_progs[0]); ++i)")
    L.append("        if (own_arm_progs[i].rows == rows) return &own_arm_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_add_rmsnorm_rows_bufsize(int rows)")
    L.append("{")
    L.append("    const own_madd_prog_t *p = own_arm_pick(rows);")
    L.append("    return p ? (size_t)p->bufs[0].size : 0;")
    L.append("}")
    L.append("")
    L.append("int s600_own_add_rmsnorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    const own_madd_prog_t *p = own_arm_pick(rows);")
    L.append("    if (!p || !out || !img) return -1;")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, p->image, p->image_len);")
    L.append("    memset(out, 0, sizeof(*out));")
    L.append("    out->name = p->name;")
    L.append("    out->blob = p->blob;")
    L.append("    out->blob_len = p->blob_len;")
    L.append("    out->image = img;")
    L.append("    out->image_len = p->image_len;")
    L.append("    out->bufs = p->bufs;")
    L.append("    out->nbufs = p->nbufs;")
    L.append("    out->patches = p->patches;")
    L.append("    out->npatches = p->npatches;")
    L.append("    out->reloc = p->reloc;")
    L.append("    out->nreloc = p->nreloc;")
    L.append("    return 0;")
    L.append("}")
    L.append("")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L))
    return len(add_progs) + len(arm_progs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-c", default=os.path.join(HERE, "..", "..", "src", "own", "own_multiadd.c"))
    a = ap.parse_args()
    n = emit_c(a.emit_c)
    print("emitted %d multiadd kernels -> %s" % (n, a.emit_c))


if __name__ == "__main__":
    main()
