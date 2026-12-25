#!/usr/bin/env python3
"""gen_vpu_self.py -- self-developed VPU kernel generator (no hbdk artifacts).

Everything in the image and the task blob is emitted from our own
reverse-engineered instruction/schema tables (vpu_tables.py):

    family (binary672 / unary560 / unary528 / 736 / f16.binary / f16.unary560)
    + shape (element count -> shape class; ordered chunks -> slots 2/4/6/8)
        -> VPU template (op selector words patched per slot)
        -> vpu_task_command register-init script (PC relocated)
        -> ACU scheduler instruction stream (per shape class, op-independent)
        -> image in OUR layout (below)
        -> task blob (our flatbuffer writer + fixed section-B layout table)
        -> patch table / spec.txt (core, addr/dev/host, imgaddr/imgdev/imghost)

Image layout (all families; much smaller than the 0xb0000 hbdk capture):

    0x1000 .. 0x2fff   ACU scheduler text  (per shape class, <= 0x1600 B)
    0x3000 .. 0x30ff   VPU task_command    (32 x (reg,value), PC relocated)
    0x3100 .. 0x34ff   VPU template        (560/528/672/736 B, op-patched)
    0x4000 .. 0xbfff   ACU rodata          (fill words, length from shape)
    total image length 0xC000 bytes

Shape classes come from reverse-engineered ACU programs:
    binN   : 3 buffers, N f32 elements (also used by 736 and f16.binary;
             f16.binary processes 2N f16 elements in the same byte buffers)
    unN    : 2 buffers, N f32 elements (560 / 528 unary)
    f16unN : 2 buffers, N f16 elements (f16 unary 560)
The ACU scheduler is shape-class fixed and op-independent; it is embedded as
a reverse-engineered 8-byte-instruction table per shape (vpu_tables.SHAPES).
All shapes are padded bucketed: a request for n elements uses the smallest
shape of its class with shape.n >= n.

Blob note: total length must be 8-byte aligned (footer u64 at total-0x10),
and TableInfo2.f4 must equal the TaskDetail content length.

Usage:
    python3 kernels/vpu/gen_vpu_self.py --kind binary --op mul --out /tmp/vpu_self
    python3 kernels/vpu/gen_vpu_self.py --kind binary --op add --n 128 --out /tmp/vpu_a128
    python3 kernels/vpu/gen_vpu_self.py --kind unary560 --op exp --n 64 --out /tmp/vpu_e64
    python3 kernels/vpu/gen_vpu_self.py --emit-c        # regenerate src/vpu data
    python3 kernels/vpu/oracle_check.py                 # byte-diff vs captures
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vpu_tables import (  # noqa: E402
    SHAPES, TPL_672, TPL_560, TPL_528, TPL_736, TPL_F16_560,
    TPL_560_SEL, TPL_528_OP, TPL_736_PAIR, TPL_736_BIN,
    BIN_OPS, U560_OPS, U528_OPS, U736_BIN, U736_U, F16U_OPS,
    DETAIL_B, DETAIL_B_GPR, PROGS)

PROG_IMG_LEN = 0x28000   # S600_VPU_IMAGE_LEN
PROG_OPS = sorted(PROGS)
PROG_BUCKETS = [8, 16, 32, 64, 128, 256, 512, 1024]


def _pcid(op):
    """C identifier for a program op name (dots become underscores)."""
    return op.replace(".", "_")


def _is_public_prog(op):
    """Program ops that get an exported static kernel + BSS image.

    Legacy-family large-N programs are namespaced (binary.add, f16.binary.mul,
    ...) and only reached through the legacy API, so they need no static
    instance.  f16.silu is a user-facing op and gets one.
    """
    return "." not in op or op == "f16.silu"


def lz4_decompress(src, dst_len):
    """Minimal LZ4 block decoder (inverse of build_progs.lz4_compress)."""
    src = bytes(src)
    dst = bytearray()
    ip = 0
    while ip < len(src):
        tok = src[ip]
        ip += 1
        lit = tok >> 4
        if lit == 15:
            while True:
                b = src[ip]
                ip += 1
                lit += b
                if b != 255:
                    break
        dst += src[ip:ip + lit]
        ip += lit
        if ip >= len(src):
            break
        off = src[ip] | (src[ip + 1] << 8)
        ip += 2
        m = (tok & 0xF) + 4
        if (tok & 0xF) == 15:
            while True:
                b = src[ip]
                ip += 1
                m += b
                if b != 255:
                    break
        for _ in range(m):
            dst.append(dst[-off])
    if len(dst) != dst_len:
        raise RuntimeError("lz4: got %d bytes, want %d" % (len(dst), dst_len))
    return bytes(dst)


def prog_bucket_n(op, n):
    bks = sorted(PROGS[op]["buckets"])
    for b in bks:
        if b >= n:
            return b
    return -1

# ------------------------------------------------------------------ layout
TEXT_OFF = 0x1000
CMD_OFF = 0x3000
CMD_LEN = 0x100
TPL_OFF = 0x3100
TPL_MAX = 0x400
RODATA_OFF = 0x4000
RODATA_MAX = 0x8000
IMG_LEN = 0xC000

# aliases kept for the blob/spec builder defaults (same values)
IMG_ACU_TEXT_OFF = TEXT_OFF
IMG_ACU_TEXT_LEN = 0x15A0
IMG_CMD_OFF = CMD_OFF
IMG_CMD_LEN = CMD_LEN
IMG_TPL_OFF = TPL_OFF
IMG_TPL_LEN = TPL_MAX
IMG_RODATA_OFF = RODATA_OFF
IMG_RODATA_LEN = 0x3000
IMG_LEN = IMG_LEN
N_ELEM = 1024
BUF_SIZE = 4096
NBUF = 3

ALU_SLOTS = (55, 58, 60, 62)

# patch kinds (must match include/s600ops.h)
PATCH_CORE, PATCH_ADDR, PATCH_DEV, PATCH_HOST = 0, 1, 2, 3
PATCH_IMGDEV, PATCH_IMGHOST, PATCH_IMGADDR = 4, 5, 6

# kernel kinds -> (shape class, multiplier for user element count)
KINDS = {
    "binary":        ("bin", 1),
    "unary560":      ("un", 1),
    "unary528":      ("un", 1),
    "736":           ("bin", 1),
    "f16.binary":    ("bin", 2),   # 1 bin shape element = 1 f32 slot = 2 f16
    "f16.unary560":  ("f16un", 1),
}
# default n for the legacy *_make()/static kernels (in the kind's element unit)
DEFAULT_N = {
    "binary": 1024, "unary560": 1024, "unary528": 1024, "736": 1024,
    "f16.binary": 2048, "f16.unary560": 64,
}


def _wr32(b, off, v):
    struct.pack_into("<I", b, off, v)


def _rd32(b, off):
    return struct.unpack_from("<I", b, off)[0]


def shape_for(kind, n):
    """Return the shape key (smallest bucket >= n) for kind."""
    cls, mul = KINDS[kind]
    need = (n + mul - 1) // mul
    cands = [(s["n"], key) for key, s in SHAPES.items()
             if s["cls"] == cls and s["n"] >= need]
    if not cands:
        raise ValueError("no %s shape for n=%d (max %d)" % (
            kind, n, max([s["n"] for s in SHAPES.values() if s["cls"] == cls] or [0]) * mul))
    return min(cands)[1]


def shape_bucket_n(kind, n):
    """Element count (in the kind's own unit) of the selected bucket."""
    key = shape_for(kind, n)
    return SHAPES[key]["n"] * KINDS[kind][1]


def shape_buffer_size(kind, n):
    return SHAPES[shape_for(kind, n)]["buf_size"]


# ------------------------------------------------------- VPU instruction stream
def _tpl_bytes(base, size):
    b = bytearray(base)
    assert len(b) == size, (len(b), size)
    return b


def build_template_for(kind, ops=None, unys=None):
    """Emit the VPU template for kind with per-slot ops[4]/unys[4]."""
    ops = list(ops) if ops else [None] * 4
    unys = list(unys) if unys else [None] * 4
    ops = (ops + [None] * 4)[:4]
    unys = (unys + [None] * 4)[:4]

    if kind in ("binary", "f16.binary"):
        f16 = kind == "f16.binary"
        out = bytearray()
        for i, (imm, opw) in enumerate(TPL_672):
            if i in ALU_SLOTS:
                nm = ops[ALU_SLOTS.index(i)] or "mul"
                if nm not in BIN_OPS:
                    raise ValueError("unsupported binary op %r" % nm)
                if f16:
                    imm |= 0x20000000  # half2 datatype bit
                opw = (opw & ~0xF00) | (BIN_OPS[nm] << 8)
            out += struct.pack("<II", imm, opw)
        assert len(out) == 672
        return bytes(out)

    if kind == "unary560":
        t = bytearray(_tpl_bytes(TPL_560, 560))
        for k in range(4):
            nm = ops[k] or "exp"
            if nm not in U560_OPS:
                raise ValueError("unsupported 560 unary op %r" % nm)
            w = U560_OPS[nm]
            _wr32(t, TPL_560_SEL[2 * k], w[2 * k])
            _wr32(t, TPL_560_SEL[2 * k + 1], w[2 * k + 1])
        return bytes(t)

    if kind == "unary528":
        t = _tpl_bytes(TPL_528, 528)
        for k in range(4):
            nm = ops[k] or "neg"
            if nm not in U528_OPS:
                raise ValueError("unsupported 528 unary op %r" % nm)
            off = TPL_528_OP[k]
            _wr32(t, off, (_rd32(t, off) & ~0xF00) | (U528_OPS[nm] << 8))
        return bytes(t)

    if kind == "736":
        t = _tpl_bytes(TPL_736, 736)
        for k in range(4):
            bn = ops[k] or "mul"
            un = unys[k] or "rec"
            if bn not in U736_BIN:
                raise ValueError("unsupported 736 binary op %r" % bn)
            if un not in U736_U:
                raise ValueError("unsupported 736 unary op %r" % un)
            off = TPL_736_PAIR[k] + 4
            _wr32(t, off, (_rd32(t, off) & ~0x0F000000) | (U736_U[un] << 24))
            off = TPL_736_BIN[k]
            _wr32(t, off, (_rd32(t, off) & ~0xF00) | (U736_BIN[bn] << 8))
        return bytes(t)

    if kind == "f16.unary560":
        t = _tpl_bytes(TPL_F16_560, 560)
        for k in range(4):
            nm = ops[k] or "exp"
            if nm not in F16U_OPS:
                raise ValueError("unsupported f16 unary op %r" % nm)
            param, op_b1, op_b3 = F16U_OPS[nm]
            oi = TPL_560_SEL[2 * k]
            wi = _rd32(t, oi)
            _wr32(t, oi, (wi & 0xFFFF00FF) | (param << 8))
            oo = TPL_560_SEL[2 * k + 1]
            wo = _rd32(t, oo)
            _wr32(t, oo, (wo & 0x00FF00FF) | (op_b1 << 8) | (op_b3 << 24))
        return bytes(t)

    raise ValueError("unknown kind %r" % kind)


# backwards-compatible helper (f32 binary template)
def build_template(op):
    return build_template_for("binary", [op] * 4, None)


def build_cmd(shape_cmd, tpl_off=TPL_OFF):
    """Relocate the two VPU-PC registers in a shape's cmd table."""
    out = bytearray(shape_cmd)
    assert len(out) == CMD_LEN
    for i in range(CMD_LEN // 8):
        reg = _rd32(out, 8 * i)
        if reg == 0xF0003048:
            _wr32(out, 8 * i + 4, 0x10000000 | (tpl_off >> 4))
        elif reg == 0xF000401C:
            _wr32(out, 8 * i + 4, 0x01000000 | (tpl_off >> 8))
    return bytes(out)


def build_acu_text(shape_text, cmd_off=CMD_OFF):
    """Relocate the VPU task_command address immediate in the ACU program."""
    out = bytearray(shape_text)
    found = 0
    for i in range(len(out) // 8):
        opw = _rd32(out, 8 * i + 4)
        imm = _rd32(out, 8 * i)
        if opw == 0xF8C10001 and (imm & 0xF0000000) == 0x10000000:
            _wr32(out, 8 * i, 0x10000000 | (cmd_off >> 4))
            found += 1
    assert found == 1, "expected 1 VPU call immediate, got %d" % found
    return bytes(out)


def build_rodata(shape):
    n = shape["ro_words"]
    fill = shape["ro_fill"]
    words = [fill] * n
    for k in range(shape.get("ro_zero_groups", 0)):
        p = n - 32 * k - 4
        assert p >= 0
        for j in range(4):
            words[p + j] = 0
    return struct.pack("<%dI" % n, *words)


def build_image(kind, shape_key, ops=None, unys=None):
    sh = SHAPES[shape_key]
    text = build_acu_text(sh["text"], CMD_OFF)
    cmd = build_cmd(sh["cmd"], TPL_OFF)
    tpl = build_template_for(kind, ops, unys)
    ro = build_rodata(sh)
    assert len(text) <= CMD_OFF - TEXT_OFF
    assert len(tpl) <= TPL_MAX
    assert len(ro) <= RODATA_MAX
    img = bytearray(IMG_LEN)
    img[TEXT_OFF:TEXT_OFF + len(text)] = text
    img[CMD_OFF:CMD_OFF + len(cmd)] = cmd
    img[TPL_OFF:TPL_OFF + len(tpl)] = tpl
    img[RODATA_OFF:RODATA_OFF + len(ro)] = ro
    return bytes(img)


# ---------------------------------------------------------- flatbuffer writer
class FB:
    """Forward flatbuffer builder with explicit table layouts.

    A layout is (vsize, osize, field_offsets): field_offsets[i] is the byte
    offset of field i inside the table (0 = absent).  Field kinds:
      u8/u16/u32/u64 : inline scalar
      uoff           : uoffset32 to a child (value is a callable returning
                       the absolute position of the child)
    Offsets are absolute positions in the blob; the buffer is rooted at
    `start` so alignment is computed against the final blob layout.
    """

    def __init__(self, blob, start):
        self.b = blob
        self.start = start

    def off(self):
        return len(self.b)

    def pad(self, align):
        while self.off() % align:
            self.b.append(0)

    def w(self, fmt, *vals):
        self.b += struct.pack(fmt, *vals)

    def table(self, layout, fields):
        vs, os_, offs = layout
        self.pad(2)
        vtpos = self.off()
        self.w("<HH", vs, os_)
        for o in offs:
            self.w("<H", o)
        # FlatBuffers alignment: tables with u64 fields must be placed so
        # every u64 field is 8-byte aligned relative to the section start
        # (which we keep 8-byte aligned).  Tables without u64 are 4-aligned.
        need, residue = 4, 0
        for idx, (kind, _val) in fields.items():
            if kind == "u64":
                need = 8
                residue = (-offs[idx]) % 8
        while (self.off() % need) != residue:
            self.b.append(0)
        tpos = self.off()
        self.w("<i", tpos - vtpos)
        self.b += bytes(os_ - 4)
        pending = []
        for idx, (kind, val) in fields.items():
            fp = tpos + offs[idx]
            if kind == "uoff":
                pending.append((fp, val))
            elif kind == "u8":
                self.b[fp] = val & 0xFF
            elif kind == "u16":
                struct.pack_into("<H", self.b, fp, val)
            elif kind == "u32":
                struct.pack_into("<I", self.b, fp, val)
            elif kind == "u64":
                struct.pack_into("<Q", self.b, fp, val)
            else:
                raise ValueError(kind)
        for fp, fn in pending:
            cp = fn()
            struct.pack_into("<I", self.b, fp, cp - fp)
        return tpos

    def string(self, s):
        data = s.encode() + b"\0"
        self.pad(4)
        p = self.off()
        self.w("<I", len(data) - 1)
        self.b += data
        return p

    def vec_u32(self, vals):
        self.pad(4)
        p = self.off()
        self.w("<I", len(vals))
        self.b += struct.pack("<%dI" % len(vals), *vals)
        return p

    def vec_off(self, fns):
        self.pad(4)
        p = self.off()
        self.w("<I", len(fns))
        slots = []
        for _ in fns:
            slots.append(self.off())
            self.w("<I", 0)
        for slot, fn in zip(slots, fns):
            cp = fn()
            struct.pack_into("<I", self.b, slot, cp - slot)
        return p


# ------------------------------------------------------------- blob schema
ROOT = (16, 30, [4, 8, 0, 20, 12, 16])
SECDESC_A = (14, 24, [8, 16, 0, 0, 4])
SECDESC_B = (14, 26, [8, 16, 0, 0, 4])
A_ROOT_3 = (14, 28, [8, 0, 12, 7, 24])
A_ROOT_2 = (14, 24, [8, 0, 12, 7, 20])
MEMSPACE = (18, 44, [8, 16, 0, 4, 0, 24, 32])
MEMVAL0 = (8, 12, [0, 4])        # f1 u64 @4  (device address)
MEMVAL1 = (8, 20, [4, 8])        # f0 u32 @4 = 4, f1 u64 @8 (host address)
TINY_A = (8, 12, [0, 4])         # f1 u64 @4 = 0
TINY_B = (8, 20, [4, 8])         # f0 u32 @4 = 4, f1 u64 @8 = 0
B_ROOT = (12, 20, [7, 8, 12, 16])
B_TBL = (6, 8, [4])
B_VEC = (6, 8, [4])
FUNCCALL = (18, 28, [8, 7, 12, 0, 16, 20, 24])
EMPTY = (4, 4, [])
GPRDESC = (10, 14, [6, 5, 8])    # f1 u8 @5, f0 u16 @6, f2 uoff @8
GPRVAL = (6, 8, [4])             # f0 u32 @4

GPR_REGS = {3: [6, 5, 4, 2, 3], 2: [5, 4, 2, 3]}

# fixed header region (bytes 0x00..0x88): our reverse-engineered container
HEADER_PREFIX = struct.pack("<II", 0x80, 0)  # word0 kept 0x80 (section A ptr)


def build_blob(nbuf=NBUF, buf_size=BUF_SIZE, text_delta=TEXT_OFF,
               rodata_delta=RODATA_OFF, text_size=IMG_ACU_TEXT_LEN,
               rodata_size=IMG_RODATA_LEN, node_name="vpu_kernel"):
    """Emit the whole task blob + patch list from scratch.

    Returns (blob_bytes, patches) where patches is a list of
    (kind, blob_offset, buf_index, delta).
    """
    b = bytearray(0x88)  # header region, filled in below
    patches = []

    def patch(kind, off, buf=-1, delta=0):
        patches.append((kind, off, buf, delta))

    # ---- header: root table + section descriptors (fixed 0x00..0x88)
    b[0:8] = struct.pack("<II", 0x80, 0)
    struct.pack_into("<I", b, 0x08, 0x14)  # root uoffset -> 0x1c
    # root vtable @0x0c
    struct.pack_into("<HH", b, 0x0C, ROOT[0], ROOT[1])
    for i, o in enumerate(ROOT[2]):
        struct.pack_into("<H", b, 0x10 + 2 * i, o)
    # root table @0x1c
    struct.pack_into("<i", b, 0x1C, 0x10)      # soffset to vtable @0x0c
    struct.pack_into("<I", b, 0x20, 0x70 - 0x20)  # f0 -> secA descriptor
    struct.pack_into("<I", b, 0x24, 0x48 - 0x24)  # f1 -> secB descriptor
    # f4@0x28, f5@0x2c, f3@0x30 filled after total size is known
    # secB descriptor vtable @0x3a + table @0x48
    struct.pack_into("<HH", b, 0x3A, SECDESC_B[0], SECDESC_B[1])
    for i, o in enumerate(SECDESC_B[2]):
        struct.pack_into("<H", b, 0x3E + 2 * i, o)
    struct.pack_into("<i", b, 0x48, 0x0E)
    # f4@0x4c (aux vector), f0@0x50 (secB offset), f1@0x58 (secB size) later
    # secA descriptor vtable @0x62 + table @0x70
    struct.pack_into("<HH", b, 0x62, SECDESC_A[0], SECDESC_A[1])
    for i, o in enumerate(SECDESC_A[2]):
        struct.pack_into("<H", b, 0x66 + 2 * i, o)
    struct.pack_into("<i", b, 0x70, 0x0E)
    struct.pack_into("<Q", b, 0x78, 0x80)  # f0: section A region start

    # ---- section A flatbuffer starts at 0x88
    assert len(b) == 0x88
    fb = FB(b, 0x88)
    fb.w("<I", 0)  # root uoffset placeholder (patched below)

    def build_memspace(size, delta, buf_idx):
        rec = {"sub0": None, "sub1": None, "addr": None, "top": None}

        def mk_memval0():
            p = fb.table(MEMVAL0, {1: ("u64", 0)})
            rec["sub0"] = p + 4
            return p

        def mk_memval1():
            p = fb.table(MEMVAL1, {0: ("u32", 4), 1: ("u64", 0)})
            rec["sub1"] = p + 8
            return p

        def subvec():
            return fb.vec_off([mk_memval0, mk_memval1])

        tpos = fb.table(MEMSPACE, {
            0: ("u64", 0),          # addr
            1: ("u64", size),       # size
            3: ("uoff", subvec),
            5: ("u64", 0),          # dev
            6: ("u64", 0),          # host
        })
        rec["top"] = tpos
        rec["addr"] = tpos + 8
        return rec

    # memspace order: ACU text, buf[n-1]..buf[1], ACU rodata, buf0
    ms_order = [("text", text_delta, text_size, None)]
    for k in range(nbuf - 1, 0, -1):
        ms_order.append(("buf", 0, buf_size, k))
    ms_order.append(("rodata", rodata_delta, rodata_size, None))
    ms_order.append(("buf", 0, buf_size, 0))

    recs = []

    def mk_memspace(i):
        kind, delta, size, buf_idx = ms_order[i]
        rec = build_memspace(size, delta, buf_idx)
        recs.append((kind, delta, buf_idx, rec))
        return rec["top"]

    # build in order; memspace children appended after root -> fine
    def build_memspaces():
        return fb.vec_off([(lambda i=i: mk_memspace(i)) for i in range(len(ms_order))])

    aroot = fb.table(A_ROOT_3 if nbuf == 3 else A_ROOT_2, {
        0: ("uoff", build_memspaces),
        2: ("u32", 0xDAB),
        3: ("u8", 1),
        4: ("u32", 0),           # core index already 0
    })
    struct.pack_into("<I", b, 0x88, aroot - 0x88)

    # patch table for memspaces (positions known after build)
    for kind, delta, buf_idx, rec in recs:
        t = rec["top"]
        if kind == "text" or kind == "rodata":
            patch(PATCH_IMGADDR, rec["addr"], -1, delta)
            patch(PATCH_IMGDEV, t + 24, -1, delta)
            patch(PATCH_IMGHOST, t + 32, -1, delta)
            patch(PATCH_IMGDEV, rec["sub0"], -1, delta)
            patch(PATCH_IMGHOST, rec["sub1"], -1, delta)
        else:
            patch(PATCH_ADDR, rec["addr"], buf_idx, 0)
            patch(PATCH_DEV, t + 24, buf_idx, 0)
            patch(PATCH_HOST, t + 32, buf_idx, 0)
            patch(PATCH_DEV, rec["sub0"], buf_idx, 0)
            patch(PATCH_HOST, rec["sub1"], buf_idx, 0)

    # aux vector for secB descriptor f4: vector of 2 tiny tables
    aux_pos = fb.vec_off([
        lambda: fb.table(TINY_A, {1: ("u64", 0)}),
        lambda: fb.table(TINY_B, {0: ("u32", 4), 1: ("u64", 0)}),
    ])
    while len(b) % 8:                        # keep section B flatbuffer 8-aligned
        b.append(0)
    seca_end = len(b)
    seca_fb_size = seca_end - 0x88          # from root uoffset to BASICEND
    seca_total = seca_end - 0x80            # includes the 8-byte f1 overlap
    struct.pack_into("<I", b, 0x74, seca_fb_size)
    struct.pack_into("<Q", b, 0x80, seca_total)

    # ---- section B: "BASICEND" + task-detail flatbuffer + footer + HBFW_END
    # Emitted from the reverse-engineered fixed wire layout table (the
    # firmware is layout-sensitive here); GPR register/type/value fields are
    # written by us from the memspace order, the footer total is ours.
    secb_prefix = len(b)
    tpl = bytearray(DETAIL_B[nbuf])
    assert tpl[:8] == b"BASICEND"
    gpr_offs = DETAIL_B_GPR[nbuf]
    assert len(gpr_offs) == len(ms_order)
    regs = GPR_REGS[nbuf]
    f1s = [1] * (len(ms_order) - 1) + [2]
    vals = list(range(1, len(ms_order))) + [0xFFFF]
    for (reg_off, f1_off, val_off), reg, f1v, val in zip(gpr_offs, regs, f1s, vals):
        struct.pack_into("<H", tpl, reg_off, reg)
        tpl[f1_off] = f1v
        struct.pack_into("<I", tpl, val_off, val)
    b += tpl
    total = len(b)
    assert total % 8 == 0, "blob total must be 8-byte aligned (footer u64)"
    secb_size = (total - 8) - secb_prefix  # up to HBFW_END
    struct.pack_into("<Q", b, 0x50, secb_prefix)
    struct.pack_into("<Q", b, 0x58, secb_size)
    struct.pack_into("<Q", b, 0x30, total)         # f3 total size
    struct.pack_into("<I", b, 0x28, total - 0x18)  # f4 footer magic offset
    struct.pack_into("<I", b, 0x2C, total - 0x20)  # f5 footer base offset
    # TableInfo2.f4 = TaskDetail flatbuffer content size (root .. footer magic)
    struct.pack_into("<I", b, 0x4C, total - secb_prefix - 0x20)
    struct.pack_into("<Q", b, total - 0x10, total)  # footer u64 total
    return bytes(b), patches


# ------------------------------------------------------------------- spec
KIND_NAME = {
    PATCH_CORE: "core", PATCH_ADDR: "addr", PATCH_DEV: "dev",
    PATCH_HOST: "host", PATCH_IMGDEV: "imgdev", PATCH_IMGHOST: "imghost",
    PATCH_IMGADDR: "imgaddr",
}


def build_spec(patches, img_len=IMG_LEN, n_elem=N_ELEM, nbuf=NBUF,
               buf_size=BUF_SIZE):
    lines = []
    lines.append("img_size %d" % img_len)
    lines.append("n %d" % n_elem)
    lines.append("nbuf %d" % nbuf)
    for i in range(nbuf):
        usage = 2 if i == nbuf - 1 else 1
        lines.append("buf %d %d %d" % (i, buf_size, usage))
    for kind, off, buf, delta in patches:
        if kind == PATCH_CORE:
            lines.append("core %d" % off)
        elif kind in (PATCH_IMGDEV, PATCH_IMGHOST, PATCH_IMGADDR):
            lines.append("%s %d %d" % (KIND_NAME[kind], off, delta))
        else:
            lines.append("%s %d %d" % (KIND_NAME[kind], off, buf))
    return "\n".join(lines) + "\n"




# ------------------------------------------------------------- C emission
def _static_kernels():
    """Exported static kernels: (symbol suffix, kind, ops[4], unys[4])."""
    out = []
    for op in ("add", "max", "min", "mul", "sub"):
        out.append((op, "binary", [op] * 4, [None] * 4))
    for op in ("exp", "sin", "cos", "sqrt", "rec", "exp2", "sinpi", "cospi"):
        out.append((op, "unary560", [op] * 4, [None] * 4))
    for op in ("id", "relu", "min0", "zero", "neg"):
        out.append((op, "unary528", [op] * 4, [None] * 4))
    out.append(("div", "736", ["mul"] * 4, ["rec"] * 4))
    for op in ("add", "max", "min", "mul", "sub"):
        out.append(("f16_" + op, "f16.binary", [op] * 4, [None] * 4))
    for op in ("exp", "sin", "cos", "exp2", "sinpi", "cospi", "sqrt", "rec"):
        out.append(("f16_" + op, "f16.unary560", [op] * 4, [None] * 4))
    return out


KIND_ID = {"binary": 0, "unary560": 1, "unary528": 2, "736": 3,
           "f16.binary": 4, "f16.unary560": 5}
CLS_ID = {"bin": 0, "un": 1, "f16un": 2}


def _c_bytes(name, data, per_line=16, static=True):
    lines = []
    qual = "static " if static else ""
    if len(data) == 0:
        lines.append("%sconst uint8_t %s[1] = { 0 };" % (qual, name))
        return lines
    lines.append("%sconst uint8_t %s[%d] = {" % (qual, name, len(data)))
    for i in range(0, len(data), per_line):
        chunk = data[i:i + per_line]
        lines.append("    " + ", ".join("0x%02x" % b for b in chunk) + ",")
    lines.append("};")
    return lines


def _c_u64(name, data, static=True):
    """Emit bytes as little-endian uint64 words and alias a uint8_t view."""
    pad = (-len(data)) & 7
    d = bytes(data) + b"\0" * pad
    words = struct.unpack("<%dQ" % (len(d) // 8), d) if d else ()
    qual = "static " if static else ""
    lines = []
    if not words:
        lines.append("%sconst uint64_t %s_w[1] = { 0 }; /* empty */" % (qual, name))
    else:
        lines.append("%sconst uint64_t %s_w[%d] = {" % (qual, name, len(words)))
        for i in range(0, len(words), 4):
            lines.append("    " + ", ".join("0x%016xULL" % w for w in words[i:i + 4]) + ",")
        lines.append("};")
    lines.append("#define %s ((const uint8_t *)%s_w)" % (name, name))
    return lines


def prog_spec(r):
    lines = ["img_size %d" % PROG_IMG_LEN, "n %d" % r["n"],
             "nbuf %d" % len(r["bufs"])]
    for idx, size, usage in r["bufs"]:
        lines.append("buf %d %d %d" % (idx, size, usage))
    for kind, off, buf, delta in r["patches"]:
        if kind == 0:
            lines.append("core %d" % off)
        elif kind in (4, 5, 6):
            lines.append("%s %d %d" % (KIND_NAME[kind], off, delta))
        else:
            lines.append("%s %d %d" % (KIND_NAME[kind], off, buf))
    return "\n".join(lines) + "\n"


def _shape_sort_key(item):
    key, s = item
    return (CLS_ID[s["cls"]], s["n"], key)


_kind_cid = {k: k.replace(".", "_") for k in
             ("binary", "unary560", "unary528", "736", "f16.binary", "f16.unary560")}


def _shape_blob(key):
    s = SHAPES[key]
    blob, patches = build_blob(
        nbuf=s["nbuf"], buf_size=s["buf_size"],
        text_delta=TEXT_OFF, rodata_delta=RODATA_OFF,
        text_size=len(s["text"]), rodata_size=s["ro_words"] * 4)
    return blob, patches


def _shape_base_relocs(s):
    """Relocation entries for the legacy fixed-layout base image built by
    build_image(): one ACU text call target (kind 0) and the two VPU command
    template references (kind 0 at F0003048, kind 1 at F000401C)."""
    reloc = []
    text = s["text"]
    cmd = s["cmd"]
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", text, i * 8)
        if opw == 0xF8C10001 and (imm >> 28) == 1:
            reloc.append((TEXT_OFF + i * 8, 0))
    for i in range(len(cmd) // 8):
        reg, _v = struct.unpack_from("<II", cmd, i * 8)
        if reg == 0xF0003048:
            reloc.append((CMD_OFF + i * 8 + 4, 0))
        elif reg == 0xF000401C:
            reloc.append((CMD_OFF + i * 8 + 4, 1))
    reloc.sort()
    return reloc


def emit_c(root=None):
    root = root or os.path.dirname(os.path.dirname(HERE))
    vpudir = os.path.join(root, "src", "vpu")
    incdir = os.path.join(root, "include")
    os.makedirs(vpudir, exist_ok=True)
    shapes = sorted(SHAPES.items(), key=_shape_sort_key)
    shape_index = {k: i for i, (k, _) in enumerate(shapes)}
    base_relocs = {k: _shape_base_relocs(s) for k, s in shapes}
    kernels = _static_kernels()

    # blobs + patches (sorted for determinism)
    blobs = {}
    patch_tables = {}
    for key, s in shapes:
        blob, patches = _shape_blob(key)
        blobs[key] = blob
        n = s["nbuf"]
        if n in patch_tables:
            assert patch_tables[n] == patches, "patch table differs for nbuf=%d" % n
        else:
            patch_tables[n] = patches

    data = []
    data.append("/* Generated by kernels/vpu/gen_vpu_self.py -- do not edit by hand. */")
    data.append("/* All bytes are produced by our own generator from vpu_tables.py;")
    data.append(" * no capture/hbdk data is embedded.  See docs/vpu_image_layout.md. */")
    data.append('#include "vpu_internal.h"')
    data.append('#include "vpu_kernels_gen.h"')
    data.append("")
    data.append("/* ---- reverse-engineered base templates (bytes) ---- */")
    tpl672 = b"".join(struct.pack("<II", a, b) for a, b in TPL_672)
    for nm, dat in (("tpl_672", tpl672), ("tpl_560", TPL_560),
                    ("tpl_528", TPL_528), ("tpl_736", TPL_736),
                    ("tpl_f16_560", TPL_F16_560)):
        data += _c_bytes("s600__vpu_" + nm, dat, static=False)
        data.append("")
    data.append("/* ---- per-shape ACU scheduler text / cmd / blob / buffers ---- */")
    for key, s in shapes:
        data += _c_bytes("s600__text_%s" % key, s["text"])
        data += _c_bytes("s600__cmd_%s" % key, s["cmd"])
        data += _c_bytes("s600__blob_%s" % key, blobs[key])
        data.append("static const s600_buf_desc_t s600__bufs_%s[%d] = {" % (key, s["nbuf"]))
        for i in range(s["nbuf"]):
            usage = 2 if i == s["nbuf"] - 1 else 1
            data.append("    { %d, %du, %d }," % (i, s["buf_size"], usage))
        data.append("};")
        data.append("")
    for key, s in shapes:
        rl = base_relocs[key]
        data.append("static const s600_reloc_t s600__base_reloc_%s[%d] = {" % (key, len(rl)))
        for off, kind in rl:
            data.append("    { %du, %du }," % (off, kind))
        data.append("};")
        data.append("")
    for n in sorted(patch_tables):
        plist = patch_tables[n]
        data.append("static const s600_patch_t s600__patches_n%d[%d] = {" % (n, len(plist)))
        for kind, off, buf, delta in plist:
            data.append("    { %d, %du, %d, %du }," % (kind, off, buf, delta))
        data.append("};")
        data.append("")
    # Per-kind copies of the patch tables.  s600_run() keys its task cache on
    # the (blob, image, bufs, patches) pointer tuple; giving each family its
    # own patches table makes switching family through a reused image buffer
    # invalidate the cache just like the old per-family data did.
    kind_names = ["binary", "unary560", "unary528", "736", "f16.binary", "f16.unary560"]
    for kn in kind_names:
        for n in sorted(patch_tables):
            plist = patch_tables[n]
            data.append("static const s600_patch_t s600__patches_%s_n%d[%d] = {"
                        % (kn.replace(".", "_"), n, len(plist)))
            for kind, off, buf, delta in plist:
                data.append("    { %d, %du, %d, %du }," % (kind, off, buf, delta))
            data.append("};")
    data.append("")
    data.append("const s600_patch_t *const s600__vpu_kind_patches[6][2] = {")
    for kn in kind_names:
        data.append("    { s600__patches_%s_n2, s600__patches_%s_n3 },"
                    % (kn.replace(".", "_"), kn.replace(".", "_")))
    data.append("};")
    data.append("")
    data.append("const uint32_t s600__vpu_nshapes = %du;" % len(shapes))
    data.append("")
    data.append("const vpu_shape_t s600__vpu_shapes[] = {")
    for key, s in shapes:
        data.append("    {")
        data.append('        .name = "%s",' % key)
        data.append("        .cls = %d, .n = %du, .nbuf = %d, .buf_size = %du,"
                    % (CLS_ID[s["cls"]], s["n"], s["nbuf"], s["buf_size"]))
        data.append("        .text = s600__text_%s, .text_len = %du," % (key, len(s["text"])))
        data.append("        .cmd = s600__cmd_%s," % key)
        data.append("        .blob = s600__blob_%s, .blob_len = %du," % (key, len(blobs[key])))
        data.append("        .bufs = s600__bufs_%s," % key)
        data.append("        .patches = s600__patches_n%d, .npatches = %du,"
                    % (s["nbuf"], len(patch_tables[s["nbuf"]])))
        data.append("        .ro_words = %du, .ro_fill = 0x%08xu, .ro_zero_groups = %du,"
                    % (s["ro_words"], s["ro_fill"], s["ro_zero_groups"]))
        data.append("        .reloc = s600__base_reloc_%s, .nreloc = %du,"
                    % (key, len(base_relocs[key])))
        data.append("    },")
    data.append("};")
    data.append("")
    data.append("/* ---- static kernel images (filled by s600__vpu_init_static) ---- */")
    for sym, kind, ops4, unys4 in kernels:
        data.append("uint8_t s600__img_%s[S600_VPU_IMAGE_LEN];" % sym)
    data.append("")
    for sym, kind, ops4, unys4 in kernels:
        skey = shape_for(kind, DEFAULT_N[kind])
        s = SHAPES[skey]
        data.append("const s600_kernel_t s600_kernel_vpu_%s = {" % sym)
        data.append('    "vpu_%s",' % sym)
        data.append("    s600__blob_%s, (size_t)sizeof(s600__blob_%s)," % (skey, skey))
        data.append("    s600__img_%s, (size_t)S600_VPU_BASE_IMAGE_LEN," % sym)
        data.append("    s600__bufs_%s, %d, s600__patches_%s_n%d, %d,"
                    % (skey, s["nbuf"], _kind_cid[kind], s["nbuf"],
                       len(patch_tables[s["nbuf"]])))
        data.append("    s600__base_reloc_%s, %du,"
                    % (skey, len(base_relocs[skey])))
        data.append("};")
    data.append("")
    # ---- elementwise program kernels (packed captures, LZ4 image stream)
    prog_ops = [op for op in PROG_OPS if PROGS[op].get("buckets")]
    for op in prog_ops:
        opd = PROGS[op]
        cid = _pcid(op)
        bks = sorted(opd["buckets"])
        pub = _is_public_prog(op)
        data.append("/* ---- program op %s ---- */" % op)
        data += _c_u64("s600__prog_%s_img_lz4" % cid, opd["img_lz4"])
        if pub:
            data.append("uint8_t s600__prog_img_%s[S600_VPU_IMAGE_LEN];" % cid)
        for bn in bks:
            r = opd["buckets"][bn]
            data += _c_u64("s600__prog_%s_%d_blob" % (cid, bn), r["blob"])
            data.append("static const s600_buf_desc_t s600__prog_%s_%d_bufs[%d] = {"
                        % (cid, bn, len(r["bufs"])))
            for idx, size, usage in r["bufs"]:
                data.append("    { %d, %du, %d }," % (idx, size, usage))
            data.append("};")
            if r["patches"]:
                data.append("static const s600_patch_t s600__prog_%s_%d_patches[%d] = {"
                            % (cid, bn, len(r["patches"])))
                for kind, off, buf, delta in r["patches"]:
                    data.append("    { %d, %du, %d, %du }," % (kind, off, buf, delta))
                data.append("};")
            else:
                data.append("static const s600_patch_t s600__prog_%s_%d_patches[1] = { { 0, 0, 0, 0 } };"
                            % (cid, bn))
            if r["params"]:
                data.append("static const uint32_t s600__prog_%s_%d_params[%d] = { %s };"
                            % (cid, bn, len(r["params"]),
                               ", ".join("%du" % p for p in r["params"])))
            else:
                data.append("static const uint32_t s600__prog_%s_%d_params[1] = { 0 };"
                            % (cid, bn))
            reloc = r.get("reloc", [])
            if reloc:
                data.append("static const s600_reloc_t s600__prog_%s_%d_reloc[%d] = {"
                            % (cid, bn, len(reloc)))
                for off, kind in reloc:
                    data.append("    { %du, %du }," % (off, kind))
                data.append("};")
            else:
                data.append("static const s600_reloc_t s600__prog_%s_%d_reloc[1] = { { 0u, 0u } };"
                            % (cid, bn))
            data.append("static const vpu_prog_t s600__prog_%s_%d = {" % (cid, bn))
            data.append("    .n = %d, .img_off = %du, .img_len = %du,"
                        % (r["n"], r["off"], r["img_len"]))
            data.append("    .blob = s600__prog_%s_%d_blob, .blob_len = %du,"
                        % (cid, bn, len(r["blob"])))
            data.append("    .bufs = s600__prog_%s_%d_bufs, .nbuf = %d,"
                        % (cid, bn, len(r["bufs"])))
            data.append("    .patches = s600__prog_%s_%d_patches, .npatches = %du,"
                        % (cid, bn, len(r["patches"])))
            data.append("    .params = s600__prog_%s_%d_params, .nparams = %d,"
                        % (cid, bn, len(r["params"])))
            data.append("    .reloc = s600__prog_%s_%d_reloc, .nreloc = %du,"
                        % (cid, bn, len(reloc)))
            data.append("};")
        data.append("static const vpu_prog_t s600__prog_%s_buckets[%d] = {"
                    % (cid, len(bks)))
        for bn in bks:
            data.append("    s600__prog_%s_%d," % (cid, bn))
        data.append("};")
        if pub:
            # Public static kernels keep the historical 1024-element default
            # (s600_vpu_op_make() also defaults to n=1024) even though the
            # sparse table now contains larger buckets above it.
            dflt_idx = bks.index(1024) if 1024 in bks else len(bks) - 1
            dflt = bks[dflt_idx]
            r = opd["buckets"][dflt]
            data.append("const s600_kernel_t s600_kernel_vpu_%s = {" % cid)
            data.append('    "vpu_%s",' % cid)
            data.append("    s600__prog_%s_%d_blob, (size_t)%du," % (cid, dflt, len(r["blob"])))
            data.append("    s600__prog_img_%s, (size_t)%du," % (cid, r["img_len"]))
            data.append("    s600__prog_%s_%d_bufs, %d, s600__prog_%s_%d_patches, %d,"
                        % (cid, dflt, len(r["bufs"]), cid, dflt, len(r["patches"])))
            data.append("    s600__prog_%s_%d_reloc, %du,"
                        % (cid, dflt, len(r.get("reloc", []))))
            data.append("};")
            data.append("")
    if "swish" in prog_ops:
        sd = PROGS["swish"]
        sbks = sorted(sd["buckets"])
        sbn = sbks[sbks.index(1024) if 1024 in sbks else len(sbks) - 1]
        sr = sd["buckets"][sbn]
        data.append("const s600_kernel_t s600_kernel_vpu_silu = {")
        data.append('    "vpu_silu",')
        data.append("    s600__prog_swish_%d_blob, (size_t)%du," % (sbn, len(sr["blob"])))
        data.append("    s600__prog_img_swish, (size_t)%du," % sr["img_len"])
        data.append("    s600__prog_swish_%d_bufs, %d, s600__prog_swish_%d_patches, %d,"
                    % (sbn, len(sr["bufs"]), sbn, len(sr["patches"])))
        data.append("    s600__prog_swish_%d_reloc, %du,"
                    % (sbn, len(sr.get("reloc", []))))
        data.append("};")
        data.append("")
    data.append("const vpu_prog_op_t s600__vpu_prog_ops[] = {")
    aliases = 0
    for op in prog_ops:
        opd = PROGS[op]
        cid = _pcid(op)
        bks = sorted(opd["buckets"])
        pub = _is_public_prog(op)
        simg = ("s600__prog_img_%s" % cid) if pub else "NULL"
        kptr = ("&s600_kernel_vpu_%s" % cid) if pub else "NULL"
        didx = bks.index(1024) if 1024 in bks else len(bks) - 1
        data.append('    { "%s", s600__prog_%s_img_lz4, %du, %du, s600__prog_%s_buckets, %d, %d, %s, %s },'
                    % (op, cid, len(opd["img_lz4"]), opd["img_total"], cid, len(bks), didx, simg, kptr))
        if op == "swish":
            data.append('    { "silu", s600__prog_swish_img_lz4, %du, %du, s600__prog_swish_buckets, %d, %d, s600__prog_img_swish, &s600_kernel_vpu_silu },'
                        % (len(opd["img_lz4"]), opd["img_total"], len(bks), didx))
            aliases += 1
        if op == "f16.silu":
            data.append('    { "f16.swish", s600__prog_f16_silu_img_lz4, %du, %du, s600__prog_f16_silu_buckets, %d, %d, s600__prog_img_f16_silu, &s600_kernel_vpu_f16_silu },'
                        % (len(opd["img_lz4"]), opd["img_total"], len(bks), didx))
            aliases += 1
    data.append("};")
    data.append("const uint32_t s600__vpu_prog_nops = %du;" % (len(prog_ops) + aliases))
    data.append("")
    data.append("/* Pull vpu_kernels.o into the link and fill the static images. */")
    data.append("extern void s600__vpu_init_static(void);")
    data.append("extern void s600__vpu_init_progs(void);")
    data.append("__attribute__((constructor))")
    data.append("static void s600__vpu_data_init(void) { s600__vpu_init_static(); s600__vpu_init_progs(); }")
    data.append("")
    open(os.path.join(vpudir, "vpu_data.c"), "w").write("\n".join(data))

    # ---- vpu_kernels_gen.h: externs + op tables + static init table
    gh = []
    gh.append("/* Generated by kernels/vpu/gen_vpu_self.py -- do not edit by hand. */")
    gh.append("#ifndef S600_VPU_KERNELS_GEN_H")
    gh.append("#define S600_VPU_KERNELS_GEN_H")
    gh.append('#include "vpu_internal.h"')
    gh.append("")
    gh.append("extern const uint8_t s600__vpu_tpl_672[672];")
    gh.append("extern const uint8_t s600__vpu_tpl_560[560];")
    gh.append("extern const uint8_t s600__vpu_tpl_528[528];")
    gh.append("extern const uint8_t s600__vpu_tpl_736[736];")
    gh.append("extern const uint8_t s600__vpu_tpl_f16_560[560];")
    gh.append("extern const s600_patch_t *const s600__vpu_kind_patches[6][2];")
    gh.append("")
    for i, (k, _) in enumerate(shapes):
        gh.append("#define S600_VPU_SHAPE_%s %d" % (k.upper(), i))
    gh.append("")
    gh.append("typedef struct { const char *name; uint32_t w[8]; } vpu_u560_op_t;")
    gh.append("static const vpu_u560_op_t s600__u560_ops[] = {")
    for name in ("exp", "sin", "cos", "sqrt", "rec", "exp2", "sinpi", "cospi"):
        w = U560_OPS[name]
        gh.append('    { "%s", { %s } },' % (name, ", ".join("0x%08xu" % x for x in w)))
    gh.append("};")
    gh.append("typedef struct { const char *name; uint8_t param, op_b1, op_b3; } vpu_f16u_op_t;")
    gh.append("static const vpu_f16u_op_t s600__f16u_ops[] = {")
    for name in ("exp", "sin", "cos", "sqrt", "rec", "exp2", "sinpi", "cospi"):
        p, b1, b3 = F16U_OPS[name]
        gh.append('    { "%s", 0x%02x, 0x%02x, 0x%02x },' % (name, p, b1, b3))
    gh.append("};")
    gh.append("typedef struct { const char *name; uint32_t nibble; } vpu_nibble_op_t;")
    gh.append("static const vpu_nibble_op_t s600__bin_ops[] = {")
    for name in ("add", "max", "min", "mul", "sub"):
        gh.append('    { "%s", 0x%xu },' % (name, BIN_OPS[name]))
    gh.append("};")
    gh.append("static const vpu_nibble_op_t s600__t528_ops[] = {")
    for name in ("id", "relu", "min0", "zero", "neg"):
        gh.append('    { "%s", 0x%xu },' % (name, U528_OPS[name]))
    gh.append("};")
    gh.append("static const vpu_nibble_op_t s600__736_bin_ops[] = {")
    for name in ("add", "max", "min", "mul", "sub"):
        gh.append('    { "%s", 0x%xu },' % (name, U736_BIN[name]))
    gh.append("};")
    gh.append("typedef struct { const char *name; uint32_t sel; } vpu_736_u_op_t;")
    gh.append("static const vpu_736_u_op_t s600__736_u_ops[] = {")
    for name in ("rec", "sqrt", "exp2", "sinpi", "cospi"):
        gh.append('    { "%s", 0x%xu },' % (name, U736_U[name]))
    gh.append("};")
    gh.append("")
    for sym, kind, ops4, unys4 in kernels:
        gh.append("extern uint8_t s600__img_%s[S600_VPU_IMAGE_LEN];" % sym)
    gh.append("")
    for sym, kind, ops4, unys4 in kernels:
        if any(x is not None for x in ops4):
            gh.append("static const char *const s600__ops_%s[4] = { %s };"
                      % (sym, ", ".join('"%s"' % x for x in ops4)))
        if any(x is not None for x in unys4):
            gh.append("static const char *const s600__unys_%s[4] = { %s };"
                      % (sym, ", ".join('"%s"' % x for x in unys4)))
    gh.append("")
    gh.append("typedef struct { int kind; int shape; const char *const *ops;"
              " const char *const *unys; uint8_t *img; } s600__vpu_init_t;")
    gh.append("static const s600__vpu_init_t s600__vpu_inits[] = {")
    for sym, kind, ops4, unys4 in kernels:
        o = ("s600__ops_%s" % sym) if any(x is not None for x in ops4) else "NULL"
        u = ("s600__unys_%s" % sym) if any(x is not None for x in unys4) else "NULL"
        skey = shape_for(kind, DEFAULT_N[kind])
        gh.append("    { %d, S600_VPU_SHAPE_%s, %s, %s, s600__img_%s },"
                  % (KIND_ID[kind], skey.upper(), o, u, sym))
    gh.append("};")
    gh.append("")
    gh.append("extern const vpu_prog_op_t s600__vpu_prog_ops[];")
    gh.append("extern const uint32_t s600__vpu_prog_nops;")
    gh.append("#endif /* S600_VPU_KERNELS_GEN_H */")
    gh.append("")
    open(os.path.join(vpudir, "vpu_kernels_gen.h"), "w").write("\n".join(gh))

    # ---- include/s600vpu_kernels.inc
    kd = ["/* Generated by kernels/vpu/gen_vpu_self.py -- do not edit by hand. */",
          "/* Exported static VPU kernels (default shape; see s600vpu.h). */"]
    for sym, kind, ops4, unys4 in kernels:
        kd.append("extern const s600_kernel_t s600_kernel_vpu_%s;" % sym)
    for op in [o for o in PROG_OPS if PROGS[o].get("buckets") and _is_public_prog(o)]:
        kd.append("extern const s600_kernel_t s600_kernel_vpu_%s;" % _pcid(op))
    if "swish" in PROGS and PROGS["swish"].get("buckets"):
        kd.append("extern const s600_kernel_t s600_kernel_vpu_silu;")
    kd.append("")
    open(os.path.join(incdir, "s600vpu_kernels.inc"), "w").write("\n".join(kd))

    print("gen_vpu_self: emitted %d shapes, %d static kernels, %d program ops -> src/vpu/vpu_data.c"
          % (len(shapes), len(kernels), len(prog_ops)))
    for key, s in shapes:
        print("  %-9s n=%-5d nbuf=%d buf=%-5d text=%-5d ro=%d words blob=%d"
              % (key, s["n"], s["nbuf"], s["buf_size"], len(s["text"]),
                 s["ro_words"], len(blobs[key])))


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default=None, choices=sorted(KINDS) + PROG_OPS)
    ap.add_argument("--op", default=None,
                    help="single op used on all 4 slots (legacy default: mul)")
    ap.add_argument("--ops", default=None, help="comma list of 4 per-slot ops")
    ap.add_argument("--bins", default=None, help="736: comma list of 4 binary ops")
    ap.add_argument("--unys", default=None, help="736: comma list of 4 unary ops")
    ap.add_argument("--n", type=int, default=None, help="element count (kind unit)")
    ap.add_argument("--shape", default=None, help="explicit shape key, e.g. bin128")
    ap.add_argument("--out", default="/tmp/vpu_self")
    ap.add_argument("--emit-c", action="store_true",
                    help="regenerate src/vpu/vpu_data.c, vpu_kernels_gen.h, include/s600vpu_kernels.inc")
    ap.add_argument("--list", action="store_true", help="list shapes and exit")
    args = ap.parse_args()
    if args.list:
        for key, s in sorted(SHAPES.items(), key=_shape_sort_key):
            print("%-9s cls=%-5s n=%-5d nbuf=%d buf=%-5d text=%-5d ro_words=%d"
                  % (key, s["cls"], s["n"], s["nbuf"], s["buf_size"],
                     len(s["text"]), s["ro_words"]))
        for op in PROG_OPS:
            print("prog      %-10s buckets=%s" % (op, sorted(PROGS[op]["buckets"])))
        return 0
    if args.emit_c:
        emit_c()
        return 0
    kind = args.kind or "binary"
    if kind in PROGS:
        opd = PROGS[kind]
        n = args.n if args.n is not None else 1024
        bn = prog_bucket_n(kind, n)
        if bn < 0:
            raise SystemExit("no bucket for %s n=%d" % (kind, n))
        r = opd["buckets"][bn]
        stream = lz4_decompress(opd["img_lz4"], opd["img_total"])
        img = stream[r["off"]:r["off"] + r["img_len"]]
        img = img + b"\0" * (PROG_IMG_LEN - len(img))
        spec = prog_spec(r)
        out = args.out
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "image.bin"), "wb").write(img)
        open(os.path.join(out, "blob.bin"), "wb").write(r["blob"])
        open(os.path.join(out, "spec.txt"), "w").write(spec)
        print("kind=%s bucket=%d image=%d bytes blob=%d bytes patches=%d -> %s"
              % (kind, bn, len(img), len(r["blob"]), len(r["patches"]), out))
        return 0
    if args.shape:
        skey = args.shape
        if skey not in SHAPES:
            raise SystemExit("unknown shape %r" % skey)
        if SHAPES[skey]["cls"] != KINDS[kind][0]:
            raise SystemExit("shape %s is not for kind %s" % (skey, kind))
    else:
        n = args.n if args.n is not None else DEFAULT_N[kind]
        skey = shape_for(kind, n)

    if args.ops:
        ops = [x.strip() or None for x in args.ops.split(",")]
    elif args.op is not None:
        ops = [args.op] * 4
    else:
        ops = {"unary560": ["exp"] * 4, "unary528": ["neg"] * 4,
               "f16.unary560": ["exp"] * 4, "736": ["mul"] * 4}.get(kind, ["mul"] * 4)
    unys = [x.strip() or None for x in args.unys.split(",")] if args.unys else None
    if args.bins:
        ops = [x.strip() or None for x in args.bins.split(",")]
    if kind == "736" and unys is None:
        unys = ["rec"] * 4

    img = build_image(kind, skey, ops, unys)
    s = SHAPES[skey]
    blob, patches = build_blob(
        nbuf=s["nbuf"], buf_size=s["buf_size"],
        text_delta=TEXT_OFF, rodata_delta=RODATA_OFF,
        text_size=len(s["text"]), rodata_size=s["ro_words"] * 4)
    spec = build_spec(patches, img_len=IMG_LEN, n_elem=s["n"],
                      nbuf=s["nbuf"], buf_size=s["buf_size"])

    out = args.out
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "image.bin"), "wb").write(img)
    open(os.path.join(out, "blob.bin"), "wb").write(blob)
    open(os.path.join(out, "spec.txt"), "w").write(spec)
    tpl = img[TPL_OFF:TPL_OFF + 0x300]
    open(os.path.join(out, "vpu_template.bin"), "wb").write(tpl)
    open(os.path.join(out, "vpu_cmd.bin"), "wb").write(
        img[CMD_OFF:CMD_OFF + CMD_LEN])
    print("kind=%s shape=%s image=%d bytes blob=%d bytes patches=%d -> %s" % (
        kind, skey, len(img), len(blob), len(patches), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
