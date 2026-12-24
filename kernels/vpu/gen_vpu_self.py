#!/usr/bin/env python3
"""gen_vpu_self.py -- self-developed VPU kernel generator (no hbdk artifacts).

Pipeline (all bytes produced by this script, no capture files read):

    op (add/mul/...) + shape (1x1024 f32)
        -> 8-byte VPU instruction stream (672B template, from our decoded
           instruction table in vpu_tables.py; slot ALU op nibble patched)
        -> vpu_task_command register-init table (32 (reg,value) pairs)
        -> image in OUR layout:
              0x0000 .. 0x0fff  (unused / zero)
              0x1000 .. 0x259f  ACU scheduler program (shape-class fixed
                                instruction table, op-independent)
              0x3000 .. 0x30ff  VPU task_command (ours, PC relocated)
              0x3100 .. 0x339f  VPU template (ours, 672B)
              0x4000 .. 0x6fff  ACU rodata (0x3000 bytes of 1.0f)
        -> blob (header + section A memspace descriptors built by our own
           flatbuffer writer; section B emitted from the reverse-engineered
           fixed wire layout table in vpu_tables.py; 24-byte footer) + patch
           table -> spec.txt in the derive_spec format (core/addr/dev/host/
           imgdev/imghost/imgaddr), usable by mk_run and the s600ops runtime.

Note: the blob total length must be 8-byte aligned (the footer u64 total lives
at total-0x10; misalignment makes the firmware read zeros / hang), and
TableInfo2.f4 must equal the TaskDetail content length (root .. footer magic).

Usage:
    python3 kernels/vpu/gen_vpu_self.py --op mul --out /tmp/vpu_self
    python3 kernels/vpu/gen_vpu_self.py --op add --out /tmp/vpu_self_add

ACU scheduler note: the ACU .text is a fixed scheduler program for this shape
class (1x1024 f32 binary, 3 buffers), reverse-engineered as an 8-byte
instruction table in vpu_tables.py.  It is op-independent (mul and div
captures have byte-identical ACU text).  Everything else in the image and
the whole blob are emitted from scratch here.
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vpu_tables import (ACU_BIN1024, CMD_BIN1024, TPL_672,  # noqa: E402
                        DETAIL_B, DETAIL_B_GPR)

# ------------------------------------------------------------------ layout
IMG_ACU_TEXT_OFF = 0x1000
IMG_ACU_TEXT_LEN = 0x15A0
IMG_CMD_OFF = 0x3000
IMG_CMD_LEN = 0x100
IMG_TPL_OFF = 0x3100
IMG_TPL_LEN = 0x2A0
IMG_RODATA_OFF = 0x4000
IMG_RODATA_LEN = 0x3000
IMG_LEN = 0x7000

N_ELEM = 1024
BUF_SIZE = 4096
NBUF = 3

# 672B template slot indices (function nibble lives in op[8:12]) and the
# binary op table.
ALU_SLOTS = (55, 58, 60, 62)
BIN_OPS = {"add": 0x0, "max": 0x4, "min": 0x6, "mul": 0x8, "sub": 0xC}

# patch kinds (must match include/s600ops.h)
PATCH_CORE, PATCH_ADDR, PATCH_DEV, PATCH_HOST = 0, 1, 2, 3
PATCH_IMGDEV, PATCH_IMGHOST, PATCH_IMGADDR = 4, 5, 6


# ------------------------------------------------------- VPU instruction stream
def build_template(op):
    """Emit the 672-byte (84 instruction, 8B each) f32 binary template."""
    if op not in BIN_OPS:
        raise ValueError("unsupported op %r" % op)
    nib = BIN_OPS[op]
    out = bytearray()
    for i, (imm, opw) in enumerate(TPL_672):
        if i in ALU_SLOTS:
            # function nibble = op[8:12]; keep type/fields of the base word
            opw = (opw & ~0xF00) | (nib << 8)
        out += struct.pack("<II", imm, opw)
    assert len(out) == IMG_TPL_LEN
    return bytes(out)


def build_cmd(tpl_off=IMG_TPL_OFF):
    """Emit the 256-byte vpu_task_command register-init script."""
    out = bytearray()
    for i, (reg, val) in enumerate(CMD_BIN1024):
        if reg == 0xF0003048:      # VPU PC: 0x10000000 | (template_off >> 4)
            val = 0x10000000 | (tpl_off >> 4)
        elif reg == 0xF000401C:    # same address, alternate encoding
            val = 0x01000000 | (tpl_off >> 8)
        out += struct.pack("<II", reg, val)
    assert len(out) == IMG_CMD_LEN
    return bytes(out)


def build_acu_text(cmd_off=IMG_CMD_OFF):
    """Emit the ACU scheduler instruction stream (shape-class fixed table).

    The only image-relative immediate in the ACU program is the VPU cmd PC
    passed at the VPU call; it is relocated to our cmd offset.
    """
    call_imm_idx = None
    out = bytearray()
    for i, (imm, opw) in enumerate(ACU_BIN1024):
        if opw == 0xF8C10001 and (imm & 0xF0000000) == 0x10000000:
            call_imm_idx = i
            imm = 0x10000000 | (cmd_off >> 4)
        out += struct.pack("<II", imm, opw)
    assert call_imm_idx is not None
    assert len(out) == IMG_ACU_TEXT_LEN
    return bytes(out)


def build_rodata():
    """ACU rodata for the binary shape class: 0x3000 bytes of float 1.0f."""
    return struct.pack("<%dI" % (IMG_RODATA_LEN // 4), *([0x3F800000] * (IMG_RODATA_LEN // 4)))


def build_image(op):
    img = bytearray(IMG_LEN)
    img[IMG_ACU_TEXT_OFF:IMG_ACU_TEXT_OFF + IMG_ACU_TEXT_LEN] = build_acu_text(IMG_CMD_OFF)
    img[IMG_CMD_OFF:IMG_CMD_OFF + IMG_CMD_LEN] = build_cmd(IMG_TPL_OFF)
    img[IMG_TPL_OFF:IMG_TPL_OFF + IMG_TPL_LEN] = build_template(op)
    img[IMG_RODATA_OFF:IMG_RODATA_OFF + IMG_RODATA_LEN] = build_rodata()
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


def build_blob(nbuf=NBUF, buf_size=BUF_SIZE, text_delta=IMG_ACU_TEXT_OFF,
               rodata_delta=IMG_RODATA_OFF, text_size=IMG_ACU_TEXT_LEN,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", default="mul", choices=sorted(BIN_OPS))
    ap.add_argument("--out", default="/tmp/vpu_self")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    img = build_image(args.op)
    blob, patches = build_blob()
    spec = build_spec(patches)

    open(os.path.join(args.out, "image.bin"), "wb").write(img)
    open(os.path.join(args.out, "blob.bin"), "wb").write(blob)
    open(os.path.join(args.out, "spec.txt"), "w").write(spec)
    open(os.path.join(args.out, "vpu_template.bin"), "wb").write(
        img[IMG_TPL_OFF:IMG_TPL_OFF + IMG_TPL_LEN])
    open(os.path.join(args.out, "vpu_cmd.bin"), "wb").write(
        img[IMG_CMD_OFF:IMG_CMD_OFF + IMG_CMD_LEN])
    print("op=%s image=%d bytes blob=%d bytes patches=%d -> %s" % (
        args.op, len(img), len(blob), len(patches), args.out))


if __name__ == "__main__":
    main()
