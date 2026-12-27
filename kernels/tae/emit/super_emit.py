#!/usr/bin/env python3
"""Super-task emitter: multiple TAE segments (+ later VPU segments) in ONE task.

Background (see REPORT_SUPER.md):
  * A task = image + blob.  The blob is the same flatbuffer container used by
    the VPU kernels (TaskHeader / TaskBasicInfo.memspace table /
    TaskDetail.funccall.GprDesc / footer).
  * The ACU program only contains *local SRAM* addresses.  The DDR base of
    each buffer reaches the ACU through the blob's memspace table: each
    non-text memspace is bound to an ACU "GPR" register by a GprDesc
    (reg, type=1, value=memspace_index).  The TAE/setup/ptr groups select a
    GPR through the `arg` field of the `reg=0x18` setup instruction
    (arg=2 -> A, 4 -> B, 5 -> rodata, 6 -> C in the qwen_i8 kernels).
  * Therefore one task can run several TAE segments with *different* A/B/C
    buffers as long as each segment's setup groups address GPR registers that
    are bound to that segment's buffers.  This module rebuilds the blob with
    an arbitrary number of memspaces / GPR bindings and rewrites the `arg`
    fields of the setup instructions per segment.

The emitter does not modify acu_emit.py / hybrid_emit.py; it consumes
`AcuEmitter.emit(..., compact=True)` packets and composes them.
"""
import base64
import copy
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from acu_emit import EmittedKernel  # noqa: E402
from acu_emit import AcuEmitter, _u32s  # noqa: E402

# ---------------------------------------------------------------------------
# flatbuffer writer (same conventions as kernels/vpu/gen_vpu_self.py)
# ---------------------------------------------------------------------------
class FB:
    def __init__(self, blob, start=0):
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


# ---- flatbuffer table layouts (reverse engineered) ------------------------
ROOT = (16, 30, [4, 8, 0, 20, 12, 16])
SECDESC_A = (14, 24, [8, 16, 0, 0, 4])
SECDESC_B = (14, 26, [8, 16, 0, 0, 4])
A_ROOT = (14, 28, [8, 0, 12, 7, 24])       # core index at +24
MEMSPACE = (18, 44, [8, 16, 0, 4, 0, 24, 32])
MEMVAL0 = (8, 12, [0, 4])
MEMVAL1 = (8, 20, [4, 8])
TINY_A = (8, 12, [0, 4])
TINY_B = (8, 20, [4, 8])
B_ROOT = (12, 20, [7, 8, 12, 16])
B_TBL = (6, 8, [4])
FUNCCALL = (18, 28, [8, 7, 12, 0, 16, 20, 24])
EMPTY = (4, 4, [])
GPRDESC = (10, 14, [6, 5, 8])
GPRVAL = (6, 8, [4])

PATCH_CORE = 0
PATCH_ADDR = 1
PATCH_DEV = 2
PATCH_HOST = 3
PATCH_IMGDEV = 4
PATCH_IMGHOST = 5
PATCH_IMGADDR = 6


def build_detail(gprs):
    """Build TaskDetail flatbuffer (root) from [(reg, type, value), ...]."""
    b = bytearray()
    fb = FB(b)
    fb.w("<I", 0)  # root uoffset placeholder

    def gprval(v):
        return lambda: fb.table(GPRVAL, {0: ("u32", v)})

    def gprdesc(g):
        reg, typ, val = g
        return lambda: fb.table(GPRDESC, {0: ("u16", reg), 1: ("u8", typ),
                                          2: ("uoff", gprval(val))})

    def vec_gpr():
        return fb.vec_off([gprdesc(g) for g in gprs])

    def empty():
        return fb.table(EMPTY, {})

    def funccall():
        return fb.table(FUNCCALL, {0: ("uoff", vec_gpr), 1: ("u8", 1),
                                   2: ("uoff", empty), 4: ("u32", 0x10),
                                   5: ("u32", 8), 6: ("uoff", empty)})

    def b1():
        return fb.table(B_TBL, {0: ("uoff", lambda: fb.vec_off([funccall]))})

    def t3():
        return fb.table(B_TBL, {0: ("uoff", lambda: fb.vec_u32(
            [0x16, 0, 0, 0, 0, 0]))})

    root = fb.table(B_ROOT, {0: ("u8", 1), 1: ("uoff", b1),
                             2: ("uoff", lambda: fb.string(",")),
                             3: ("uoff", t3)})
    struct.pack_into("<I", b, 0, root)
    return bytes(b)


_TMPL_PATH = os.path.join(HERE, "super_detail_templates.json")
_TMPL_CACHE = {}


def load_detail_templates():
    """Captured TaskDetail wire layouts (known-good for the firmware).

    The firmware parses section B with a fixed wire layout, so the detail is
    taken from captured kernels and only patched in place:
      "5": qwen i8 / 3-buffer (5 GPR entries, 560 B)
      "6": VPU pow/mod 4-buffer (6 GPR entries, 592 B)
    """
    if not _TMPL_CACHE:
        with open(_TMPL_PATH) as f:
            raw = json.load(f)
        for k, v in raw.items():
            _TMPL_CACHE[k] = base64.b64decode(v)
    return _TMPL_CACHE


def _detail_gpr_layout(detail):
    """Locate the GPR vector / per-entry patch offsets inside a detail."""
    def u16(o):
        return struct.unpack_from("<H", detail, o)[0]

    def u32(o):
        return struct.unpack_from("<I", detail, o)[0]

    def i32(o):
        return struct.unpack_from("<i", detail, o)[0]

    def fields(tpos):
        vpos = tpos - i32(tpos)
        vs = u16(vpos)
        return {i: u16(vpos + 4 + 2 * i) for i in range((vs - 4) // 2)}

    root = u32(0)
    f = fields(root)
    p1 = root + f[1]
    t1 = p1 + u32(p1)
    f1 = fields(t1)
    p0 = t1 + f1[0]
    fcvec = p0 + u32(p0)
    assert u32(fcvec) == 1, "expected exactly one funccall"
    ep0 = fcvec + 4
    fc = ep0 + u32(ep0)
    ff = fields(fc)
    f0_off = fc + ff[0]
    vec = f0_off + u32(f0_off)
    n = u32(vec)
    slots = []
    for k in range(n):
        ep = vec + 4 + 4 * k
        desc = ep + u32(ep)
        df = fields(desc)
        gv = desc + df[2]
        gtp = gv + u32(gv)
        gf = fields(gtp)
        slots.append({
            "vec_slot": ep,
            "desc": desc,
            "reg_off": desc + df[0],
            "type_off": desc + df[1],
            "val_off": gtp + gf[0],
            "vtable": desc - i32(desc),
            "vtable_val": gtp - i32(gtp),
        })
    return {"root": root, "funccall": fc, "f0_off": f0_off, "vec": vec,
            "n": n, "slots": slots}


def patch_detail_gprs(detail, gprs):
    """Patch an existing detail template to the given GPR list (same count)."""
    b = bytearray(detail)
    lay = _detail_gpr_layout(bytes(b))
    if len(gprs) != lay["n"]:
        raise ValueError("template has %d GPRs, got %d" % (lay["n"], len(gprs)))
    for sl, (reg, typ, val) in zip(lay["slots"], gprs):
        struct.pack_into("<H", b, sl["reg_off"], reg)
        b[sl["type_off"]] = typ
        struct.pack_into("<I", b, sl["val_off"], val)
    return bytes(b)


def extend_detail_gprs(detail, gprs):
    """Extend a captured detail template with extra GPR entries.

    The captured wire layout is kept byte-for-byte; a fresh GPR vector plus
    fresh GprDesc/GprVal tables for ALL entries are appended (flatbuffers
    only allow forward uoffsets) and the funccall's GPR-vector uoffset is
    repointed at the new vector.
    """
    b = bytearray(detail)
    lay = _detail_gpr_layout(bytes(b))
    n_old = lay["n"]
    if len(gprs) < n_old:
        raise ValueError("template has %d GPRs, cannot shrink to %d" %
                         (n_old, len(gprs)))
    if len(gprs) == n_old:
        return patch_detail_gprs(detail, gprs)
    slots = lay["slots"]
    vt_desc = slots[0]["vtable"]
    vt_val = slots[0]["vtable_val"]
    while len(b) % 4:
        b.append(0)
    nvec = len(b)
    b += struct.pack("<I", len(gprs))
    vec_slots = []
    for _ in gprs:
        vec_slots.append(len(b))
        b += struct.pack("<I", 0)
    for k, (reg, typ, val) in enumerate(gprs):
        while len(b) % 4:
            b.append(0)
        dpos = len(b)
        b += struct.pack("<i", dpos - vt_desc)   # soffset -> GprDesc vtable
        b += bytes(4)
        b[dpos + 5] = typ & 0xFF
        struct.pack_into("<H", b, dpos + 6, reg)
        b += struct.pack("<I", 0)                # uoffset to GprVal (patched)
        while len(b) % 4:
            b.append(0)
        vpos = len(b)
        b += struct.pack("<i", vpos - vt_val)    # soffset -> GprVal vtable
        b += struct.pack("<I", val)
        struct.pack_into("<I", b, dpos + 8, vpos - (dpos + 8))
        struct.pack_into("<I", b, vec_slots[k], dpos - vec_slots[k])
    struct.pack_into("<I", b, lay["f0_off"],
                     (nvec - lay["f0_off"]) & 0xFFFFFFFF)
    return bytes(b)


def build_blob(memspaces, gprs, core=0, detail=None):
    """Build a complete task blob.

    memspaces: list of dicts in flatbuffer order:
        {"kind": "text"|"rodata", "size": int, "delta": image_delta}
        {"kind": "buf", "size": int, "buf": buffer_index}
    gprs: list of (reg, type, value) exactly len(memspaces) entries; the
        last one is the special (3, 2, 0xffff) entry.
    Returns (blob_bytes, patches) with patches in the runtime s600_patch_t
    format (kind, blob_offset, buf, delta).
    """
    assert len(gprs) == len(memspaces)
    b = bytearray(0x88)
    patches = []

    def patch(kind, off, buf=-1, delta=0):
        patches.append((kind, off, buf, delta))

    b[0:8] = struct.pack("<II", 0x80, 0)
    struct.pack_into("<I", b, 0x08, 0x14)
    struct.pack_into("<HH", b, 0x0C, ROOT[0], ROOT[1])
    for i, o in enumerate(ROOT[2]):
        struct.pack_into("<H", b, 0x10 + 2 * i, o)
    struct.pack_into("<i", b, 0x1C, 0x10)
    struct.pack_into("<I", b, 0x20, 0x70 - 0x20)
    struct.pack_into("<I", b, 0x24, 0x48 - 0x24)
    struct.pack_into("<HH", b, 0x3A, SECDESC_B[0], SECDESC_B[1])
    for i, o in enumerate(SECDESC_B[2]):
        struct.pack_into("<H", b, 0x3E + 2 * i, o)
    struct.pack_into("<i", b, 0x48, 0x0E)
    struct.pack_into("<HH", b, 0x62, SECDESC_A[0], SECDESC_A[1])
    for i, o in enumerate(SECDESC_A[2]):
        struct.pack_into("<H", b, 0x66 + 2 * i, o)
    struct.pack_into("<i", b, 0x70, 0x0E)
    struct.pack_into("<Q", b, 0x78, 0x80)

    assert len(b) == 0x88
    fb = FB(b, 0x88)
    fb.w("<I", 0)  # root uoffset placeholder

    recs = []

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
            0: ("u64", 0),
            1: ("u64", size),
            3: ("uoff", subvec),
            5: ("u64", 0),
            6: ("u64", 0),
        })
        rec["top"] = tpos
        rec["addr"] = tpos + 8
        return rec

    def mk(i):
        ms = memspaces[i]
        rec = build_memspace(ms["size"], ms.get("delta", 0), ms.get("buf"))
        recs.append((ms, rec))
        return rec["top"]

    def build_memspaces():
        return fb.vec_off([(lambda i=i: mk(i)) for i in range(len(memspaces))])

    aroot = fb.table(A_ROOT, {
        0: ("uoff", build_memspaces),
        2: ("u32", 0xDAB),
        3: ("u8", 1),
        4: ("u32", core),
    })
    struct.pack_into("<I", b, 0x88, aroot - 0x88)

    for ms, rec in recs:
        t = rec["top"]
        if ms["kind"] in ("text", "rodata"):
            d = ms.get("delta", 0)
            patch(PATCH_IMGADDR, rec["addr"], -1, d)
            patch(PATCH_IMGDEV, t + 24, -1, d)
            patch(PATCH_IMGHOST, t + 32, -1, d)
            patch(PATCH_IMGDEV, rec["sub0"], -1, d)
            patch(PATCH_IMGHOST, rec["sub1"], -1, d)
        else:
            bi = ms["buf"]
            dd = ms.get("delta", 0)
            patch(PATCH_ADDR, rec["addr"], bi, dd)
            patch(PATCH_DEV, t + 24, bi, dd)
            patch(PATCH_HOST, t + 32, bi, dd)
            patch(PATCH_DEV, rec["sub0"], bi, dd)
            patch(PATCH_HOST, rec["sub1"], bi, dd)

    aux_pos = fb.vec_off([
        lambda: fb.table(TINY_A, {1: ("u64", 0)}),
        lambda: fb.table(TINY_B, {0: ("u32", 4), 1: ("u64", 0)}),
    ])
    while len(b) % 8:
        b.append(0)
    seca_end = len(b)
    seca_fb_size = seca_end - 0x88
    seca_total = seca_end - 0x80
    struct.pack_into("<I", b, 0x74, seca_fb_size)
    struct.pack_into("<Q", b, 0x80, seca_total)

    # section B: BASICEND + detail + empty table + footer + HBFW_END
    secb_prefix = len(b)
    b += b"BASICEND"
    if detail is None:
        detail = build_detail(gprs)
    assert len(b) % 4 == 0
    b += detail
    # pad so that (detail + 0x20 footer/HBFW_END) is 8-byte aligned
    while (len(b) + 0x20) % 8:
        b.append(0)
    total = len(b) + 0x20
    b += bytes([0x04, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00, 0x00])  # empty table
    b += struct.pack("<IIQ", 0xF83978A7, 0x000C0024, total)
    b += b"HBFW_END"
    assert len(b) == total, (len(b), total)
    struct.pack_into("<Q", b, 0x50, secb_prefix)
    struct.pack_into("<Q", b, 0x58, total - 8 - secb_prefix)
    struct.pack_into("<Q", b, 0x30, total)
    struct.pack_into("<I", b, 0x28, total - 0x18)
    struct.pack_into("<I", b, 0x2C, total - 0x20)
    struct.pack_into("<I", b, 0x4C, total - secb_prefix - 0x20)
    return bytes(b), patches


# ---------------------------------------------------------------------------
# blob parser (validation / debugging)
# ---------------------------------------------------------------------------
def parse_blob(blob):
    """Return dict with memspace list and gpr list of an existing blob."""
    def u16(o):
        return struct.unpack_from("<H", blob, o)[0]

    def u32(o):
        return struct.unpack_from("<I", blob, o)[0]

    def i32(o):
        return struct.unpack_from("<i", blob, o)[0]

    def u64(o):
        return struct.unpack_from("<Q", blob, o)[0]

    def fields(tpos):
        vs, os_ = struct.unpack_from("<HH", blob, tpos - i32(tpos))
        vpos = tpos - i32(tpos)
        return {i: u16(vpos + 4 + 2 * i) for i in range((vs - 4) // 2)}

    root = 0x88 + u32(0x88)
    f = fields(root)
    vp = root + f[0]
    vec = vp + u32(vp)
    n = u32(vec)
    ms = []
    for i in range(n):
        ep = vec + 4 + 4 * i
        tp = ep + u32(ep)
        mf = fields(tp)
        ms.append({"size": u64(tp + mf[1]) if 1 in mf else 0})
    be = blob.find(b"BASICEND")
    s = be + 8
    r = s + u32(s)
    rf = fields(r)
    p1 = r + rf[1]
    t1 = p1 + u32(p1)
    f1 = fields(t1)
    fcp = t1 + f1[0]
    fcvec = fcp + u32(fcp)
    nfc = u32(fcvec)
    gprs = []
    for j in range(nfc):
        ep = fcvec + 4 + 4 * j
        fp = ep + u32(ep)
        ff = fields(fp)
        gp = fp + ff[0]
        gvec = gp + u32(gp)
        ng = u32(gvec)
        g = []
        for k in range(ng):
            ge = gvec + 4 + 4 * k
            gtp = ge + u32(ge)
            gf = fields(gtp)
            reg = u16(gtp + gf[0])
            typ = blob[gtp + gf[1]]
            vp2 = gtp + gf[2]
            vtp = vp2 + u32(vp2)
            vf = fields(vtp)
            val = u32(vtp + vf[0])
            g.append((reg, typ, val))
        gprs.append(g)
    return {"memspaces": ms, "gprs": gprs}


# ---------------------------------------------------------------------------
# super-task emitter
# ---------------------------------------------------------------------------
DEFAULT_CLUSTER_REGS = [
    {"A": 2, "B": 4, "ro": 5, "C": 6},          # cluster 0 (original qwen i8)
]
# qwen i8: setup group `reg=0x18` arg -> buffer role
ARG_ROLE = {2: "A", 4: "B", 5: "ro", 6: "C"}


def _own_build_image_large(OA, shape_key, template_bytes, cmd_patch=None):
    """Build an own VPU packet image allowing templates over the 0x8000 limit."""
    import struct as _st
    sh = OA.T.SHAPES[shape_key]
    text = OA.G.build_acu_text(sh["text"], OA.CMD_OFF)
    shape_cmd = sh["cmd"]
    if cmd_patch:
        c = bytearray(shape_cmd)
        for i in range(len(c) // 8):
            reg = _st.unpack_from("<I", c, i * 8)[0]
            if reg in cmd_patch:
                _st.pack_into("<I", c, i * 8 + 4, cmd_patch[reg] & 0xFFFFFFFF)
        shape_cmd = bytes(c)
    cmd = OA.G.build_cmd(shape_cmd, OA.TPL_OFF)
    ro = OA.G.build_rodata(sh)
    tpl_off = 0x4000
    ro_off = (tpl_off + len(template_bytes) + 0xFF) & ~0xFF
    # the builder returns these via the image; recompute image layout the same
    # way own_asm does but with tpl_off=0x4000 and a later rodata (cmd/tpl
    # relocs are patched by the caller from the cmd block itself).
    img_len = max(OA.IMG_LEN, ro_off + len(ro) + 0x1000)
    img = bytearray((img_len + 0xFF) & ~0xFF)
    img[OA.TEXT_OFF:OA.TEXT_OFF + len(text)] = text
    img[OA.CMD_OFF:OA.CMD_OFF + len(cmd)] = cmd
    img[tpl_off:tpl_off + len(template_bytes)] = template_bytes
    img[ro_off:ro_off + len(ro)] = ro
    reloc = []
    for i in range(len(text) // 8):
        imm, opw = _st.unpack_from("<II", text, i * 8)
        if opw == 0xF8C10001 and (imm >> 28) == 1:
            reloc.append((OA.TEXT_OFF + i * 8, 0))
    for i in range(len(cmd) // 8):
        reg, _v = _st.unpack_from("<II", cmd, i * 8)
        if reg == 0xF0003048:
            reloc.append((OA.CMD_OFF + i * 8 + 4, 0))
        elif reg == 0xF000401C:
            reloc.append((OA.CMD_OFF + i * 8 + 4, 1))
    reloc.sort()
    return bytes(img), reloc


class SuperEmitter:
    """Compose TAE (qwen_i8) and VPU (own kernel) segments into one task."""

    def __init__(self, model_path=None):
        self.emu = AcuEmitter(model_path) if model_path else AcuEmitter()
        self.model = self.emu.model
        self.ro_q = self.model["rodata_q"]
        self._segs = {}

    # -- segment loaders ---------------------------------------------------
    def load_tae(self, shape, scales=None):
        M, K, N = shape
        ker = self.emu.emit(M, K, N, scales=scales, compact=True)
        acu = ker.layout["acu_off"]
        tb = ker.layout["text_bytes"]
        raw = struct.unpack_from("<%dI" % (tb // 4), ker.image, acu)
        imms = list(raw[0::2])
        ops = list(raw[1::2])
        ro_off = ker.layout["ro_off"]
        ro_rec = list(struct.unpack_from("<4f", ker.image, ro_off))
        bufs = [tuple(x) for x in ker.bufs]     # idx 0=B, 1=A, 2=C
        return {
            "kind": "tae", "shape": (M, K, N), "M": M, "K": K, "N": N,
            "ops": ops, "imms": imms, "text_bytes": tb,
            "ro": {"N": N, "rec": ro_rec, "bytes": None},
            "ro_size": N * 16,
            "buf_sizes": {"B": bufs[0][1], "A": bufs[1][1], "C": bufs[2][1]},
            "args": {2: "A", 4: "B", 5: "ro", 6: "C"},
        }

    def load_vpu(self, shape_key, template_bytes, ro_off=None,
                 cmd_patch=None):
        """Build an own VPU kernel packet and extract its composable parts."""
        own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
        if own_dir not in sys.path:
            sys.path.insert(0, own_dir)
        import own_asm as OA  # noqa: E402
        import struct as _st
        sh = OA.T.SHAPES[shape_key]
        img, reloc = _own_build_image_large(OA, shape_key, template_bytes,
                                            cmd_patch=cmd_patch)
        text_len = len(sh["text"])
        text = bytes(img[0x1000:0x1000 + text_len])
        cmd = bytes(img[0x3000:0x3100])
        tpl = bytes(template_bytes)
        if ro_off is None:
            ro_off = (0x4000 + len(tpl) + 0xFF) & ~0xFF
        ro = bytes(img[ro_off:ro_off + sh["ro_words"] * 4])
        # own kernel memspace order: [text, buf2, buf1, ro, buf0] with
        # GPRs [6,5,4,2,3]: arg 2 -> buf0, 4 -> ro, 5 -> buf1, 6 -> buf2.
        # square buffers (bin/f16un) have buf_size for all three buffers.
        bufs = [(0, sh["buf_size"], 1), (1, sh["buf_size"], 1),
                (2, sh["buf_size"], 2)]
        return {
            "kind": "vpu", "shape_key": shape_key,
            "text": text, "text_bytes": text_len,
            "cmd": cmd, "tpl": tpl, "ro": {"bytes": ro, "size": len(ro),
                                            "rec": None, "N": 0},
            "ro_size": len(ro),
            "buf_sizes": {"b0": bufs[0][1], "b1": bufs[1][1],
                          "b2": bufs[2][1]},
            "args": {2: "b0", 4: "ro", 5: "b1", 6: "b2"},
            "bufs": bufs,
            "packet_reloc": reloc,
        }

    def load_vpu_packed(self, base_op, base_bucket, template_bytes):
        """Load a captured *packed* base program (vpu_progs) for composition.

        Packed programs are arbitrary-size 3-buffer elementwise kernels
        (window = whole bucket in L1, up to 16 KB per pass); the ACU text and
        cmd block come from the captured image, the VPU template is replaced
        by ours.  Layout observed in the captured slice for base_op
        'binary.mul' (buckets 2048/3072):
            [0x1000, text_end)  ACU text (0x1600 B, ends at first 0x3f800000)
            [text_end, old_tpl) rodata (opaque, size = old_tpl - text_end)
            [old_tpl, cmd)      original template (replaced)
            [cmd, cmd+0x100)    cmd block (two template-PC regs at +0x14/+0x24)
        buffer sizes come from the bucket entry (all three equal the bucket
        byte size); arg ids are the usual own-kernel {2:b0,4:ro,5:b1,6:b2}.
        """
        own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
        if own_dir not in sys.path:
            sys.path.insert(0, own_dir)
        import own_asm as OA  # noqa: E402
        import vpu_progs as _VP  # noqa: E402
        import struct as _st
        progs = _VP.PROGS[base_op]
        v = progs["buckets"][base_bucket]
        img = OA.lz4_decompress(progs["img_lz4"], progs["img_total"])
        sl = bytes(img[v["off"]:v["off"] + v["img_len"]])
        cmds = OA._find_cmds(sl)
        if len(cmds) != 1:
            raise SystemExit("packed %s/%d: expected 1 cmd, got %d" %
                             (base_op, base_bucket, len(cmds)))
        cs = cmds[0]
        old_tpl = (_st.unpack_from("<I", sl, cs + 0x14)[0] & 0x0FFFFFFF) << 4
        fill = 0x3F800000
        words = _st.unpack_from("<%dI" % ((old_tpl - 0x1000) // 4), sl, 0x1000)
        ff = next((i for i, w in enumerate(words) if w == fill), None)
        if ff is None:
            # 16 KB+ buckets carry no 0x3f800000 fill: the ACU text runs to
            # the (replaced) template and there is no rodata.
            text_end = old_tpl
        else:
            text_end = 0x1000 + ff * 4
        text = sl[0x1000:text_end]
        if len(text) % 16:
            raise SystemExit("packed text not 16B aligned: %d" % len(text))
        ro = sl[text_end:old_tpl]
        cmd = sl[cs:cs + 0x100]
        bufsz = [int(x[1]) for x in v["bufs"]]
        if len(bufsz) != 3:
            raise SystemExit("packed bufs != 3")
        return {
            "kind": "vpu", "shape_key": "packed:%s:%d" % (base_op, base_bucket),
            "text": text, "text_bytes": len(text),
            "cmd": cmd, "tpl": bytes(template_bytes),
            "ro": {"bytes": ro, "size": len(ro), "rec": None, "N": 0},
            "ro_size": len(ro),
            "buf_sizes": {"b0": bufsz[0], "b1": bufsz[1], "b2": bufsz[2]},
            "args": {2: "b0", 4: "ro", 5: "b1", 6: "b2"},
            "packet_reloc": [],
        }

    def load_vpu_single(self, shape_key, template_bytes, ro_off=None,
                        cmd_patch=None, text_bytes=None):
        """Load ONLY the first ACU call of an own VPU kernel (one bin chunk).

        own text prologue:  f8300001 (start)
                            ... first ACU call ...
                            fc000000 imm=0x100 (barrier)
                            ... per-chunk loop (calls >= 2 for bin512/1024) ...
        For a float shape a single call is enough when the template operates
        on one 64-word chunk (e.g. rmsnorm row pass of 128 words uses 2 calls
        -> use the bin128 shape whose whole n = 64?  No: binN is word count;
        bin64 = 64 words = 256 B = one call for D=128 f32).
        """
        own_dir = os.path.normpath(os.path.join(HERE, "..", "..", "own"))
        if own_dir not in sys.path:
            sys.path.insert(0, own_dir)
        import own_asm as OA  # noqa: E402
        sh = OA.T.SHAPES[shape_key]
        img, reloc = _own_build_image_large(OA, shape_key, template_bytes,
                                            cmd_patch=cmd_patch)
        full = bytes(img[0x1000:0x1000 + len(sh["text"])])
        # cut at the first barrier (fc000000 reg=c0)
        cut = None
        for i in range(len(full) // 8):
            imm, op = struct.unpack_from("<II", full, i * 8)
            if op == 0xFC000000:
                cut = (i + 1) * 8
                break
        if cut is None or cut % 16:
            raise SystemExit("cannot find 16B-aligned barrier in own text")
        if text_bytes is not None and cut != text_bytes:
            raise SystemExit("barrier cut %d != requested %d" %
                             (cut, text_bytes))
        text = full[:cut] + bytes(16)  # 16B pad for safety
        text = text[:cut]  # keep exactly cut bytes; cut is 16B multiple
        cmd = bytes(img[0x3000:0x3100])
        tpl = bytes(template_bytes)
        if ro_off is None:
            ro_off = (0x4000 + len(tpl) + 0xFF) & ~0xFF
        ro = bytes(img[ro_off:ro_off + sh["ro_words"] * 4])
        return {
            "kind": "vpu", "shape_key": shape_key,
            "text": text, "text_bytes": len(text),
            "cmd": cmd, "tpl": tpl,
            "ro": {"bytes": ro, "size": len(ro), "rec": None, "N": 0},
            "ro_size": len(ro),
            "buf_sizes": {"b0": sh["buf_size"], "b1": sh["buf_size"],
                          "b2": sh["buf_size"]},
            "args": {2: "b0", 4: "ro", 5: "b1", 6: "b2"},
            "packet_reloc": reloc,
        }

    # -- composition -------------------------------------------------------
    def emit(self, segspecs, name="tae_super"):
        """Compose a super-task.

        segspecs: list of segment dicts.  Common keys:
          "gpr": {role: gpr_reg}   (TAE roles: A,B,C,ro; VPU roles: b0,b1,b2,ro)
          "buf": {role: buf_index} (TAE: A,B,C; VPU: b0,b1,b2)
          "ro_key": hashable key for sharing an identical rodata block
          "dtype": "tae" (default) | "vpu"
          tae: "shape": (M,K,N), optional "scales"
          vpu: "shape_key", "template_bytes" or "template" (bytes),
               optional "cmd_patch"
        """
        loaded = []
        for sp in segspecs:
            if sp.get("dtype") in ("vpu", "vpu_single", "vpu_packed") or sp.get("kind") == "vpu":
                tpl = sp.get("template_bytes", sp.get("template"))
                if tpl is None:
                    raise SystemExit("vpu segment needs template_bytes")
                if sp.get("dtype") == "vpu_packed":
                    ld = self.load_vpu_packed(sp["packed_base"],
                                              sp["packed_bucket"], tpl)
                elif sp.get("dtype") == "vpu_single":
                    ld = self.load_vpu_single(sp["shape_key"], tpl,
                                              ro_off=sp.get("ro_off"),
                                              cmd_patch=sp.get("cmd_patch"))
                else:
                    ld = self.load_vpu(sp["shape_key"], tpl,
                                       ro_off=sp.get("ro_off"),
                                       cmd_patch=sp.get("cmd_patch"))
                ld["spec"] = sp
            else:
                ld = self.load_tae(sp["shape"], sp.get("scales"))
                ld["spec"] = sp
            loaded.append(ld)

        # Optional (isa2): strip per-segment own-kernel S4 finish flags
        # (imm 0x400,0x800,0x4000000,0x8000000 at the tail of every own VPU
        # text, plus trailing zero padding in packed texts) and append ONE S4
        # at the very end of the super-task.  Env-gated A/B experiment.
        #
        # WARNING (board-verified 2026-12-26): SUPER_SINGLE_S4=1 WITHOUT
        # SUPER_SYNC=vpu|all HANGS the task (back-to-back VPU calls with no
        # inter-segment wait never return).  It is therefore only allowed
        # together with SUPER_SYNC=vpu|all; even then it is NOT more
        # deterministic than the default build (s4+vpu is still flaky, s4+all
        # changes the numerics) -> default OFF, do not ship.
        _single_s4 = os.environ.get("SUPER_SINGLE_S4", "") in ("1", "true", "yes")
        if _single_s4 and os.environ.get("SUPER_SYNC", "").lower()                 not in ("vpu", "all"):
            raise SystemExit(
                "SUPER_SINGLE_S4=1 requires SUPER_SYNC=vpu|all "
                "(S4 strip without inter-segment wait hangs the BPU task)")
        if _single_s4:
            _S4 = [(0x400, 0xfc000000), (0x800, 0xfc000000),
                   (0x04000000, 0xfc000000), (0x08000000, 0xfc000000)]
            for ld in loaded:
                if ld["kind"] != "vpu":
                    continue
                _t = ld["text"]
                _ops = [struct.unpack_from("<II", _t, i * 8)
                        for i in range(len(_t) // 8)]
                _cut = None
                for _i in range(len(_ops) - 4, -1, -1):
                    if _ops[_i:_i + 4] == _S4:
                        _cut = _i
                        break
                if _cut is None:
                    raise SystemExit("SUPER_SINGLE_S4: S4 tail not found")
                for _imm, _op in _ops[_cut + 4:]:
                    if _op != 0 or _imm != 0:
                        raise SystemExit("SUPER_SINGLE_S4: nonzero after S4")
                _ops = _ops[:_cut]
                ld["text"] = b"".join(struct.pack("<II", a, b)
                                      for a, b in _ops)
                ld["text_bytes"] = len(ld["text"])

        # ---- rodata regions (per distinct ro_key) ------------------------
        ro_regions = []
        ro_map = {}
        for ld in loaded:
            sp = ld["spec"]
            if sp.get("ro_buf") is not None:
                # TAE rodata lives in a caller-provided buffer (per-layer
                # scales as a DDR buffer) -> no image rodata block.
                ld["ro_key"] = None
                continue
            if sp.get("ro_bytes") is not None:
                key = sp.get("ro_key", ("robytes", len(ro_regions)))
            elif "ro_key" in sp and sp["ro_key"] is not None:
                key = sp["ro_key"]
            elif ld["kind"] == "tae":
                key = ("tae", ld["shape"], tuple(ld["ro"]["rec"]))
            else:
                key = ("vpu", sum(1 for x in loaded[:loaded.index(ld)]
                                  if x["kind"] == "vpu"))
            ld["ro_key"] = key
            if key not in ro_map:
                ro_map[key] = len(ro_regions)
                if sp.get("ro_bytes") is not None:
                    rb = bytes(sp["ro_bytes"])
                    ro_regions.append({"N": 0, "rec": None, "bytes": rb,
                                       "size": len(rb)})
                elif ld["kind"] == "tae":
                    ro_regions.append({"N": ld["ro"]["N"], "rec": ld["ro"]["rec"],
                                       "bytes": None,
                                       "size": ld["ro"]["N"] * 16})
                else:
                    ro_regions.append({"N": 0, "rec": None,
                                       "bytes": ld["ro"]["bytes"],
                                       "size": ld["ro"]["size"]})

        # ---- text layout + VPU sub-blocks --------------------------------
        # inter-segment sync: FLAG(S1) waits the TAE/VPU engines (README.md
        # "ACU<->VPU sync"): insert S1={1,4,0x4000,0x10000} after a segment
        # when SUPER_SYNC is "all" (both kinds) or "vpu" (only after VPU).
        # WARNING (experiment-only, default off): SUPER_SYNC=all changes the
        # numerical result; SUPER_SINGLE_S4=1 alone HANGS (stripped S4 leaves
        # nothing waiting the final VPU); neither fixes the residual ~5-10%
        # VPU<->VPU/TAE write-back race.  Keep them off unless debugging.
        # NOTE: "all" changes the numerics (fb83d942/f19264e1 vs fc28fe3c) ->
        # do not enable by default.  (SUPER_SLOT slot-wait triple at segment
        # end was tried and hangs; SUPER_SYNC=s4* strip modes are superseded
        # by SUPER_SINGLE_S4 and were removed.)
        _sync = os.environ.get("SUPER_SYNC", "").lower()
        S1_BITS = [0x1, 0x4, 0x4000, 0x10000]
        def _need_sync(ld):
            if _sync == "all":
                return True
            if _sync == "vpu":
                return ld["kind"] == "vpu"
            return False
        text_off = 0x1000
        cur = text_off
        seg_text = []
        for ld in loaded:
            assert ld["text_bytes"] % 16 == 0, "segment text not 16B aligned"
            seg_text.append(cur)
            cur += ld["text_bytes"]
            if _need_sync(ld):
                cur += 8 * len(S1_BITS)
        text_total = cur - text_off
        cur = (cur + 0xFF) & ~0xFF
        # per-VPU segment cmd / template blocks
        for ld in loaded:
            if ld["kind"] != "vpu":
                continue
            tpl_len = len(ld["tpl"])
            cmd_len = len(ld["cmd"])
            ld["cmd_off"] = cur
            cur += (cmd_len + 0x1F) & ~0x1F
            cur = (cur + 0xFF) & ~0xFF
            ld["tpl_off"] = cur
            cur += (tpl_len + 0xFF) & ~0xFF
            cur = 0xFF & (cur + 0x7F) if False else ((cur + 0xFF) & ~0xFF)
        # rodata blocks
        for rb in ro_regions:
            rb["delta"] = cur
            cur += (rb["size"] + 0xFF) & ~0xFF
        image_len = (cur + 0xFFF) & ~0xFFF
        if image_len < 0x2000:
            image_len = 0x2000

        img = bytearray(image_len)
        for rb in ro_regions:
            if rb["bytes"] is not None:
                img[rb["delta"]:rb["delta"] + rb["size"]] = rb["bytes"]
            else:
                for c in range(rb["N"]):
                    struct.pack_into("<4f", img, rb["delta"] + c * 16, *rb["rec"])

        # ---- ACU text -----------------------------------------------------
        all_ops, all_imms = [], []
        relocs = []
        for ld, toff in zip(loaded, seg_text):
            sp = ld["spec"]
            if ld["kind"] == "tae":
                ops = list(ld["ops"])
                imms = list(ld["imms"])
                # rewrite F5 GPR args per segment
                arg_map = {}
                for oarg, role in ld["args"].items():
                    if role in sp["gpr"]:
                        arg_map[oarg] = sp["gpr"][role]
                for i, op in enumerate(ops):
                    if ((op >> 20) & 0xFF) in (0x18, 0x98) and ((op >> 16) & 0xF) == 0:
                        a = op & 0xFFFF
                        if a in arg_map:
                            ops[i] = (op & 0xFFFF0000) | (arg_map[a] & 0xFFFF)
            else:
                text = bytearray(ld["text"])
                # rewrite F5 GPR args
                arg_map = {}
                for oarg, role in ld["args"].items():
                    if role in sp["gpr"]:
                        arg_map[oarg] = sp["gpr"][role]
                ops, imms = [], []
                for i in range(len(text) // 8):
                    imm, op = struct.unpack_from("<II", text, i * 8)
                    if ((op >> 20) & 0xFF) in (0x18, 0x98) and ((op >> 16) & 0xF) == 0:
                        a = op & 0xFFFF
                        if a in arg_map:
                            op = (op & 0xFFFF0000) | (arg_map[a] & 0xFFFF)
                    ops.append(op)
                    imms.append(imm)
                # patch VPU call imm -> this segment's cmd block, add reloc
                for i in range(len(ops)):
                    if ops[i] == 0xF8C10001 and (imms[i] >> 28) == 1:
                        imms[i] = 0x10000000 | (ld["cmd_off"] >> 4)
                        relocs.append((toff + i * 8, 0))
                # place cmd block, patch template pointers, add relocs
                cmd = bytearray(ld["cmd"])
                for i in range(len(cmd) // 8):
                    reg = struct.unpack_from("<I", cmd, i * 8)[0]
                    if reg == 0xF0003048:
                        struct.pack_into("<I", cmd, i * 8 + 4,
                                         0x10000000 | (ld["tpl_off"] >> 4))
                        relocs.append((ld["cmd_off"] + i * 8 + 4, 0))
                    elif reg == 0xF000401C:
                        struct.pack_into("<I", cmd, i * 8 + 4,
                                         0x01000000 | (ld["tpl_off"] >> 8))
                        relocs.append((ld["cmd_off"] + i * 8 + 4, 1))
                img[ld["cmd_off"]:ld["cmd_off"] + len(cmd)] = cmd
                img[ld["tpl_off"]:ld["tpl_off"] + len(ld["tpl"])] = ld["tpl"]
            all_ops += ops
            all_imms += imms
            if _need_sync(ld):
                for bit in S1_BITS:
                    all_ops.append(0xFC000000)
                    all_imms.append(bit)
        if _single_s4:
            if len(all_ops) & 1:
                all_ops.append(0xFC000000)
                all_imms.append(0)
            for _imm in (0x400, 0x800, 0x4000000, 0x8000000):
                all_ops.append(0xFC000000)
                all_imms.append(_imm)
        if len(all_ops) & 1:
            raise SystemExit("odd total instruction count")
        raw = []
        for imm, op in zip(all_imms, all_ops):
            raw.append(imm)
            raw.append(op)
        img[text_off:text_off + len(raw) * 4] = struct.pack(
            "<%dI" % len(raw), *raw)
        text_bytes = len(all_ops) * 8
        relocs.sort()

        # ---- memspaces / GPR bindings -------------------------------------
        # A GPR register is the identity of a (kind, buf/ro) binding.
        reg_bind = {}        # reg -> ("buf", buf_idx, size) | ("ro", ro_key)
        memspaces = [{"kind": "text", "size": text_bytes, "delta": text_off}]
        gprs = []
        order = []

        def add_binding(reg, kind, obj, size, off=0):
            key = (kind, obj, off)
            if reg in reg_bind:
                old = reg_bind[reg]
                if (old[0], old[1], old[3]) != key:
                    raise SystemExit(
                        "GPR %d bound to %r and %r" % (reg, reg_bind[reg], key))
                return
            reg_bind[reg] = (key[0], key[1], size, key[2])
            if kind == "buf":
                ms = {"kind": "buf", "size": max(size - off, 0), "buf": obj,
                      "delta": off}
            else:
                rb = ro_regions[obj]
                ms = {"kind": "rodata", "size": rb["size"],
                      "delta": rb["delta"]}
            memspaces.append(ms)
            gprs.append((reg, 1, len(memspaces) - 1))
            order.append(reg)

        for ld in loaded:
            sp = ld["spec"]
            gpr = sp["gpr"]
            buf = sp.get("buf", {})
            for role, reg in gpr.items():
                if role == "ro" and sp.get("ro_buf") is not None:
                    add_binding(reg, "buf", sp["ro_buf"], ld["ro_size"],
                                sp.get("buf_off", {}).get(role, 0))
                elif role == "ro":
                    rkey = ld.get("ro_key")
                    ridx = ro_map.get(rkey)
                    if ridx is None:
                        raise SystemExit("ro_key %r not found" % (rkey,))
                    rb = ro_regions[ridx]
                    # resolve region index: ro_map maps key->idx
                    add_binding(reg, "ro", ridx, rb["size"])
                else:
                    bi = buf[role]
                    bso = sp.get("buf_size_override", {})
                    size = bso.get(role, ld["buf_sizes"].get(role, 0))
                    add_binding(reg, "buf", bi, size,
                                sp.get("buf_off", {}).get(role, 0))
        gprs.append((3, 2, 0xFFFF))

        # ---- buffer table (merge: max size, usage 2 if any producer) ------
        bufs = {}
        for ld in loaded:
            sp = ld["spec"]
            entries = list(sp.get("buf", {}).items())
            if sp.get("ro_buf") is not None:
                entries.append(("ro_buf", sp["ro_buf"]))
            for role, bi in entries:
                bso = sp.get("buf_size_override", {})
                size = (ld["ro_size"] if role == "ro_buf" else
                        bso.get(role, ld["buf_sizes"].get(role, 0)))
                usage = 2 if role in ("C", "b2") else 1
                if bi in bufs:
                    bi0, sz0, us0 = bufs[bi]
                    bufs[bi] = (bi0, max(sz0, size),
                                max(us0, usage))
                else:
                    bufs[bi] = (bi, size, usage)
        buflist = [bufs[k] for k in sorted(bufs)]

        # ---- blob ------------------------------------------------------------
        tmpls = load_detail_templates()
        if len(gprs) == 5:
            det = patch_detail_gprs(tmpls["5"], gprs)
        elif len(gprs) == 6:
            det = patch_detail_gprs(tmpls["6"], gprs)
        else:
            det = extend_detail_gprs(tmpls["6"], gprs)
        blob, patches = build_blob(memspaces, gprs, detail=det)
        # relocate blob patches: build_blob addresses are final
        M0, K0, N0 = (loaded[0]["shape"] if loaded[0]["kind"] == "tae"
                      else (0, 0, 0))
        layout = {"text_off": text_off,
                  "ro_off": ro_regions[0]["delta"] if ro_regions else 0,
                  "ro_blocks": [{"delta": r["delta"], "size": r["size"]}
                                for r in ro_regions],
                  "seg_text": seg_text, "text_bytes": text_bytes,
                  "acu_off": text_off,
                  "vpu_text_len": 0}
        ker = EmittedKernel(name, M0, K0, N0, bytes(img), blob, buflist,
                            patches, relocs, layout, "super",
                            dtype="int8")
        return ker


def self_test():
    """Sanity: generic blob builder reproduces a working 5-memspace blob."""
    se = SuperEmitter()
    seg = {"dtype": "tae", "shape": (1, 1024, 1024),
           "gpr": {"A": 2, "B": 4, "ro": 5, "C": 6},
           "buf": {"A": 1, "B": 0, "C": 2}}
    ker = se.emit([seg], name="super_selftest")
    print("emitted %s image=%d blob=%d patches=%d bufs=%s" %
          (ker.name, len(ker.image), len(ker.blob), len(ker.patches), ker.bufs))
    p = parse_blob(ker.blob)
    print("memspaces:", [m["size"] for m in p["memspaces"]])
    print("gprs:", p["gprs"])
    # compare against the stock compact emit
    ref = se.emu.emit(1, 1024, 1024, compact=True)
    print("ref: image=%d blob=%d patches=%d" %
          (len(ref.image), len(ref.blob), len(ref.patches)))
    print("text bytes equal:", ker.layout["text_bytes"] == ref.layout["text_bytes"])
    pb = parse_blob(ref.blob)
    print("ref memspaces:", [m["size"] for m in pb["memspaces"]])
    print("ref gprs:", pb["gprs"])
    return 0


if __name__ == "__main__":
    sys.exit(self_test())
