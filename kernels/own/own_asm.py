#!/usr/bin/env python3
"""Own VPU instruction emitter + kernel builder (no hbdk / no x86 tools).

We reuse the reverse-engineered *shape* classes from s600-ops
(`vpu_tables.SHAPES`: ACU scheduler text, cmd table, rodata rules and the
forward-flatbuffer blob builder in `gen_vpu_self`) and only replace the VPU
template with our own hand-assembled instruction stream.

Encodings are the ones decoded in REVERSE_S600_BPU.md + data/fp16/*.md:
  instruction = (imm32, op32), 8 bytes little-endian.
  ALU binary : imm = [type bits] | (Rb<<11) | Ra
               op  = 0x40000000 | (slot<<16) | (0x80|nib)<<8 | Rd
  ALU unary  : imm = 0xa0110000 | (param<<8) | src      (f16x2)
                     0x80130000 | (param<<8) | src      (f32)
               op  = (b3<<24) | (slot<<16) | (b1<<8) | dst
  LD local   : imm = (word_off<<16) | addr_reg ; op = (slot_byte<<24)|0x4400|dst
  ST local   : imm = (word_off<<16) | data_reg ; op = 0x4600|addr_reg
  slots      : 0..3 -> slot byte 0x02,0x04,0x06,0x08

Skeleton choice:
  'bin'   : 3-buffer binary shape (TPL_672).  L1 stream A/out at v1, stream B
            at v5; body starts at instr 48; zero reg v6.
  'unary' : 2-buffer unary shape (TPL_F16_560).  L1 stream at v3; body starts
            at instr 34; zero reg v4.
"""
import os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "vpu"), os.path.join(HERE, "..", "vpu")):
    if os.path.isdir(_p):
        sys.path.insert(0, _p)
        break
import vpu_tables as T            # noqa: E402
import gen_vpu_self as G          # noqa: E402

TEXT_OFF, CMD_OFF, TPL_OFF, RODATA_OFF, IMG_LEN = 0x1000, 0x3000, 0x3100, 0x4000, 0xC000
TPL_MAX = RODATA_OFF - TPL_OFF      # 0xF00 = 3840 B = 480 instrs

BIN_NIB = {"add": 0x0, "max": 0x4, "min": 0x6, "mul": 0x8, "sub": 0xC}
F16U = T.F16U_OPS
# f32 unary selectors from the reverse-engineered 560 table (param,b1,b3)
U32 = {}
for _n, _t in T.U560_OPS.items():
    _imm, _op = _t[0], _t[1]
    U32[_n] = ((_imm >> 8) & 0xFF, (_op >> 8) & 0xFF, (_op >> 24) & 0xFF)

SLOTB = (0x02, 0x04, 0x06, 0x08)


# ---------------------------------------------------------------- encoders
def binop(op, dst, ra, rb, slot=0, f16=True):
    """Elementwise binary ALU: dst = ra <op> rb."""
    imm = (0x20000000 if f16 else 0) | (rb << 11) | ra
    opw = 0x40000000 | (SLOTB[slot] << 16) | ((0x80 | BIN_NIB[op]) << 8) | dst
    return (imm & 0xFFFFFFFF, opw & 0xFFFFFFFF)


def unary(op, dst, src, slot=0, f16=True):
    """Elementwise unary ALU: dst = op(src)."""
    if f16:
        param, b1, b3 = F16U[op]
        imm = 0xA0110000 | (param << 8) | src
    else:
        param, b1, b3 = U32[op]
        imm = 0x80130000 | (param << 8) | src
    opw = (b3 << 24) | (SLOTB[slot] << 16) | (b1 << 8) | dst
    return (imm & 0xFFFFFFFF, opw & 0xFFFFFFFF)


def ld(slot, dst, addr, word_off=0):
    opw = (SLOTB[slot] << 24) | 0x004400 | dst
    return (((word_off & 0xFF) << 16) | addr, opw)


def st(slot, addr, src, word_off=0):
    opw = 0x00004600 | addr
    return (((word_off & 0xFF) << 16) | src, opw)


def nop(slot=0):
    return (0, SLOTB[slot % 4] << 24)


OP88 = (0, 0x88000000)


def mov_imm(dst, val):
    return (0x15400400 | (val & 0xFF), 0x200 | dst)


def mov_ureg(dst, ureg):
    """dst <- special/uniform register (0xe0..0xff)."""
    bank = 0 if ureg >= 0xE0 else 8
    return (0x15400000 | (bank << 8) | ureg, 0x200 | dst)


def mov3(dst, src, kind=0):
    """MOV between vector regs / special regs as seen in head templates.

    kind=0: imm=0x15400000|(src)  (e.g. v1c <- v3f, src in low byte)
    kind=3: imm=0x15400300|(src)  (epilogue constants/shuffles)
    """
    return (0x15400000 | (kind << 8) | src, 0x200 | dst)


# ---------------------------------------------------------------- skeletons
class Skeleton:
    def __init__(self, kind):
        self.kind = kind
        if kind == "bin":
            self.base = list(T.TPL_672)
            self.body_start = 48
            self.epilogue_start = 65       # first instr after the 2nd OP88
            self.zero_reg = 6
            self.a_reg, self.b_reg = 1, 5
            self.early_br = 10             # instr index
            self.early_target = 81         # original target (2nd EJECT)
            self.loop_br = 78              # original loop-back BR index
            self.loop_target = 24
        elif kind == "unary":
            b = T.TPL_F16_560
            self.base = list(struct.unpack("<%dI" % (len(b) // 4), b))
            self.base = [(self.base[i], self.base[i + 1]) for i in range(0, len(self.base), 2)]
            self.body_start = 34
            self.epilogue_start = 51
            self.zero_reg = 4
            self.a_reg, self.b_reg = 3, None
            self.early_br = 8
            self.early_target = 67
            self.loop_br = 64
            self.loop_target = 20
        else:
            raise ValueError(kind)
        # original layout: head .. OP88 @ body_start-1, body @ body_start..body_start+15,
        # OP88, epilogue.. (loop_br, EJECT/MRG/EJECT/MRG/EXT)
        self.op88_after_body = self.body_start + 16
        assert self.base[self.body_start - 1] == (0, 0x88000000)
        assert self.base[self.op88_after_body] == (0, 0x88000000)
        assert self.base[self.loop_br][1] == 0x80000000

    def assemble(self, body, epilogue=None):
        """body: list of (imm,op) for the per-iteration block.
        epilogue: optional list of instrs appended after the loop (before the
        final EJECT/MRG/EJECT/MRG/EXT block) -- the loop-back BR falls through
        to them when the loop ends."""
        base = self.base
        k = len(body) - 16
        ep = list(epilogue or [])
        out = list(base[:self.body_start]) + list(body) + [base[self.op88_after_body]]
        tail = list(base[self.epilogue_start:])
        # tail = [loop-body tail instrs..., loop_br, EJECT, MRG, EJECT, MRG, EXT]
        # locate loop_br within tail
        tbr = self.loop_br - self.epilogue_start
        assert tail[tbr][1] == 0x80000000
        # shift loop tail and loop_br by k; epilogue inserted after loop_br
        tail = tail[:tbr + 1] + ep + tail[tbr + 1:]
        out += tail
        # patches
        # 1) early BR (instr self.early_br): target = early_target + k  (epilogue is after target? no:
        #    epilogue is before the EJECT block, early-exit skips the loop and must
        #    land on the 2nd EJECT; add k only for the body shift)
        new_early = self.early_target + k
        d = (new_early - self.early_br) * 8
        imm = ((0x40 | ((d >> 24) & 0x3F)) << 24) | (d & 0xFFFFFF)
        out[self.early_br] = (imm & 0xFFFFFFFF, base[self.early_br][1])
        # 2) loop-back BR at index self.loop_br + k
        nlb = self.loop_br + k
        d = (self.loop_target - nlb) * 8
        imm = ((0x40 | ((d >> 24) & 0x3F)) << 24) | (d & 0xFFFFFF)
        out[nlb] = (imm & 0xFFFFFFFF, base[self.loop_br][1])
        return out

    def words(self, instrs):
        return b"".join(struct.pack("<II", a & 0xFFFFFFFF, b & 0xFFFFFFFF) for a, b in instrs)

    def to_asm(self, instrs):
        lines = []
        for i, (imm, op) in enumerate(instrs):
            lines.append("%3d: %08x %08x" % (i, imm, op))
        return "\n".join(lines)


# ---------------------------------------------------------------- image/blob
def build_image(shape_key, template_bytes, rodata_bytes=None, tpl_off=TPL_OFF,
                rodata_off=RODATA_OFF, cmd_patch=None):
    sh = T.SHAPES[shape_key]
    text = G.build_acu_text(sh["text"], CMD_OFF)
    shape_cmd = sh["cmd"]
    if cmd_patch:
        c = bytearray(shape_cmd)
        for i in range(len(c) // 8):
            reg = struct.unpack_from("<I", c, i * 8)[0]
            if reg in cmd_patch:
                struct.pack_into("<I", c, i * 8 + 4, cmd_patch[reg] & 0xFFFFFFFF)
        shape_cmd = bytes(c)
    cmd = G.build_cmd(shape_cmd, tpl_off)
    ro = rodata_bytes if rodata_bytes is not None else G.build_rodata(sh)
    assert len(template_bytes) <= TPL_MAX, len(template_bytes)
    assert rodata_off + len(ro) <= IMG_LEN, (rodata_off, len(ro))
    img = bytearray(IMG_LEN)
    img[TEXT_OFF:TEXT_OFF + len(text)] = text
    img[CMD_OFF:CMD_OFF + len(cmd)] = cmd
    img[tpl_off:tpl_off + len(template_bytes)] = template_bytes
    img[rodata_off:rodata_off + len(ro)] = ro
    reloc = []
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
    return bytes(img), reloc


def build_kernel(shape_key, template_bytes, rodata_bytes=None, cmd_patch=None):
    sh = T.SHAPES[shape_key]
    img, reloc = build_image(shape_key, template_bytes, rodata_bytes, cmd_patch=cmd_patch)
    blob, patches = G.build_blob(
        nbuf=sh["nbuf"], buf_size=sh["buf_size"],
        text_delta=TEXT_OFF, rodata_delta=RODATA_OFF,
        text_size=len(sh["text"]), rodata_size=sh["ro_words"] * 4)
    bufs = [(i, sh["buf_size"], 2 if i == sh["nbuf"] - 1 else 1)
            for i in range(sh["nbuf"])]
    # patches from build_blob are (kind, off, buf, delta); image deltas are
    # relative to image base at 0 (text/rodata deltas already applied by builder)
    return dict(image=img, blob=blob, patches=patches, reloc=reloc,
                bufs=bufs, shape=shape_key, n=sh["n"])


def cfg_block(shape_key, regs=None):
    """Extract the VPU config / shape-param registers from a shape cmd."""
    c = T.SHAPES[shape_key]["cmd"]
    d = {}
    for i in range(len(c) // 8):
        r, v = struct.unpack_from("<II", c, i * 8)
        d[r] = v
    if regs is not None:
        return {r: d[r] for r in regs if r in d}
    return d


CFG_REGS = [0xF0016000 + 4 * i for i in range(0x34 // 4)] + \
           [0xF00167F0, 0xF00167F4, 0xF00167F8, 0xF00167FC]


def write_pack(path, k):
    b = bytearray()
    b += b"OWNK"
    b += struct.pack("<I", len(k["bufs"]))
    for idx, size, usage in k["bufs"]:
        b += struct.pack("<QII", size, usage, idx)
    b += struct.pack("<I", len(k["patches"]))
    for kind, off, buf, delta in k["patches"]:
        b += struct.pack("<IIiQ", kind, off, buf, delta)
    b += struct.pack("<I", len(k["reloc"]))
    for off, kind in k["reloc"]:
        b += struct.pack("<II", off, kind)
    b += struct.pack("<II", len(k["image"]), len(k["blob"]))
    b += k["image"] + k["blob"]
    open(path, "wb").write(b)


def write_spec(path, k):
    lines = ["img_size %d" % len(k["image"]), "n %d" % k["n"],
             "nbuf %d" % len(k["bufs"])]
    for idx, size, usage in k["bufs"]:
        lines.append("buf %d %d %d" % (idx, size, usage))
    KN = {0: "core", 1: "addr", 2: "dev", 3: "host", 4: "imgdev", 5: "imghost", 6: "imgaddr"}
    for kind, off, buf, delta in k["patches"]:
        if kind == 0:
            lines.append("core %d" % off)
        elif kind in (4, 5, 6):
            lines.append("%s %d %d" % (KN[kind], off, delta))
        else:
            lines.append("%s %d %d" % (KN[kind], off, buf))
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    # self-test: re-emit the stock f16.binary template from TPL_672 words and
    # compare bytes with gen_vpu_self's output.
    a = G.build_template_for("f16.binary", ["mul"] * 4)
    print("stock f16 mul tpl len", len(a))
    print("zero reg bin=v6 unary=v4; U32 rec", U32["rec"], "exp", U32["exp"])


# ------------------------------------------------------------------ lz4 block
def lz4_decompress(src, out_size=None):
    src = bytes(src)
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        token = src[i]; i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]; i += 1
                lit += b
                if b != 255:
                    break
        out += src[i:i + lit]; i += lit
        if i >= n:
            break
        off = src[i] | (src[i + 1] << 8); i += 2
        mlen = token & 15
        if mlen == 15:
            while True:
                b = src[i]; i += 1
                mlen += b
                if b != 255:
                    break
        mlen += 4
        if off == 0:
            raise ValueError("bad lz4 offset 0")
        start = len(out) - off
        for k in range(mlen):
            out.append(out[start + k])
    if out_size is not None:
        assert len(out) == out_size, (len(out), out_size)
    return bytes(out)


# ------------------------------------------------- packed-base kernel builder
def _find_cmds(sl):
    """Locate VPU cmd blocks in a packed image slice (return cmd starts)."""
    starts = []
    for i in range(0, len(sl) - 4, 4):
        if struct.unpack_from("<I", sl, i)[0] == 0xF0016000:
            starts.append(i - 0x50)
    return starts


def build_packed_kernel(base_bucket, template_bytes, base_op="binary.mul"):
    """Build a custom 3-buffer elementwise kernel on a captured packed base.

    The captured program image supplies the ACU text (multi-call loop), cmd
    blocks and blob/patches/reloc; we relocate the VPU template to a free
    region inside the image and repoint every cmd's PC registers at it.
    """
    import vpu_progs as P
    b = P.PROGS[base_op]
    v = b["buckets"][base_bucket]
    img = bytearray(lz4_decompress(b["img_lz4"], b["img_total"]))
    sl = bytearray(img[v["off"]:v["off"] + v["img_len"]])
    cmds = _find_cmds(sl)
    assert cmds, "no cmd found"
    tpls = set()
    for cs in cmds:
        w1 = struct.unpack_from("<I", sl, cs + 0x14)[0]
        w2 = struct.unpack_from("<I", sl, cs + 0x24)[0]
        t1 = (w1 & 0x0FFFFFFF) << 4
        t2 = (w2 & 0x00FFFFFF) << 8
        assert t1 == t2, (hex(t1), hex(t2))
        tpls.add(t1)
    assert len(tpls) == 1, tpls
    old_tpl = tpls.pop()
    # find end of used region
    lastnz = max(i for i in range(len(sl)) if sl[i])
    new_off = (lastnz + 1 + 0xFF) & ~0xFF
    if new_off + len(template_bytes) > len(sl):
        raise RuntimeError("no space for template: need %d at %#x in %#x" %
                           (len(template_bytes), new_off, len(sl)))
    for cs in cmds:
        struct.pack_into("<I", sl, cs + 0x14, 0x10000000 | (new_off >> 4))
        struct.pack_into("<I", sl, cs + 0x24, 0x01000000 | (new_off >> 8))
    sl[new_off:new_off + len(template_bytes)] = template_bytes
    bufs = [tuple(x) for x in v["bufs"]]
    assert len(bufs) == 3, bufs
    return dict(image=bytes(sl), blob=v["blob"], patches=v["patches"],
                reloc=v["reloc"], bufs=bufs, base=(base_op, base_bucket),
                n=base_bucket * 2)


PACKED_SAFE = [2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576]


def pick_packed_bucket(n_f16, base_op="binary.mul"):
    """Smallest safe packed binary.mul bucket whose buffer holds n_f16 f16."""
    import vpu_progs as P
    b = P.PROGS[base_op]
    for bk in PACKED_SAFE:
        if bk not in b["buckets"]:
            continue
        cap = b["buckets"][bk]["bufs"][0][1]
        if cap >= n_f16 * 2:
            return bk
    return None
