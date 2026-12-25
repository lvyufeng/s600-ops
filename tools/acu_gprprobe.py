#!/usr/bin/env python3
"""Generate GPR / F5 probe variants for the ACU (TAE) memspace-base mechanism.

Background (docs/acu_isa.md §8.1):
  * ACU setup (eng 4/0xc) and fin (eng 5/0xd) descriptors carry an `F5`
    field (reg=0x18 bank0 / reg=0x98 bank1, sub=0) whose 16-bit `arg` is
    the **GPR number** that supplies the DDR base of that DMA transfer.
  * GPR values come from the blob's memspace table + TaskDetail GprDesc
    (reg, type, value=memspace index); the ACU has no instruction that
    writes those GPRs.  GPR 2..31 are usable; 0/1 give wrong results and
    3 is reserved (image, 0xffff) -- using F5=3 hangs.
  * n memspaces -> GPR 2..n+1 for small n, but any reg number can be
    bound through GprDesc (multi-segment super-tasks use 8+ GPRs).

Probe directories are based on an emitted qwen_i8 packet (image.bin,
blob.bin, meta.txt) and are patched **in place** (template blob, never
rebuilt): one GprDesc `reg` u16 + the F5 arg in BOTH banks (reg 0x18 and
reg 0x98 -- rewriting only one bank gives exactly half the output wrong).

Variants:
  base         unchanged (control)
  gpr7/8/9     A's GprDesc reg 2 -> 7/8/9, setup F5 2 -> 7/8/9 (both banks)
  gprdesc_only only the GprDesc reg is changed (F5 left at 2)
  swap_ab      GprDesc reg 2<->4 and F5 2<->4 (A and B swapped)
  f5_6         F5 2 -> 6 for A (A reads C's base)
  neg_f5_7     F5 2 -> 7 with no GprDesc for reg 7 (invalid GPR -> hangs)
  ms6_gpr7     NOT supported here: >5-memspace blobs must be built from the
               captured detail template (see super_emit.extend_detail_gprs),
               not by rebuilding section A from scratch.

IMPORTANT: a variant that hangs (invalid GPR) leaves the board in a state
where the *next* probe also hangs.  Run each variant in its own process
with `timeout -k 2 20` and do not chain after a hang.

Usage:
  python3 tools/acu_gprprobe.py --base DIR --out OUTDIR
  python3 tools/acu_gprprobe.py --base DIR --relabel 2:7 --out DIR2
"""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EMIT_DIR = os.path.join(os.path.dirname(HERE), "kernels", "tae", "emit")
sys.path.insert(0, EMIT_DIR)
import super_emit as S  # noqa: E402

VARIANTS = ["base", "gpr7", "gpr8", "gpr9", "gprdesc_only", "swap_ab",
            "f5_6", "neg_f5_7"]

# qwen_i8 16x1024x1024 memspace order: [text, C, rodata, B, A]
# GprDesc: [(6,1,1),(5,1,2),(4,1,3),(2,1,4),(3,2,0xffff)]
A_GPR = 2          # GPR bound to the A memspace (ms4)
A_MS = 4           # memspace index of A
A_F5 = 2           # setup F5 arg for A loads


def read_meta(path):
    meta = {"bufs": [], "patches": [], "relocs": [], "lines": []}
    for line in open(path):
        meta["lines"].append(line.rstrip("\n"))
        p = line.split()
        k = p[0] if p else ""
        if k == "buf":
            meta["bufs"].append((int(p[1]), int(p[2]), int(p[3])))
        elif k == "patch":
            meta["patches"].append((int(p[1]), int(p[2]), int(p[3]),
                                    int(p[4])))
        elif k == "nrelocs":
            meta["nrelocs"] = int(p[1])
        elif k in ("name", "family", "dtype"):
            meta[k] = p[1]
        elif k in ("M", "K", "N", "image_len", "blob_len", "ro_off",
                   "acu_off", "text_bytes"):
            meta[k] = int(p[1])
    return meta


def write_meta(path, meta, name, blob, patches):
    with open(path, "w") as f:
        f.write("name %s\n" % name)
        for k in ("M", "K", "N", "family", "dtype", "image_len"):
            f.write("%s %s\n" % (k, meta[k]))
        f.write("blob_len %d\n" % len(blob))
        for k in ("ro_off", "acu_off", "text_bytes"):
            f.write("%s %d\n" % (k, meta[k]))
        f.write("nbufs %d\n" % len(meta["bufs"]))
        for idx, size, usage in meta["bufs"]:
            f.write("buf %d %d %d\n" % (idx, size, usage))
        f.write("npatches %d\n" % len(patches))
        for kind, off, buf, delta in patches:
            f.write("patch %d %d %d %d\n" % (kind, off, buf, delta))
        f.write("nrelocs %d\n" % len(meta["relocs"]))
        for r in meta["relocs"]:
            f.write("reloc %s\n" % " ".join(str(x) for x in r))


def set_f5(image, acu_off, text_bytes, old, new):
    """Rewrite setup/fin F5 args in the ACU text inside image.

    F5 is reg 0x18 (bank0) and reg 0x98 (bank1, reg|0x80); both must be
    rewritten or only half of the DMA descriptors switch GPR.
    """
    n = 0
    for i in range(text_bytes // 8):
        imm, op = struct.unpack_from("<II", image, acu_off + i * 8)
        reg = (op >> 20) & 0xFF
        sub = (op >> 16) & 0xF
        if reg in (0x18, 0x98) and sub == 0 and (op & 0xFFFF) == old:
            struct.pack_into("<I", image, acu_off + i * 8 + 4,
                             (op & 0xFFFF0000) | new)
            n += 1
    return n


def set_f5_map(image, acu_off, text_bytes, mapping):
    """Single-pass rewrite of F5 args (both banks) through a dict."""
    n = 0
    for i in range(text_bytes // 8):
        imm, op = struct.unpack_from("<II", image, acu_off + i * 8)
        reg = (op >> 20) & 0xFF
        sub = (op >> 16) & 0xF
        if reg in (0x18, 0x98) and sub == 0 and (op & 0xFFFF) in mapping:
            struct.pack_into("<I", image, acu_off + i * 8 + 4,
                             (op & 0xFFFF0000) | mapping[op & 0xFFFF])
            n += 1
    return n


def find_gprdesc_reg(blob, old_reg, value=None):
    """Find the GprDesc table whose reg==old_reg (and value==value if
    given); return the blob offset of its u16 reg field, or None."""
    N = len(blob)

    def i32(o):
        return struct.unpack_from("<i", blob, o)[0]

    def u16(o):
        return struct.unpack_from("<H", blob, o)[0]

    def u32(o):
        return struct.unpack_from("<I", blob, o)[0]

    def fields(tpos):
        vpos = tpos - i32(tpos)
        vs = u16(vpos)
        return {i: u16(vpos + 4 + 2 * i) for i in range((vs - 4) // 2)}

    for T in range(0x300, N - 14):
        V = T - i32(T)
        if not (0 <= V <= N - 10):
            continue
        vs, ts = u16(V), u16(V + 2)
        if vs != 10 or ts not in (12, 14):
            continue
        offs = [u16(V + 4 + 2 * i) for i in range(3)]
        if offs != [6, 5, 8]:
            continue
        reg = u16(T + 6)
        vp2 = T + 8
        if vp2 + 4 > N:
            continue
        vtp = vp2 + u32(vp2)
        if not (0 <= vtp < N - 8):
            continue
        vf = fields(vtp)
        if not vf:
            continue
        val = u32(vtp + vf[0])
        if reg == old_reg and (value is None or val == value):
            return T + 6
    return None


def build(base_dir, variant, out_dir):
    meta = read_meta(os.path.join(base_dir, "meta.txt"))
    image = bytearray(open(os.path.join(base_dir, "image.bin"), "rb").read())
    blob = bytearray(open(os.path.join(base_dir, "blob.bin"), "rb").read())
    patches = list(meta["patches"])

    if variant == "base":
        pass
    elif variant == "neg_f5_7":
        n = set_f5(image, meta["acu_off"], meta["text_bytes"], A_F5, 7)
        assert n > 0, "no F5=2 instruction found"
    elif variant in ("gpr7", "gpr8", "gpr9"):
        new = int(variant[3:])
        off = find_gprdesc_reg(bytes(blob), A_GPR, A_MS)
        assert off is not None, "GprDesc for A (reg 2, value 4) not found"
        struct.pack_into("<H", blob, off, new)
        n = set_f5(image, meta["acu_off"], meta["text_bytes"], A_F5, new)
        assert n > 0
    elif variant == "gprdesc_only":
        # only the GprDesc reg is changed (F5 left at 2): discriminates
        # "F5 = GPR number" from "F5 = fixed role selector"
        off = find_gprdesc_reg(bytes(blob), A_GPR, A_MS)
        assert off is not None
        struct.pack_into("<H", blob, off, 7)
    elif variant == "f5_6":
        n = set_f5_map(image, meta["acu_off"], meta["text_bytes"], {2: 6})
        assert n > 0
    elif variant == "swap_ab":
        # swap the GPR numbers of A (reg 2, value 4) and B (reg 4, value 3)
        # and swap the F5 args: if the GPR number is honoured, A reads B's
        # buffer and B reads A's -> wrong result; if the firmware assigns by
        # position/value, the result stays correct.
        oa = find_gprdesc_reg(bytes(blob), 2, 4)
        ob = find_gprdesc_reg(bytes(blob), 4, 3)
        assert oa is not None and ob is not None
        struct.pack_into("<H", blob, oa, 4)
        struct.pack_into("<H", blob, ob, 2)
        set_f5_map(image, meta["acu_off"], meta["text_bytes"],
                   {2: 4, 4: 2})
    else:
        raise SystemExit("unknown variant %r" % variant)

    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "image.bin"), "wb").write(bytes(image))
    open(os.path.join(out_dir, "blob.bin"), "wb").write(bytes(blob))
    write_meta(os.path.join(out_dir, "meta.txt"), meta, "gpr_" + variant,
               bytes(blob), patches)
    return out_dir


def build_relabel(base_dir, old, new, out_dir):
    """Generic: change the GprDesc reg `old` -> `new` and F5 old -> new."""
    meta = read_meta(os.path.join(base_dir, "meta.txt"))
    image = bytearray(open(os.path.join(base_dir, "image.bin"), "rb").read())
    blob = bytearray(open(os.path.join(base_dir, "blob.bin"), "rb").read())
    off = find_gprdesc_reg(bytes(blob), old, None)
    assert off is not None, "GprDesc for reg %d not found" % old
    struct.pack_into("<H", blob, off, new)
    n = set_f5_map(image, meta["acu_off"], meta["text_bytes"], {old: new})
    assert n > 0, "no F5=%d instruction found" % old
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "image.bin"), "wb").write(bytes(image))
    open(os.path.join(out_dir, "blob.bin"), "wb").write(bytes(blob))
    write_meta(os.path.join(out_dir, "meta.txt"), meta,
               "relabel_%d_%d" % (old, new), bytes(blob), meta["patches"])
    return out_dir


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="emitted qwen_i8 probe dir")
    ap.add_argument("--out", help="output dir (all variants) or dir for one")
    ap.add_argument("--variant", default=None, help="single variant name")
    ap.add_argument("--relabel", default=None,
                    help="OLD:NEW -- relabel GPR OLD to NEW (GprDesc + F5)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print(" ".join(VARIANTS))
        return
    if not a.base or not a.out:
        ap.error("--base and --out required")
    if a.relabel:
        old, new = (int(x) for x in a.relabel.split(":"))
        build_relabel(a.base, old, new, a.out)
        print(a.out)
        return
    if a.variant:
        build(a.base, a.variant, a.out)
        print(os.path.join(a.out, a.variant))
    else:
        for v in VARIANTS:
            build(a.base, v, os.path.join(a.out, v))
            print(os.path.join(a.out, v))


if __name__ == "__main__":
    main()
