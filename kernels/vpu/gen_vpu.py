#!/usr/bin/env python3
"""gen_vpu.py -- extract VPU template bytes from the research repo into
s600-ops static data, and generate the C tables used by src/vpu/.

The generated library never reads files at run time: all template bytes are
compiled into libs600ops.a (LZ4-compressed image chunks + raw blobs +
buffer/patch tables).  Nothing here depends on hbdk / hbm / x86.

Usage (from anywhere):
    python3 kernels/vpu/gen_vpu.py [--src ../../..] [--no-extract]

Inputs (research repo, read-only):
    data/snapshot/bpumirror/bpumirror/  cap/exp/neg/div captures
    data/fp16/                          expf16 capture

Outputs:
    kernels/vpu/vpu_low.lz4
    kernels/vpu/vpu_high_{mul,exp,neg,div,f16}.lz4
    kernels/vpu/blob_{mul,exp,neg,div,f16}.bin
    kernels/vpu/spec_{cap,exp,f16}.txt
    src/vpu/vpu_data.c          (embedded compressed image chunks + blobs + specs)
    src/vpu/vpu_offsets.h       (image patch offsets + op tables)
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))  # s600-ops

LOW_LEN = 0xA0000     # shared image data region (0 .. 0xa0000)
HIGH_LEN = 0x10000    # wrapper ELF / templates (0xa0000 .. 0xb0000)
IMG_LEN = LOW_LEN + HIGH_LEN  # 0xb0000; verified sufficient on board

# image bases: (name, relative source path, blob source, spec source)
IMAGES = [
    ("mul", "data/snapshot/bpumirror/bpumirror/cap_img.bin",
     "data/snapshot/bpumirror/bpumirror/cap_before.bin",
     "data/snapshot/bpumirror/bpumirror/cap_spec.txt"),
    ("exp", "data/snapshot/bpumirror/bpumirror/img_exp.bin",
     "data/snapshot/bpumirror/bpumirror/exp_before.bin",
     "data/snapshot/bpumirror/bpumirror/exp_spec.txt"),
    ("neg", "data/snapshot/bpumirror/bpumirror/img_neg.bin",
     "data/snapshot/bpumirror/bpumirror/bl_neg.bin",
     "data/snapshot/bpumirror/bpumirror/exp_spec.txt"),
    ("div", "data/snapshot/bpumirror/bpumirror/imgdiv.bin",
     "data/snapshot/bpumirror/bpumirror/bd.bin",
     "data/snapshot/bpumirror/bpumirror/cap_spec.txt"),
    ("f16", "data/fp16/expf16_i.bin",
     "data/fp16/expf16_b.bin",
     "data/fp16/s_expf16.txt"),
]

# kernel families: (name, image base, blob key, spec key)
FAMILIES = [
    ("binary672", "mul", "mul", "cap"),
    ("unary560", "exp", "exp", "exp"),
    ("unary528", "neg", "neg", "exp"),
    ("misc736", "div", "div", "cap"),
    ("f16_unary560", "f16", "f16", "f16"),
]

SPEC_KEYS = {"cap": "cap", "exp": "exp", "f16": "f16"}

# exported static kernels: (symbol suffix, kind, family, ops[4], unys[4])
# kind: bin | u560 | u528 | 736 | f16_bin | f16_u560
F32_BIN = ["add", "max", "min", "mul", "sub"]
F32_U560 = ["exp", "sin", "cos", "sqrt", "rec", "exp2", "sinpi", "cospi"]
F32_U528 = ["id", "relu", "min0", "zero", "neg"]
F16_U560 = ["exp", "sin", "cos", "exp2", "sinpi", "cospi", "sqrt", "rec"]


def build_kernel_specs():
    specs = []
    for op in F32_BIN:
        specs.append((op, "bin", "binary672", [op] * 4, [None] * 4))
    for op in F32_U560:
        specs.append((op, "u560", "unary560", [op] * 4, [None] * 4))
    for op in F32_U528:
        specs.append((op, "u528", "unary528", [op] * 4, [None] * 4))
    specs.append(("div", "736", "misc736", ["mul"] * 4, ["rec"] * 4))
    for op in F32_BIN:
        specs.append(("f16_" + op, "f16_bin", "binary672", [op] * 4, [None] * 4))
    for op in F16_U560:
        specs.append(("f16_" + op, "f16_u560", "f16_unary560", [op] * 4, [None] * 4))
    return specs


KERNEL_SPECS = build_kernel_specs()
KIND_ID = {"bin": 0, "u560": 1, "u528": 2, "736": 3, "f16_bin": 4, "f16_u560": 5}


# --------------------------------------------------------------------- LZ4
def lz4_compress(src):
    """Greedy LZ4 block compressor (raw block, no frame header)."""
    n = len(src)
    out = bytearray()
    anchor = 0
    i = 0
    table = {}

    def emit(lit_start, lit_end, off=0, mlen=0):
        ll = lit_end - lit_start
        tok = min(ll, 15) << 4
        mcode = 0
        if mlen:
            mcode = mlen - 4
            tok |= min(mcode, 15)
        out.append(tok)
        if ll >= 15:
            x = ll - 15
            while x >= 255:
                out.append(255)
                x -= 255
            out.append(x)
        out.extend(src[lit_start:lit_end])
        if mlen:
            out.extend(struct.pack("<H", off))
            if mcode >= 15:
                x = mcode - 15
                while x >= 255:
                    out.append(255)
                    x -= 255
                out.append(x)

    while i + 4 <= n:
        key = src[i:i + 4]
        cand = table.get(key)
        table[key] = i
        if cand is not None and 0 < i - cand < 65536:
            ml = 4
            while i + ml < n and src[cand + ml] == src[i + ml] and ml < 65535:
                ml += 1
            emit(anchor, i, i - cand, ml)
            end = min(i + ml, n - 3)
            for k in range(i + 1, end):
                table[src[k:k + 4]] = k
            i += ml
            anchor = i
        else:
            i += 1
    if anchor < n or not out:
        emit(anchor, n)
    return bytes(out)


# ------------------------------------------------------------------- specs
def parse_spec(text):
    bufs, patches = [], []
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        k = p[0]
        if k == "buf":
            bufs.append((int(p[1]), int(p[2]), int(p[3])))
        elif k == "core":
            patches.append((0, int(p[1]), 0, 0))
        elif k in ("addr", "dev", "host"):
            patches.append(({"addr": 1, "dev": 2, "host": 3}[k], int(p[1]), int(p[2]), 0))
        elif k in ("imgdev", "imghost"):
            patches.append(({"imgdev": 4, "imghost": 5}[k], int(p[1]), -1, int(p[2])))
    return bufs, patches


# ------------------------------------------------------------- op tables
BIN_OPS = [("add", 0x0), ("max", 0x4), ("min", 0x6), ("mul", 0x8), ("sub", 0xC)]
T528_OPS = [("id", 0x0), ("relu", 0x4), ("min0", 0x6), ("zero", 0x8), ("neg", 0xC)]
DIV_U = [("rec", 0), ("sqrt", 1), ("exp2", 2), ("sinpi", 4), ("cospi", 5)]
DIV_BIN = [("add", 0), ("max", 4), ("min", 6), ("mul", 8), ("sub", 0xC)]

# 560B unary: 8 selector words (w70,w71,w74,w75,w78,w79,w86,w87) for f32
U_REL = [0, 4, 16, 20, 32, 36, 64, 68]
UNARY = [
    ("exp",   [0x80133806, 0x42028806, 0x80133807, 0x42048807,
               0x80133808, 0x42068808, 0x80133809, 0x42088806]),
    ("sin",   [0x80135006, 0x44028806, 0x80135007, 0x44048807,
               0x80135008, 0x44068808, 0x80135009, 0x44088806]),
    ("cos",   [0x80135006, 0x45028806, 0x80135007, 0x45048807,
               0x80135008, 0x45068808, 0x80135009, 0x45088806]),
    ("sqrt",  [0x80130006, 0x41028006, 0x80130007, 0x41048007,
               0x80130008, 0x41068008, 0x80130009, 0x41088006]),
    ("rec",   [0x80070006, 0x40028006, 0x80070007, 0x40048007,
               0x80070008, 0x40068008, 0x80070009, 0x40088006]),
    ("exp2",  [0x80130006, 0x42028006, 0x80130007, 0x42048007,
               0x80130008, 0x42068008, 0x80130009, 0x42088006]),
    ("sinpi", [0x80130006, 0x44028006, 0x80130007, 0x44048007,
               0x80130008, 0x44068008, 0x80130009, 0x44088006]),
    ("cospi", [0x80130006, 0x45028006, 0x80130007, 0x45048007,
               0x80130008, 0x45068008, 0x80130009, 0x45088006]),
]

# f16 560B unary: (name, imm.param b1, op.b1, op.b3)  -- fp16_probe_report.md
F16_UNARY = [
    ("exp",   0x38, 0x88, 0x42),
    ("sin",   0x50, 0x88, 0x44),
    ("cos",   0x50, 0x88, 0x45),
    ("exp2",  0x00, 0x80, 0x42),
    ("sinpi", 0x00, 0x80, 0x44),
    ("cospi", 0x00, 0x80, 0x45),
    ("sqrt",  0x00, 0x80, 0x41),
    ("rec",   0x00, 0x80, 0x40),
]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def find_offsets(imgs):
    """Locate the instruction words to patch in each base image.

    Mirrors tools/s600asm.py of the research repo; asserts the base words so
    a changed source image fails loudly instead of producing a broken kernel.
    """
    mul, exp, neg, div, f16 = imgs["mul"], imgs["exp"], imgs["neg"], imgs["div"], imgs["f16"]
    off = {}

    # --- 672B binary (mul image)
    pat = struct.pack("<8I", 0x00006008, 0x40028808, 0x00C00005, 0x0800440C,
                      0x00000008, 0x00004601, 0x00006809, 0x40048808)
    i = mul.find(pat)
    assert i >= 0, "672B binary template not found"
    bin_ops = [i + 4, i + 4 + 0x18, i + 4 + 0x28, i + 4 + 0x38]
    base = [0x40028808, 0x40048808, 0x40068808, 0x40088808]
    for k, o in enumerate(bin_ops):
        assert u32(mul, o) == base[k], "unexpected 672 op word @%#x" % o
    off["bin_ops"] = bin_ops

    # --- 528B unary (neg image)
    pat = struct.pack("<2I", 0x000030E0, 0x40028C06)
    i = neg.find(pat)
    assert i >= 0, "528B template not found"
    t528 = [i + 4, i + 4 + 0x18, i + 4 + 0x28, i + 4 + 0x38]
    base = [0x40028C06, 0x40048C06, 0x40068C06, 0x40028C06]
    for k, o in enumerate(t528):
        assert u32(neg, o) == base[k], "unexpected 528 op word @%#x" % o
    off["u528_ops"] = t528

    # --- 560B unary (exp image)
    w0 = UNARY[0][1]
    p = struct.pack("<2I", w0[0], w0[1])
    i = exp.find(p)
    bpos = -1
    while i >= 0:
        if (u32(exp, i + 16) == w0[2] and u32(exp, i + 32) == w0[4]
                and u32(exp, i + 64) == w0[6]):
            bpos = i
            break
        i = exp.find(p, i + 1)
    assert bpos >= 0, "560B unary block not found"
    for k in range(0, 8, 2):
        assert u32(exp, bpos + U_REL[k]) & 0xFFFF0000 == 0x80130000
    off["u560_bpos"] = bpos

    # --- f16 560B unary (f16 exp image)
    w0f = [0xA0113806, 0x42028806, 0xA0113807, 0x42048807,
           0xA0113808, 0x42068808, 0xA0113809, 0x42088806]
    p = struct.pack("<2I", w0f[0], w0f[1])
    i = f16.find(p)
    bpos = -1
    while i >= 0:
        if (u32(f16, i + 16) == w0f[2] and u32(f16, i + 32) == w0f[4]
                and u32(f16, i + 64) == w0f[6]):
            bpos = i
            break
        i = f16.find(p, i + 1)
    assert bpos >= 0, "f16 560B unary block not found"
    off["f16_u560_bpos"] = bpos

    # --- 736B binary+unary (div image)
    p = struct.pack("<2I", 0x80130008, 0x40028008)
    i = div.find(p)
    assert i >= 0, "736B template not found"
    pair = [i, i + 24, i + 64, i + 104]
    pair_sid = [(u32(div, o + 4) >> 16) & 0xF for o in pair]
    # bin op words inside the 736 template, indexed by their slot id
    tstart = i - 102 * 4
    bin_by_sid = {}
    for k in range(736 // 4):
        o = tstart + k * 4
        v = u32(div, o)
        if v in (0x40028808, 0x40068808, 0x400A8808, 0x40048808):
            bin_by_sid[(v >> 16) & 0xF] = o
    assert sorted(pair_sid) == sorted(bin_by_sid.keys()), (
        "736 pair/bin slot mismatch", pair_sid, bin_by_sid)
    bin_offs = [bin_by_sid[s] for s in pair_sid]
    assert u32(div, pair[0] + 4) == 0x40028008
    off["u736_pair"] = pair
    off["u736_bin"] = bin_offs
    return off


# ----------------------------------------------------------------- emit C
def c_bytes(arr, per_line=16):
    lines = []
    for i in range(0, len(arr), per_line):
        chunk = arr[i:i + per_line]
        lines.append("    " + ", ".join("0x%02x" % b for b in chunk) + ",")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(REPO, ".."),
                    help="research repo root (default: parent of s600-ops)")
    args = ap.parse_args()
    src = os.path.abspath(args.src)
    out_data = os.path.join(HERE)

    imgs, blobs, specs = {}, {}, {}
    for name, ipath, bpath, spath in IMAGES:
        raw = open(os.path.join(src, ipath), "rb").read()
        assert len(raw) == 0x150000, (name, len(raw))
        imgs[name] = raw
    for name, ipath, bpath, spath in IMAGES:
        blobs[name] = open(os.path.join(src, bpath), "rb").read()
        skey = "f16" if name == "f16" else ("exp" if name in ("exp", "neg") else "cap")
        specs[skey] = open(os.path.join(src, spath), "r").read()

    # all captures share the 0..0xa0000 data region; verify before sharing it
    low = imgs["mul"][:LOW_LEN]
    for name in imgs:
        assert imgs[name][:LOW_LEN] == low, "image low region differs for " + name

    highs = {name: imgs[name][LOW_LEN:IMG_LEN] for name in imgs}
    offs = find_offsets(imgs)

    # --- write kernels/vpu data files
    os.makedirs(out_data, exist_ok=True)
    low_lz = lz4_compress(low)
    open(os.path.join(out_data, "vpu_low.lz4"), "wb").write(low_lz)
    high_lz = {}
    for name, *_ in IMAGES:
        c = lz4_compress(highs[name])
        high_lz[name] = c
        open(os.path.join(out_data, "vpu_high_%s.lz4" % name), "wb").write(c)
    for name, *_ in IMAGES:
        open(os.path.join(out_data, "blob_%s.bin" % name), "wb").write(blobs[name])
    for key, text in specs.items():
        open(os.path.join(out_data, "spec_%s.txt" % key), "w").write(text)

    # --- emit src/vpu/vpu_data.c
    os.makedirs(os.path.join(REPO, "src", "vpu"), exist_ok=True)
    lines = []
    lines.append("/* Generated by kernels/vpu/gen_vpu.py -- do not edit by hand. */")
    lines.append('#include "vpu_internal.h"')
    lines.append("")
    lines.append("/* LZ4 blocks: shared 0xa0000 data region + per-family 0x10000 ELF/template region. */")
    lines.append("static const uint8_t low_lz4[] = {")
    lines.append(c_bytes(low_lz))
    lines.append("};")
    for name, *_ in IMAGES:
        lines.append("static const uint8_t high_%s_lz4[] = {" % name)
        lines.append(c_bytes(high_lz[name]))
        lines.append("};")
    for name, *_ in IMAGES:
        lines.append("static const uint8_t blob_%s[] = {" % name)
        lines.append(c_bytes(blobs[name]))
        lines.append("};")
    lines.append("")

    # specs: parse and emit bufs/patches per unique spec
    spec_tables = {}
    for key, text in specs.items():
        bufs, patches = parse_spec(text)
        bname = "bufs_%s" % key
        pname = "patches_%s" % key
        lines.append("static const s600_buf_desc_t %s[] = {" % bname)
        for idx, size, usage in bufs:
            lines.append("    { %uu, %uu, %d }," % (idx, size, usage))
        lines.append("};")
        lines.append("static const s600_patch_t %s[] = {" % pname)
        for kind, o, buf, delta in patches:
            lines.append("    { %d, %uu, %d, %uu }," % (kind, o, buf, delta))
        lines.append("};")
        spec_tables[key] = (bname, len(bufs), pname, len(patches))
    lines.append("")

    lines.append("const vpu_img_chunk_t s600__vpu_low = {")
    lines.append('    "low", low_lz4, (uint32_t)sizeof(low_lz4), 0x%xu' % LOW_LEN)
    lines.append("};")
    lines.append("const vpu_img_chunk_t s600__vpu_high[S600_VPU_NIMG] = {")
    for name, *_ in IMAGES:
        lines.append('    { "%s", high_%s_lz4, (uint32_t)sizeof(high_%s_lz4), 0x%xu },'
                     % (name, name, name, HIGH_LEN))
    lines.append("};")
    lines.append("const vpu_family_t s600__vpu_families[S600_VPU_NFAM] = {")
    img_index = {name: i for i, (name, *_) in enumerate(IMAGES)}
    for fam, base, bkey, skey in FAMILIES:
        bn, nb, pn, np_ = spec_tables[skey]
        lines.append('    { "%s", %d, blob_%s, (uint32_t)sizeof(blob_%s),'
                     % (fam, img_index[base], bkey, bkey))
        lines.append('      %s, %d, %s, %d },' % (bn, nb, pn, np_))
    lines.append("};")
    lines.append("")
    lines.append("/* Per-op image buffers (lazily filled on module load) and exported kernels. */")
    for sym, kind, fam, ops4, unys4 in KERNEL_SPECS:
        lines.append("uint8_t s600__img_%s[S600_VPU_IMG_LEN];" % sym)
    lines.append("")
    fam_by_name = {f[0]: f for f in FAMILIES}
    for sym, kind, fam, ops4, unys4 in KERNEL_SPECS:
        base, bkey, skey = fam_by_name[fam][1], fam_by_name[fam][2], fam_by_name[fam][3]
        bn, nb, pn, np_ = spec_tables[skey]
        lines.append("const s600_kernel_t s600_kernel_vpu_%s = {" % sym)
        lines.append('    "vpu_%s", blob_%s, (size_t)sizeof(blob_%s),' % (sym, bkey, bkey))
        lines.append('    s600__img_%s, (size_t)S600_VPU_IMG_LEN,' % sym)
        lines.append('    %s, %d, %s, %d' % (bn, nb, pn, np_))
        lines.append("};")
    lines.append("")
    lines.append("/* Pull vpu_kernels.o into the link and run its static image init. */")
    lines.append("extern void s600__vpu_init_static(void);")
    lines.append("__attribute__((constructor))")
    lines.append("static void s600__vpu_data_init(void) { s600__vpu_init_static(); }")
    lines.append("")
    open(os.path.join(REPO, "src", "vpu", "vpu_data.c"), "w").write("\n".join(lines))

    # --- emit src/vpu/vpu_kernels_gen.h (externs + init table) and include/s600vpu_kernels.inc
    gh = []
    gh.append("/* Generated by kernels/vpu/gen_vpu.py -- do not edit by hand. */")
    gh.append("#ifndef S600_VPU_KERNELS_GEN_H")
    gh.append("#define S600_VPU_KERNELS_GEN_H")
    gh.append('#include "vpu_internal.h"')
    gh.append("")
    for sym, kind, fam, ops4, unys4 in KERNEL_SPECS:
        gh.append("extern uint8_t s600__img_%s[S600_VPU_IMG_LEN];" % sym)
    gh.append("")
    for sym, kind, fam, ops4, unys4 in KERNEL_SPECS:
        if any(x is not None for x in ops4):
            gh.append("static const char *const s600__ops_%s[4] = { %s };"
                      % (sym, ", ".join('"%s"' % x for x in ops4)))
        if any(x is not None for x in unys4):
            gh.append("static const char *const s600__unys_%s[4] = { %s };"
                      % (sym, ", ".join('"%s"' % x for x in unys4)))
    gh.append("")
    gh.append("typedef struct { int kind; const char *const *ops; const char *const *unys; uint8_t *img; } s600__vpu_init_t;")
    gh.append("static const s600__vpu_init_t s600__vpu_inits[] = {")
    for sym, kind, fam, ops4, unys4 in KERNEL_SPECS:
        o = ("s600__ops_%s" % sym) if any(x is not None for x in ops4) else "NULL"
        u = ("s600__unys_%s" % sym) if any(x is not None for x in unys4) else "NULL"
        gh.append("    { %d, %s, %s, s600__img_%s }," % (KIND_ID[kind], o, u, sym))
    gh.append("};")
    gh.append("#endif /* S600_VPU_KERNELS_GEN_H */")
    gh.append("")
    open(os.path.join(REPO, "src", "vpu", "vpu_kernels_gen.h"), "w").write("\n".join(gh))

    kd = ["/* Generated by kernels/vpu/gen_vpu.py -- do not edit by hand. */",
          "/* Exported static VPU kernels (see s600vpu.h). */"]
    for sym, kind, fam, ops4, unys4 in KERNEL_SPECS:
        kd.append("extern const s600_kernel_t s600_kernel_vpu_%s;" % sym)
    kd.append("")
    open(os.path.join(REPO, "include", "s600vpu_kernels.inc"), "w").write("\n".join(kd))

    # --- emit src/vpu/vpu_offsets.h
    h = []
    h.append("/* Generated by kernels/vpu/gen_vpu.py -- do not edit by hand. */")
    h.append("#ifndef S600_VPU_OFFSETS_H")
    h.append("#define S600_VPU_OFFSETS_H")
    h.append("")
    h.append("#define S600_VPU_OFF_BIN_OP0 0x%xu" % offs["bin_ops"][0])
    h.append("#define S600_VPU_OFF_BIN_OP1 0x%xu" % offs["bin_ops"][1])
    h.append("#define S600_VPU_OFF_BIN_OP2 0x%xu" % offs["bin_ops"][2])
    h.append("#define S600_VPU_OFF_BIN_OP3 0x%xu" % offs["bin_ops"][3])
    h.append("")
    h.append("#define S600_VPU_OFF_U560_BPOS 0x%xu" % offs["u560_bpos"])
    h.append("#define S600_VPU_OFF_U560_SLOT_STRIDE 0x0u")
    h.append("")
    h.append("#define S600_VPU_OFF_U528_OP0 0x%xu" % offs["u528_ops"][0])
    h.append("#define S600_VPU_OFF_U528_OP1 0x%xu" % offs["u528_ops"][1])
    h.append("#define S600_VPU_OFF_U528_OP2 0x%xu" % offs["u528_ops"][2])
    h.append("#define S600_VPU_OFF_U528_OP3 0x%xu" % offs["u528_ops"][3])
    h.append("")
    h.append("#define S600_VPU_OFF_736_PAIR0 0x%xu" % offs["u736_pair"][0])
    h.append("#define S600_VPU_OFF_736_PAIR1 0x%xu" % offs["u736_pair"][1])
    h.append("#define S600_VPU_OFF_736_PAIR2 0x%xu" % offs["u736_pair"][2])
    h.append("#define S600_VPU_OFF_736_PAIR3 0x%xu" % offs["u736_pair"][3])
    h.append("#define S600_VPU_OFF_736_BIN0 0x%xu" % offs["u736_bin"][0])
    h.append("#define S600_VPU_OFF_736_BIN1 0x%xu" % offs["u736_bin"][1])
    h.append("#define S600_VPU_OFF_736_BIN2 0x%xu" % offs["u736_bin"][2])
    h.append("#define S600_VPU_OFF_736_BIN3 0x%xu" % offs["u736_bin"][3])
    h.append("")
    h.append("#define S600_VPU_OFF_F16_U560_BPOS 0x%xu" % offs["f16_u560_bpos"])
    h.append("")
    h.append("/* 560B unary selector offsets relative to bpos (8 words = 4 slots) */")
    h.append("#define S600_VPU_U560_REL { 0, 4, 16, 20, 32, 36, 64, 68 }")
    h.append("")
    # f32 560 op tables
    h.append("typedef struct { const char *name; uint32_t w[8]; } vpu_u560_op_t;")
    h.append("static const vpu_u560_op_t s600__u560_ops[] = {")
    for name, w in UNARY:
        h.append('    { "%s", { %s } },' % (name, ", ".join("0x%08xu" % x for x in w)))
    h.append("};")
    h.append("typedef struct { const char *name; uint8_t param, op_b1, op_b3; } vpu_f16u_op_t;")
    h.append("static const vpu_f16u_op_t s600__f16u_ops[] = {")
    for name, param, b1, b3 in F16_UNARY:
        h.append('    { "%s", 0x%02x, 0x%02x, 0x%02x },' % (name, param, b1, b3))
    h.append("};")
    h.append("typedef struct { const char *name; uint32_t nibble; } vpu_nibble_op_t;")
    h.append("static const vpu_nibble_op_t s600__bin_ops[] = {")
    for name, v in BIN_OPS:
        h.append('    { "%s", 0x%xu },' % (name, v))
    h.append("};")
    h.append("static const vpu_nibble_op_t s600__t528_ops[] = {")
    for name, v in T528_OPS:
        h.append('    { "%s", 0x%xu },' % (name, v))
    h.append("};")
    h.append("static const vpu_nibble_op_t s600__736_bin_ops[] = {")
    for name, v in DIV_BIN:
        h.append('    { "%s", 0x%xu },' % (name, v))
    h.append("};")
    h.append("typedef struct { const char *name; uint32_t sel; } vpu_736_u_op_t;")
    h.append("static const vpu_736_u_op_t s600__736_u_ops[] = {")
    for name, v in DIV_U:
        h.append('    { "%s", 0x%xu },' % (name, v))
    h.append("};")
    h.append("#endif /* S600_VPU_OFFSETS_H */")
    h.append("")
    open(os.path.join(REPO, "src", "vpu", "vpu_offsets.h"), "w").write("\n".join(h))

    print("gen_vpu: low %d -> %d B, highs %s" % (
        LOW_LEN, len(low_lz),
        ", ".join("%s %d->%d" % (n, HIGH_LEN, len(high_lz[n])) for n, *_ in IMAGES)))
    print("gen_vpu: wrote kernels/vpu/*, src/vpu/vpu_data.c, src/vpu/vpu_offsets.h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
