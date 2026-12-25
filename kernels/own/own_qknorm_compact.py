#!/usr/bin/env python3
"""Emit src/own/own_qknorm_compact.c -- compact-table fused qknorm+rope.

Same math as `s600_own_qknorm_*` (f32 RMSNorm eps=1e-6 -> f16 -> f16 rope),
but the B input is **one 1024 B block per token**:

    [ w(128 f16) | cos(128 f16) | sin(128 f16) | pad(256 B) ]

instead of repeating that block once per 4-row group.  For decode:
  q rows=16, heads=16 -> 4 ACU calls, all reading token 0's block;
  k rows=8,  heads=8  -> 2 ACU calls, both reading token 0's block.
The kernel reads the block from an absolute L1 B-base address, computing
the token offset from the ACU call index:
    B_addr = B_base + (call / (heads/4)) * 1024 B
so a single compact block serves all heads of a token.  This is the first
step of the shared cos/sin table design: the persistent table only needs
the per-token 512 B cos/sin (+ per-layer 256 B w) if the caller assembles
the 1 KiB block on device; storing the block per token is already 3x
smaller than the isa q+k tables (2 KiB vs 6 KiB per token/layer).

Only rows=8/heads=8 and rows=16/heads=16 (one 16 KiB-single-pass bin shape)
are emitted for now; big-M prefill needs the pass-aware compact layout
described in REPORT_DEVICE_GLUE.md.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
import rmsnorm_gen as R  # noqa: E402
from rmsnorm_gen import (B, I, IC, SH, LD, ST, CVT16, CVT32, cvt, em_shr16,
                         em_shl16, f32op, f32un, f32_consts, U_S7, U_S3F, U_S2,
                         U_M1, U_S80, ISUB, ISHR, ISHL, IXOR, IAND, IOR, IADD)  # noqa: E402

SCR = 0x3C00      # rope scratch (words; absolute 0xF000)
SCRW = 0x3C00
SCRV = 0x3000     # broadcast scratch (words; absolute 0xC000)


def gen_body_compact(group_log2, shared_cs=False, heads=16):
    """group_log2 = log2(heads/4): 2 for 16 heads, 1 for 8 heads."""
    e = B()
    f32_consts(e, 128)
    e.em(I(ISUB, 10, 2, 2), 4)                # v10 = 0
    e.em(IC(IADD, 12, 10, U_S80), 4)          # 0x80
    e.em(IC(ISHL, 12, 12, U_S7), 4)           # 0x4000
    e.em(IC(ISHL, 12, 12, 7), 4)              # 0x8000   (U[7] = 1)
    e.em(IC(ISHL, 13, 12, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S2), 4)
    e.em(I(IOR, 12, 12, 13), 4)               # 0x80008000
    e.em(IC(ISHR, 11, 1, U_S7), 4)
    e.em(IC(IAND, 11, 11, 7), 4)
    e.em(I(ISUB, 15, 10, 11), 4)
    e.em(IC(ISUB, 16, 10, 7), 4)
    e.em(I(IXOR, 14, 15, 16), 4)
    e.em(I(IAND, 12, 12, 14), 6)              # signmask_lo (v12)

    # ---- compact B address vector v24 = B_base + token*1024 + 4*lane ----
    # Broadcast v1[0] (call_base) to v30 via scratch.
    e.em(ST(0, 1, 1, SCRV + 63), 16)
    e.em(LD(0, 29, 1, SCRV), 8)
    e.em(SH(30, 29, 0x80, 1), 6)
    e.em(SH(30, 30, 0x80, 1), 8)
    # v5 = B_base + call_base + 4*lane; v30 = call_base, so
    # v24 = v5 - v30 = B_base + 4*lane (absolute B block base).
    e.em(I(ISUB, 24, 5, 30), 4)               # v24 = B_base + 4*lane
    # token = call_base >> (10 + group_log2); token_offset = token << 10.
    # call_base = v30.
    if group_log2 == 2:                       # >> 12 = >>7, >>7, <<2
        e.em(IC(ISHR, 25, 30, U_S7), 4)
        e.em(IC(ISHR, 25, 25, U_S7), 4)
        e.em(IC(ISHL, 25, 25, U_S2), 4)
    elif group_log2 == 1:                     # >> 11 = >>7, >>2, >>2
        e.em(IC(ISHR, 25, 30, U_S7), 4)
        e.em(IC(ISHR, 25, 25, U_S2), 4)
        e.em(IC(ISHR, 25, 25, U_S2), 4)
    else:
        raise ValueError("unsupported group_log2")
    # token_offset <<= 10 = <<7, <<2, <<1 (add to self)
    e.em(IC(ISHL, 25, 25, U_S7), 4)
    e.em(IC(ISHL, 25, 25, U_S2), 4)
    e.em(I(IADD, 25, 25, 25), 4)
    e.em(I(IADD, 24, 24, 25), 6)              # v24 = B_base+token*1024+4*lane

    if shared_cs:
        # Shared-cs block: [cos(256B) | sin(256B) | wq(256B) | wk(256B)]
        # q (heads=16) reads w at 0x80 words; k (heads=8) reads at 0xC0.
        e.em(LD(0, 20, 24, 0x00), 8)
        e.em(LD(0, 21, 24, 0x40), 8)
        w_off = 0x80 if heads == 16 else 0xC0
    else:
        # Per-token block: [w(256B) | cos(256B) | sin(256B) | pad(256B)]
        e.em(LD(0, 20, 24, 0x40), 8)
        e.em(LD(0, 21, 24, 0x80), 8)
        w_off = 0x00
    for r in range(4):
        off = 0x40 * r
        e.em(LD(0, 8, 1, off), 8)
        cvt(e, CVT16, 16, 8)
        e.em(A.mov3(17, 8, 0), 4)
        em_shr16(e, 17)
        cvt(e, CVT16, 17, 17)
        f32op(e, 'mul', 18, 16, 16)
        f32op(e, 'mul', 19, 17, 17)
        f32op(e, 'add', 28, 18, 19)
        for code in (0x80, 0x40, 0x20, 0x10, 0x08):
            e.em(SH(29, 28, code, 0), 6)
            f32op(e, 'add', 28, 28, 29)
        e.em(SH(29, 28, 0x00, 1), 6)
        f32op(e, 'add', 28, 28, 29)
        f32op(e, 'mul', 28, 28, 26)
        f32op(e, 'add', 28, 28, 27)
        f32un(e, 'sqrt', 28, 28, 16)
        f32un(e, 'rec', 28, 28, 16)
        e.em(ST(0, 1, 28, SCRW + 63), 16)
        e.em(LD(0, 29, 1, SCRW), 8)
        e.em(SH(30, 29, 0x80, 1), 6)
        e.em(SH(30, 30, 0x80, 1), 8)
        e.em(LD(0, 9, 24, w_off), 8)           # w from block
        cvt(e, CVT16, 18, 9)
        e.em(A.mov3(19, 9, 0), 4)
        em_shr16(e, 19)
        cvt(e, CVT16, 19, 19)
        f32op(e, 'mul', 16, 16, 30)
        f32op(e, 'mul', 16, 16, 18)
        f32op(e, 'mul', 17, 17, 30)
        f32op(e, 'mul', 17, 17, 19)
        cvt(e, CVT32, 16, 16)
        cvt(e, CVT32, 17, 17)
        em_shl16(e, 17)
        e.em(I(IOR, 16, 16, 17), 6)
        e.em(ST(0, 1, 16, SCR), 4)
        e.em(ST(0, 1, 16, SCR + 0x40), 4)
        e.gap(16)
        e.em(LD(0, 17, 1, SCR + 0x20), 8)
        e.em(I(IXOR, 17, 17, 12), 8)
        e.em(A.binop('mul', 18, 16, 20, slot=0, f16=True), 6)
        e.em(A.binop('mul', 19, 17, 21, slot=0, f16=True), 6)
        e.em(A.binop('add', 18, 18, 19, slot=0, f16=True), 6)
        e.em(ST(0, 1, 18, off), 8)
    return e.b


CONFIGS = [(8, 8, "bin512"), (16, 16, "bin1024")]


def build(rows, heads, shape, shared_cs=False):
    group_log2 = (heads // 4).bit_length() - 1
    sk = A.Skeleton('bin')
    tpl = sk.words(sk.assemble(gen_body_compact(group_log2, shared_cs, heads)))
    k = R.build_kernel_big(shape, tpl)
    k['d'] = 128
    k['rows'] = rows
    k['heads'] = heads
    k['cap'] = 128 * rows
    k['name'] = ('own.qknorm_cs.d128.r%d.h%d' if shared_cs
                 else 'own.qknorm_compact.d128.r%d.h%d') % (rows, heads)
    return k


def emit_c(path):
    progs = []
    cs_progs = []
    for rows, heads, shape in CONFIGS:
        k = build(rows, heads, shape, shared_cs=False)
        k['tag'] = 'r%d_h%d' % (rows, heads)
        progs.append(k)
        kc = build(rows, heads, shape, shared_cs=True)
        kc['tag'] = 'r%d_h%d' % (rows, heads)
        cs_progs.append(kc)
    L = []
    L.append("/* Generated by kernels/own/own_qknorm_compact.py -- do not edit by hand.")
    L.append(" * Compact-table fused qknorm+rope: one 1024 B block per token. */")
    L.append('#include "s600own_qknorm_compact.h"')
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

    for k in progs:
        tag = k["tag"]
        carr("uint8_t", "own_qkn_c_img_%s" % tag, list(k["image"]), lambda x: "0x%02x" % x)
        carr("uint8_t", "own_qkn_c_blob_%s" % tag, list(k["blob"]), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t own_qkn_c_bufs_%s[%d] = {" % (tag, len(k["bufs"])))
        for (idx, size, usage) in k["bufs"]:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        if k["patches"]:
            L.append("static const s600_patch_t own_qkn_c_patches_%s[%d] = {" % (tag, len(k["patches"])))
            for (kind, off, buf, delta) in k["patches"]:
                L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
            L.append("};")
        else:
            L.append("#define own_qkn_c_patches_%s NULL" % tag)
        if k["reloc"]:
            L.append("static const s600_reloc_t own_qkn_c_reloc_%s[%d] = {" % (tag, len(k["reloc"])))
            for (off, kind) in k["reloc"]:
                L.append("    { %du, %du }," % (off, kind))
            L.append("};")
        else:
            L.append("#define own_qkn_c_reloc_%s NULL" % tag)
        L.append("")
    L.append("typedef struct {")
    L.append("    int rows, heads;")
    L.append("    const char *name;")
    L.append("    const uint8_t *image; size_t image_len;")
    L.append("    const uint8_t *blob; size_t blob_len;")
    L.append("    const s600_buf_desc_t *bufs; size_t nbufs;")
    L.append("    const s600_patch_t *patches; size_t npatches;")
    L.append("    const s600_reloc_t *reloc; size_t nreloc;")
    L.append("} own_qkn_c_prog_t;")
    L.append("")
    L.append("static const own_qkn_c_prog_t own_qkn_c_progs[] = {")
    for k in progs:
        tag = k["tag"]
        L.append('    { %d, %d, "%s", own_qkn_c_img_%s, %du, own_qkn_c_blob_%s, %du,'
                 % (k["rows"], k["heads"], k["name"], tag, len(k["image"]), tag, len(k["blob"])))
        L.append("      own_qkn_c_bufs_%s, %du, own_qkn_c_patches_%s, %du, own_qkn_c_reloc_%s, %du },"
                 % (tag, len(k["bufs"]), tag, len(k["patches"]), tag, len(k["reloc"])))
    L.append("};")
    L.append("")
    # shared-cs variant program tables
    for k in cs_progs:
        tag = k["tag"]
        carr("uint8_t", "own_qkn_s_img_%s" % tag, list(k["image"]), lambda x: "0x%02x" % x)
        carr("uint8_t", "own_qkn_s_blob_%s" % tag, list(k["blob"]), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t own_qkn_s_bufs_%s[%d] = {" % (tag, len(k["bufs"])))
        for (idx, size, usage) in k["bufs"]:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        if k["patches"]:
            L.append("static const s600_patch_t own_qkn_s_patches_%s[%d] = {" % (tag, len(k["patches"])))
            for (kind, off, buf, delta) in k["patches"]:
                L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
            L.append("};")
        else:
            L.append("#define own_qkn_s_patches_%s NULL" % tag)
        if k["reloc"]:
            L.append("static const s600_reloc_t own_qkn_s_reloc_%s[%d] = {" % (tag, len(k["reloc"])))
            for (off, kind) in k["reloc"]:
                L.append("    { %du, %du }," % (off, kind))
            L.append("};")
        else:
            L.append("#define own_qkn_s_reloc_%s NULL" % tag)
        L.append("")
    L.append("static const own_qkn_c_prog_t own_qkn_s_progs[] = {")
    for k in cs_progs:
        tag = k["tag"]
        L.append('    { %d, %d, "%s", own_qkn_s_img_%s, %du, own_qkn_s_blob_%s, %du,'
                 % (k["rows"], k["heads"], k["name"], tag, len(k["image"]), tag, len(k["blob"])))
        L.append("      own_qkn_s_bufs_%s, %du, own_qkn_s_patches_%s, %du, own_qkn_s_reloc_%s, %du },"
                 % (tag, len(k["bufs"]), tag, len(k["patches"]), tag, len(k["reloc"])))
    L.append("};")
    L.append("")
    L.append("static const own_qkn_c_prog_t *own_qkn_s_pick(int rows, int heads)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(own_qkn_s_progs)/sizeof(own_qkn_s_progs[0]); ++i)")
    L.append("        if (own_qkn_s_progs[i].rows == rows && own_qkn_s_progs[i].heads == heads) return &own_qkn_s_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("")
    L.append("static const own_qkn_c_prog_t *own_qkn_c_pick(int rows, int heads)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(own_qkn_c_progs)/sizeof(own_qkn_c_progs[0]); ++i)")
    L.append("        if (own_qkn_c_progs[i].rows == rows && own_qkn_c_progs[i].heads == heads) return &own_qkn_c_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_qknorm_compact_bufsize(int rows)")
    L.append("{")
    L.append("    if (rows == 8 || rows == 16) return (size_t)rows * 128u * 2u;")
    L.append("    return 0;")
    L.append("}")
    L.append("")
    L.append("int s600_own_qknorm_compact_make_rows(int rows, int heads, s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    const own_qkn_c_prog_t *p = own_qkn_c_pick(rows, heads);")
    L.append("    if (!p || !out || !img) return -1;")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, p->image, p->image_len);")
    L.append("    memset(out, 0, sizeof(*out));")
    L.append("    out->name = p->name;")
    L.append("    out->blob = p->blob; out->blob_len = p->blob_len;")
    L.append("    out->image = img; out->image_len = p->image_len;")
    L.append("    out->bufs = p->bufs; out->nbufs = p->nbufs;")
    L.append("    out->patches = p->patches; out->npatches = p->npatches;")
    L.append("    out->reloc = p->reloc; out->nreloc = p->nreloc;")
    L.append("    return 0;")
    L.append("}")
    L.append("")
    L.append("int s600_own_qknorm_cs_make_rows(int rows, int heads, s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    const own_qkn_c_prog_t *p = own_qkn_s_pick(rows, heads);")
    L.append("    if (!p || !out || !img) return -1;")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, p->image, p->image_len);")
    L.append("    memset(out, 0, sizeof(*out));")
    L.append("    out->name = p->name;")
    L.append("    out->blob = p->blob; out->blob_len = p->blob_len;")
    L.append("    out->image = img; out->image_len = p->image_len;")
    L.append("    out->bufs = p->bufs; out->nbufs = p->nbufs;")
    L.append("    out->patches = p->patches; out->npatches = p->npatches;")
    L.append("    out->reloc = p->reloc; out->nreloc = p->nreloc;")
    L.append("    return 0;")
    L.append("}")
    L.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L))
    return len(progs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-c", default=os.path.join(HERE, "..", "..", "src", "own", "own_qknorm_compact.c"))
    a = ap.parse_args()
    n = emit_c(a.emit_c)
    print("emitted %d compact qknorm kernels -> %s" % (n, a.emit_c))


if __name__ == "__main__":
    main()
