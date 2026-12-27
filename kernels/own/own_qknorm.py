#!/usr/bin/env python3
"""Emit src/own/own_qknorm.c -- fused f16 rmsnorm + rope (q_norm/k_norm, D=128).

  y = rope_f16( f16( x * rstd * w ), cos, sin )
  rstd = 1/sqrt(mean(x^2) + 1e-6)   (f32 math, eps = f32(1e-6))
  rope(y) = f16( f16(y*cos) + f16(rotate_half(y)*sin) )
So the numerics equal: f32 rmsnorm (one f16 rounding, as s600_own_rmsnorm_*)
followed by the f16 rope (as s600_own_rope_* default).

Buffers (rows in {4,8,16}, rows*256 B; 4 rows per ACU call):
  buf0 = x (f16, rows x 128)
  buf1 = per 4-row 1024 B block: [ w(128 f16 = 256B) | cos(128 f16 = 256B)
                                   | sin(128 f16 = 256B) | 256 B pad ]
         (w is the same for every block -> host copies it rows/4 times)
  buf2 = out (f16, rows x 128)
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

SCR = 0x3C00
SCRW = 0x3C00
BATCH = [(4, "bin256"), (8, "bin512"), (16, "bin1024")]


def gen_body_qknorm(out_off_words=0):
    e = B()
    f32_consts(e, 128)                        # v26 = 1/128, v27 = eps
    # sign mask 0x80008000 in low 32 words (f16 sign bits both lanes)
    e.em(I(ISUB, 10, 2, 2), 4)                # v10 = 0
    e.em(IC(IADD, 12, 10, U_S80), 4)          # 0x80
    e.em(IC(ISHL, 12, 12, U_S7), 4)           # 0x4000
    e.em(IC(ISHL, 12, 12, 7), 4)              # 0x8000   (U[7] = 1)
    e.em(IC(ISHL, 13, 12, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S2), 4)           # 0x8000 << 16
    e.em(I(IOR, 12, 12, 13), 4)               # 0x80008000
    # half mask hm (v14) = [-1 x32, 0 x32] from v1 bit7 -> XOR sign only low
    e.em(IC(ISHR, 11, 1, U_S7), 4)
    e.em(IC(IAND, 11, 11, 7), 4)
    e.em(IC(ISHL, 11, 11, 28), 0) if False else None
    e.em(I(ISUB, 15, 10, 11), 4)              # hmn = 0 - t
    e.em(IC(ISUB, 16, 10, 7), 4)              # -1
    e.em(I(IXOR, 14, 15, 16), 4)              # hm
    e.em(I(IAND, 12, 12, 14), 6)              # signmask_lo (v12)
    # cos / sin f16 (per-call block: B word_off 0x40 / 0x80)
    e.em(LD(0, 20, 5, 0x40), 8)
    e.em(LD(0, 21, 5, 0x80), 8)
    for r in range(4):
        off = 0x40 * r
        # ---- rmsnorm: sum of squares
        e.em(LD(0, 8, 1, off), 8)             # x f16
        cvt(e, CVT16, 16, 8)                  # E_x
        e.em(A.mov3(17, 8, 0), 4)
        em_shr16(e, 17)
        cvt(e, CVT16, 17, 17)                 # O_x
        f32op(e, 'mul', 18, 16, 16)
        f32op(e, 'mul', 19, 17, 17)
        f32op(e, 'add', 28, 18, 19)
        # tree reduce v28 across 64 f32 words
        for code in (0x80, 0x40, 0x20, 0x10, 0x08):
            e.em(SH(29, 28, code, 0), 6)
            f32op(e, 'add', 28, 28, 29)
        e.em(SH(29, 28, 0x00, 1), 6)
        f32op(e, 'add', 28, 28, 29)
        f32op(e, 'mul', 28, 28, 26)           # mean
        f32op(e, 'add', 28, 28, 27)           # + eps
        f32un(e, 'sqrt', 28, 28, 16)
        f32un(e, 'rec', 28, 28, 16)
        # broadcast rstd -> v30
        e.em(ST(0, 1, 28, SCRW + 63), 16)
        e.em(LD(0, 29, 1, SCRW), 8)
        e.em(SH(30, 29, 0x80, 1), 6)
        e.em(SH(30, 30, 0x80, 1), 8)
        # ---- scale: y1 = f16(x * rstd * w)
        e.em(LD(0, 9, 5, 0x00), 8)            # w f16 (block offset 0)
        cvt(e, CVT16, 18, 9)                  # E_w
        e.em(A.mov3(19, 9, 0), 4)
        em_shr16(e, 19)
        cvt(e, CVT16, 19, 19)                 # O_w
        f32op(e, 'mul', 16, 16, 30)           # E_x * rstd
        f32op(e, 'mul', 16, 16, 18)           # * E_w
        f32op(e, 'mul', 17, 17, 30)
        f32op(e, 'mul', 17, 17, 19)
        cvt(e, CVT32, 16, 16)                 # even -> low half
        cvt(e, CVT32, 17, 17)                 # odd  -> low half
        em_shl16(e, 17)
        e.em(I(IOR, 16, 16, 17), 6)           # y1 packed f16
        # ---- rope f16: rotate via scratch swap
        e.em(ST(0, 1, 16, SCR), 4)
        e.em(ST(0, 1, 16, SCR + 0x40), 4)
        e.gap(16)
        e.em(LD(0, 17, 1, SCR + 0x20), 8)     # [y1_2 | y1_1]
        e.em(I(IXOR, 17, 17, 12), 8)          # [-y1_2 | y1_1]
        e.em(A.binop('mul', 18, 16, 20, slot=0, f16=True), 6)   # y1*cos
        e.em(A.binop('mul', 19, 17, 21, slot=0, f16=True), 6)   # rot*sin
        e.em(A.binop('add', 18, 18, 19, slot=0, f16=True), 6)
        e.em(ST(0, 1, 18, off + out_off_words), 8)
    return e.b


def build_qknorm_kernel(rows, shape):
    sk = A.Skeleton('bin')
    body = gen_body_qknorm()
    tpl = sk.words(sk.assemble(body))
    k = R.build_kernel_big(shape, tpl)
    k['d'] = 128
    k['rows'] = rows
    k['cap'] = 128 * rows
    k['name'] = 'own.qknormrope.d128.r%d' % rows
    return k


def emit_c(path):
    progs = []
    for rows, sh in BATCH:
        k = build_qknorm_kernel(rows, sh)
        k['tag'] = 'r%d' % rows
        progs.append(k)
    L = []
    L.append("/* Generated by kernels/own/own_qknorm.py -- do not edit by hand.")
    L.append(" * Fused f16 rmsnorm + rope (q_norm/k_norm, head_dim 128). */")
    L.append('#include "s600own.h"')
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
        carr("uint8_t", "own_qkn_img_%s" % tag, list(k["image"]), lambda x: "0x%02x" % x)
        carr("uint8_t", "own_qkn_blob_%s" % tag, list(k["blob"]), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t own_qkn_bufs_%s[%d] = {" % (tag, len(k["bufs"])))
        for (idx, size, usage) in k["bufs"]:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        if k["patches"]:
            L.append("static const s600_patch_t own_qkn_patches_%s[%d] = {" % (tag, len(k["patches"])))
            for (kind, off, buf, delta) in k["patches"]:
                L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
            L.append("};")
        else:
            L.append("#define own_qkn_patches_%s NULL" % tag)
        if k["reloc"]:
            L.append("static const s600_reloc_t own_qkn_reloc_%s[%d] = {" % (tag, len(k["reloc"])))
            for (off, kind) in k["reloc"]:
                L.append("    { %du, %du }," % (off, kind))
            L.append("};")
        else:
            L.append("#define own_qkn_reloc_%s NULL" % tag)
        L.append("")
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
    L.append("} own_qkn_prog_t;")
    L.append("")
    L.append("static const own_qkn_prog_t own_qkn_progs[] = {")
    for k in progs:
        tag = k["tag"]
        L.append('    { %d, "%s", own_qkn_img_%s, %du, own_qkn_blob_%s, %du,'
                 % (k["rows"], k["name"], tag, len(k["image"]), tag, len(k["blob"])))
        L.append("      own_qkn_bufs_%s, %du, own_qkn_patches_%s, %du, own_qkn_reloc_%s, %du },"
                 % (tag, len(k["bufs"]), tag, len(k["patches"]), tag, len(k["reloc"])))
    L.append("};")
    L.append("")
    L.append("static const own_qkn_prog_t *own_qkn_pick(int rows)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(own_qkn_progs) / sizeof(own_qkn_progs[0]); ++i)")
    L.append("        if (own_qkn_progs[i].rows == rows) return &own_qkn_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_qknorm_bufsize(int rows)")
    L.append("{")
    L.append("    const own_qkn_prog_t *p = own_qkn_pick(rows);")
    L.append("    return p ? (size_t)p->bufs[0].size : 0;")
    L.append("}")
    L.append("")
    L.append("int s600_own_qknorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    const own_qkn_prog_t *p = own_qkn_pick(rows);")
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
    return len(progs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-c", default=os.path.join(HERE, "..", "..", "src", "own", "own_qknorm.c"))
    a = ap.parse_args()
    n = emit_c(a.emit_c)
    print("emitted %d qknorm buckets -> %s" % (n, a.emit_c))


if __name__ == "__main__":
    main()
