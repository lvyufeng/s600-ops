 

#!/usr/bin/env python3
"""own_qknorm_big.py -- fused f32 rmsnorm + f16 rope (q_norm/k_norm, D=128)
for large row counts (rows=32/64/128/256) on packed binary.mul buckets.

Semantics (identical to isa's s600_own_qknorm_*):
  y1  = f16( x * rstd * w )
  rstd = 1/sqrt(mean(x^2) + eps),  f32 math, eps = f32(1e-6)
  out = f16( f16(y1*cos) + f16(rotate_half(y1)*sin) )

Buffers (rows in {32,64,128,256}, all rows*256 B):
  buf0 = x   (f16, rows x 128)
  buf1 = per 4-row 1024 B block: [ w(128 f16) | cos(128 f16) |
                                   sin(128 f16) | 256 B pad ]
         (w repeated every block; cos/sin in row order)
  buf2 = out (f16, rows x 128)

Backing buckets (packed binary.mul):
  rows=32  -> bucket 2048  ( 8 KB/buf,  8 chunks, 1 pass)
  rows=64  -> bucket 4096  (16 KB/buf, 16 chunks, 1 pass)
  rows=128 -> bucket 8192  (32 KB/buf, 32 chunks, 2 passes of 16 chunks)
  rows=256 -> bucket 16384 (64 KB/buf, 64 chunks, 4 passes of 16 chunks)
The ACU processes >16 KB buckets in 16 KB passes; each pass has 16 calls
(64 rows) with A/B L1 bases reset to 0/0x4000.  The body is per-call
self-contained (4 rows/call, no cross-call L1 handoff), so the same body
works for every pass.  Scratch is call-relative 0x3000 words (byte
0xC000 + call_base, 0xC000..0xFE00 per pass), verified safe for all four
packed buckets; the 15 KB template is appended to the captured image
(image extension) because the captured buckets have <4 KB free.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
import own_multiadd as M  # noqa: E402
from own_multiadd import (  # noqa: E402
    B, I, IC, SH, LD, ST, CVT16, CVT32, cvt, em_shr16, em_shl16, f32op,
    f32un, f32_consts, U_S7, U_S2, U_M1, U_S80, ISUB, ISHR, ISHL, IXOR,
    IAND, IOR, IADD,
)

# Call-relative word offset for both rope swap and rstd broadcast scratch.
# byte address = call_base + 4*0x3000 = call_base + 0xC000 (per pass,
# call_base = 0..0x3C00 -> 0xC000..0xFE00; disjoint 0x200 B slots).
SCR = 0x3000
SCRW = 0x3000

ROWS_BUCKET = {32: 2048, 64: 4096, 128: 8192, 256: 16384}


def gen_body_qknorm():
    """Copied from isa's own_qknorm.py:gen_body_qknorm() with only SCR/SCRW
    changed from 0x3C00 to 0x3000 (safe for 16-call packed passes)."""
    e = B()
    f32_consts(e, 128)                        # v26 = 1/128, v27 = eps
    # sign mask 0x80008000 in low 32 words (f16 sign bits both lanes)
    e.em(I(ISUB, 10, 2, 2), 4)                # v10 = 0
    e.em(IC(IADD, 12, 10, U_S80), 4)          # 0x80
    e.em(IC(ISHL, 12, 12, U_S7), 4)           # 0x4000
    e.em(IC(ISHL, 12, 12, 7), 4)              # 0x8000
    e.em(IC(ISHL, 13, 12, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S2), 4)           # 0x8000 << 16
    e.em(I(IOR, 12, 12, 13), 4)               # 0x80008000
    # half mask hm (v14) = [-1 x32, 0 x32] from v1 bit7 -> XOR sign low half
    e.em(IC(ISHR, 11, 1, U_S7), 4)
    e.em(IC(IAND, 11, 11, 7), 4)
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
        e.em(ST(0, 1, 18, off), 8)
    return e.b


def build_qknorm_big_kernel(rows):
    assert rows in ROWS_BUCKET, rows
    sk = A.Skeleton('bin')
    body = gen_body_qknorm()
    tpl = sk.words(sk.assemble(body))
    k = M.build_packed_kernel_ext(ROWS_BUCKET[rows], tpl)
    k['d'] = 128
    k['rows'] = rows
    k['cap'] = 128 * rows
    k['name'] = 'own.qknormrope_big.d128.r%d' % rows
    k['kind'] = 'qknorm_big'
    k['nbody'] = len(body)
    k['tpl_len'] = len(tpl)
    return k


def emit_c(path):
    progs = []
    for rows in (32, 64, 128, 256):
        k = build_qknorm_big_kernel(rows)
        k['tag'] = 'r%d' % rows
        progs.append(k)
    L = []
    L.append("/* Generated by kernels/own/own_qknorm_big.py -- do not edit by hand.")
    L.append(" * Fused f32 rmsnorm + f16 rope (q_norm/k_norm, head_dim 128),")
    L.append(" * rows=32/64/128/256 on packed binary.mul buckets. */")
    L.append('#include "s600own_qknorm_big.h"')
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
        tag = k['tag']
        carr("uint8_t", "own_qknb_img_%s" % tag, list(k['image']), lambda x: "0x%02x" % x)
        carr("uint8_t", "own_qknb_blob_%s" % tag, list(k['blob']), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t own_qknb_bufs_%s[%d] = {" % (tag, len(k['bufs'])))
        for (idx, size, usage) in k['bufs']:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        L.append("static const s600_patch_t own_qknb_patches_%s[%d] = {" % (tag, len(k['patches'])))
        for (kind, off, buf, delta) in k['patches']:
            L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
        L.append("};")
        L.append("static const s600_reloc_t own_qknb_reloc_%s[%d] = {" % (tag, len(k['reloc'])))
        for (off, kind) in k['reloc']:
            L.append("    { %du, %du }," % (off, kind))
        L.append("};")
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
    L.append("} own_qknb_prog_t;")
    L.append("")
    L.append("static const own_qknb_prog_t own_qknb_progs[] = {")
    for k in progs:
        tag = k['tag']
        L.append('    { %d, "%s", own_qknb_img_%s, %du, own_qknb_blob_%s, %du,'
                 % (k['rows'], k['name'], tag, len(k['image']), tag, len(k['blob'])))
        L.append("      own_qknb_bufs_%s, %du, own_qknb_patches_%s, %du, own_qknb_reloc_%s, %du },"
                 % (tag, len(k['bufs']), tag, len(k['patches']), tag, len(k['reloc'])))
    L.append("};")
    L.append("")
    L.append("static const own_qknb_prog_t *own_qknb_pick(int rows)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(own_qknb_progs) / sizeof(own_qknb_progs[0]); ++i)")
    L.append("        if (own_qknb_progs[i].rows == rows) return &own_qknb_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_qknorm_big_bufsize(int rows)")
    L.append("{")
    L.append("    const own_qknb_prog_t *p = own_qknb_pick(rows);")
    L.append("    return p ? (size_t)p->bufs[0].size : 0;")
    L.append("}")
    L.append("")
    L.append("int s600_own_qknorm_big_make_rows(int rows, s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    const own_qknb_prog_t *p = own_qknb_pick(rows);")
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
    with open(path, 'w') as f:
        f.write("\n".join(L))
    return len(progs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-c", default=os.path.join(HERE, "..", "..", "src", "own", "own_qknorm_big.c"))
    a = ap.parse_args()
    n = emit_c(a.emit_c)
    print("emitted %d qknorm_big buckets -> %s" % (n, a.emit_c))


if __name__ == "__main__":
    main()
