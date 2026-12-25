import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
from own_multiadd import (B, I, IC, LD, ST, SH, IADD, IAND, IOR, IXOR, ISUB,
                          IASHR, ISHL, ISHR, U_S7, U_S2, U_M1, U_S1, U_0F00,
                          em_shr16, em_shl16, cvt, f32op, f32un, CVT16,
                          CVT32, build_const_pair, build_kernel_big,
                          build_packed_kernel_ext)  # noqa: E402

U_S3F = 2
U_S80 = 12

ROWS_SHAPE = {
    1: ("shape", "bin512"),
    2: ("shape", "bin1024"),
    4: ("packed", 2048),
    8: ("packed", 4096),
    16: ("packed", 8192),
    32: ("packed", 16384),
}

_SHIFTS = {
    1: [U_S1], 2: [U_S2], 4: [U_S2, U_S2], 7: [U_S7], 8: [U_S7, U_S1],
    9: [U_S7, U_S2], 10: [U_S7, U_S2, U_S1], 11: [U_S7, U_S2, U_S2],
    16: [U_S7, U_S7, U_S2], 21: [U_S7, U_S7, U_S7],
}


def sh(e, code, dst, reg, n, gap=2):
    seq = _SHIFTS[n]
    e.em(IC(code, dst, reg, seq[0]), gap)
    for u in seq[1:]:
        e.em(IC(code, dst, dst, u), gap)


def F32(e, op, dst, ra, rb, gap=3):
    return f32op(e, op, dst, ra, rb, gap=gap)


def F32U(e, op, dst, src, gap=8):
    return f32un(e, op, dst, src, gap=gap)


def CVT(e, base, dst, src, gap=5):
    return cvt(e, base, dst, src, gap=gap)


def f32_consts_1024(e):
    """v26 = f32 1/1024, v27 = f32 eps 1e-6, v20 = 0 (own_multiadd copy)."""
    e.em(I(ISUB, 20, 2, 2), 4)
    build_const_pair(e, 24, 0x3800, [16, 17, 18, 19, 21, 22, 23, 26, 27])
    cvt(e, CVT16, 12, 24)                            # f32 0.5
    F32(e, 'mul', 13, 12, 12)                      # 2^-2
    F32(e, 'mul', 14, 13, 13)                      # 2^-4
    F32(e, 'mul', 15, 14, 14)                      # 2^-8
    F32(e, 'mul', 16, 15, 15)                      # 2^-16
    F32(e, 'mul', 17, 16, 14)                      # 2^-20
    F32(e, 'add', 18, 12, 12)                      # 1.0
    F32(e, 'mul', 26, 15, 13)                      # 2^-10 = 1/1024
    F32(e, 'mul', 19, 13, 12)
    F32(e, 'mul', 22, 14, 12)
    F32(e, 'add', 28, 18, 22)
    F32(e, 'mul', 22, 14, 13)
    F32(e, 'add', 28, 28, 22)
    F32(e, 'mul', 23, 15, 13)
    F32(e, 'add', 28, 28, 23)
    F32(e, 'mul', 22, 23, 12)
    F32(e, 'add', 28, 28, 22)
    F32(e, 'mul', 22, 15, 14)
    F32(e, 'mul', 22, 22, 12)
    F32(e, 'add', 28, 28, 22)
    F32(e, 'mul', 22, 15, 14)
    F32(e, 'mul', 22, 22, 13)
    F32(e, 'add', 28, 28, 22)
    F32(e, 'mul', 23, 15, 14)
    F32(e, 'mul', 23, 23, 19)
    F32(e, 'add', 28, 28, 23)
    F32(e, 'add', 28, 28, 16)
    F32(e, 'mul', 27, 17, 28)                      # eps


def gen_body_rmsnorm_rows():
    """D=1024 rmsnorm, 2 calls per row (call c = 2r+p): A = h rows*2048 B,
    B = w repeated rows times (rows*2048 B), out = y rows*2048 B."""
    e = B()
    f32_consts_1024(e)
    SCRV = 0x3000
    # broadcast v1 word0 (call base bytes) -> v30
    e.em(ST(0, 1, 1, SCRV + 63), 12)
    e.em(LD(0, 29, 1, SCRV), 6)
    e.em(SH(30, 29, 0x80, 1), 6)
    e.em(SH(30, 30, 0x80, 1), 8)
    # row_base bytes = (call_base >> 11) << 11  -> v20
    sh(e, ISHR, 20, 30, 11)
    sh(e, ISHL, 20, 20, 11)
    # v17 = abs word-address vector = 4j + row_base
    e.em(I(ISUB, 17, 1, 30), 6)
    e.em(I(IADD, 17, 17, 20), 6)
    # odd mask v11 = (call & 1) ? -1 : 0  (call_base bit 10), even mask v12
    sh(e, ISHL, 11, 30, 21)
    e.em(IC(IASHR, 11, 11, U_S3F), 4)
    e.em(IC(IXOR, 12, 11, U_M1), 4)
    # load 8 h vectors (half0: words 0x000+0x40j, half1: 0x100+0x40j)
    hregs = [8, 9, 13, 14, 15, 16, 19, 21]
    for j in range(4):
        e.em(LD(j & 3, hregs[j], 17, 0x000 + 0x40 * j), 8)
    for j in range(4):
        e.em(LD(j & 3, hregs[4 + j], 17, 0x100 + 0x40 * j), 8)
    e.gap(8)
    # sum of squares (f32, two independent chains v30/v31 then merge)
    chains = [30, 31]
    first = [True, True]
    for idx, h in enumerate(hregs):
        ch = chains[idx & 1]
        e.em(A.mov3(20, h, 0), 3)
        CVT(e, CVT16, 22, h)
        em_shr16(e, 20)
        CVT(e, CVT16, 23, 20)
        F32(e, 'mul', 22, 22, 22)
        F32(e, 'mul', 23, 23, 23)
        F32(e, 'add', 22, 22, 23)
        if first[idx & 1]:
            e.em(A.mov3(ch, 22, 0), 3)
            first[idx & 1] = False
        else:
            F32(e, 'add', ch, ch, 22)
    F32(e, 'add', 28, 30, 31)
    for code in (0x80, 0x40, 0x20, 0x10, 0x08):
        e.em(SH(29, 28, code, 0), 4)
        F32(e, 'add', 28, 28, 29)
    e.em(SH(29, 28, 0x00, 1), 4)
    F32(e, 'add', 28, 28, 29)
    F32(e, 'mul', 28, 28, 26)                      # mean
    F32(e, 'add', 28, 28, 27)                      # + eps
    F32U(e, 'sqrt', 28, 28)
    F32U(e, 'rec', 28, 28)
    # broadcast rstd -> v30
    e.em(ST(0, 1, 28, SCRV + 63), 12)
    e.em(LD(0, 29, 1, SCRV), 6)
    e.em(SH(30, 29, 0x80, 1), 6)
    e.em(SH(30, 30, 0x80, 1), 8)
    # y for this call's half
    for jj in range(4):
        off = 0x40 * jj
        e.em(I(IAND, 20, hregs[jj], 12), 3)          # h_lo[jj] & even
        e.em(I(IAND, 24, hregs[4 + jj], 11), 3)      # h_hi[jj] & odd
        e.em(I(IOR, 20, 20, 24), 4)                  # v20 = h_sel
        e.em(LD(0, 22, 5, off), 8)                   # w half for this call
        CVT(e, CVT16, 23, 20)                        # h_e
        e.em(A.mov3(24, 20, 0), 3)
        em_shr16(e, 24)
        CVT(e, CVT16, 25, 24)                        # h_o
        CVT(e, CVT16, 26, 22)                        # w_e
        e.em(A.mov3(24, 22, 0), 3)
        em_shr16(e, 24)
        CVT(e, CVT16, 27, 24)                        # w_o
        F32(e, 'mul', 23, 23, 30)                    # h_e * rstd
        F32(e, 'mul', 25, 25, 30)                    # h_o * rstd
        F32(e, 'mul', 23, 23, 26)                    # y_e
        F32(e, 'mul', 25, 25, 27)                    # y_o
        CVT(e, CVT32, 24, 23)
        CVT(e, CVT32, 25, 25)
        em_shl16(e, 25)
        e.em(I(IOR, 24, 24, 25), 4)
        e.em(ST(0, 1, 24, off), 8)
    return e.b


TPL_CACHE = None


def build_kernels():
    global TPL_CACHE
    if TPL_CACHE is not None:
        return TPL_CACHE
    body = gen_body_rmsnorm_rows()
    tpl = A.Skeleton('bin').words(A.Skeleton('bin').assemble(body))
    ks = {}
    for rows, (kind, arg) in ROWS_SHAPE.items():
        if kind == "shape":
            k = build_kernel_big(arg, tpl)
        else:
            k = build_packed_kernel_ext(arg, tpl)
        ks[rows] = k
    TPL_CACHE = (body, tpl, ks)
    return TPL_CACHE


HELPER_C = r"""
/* ------------------------------------------------------------------------ *
 * Separate-pointer add_rmsnorm (D=1024 f16, rows in {1,2,4,8,16,32}).
 *
 * Two VPU tasks, no host data copies:
 *   task 1: s600_own_add_rows(rows)   h = x + residual   (A=x, B=residual)
 *   task 2: rmsnorm_rows (this file)  y = h * rstd * w   (A=h, B=w_rep)
 * w_rep = w (2048 B) repeated `rows` times = rows * 2048 B.
 * ------------------------------------------------------------------------ */
#include <time.h>
#ifdef __has_include
# if __has_include(<hb_bpu_mem.h>)
#  include <hb_bpu_mem.h>
#  define S600_AR_HAVE_BPU 1
# endif
#endif

struct s600_add_rmsnorm_sep {
    s600_ctx *ctx;
    int rows;
    int sub;            /* rows per task (32 when rows == 64) */
    int nchunk;         /* 1 or 2 */
    size_t bs;
    s600_kernel_t k_add;
    s600_kernel_t k_rms;
    uint8_t *img_add;
    uint8_t *img_rms;
};

size_t s600_own_add_rmsnorm_sep_bufsize(int rows)
{
    if (rows == 64) return 64u * 2048u;
    return s600_own_add_rows_bufsize(rows);
}

int s600_own_add_rmsnorm_sep_rmsnorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img)
{
    int i, n = (int)(sizeof(ROWS_TABLE) / sizeof(ROWS_TABLE[0]));
    for (i = 0; i < n; ++i) {
        if (ROWS_TABLE[i].rows == rows) {
            const s600_ar_prog_t *p = &ROWS_TABLE[i];
            if (!out || !img) return -1;
            memcpy(img, p->image, p->image_len);
            memset(out, 0, sizeof(*out));
            out->name = p->name;
            out->blob = p->blob;
            out->blob_len = p->blob_len;
            out->image = img;
            out->image_len = p->image_len;
            out->bufs = p->bufs;
            out->nbufs = p->nbufs;
            out->patches = p->patches;
            out->npatches = p->npatches;
            out->reloc = p->reloc;
            out->nreloc = p->nreloc;
            return 0;
        }
    }
    return -1;
}

int s600_own_add_rmsnorm_sep_create(s600_ctx *ctx, int rows, s600_add_rmsnorm_sep **out)
{
    s600_add_rmsnorm_sep *s;
    size_t bs;
    int sub = rows;
    if (!ctx || !out) return -1;
    if (s600_own_add_rmsnorm_sep_bufsize(rows) == 0) return -1;
    if (rows == 64) sub = 32;
    bs = s600_own_add_rows_bufsize(sub);
    if (bs == 0) return -1;
    s = (s600_add_rmsnorm_sep *)calloc(1, sizeof(*s));
    if (!s) return -1;
    s->ctx = ctx;
    s->rows = rows;
    s->sub = sub;
    s->nchunk = rows / sub;
    s->bs = (size_t)sub * 2048u;
    s->img_add = (uint8_t *)malloc(S600_VPU_IMAGE_LEN);
    s->img_rms = (uint8_t *)malloc(S600_VPU_IMAGE_LEN);
    if (!s->img_add || !s->img_rms) goto fail;
    if (s600_own_add_rows_make(sub, &s->k_add, s->img_add) != 0) goto fail;
    if (s600_own_add_rmsnorm_sep_rmsnorm_make_rows(sub, &s->k_rms, s->img_rms) != 0) goto fail;
    *out = s;
    return 0;
fail:
    free(s->img_add);
    free(s->img_rms);
    free(s);
    return -1;
}

void s600_own_add_rmsnorm_sep_destroy(s600_add_rmsnorm_sep *s)
{
    if (!s) return;
    free(s->img_add);
    free(s->img_rms);
    free(s);
}

int s600_own_add_rmsnorm_sep_run(s600_add_rmsnorm_sep *s,
                                 const void *x_dev, const void *residual_dev,
                                 const void *w_rep_dev,
                                 void *h_dev, void *y_dev, double *us)
{
    void *b[3];
    struct timespec t0, t1;
    int c;
    if (!s || !x_dev || !residual_dev || !w_rep_dev || !h_dev || !y_dev) return -1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (c = 0; c < s->nchunk; ++c) {
        size_t off = (size_t)c * s->bs;
        b[0] = (void *)((const uint8_t *)x_dev + off);
        b[1] = (void *)((const uint8_t *)residual_dev + off);
        b[2] = (void *)((uint8_t *)h_dev + off);
        if (s600_run_ext(s->ctx, &s->k_add, b, 3, NULL) != 0) return -2;
        b[0] = (void *)((uint8_t *)h_dev + off);
        b[1] = (void *)((const uint8_t *)w_rep_dev + off);
        b[2] = (void *)((uint8_t *)y_dev + off);
        if (s600_run_ext(s->ctx, &s->k_rms, b, 3, NULL) != 0) return -3;
    }
    if (us) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        *us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 +
              (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
    }
    return 0;
}
"""


def emit_c(path):
    body, tpl, ks = build_kernels()
    tags = sorted(ks.keys())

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

    global L
    L = ["/* Generated by kernels/own/own_add_rmsnorm.py -- do not edit by hand.",
         " * Separate-pointer rows x 1024 f16 rmsnorm kernel (companion to",
         " * s600_own_add_rows for a device-side add_rmsnorm). */",
         '#include "s600own_add_rmsnorm.h"',
         '#include "s600own_multiadd.h"',
         '#include "s600ops.h"',
         '#include "s600vpu.h"',
         '#include <stdio.h>',
         '#include <stdlib.h>',
         '#include <string.h>',
         ""]
    for r in tags:
        k = ks[r]
        carr("uint8_t", "own_ar_img_r%d" % r, list(k['image']), lambda x: "0x%02x" % x)
        carr("uint8_t", "own_ar_blob_r%d" % r, list(k['blob']), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t own_ar_bufs_r%d[%d] = {" % (r, len(k['bufs'])))
        for (idx, size, usage) in k['bufs']:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        L.append("static const s600_patch_t own_ar_patches_r%d[%d] = {" % (r, len(k['patches'])))
        for (kind, off, buf, delta) in k['patches']:
            L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
        L.append("};")
        L.append("static const s600_reloc_t own_ar_reloc_r%d[%d] = {" % (r, len(k['reloc'])))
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
    L.append("} s600_ar_prog_t;")
    L.append("")
    L.append("static const s600_ar_prog_t ROWS_TABLE[] = {")
    for r in tags:
        k = ks[r]
        L.append('    { %d, "own.rmsnorm_rows.r%d", own_ar_img_r%d, %du, own_ar_blob_r%d, %du,'
                 % (r, r, r, len(k['image']), r, len(k['blob'])))
        L.append("      own_ar_bufs_r%d, %du, own_ar_patches_r%d, %du, own_ar_reloc_r%d, %du },"
                 % (r, len(k['bufs']), r, len(k['patches']), r, len(k['reloc'])))
    L.append("};")
    L.append("")
    L.append(HELPER_C)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return len(tags)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--emit-c', default=os.path.join(HERE, '..', '..', 'src', 'own', 'own_add_rmsnorm.c'))
    ap.add_argument('--stats', action='store_true')
    args = ap.parse_args()
    if args.stats:
        for r, k in sorted(build_kernels()[2].items()):
            print("rows=%2d image=%6d blob=%4d bufs=%s" % (r, len(k['image']), len(k['blob']), k['bufs']))
    else:
        n = emit_c(args.emit_c)
        print("emitted %d rmsnorm_rows kernels -> %s" % (n, args.emit_c))
