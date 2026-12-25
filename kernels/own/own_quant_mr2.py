
#!/usr/bin/env python3
"""own_quant_mr2.py -- 2-term (hi/lo) fixed-scale quantiser for Q/K/V.

With fixed per-tensor scale s (caller: s = amax/32512):
    y  = x / s
    hi = clamp(round_half_even(y / 256), -127, 127)
    lo = clamp(round_half_even(y - 256*hi), -127, 127)
    x ~= s * (256*hi + lo)

This file emits the **lo** kernel (5 packed kernels, K=128..2048, 16 rows
per task, head-major compaction).  The **hi** output is produced by the
existing MR fixed kernel with fixed_scale' = 256*s, since
round_half_even(x/(256*s)) is exactly hi; s600_own_quant_f16_mr2_hm() calls
s600_own_quant_f16_mr_hm(..., 256*s, ...) for hi and then the lo kernel.

Outputs: a_hi_dev and a_lo_dev are separate head-major int8 arrays
[K/128][M][128], each M*K bytes.  Input x is token-major f16 [M,K].
The kernel body computes hi in f32 via the magic-number round
(t + 12582912.0f) - 12582912.0f (RN-half-even for |t| <= 127), then
lo = y - 256*hi.  Output lo is written in-place into the row's own 2K slot
(disjoint across calls), then the wrapper compacts it to a_lo_dev.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'kernels', 'vpu'))
import own_multiadd as M
import own_asm as A
from own_multiadd import (B, I, IC, LD, SH, ST, CVT16, U_S1, U_M1, U_S3F,
                          IADD, ISUB, ISHL, IASHR, IAND, IOR, IXOR,
                          f32op, f32un)
from own_quant import shl, shr, shr16, add_small_const, build_const_pair

# K, calls_active_per_pass, rows_per_call, passes, bucket
CFG = [
    (256, 16, 1, 1, 16384),
    (1024, 8, 1, 2, 32768),
    (2048, 4, 1, 4, 65536),
]


def build_body(K, C):
    e = B()
    e.em(I(ISUB, 20, 6, 6), 4)                 # v20 = 0
    build_const_pair(e, 8, 0x3800, [10, 11, 12, 13, 14, 15, 16, 17, 18])
    e.gap(6)
    e.em((CVT16 | 8, 0x200 | 8), 6)           # v8 = 0.5f
    f32op(e, 'add', 9, 8, 8, gap=6)           # v9 = 1.0f
    f32op(e, 'add', 10, 9, 9, gap=6)          # v10 = 2.0f
    for _ in range(6):
        f32op(e, 'add', 10, 10, 10, gap=6)    # 128.0f
    f32op(e, 'sub', 24, 10, 9, gap=8)         # v24 = 127.0f
    f32op(e, 'sub', 25, 20, 24, gap=8)        # v25 = -127.0f
    f32op(e, 'add', 22, 9, 8, gap=6)          # v22 = 1.5f
    for _ in range(31):
        f32op(e, 'add', 22, 22, 22, gap=6)    # v22 = 1.5*2^31 = 12582912*256
    # Adding/subtracting v22 rounds y to the nearest multiple of 256
    # (RN-half-even, ULP 256 at 1.5*2^31), giving 256*hi in 2 f32 ops.
    # call_base / c / 4*lane
    e.em(IC(IADD, 17, 20, U_M1, 0), 4)
    shl(e, 17, 10, gap=2)
    e.em(I(IAND, 30, 1, 17, 0), 4)            # v30 = call_base
    e.em(A.mov3(16, 1, 0), 2)
    shr(e, 16, 10, gap=2)                     # v16 = c
    e.em(I(ISUB, 31, 1, 30, 0), 6)            # v31 = 4*lane
    # mask = c < C
    e.em(IC(IADD, 8, 20, U_S1, 0), 4)
    for _ in range(C - 1):
        e.em(IC(IADD, 8, 8, U_S1, 0), 4)
    e.em(I(ISUB, 8, 8, 16, 0), 4)
    e.em(IC(IASHR, 8, 8, U_S3F, 0), 4)
    e.em(IC(IXOR, 8, 8, U_M1, 0), 4)          # v8 mask
    e.em(A.mov3(18, 8, 0), 2)                 # v18 saved mask
    e.em(I(IAND, 10, 16, 8, 0), 4)            # v10 = c & mask
    sh = (2 * K).bit_length() - 1
    assert (1 << sh) == 2 * K
    shl(e, 10, sh, gap=2)                     # c*2K
    e.em(I(IADD, 19, 31, 10, 0), 6)           # v19 = active out base
    add_small_const(e, 16, 0xC000)
    e.em(I(IADD, 16, 16, 31, 0), 4)           # v16 = scratch base
    e.em(IC(IXOR, 14, 8, U_M1, 0), 4)         # v14 = ~mask
    # inv = 1/s from B word63 (B base = v5 - call_base)
    e.em(I(ISUB, 17, 5, 30, 0), 4)
    e.em(LD(0, 8, 17, 0), 8)
    e.em(SH(15, 8, 0x80, 1), 6)
    e.em(SH(27, 15, 0x80, 1), 8)
    # v29 = v19 (in-place row slot), v28 = v29 + 4*lane
    e.em(A.mov3(29, 19, 0), 2)
    e.em(I(IADD, 28, 29, 31, 0), 6)
    # v26 = guarded out: (v19 & mask) | (scratch & ~mask)
    e.em(A.mov3(26, 19, 0), 2)
    e.em(I(IAND, 26, 26, 18, 0), 4)
    e.em(I(IAND, 15, 16, 14, 0), 4)
    e.em(I(IOR, 26, 26, 15, 0), 6)
    for b in range((K + 255) // 256):
        e.em(LD(0, 8, 28, 128 * b), 4)
        e.em(LD(1, 9, 28, 128 * b + 1), 6)
        e.em((CVT16 | 8, 0x200 | 10), 6)
        e.em(A.mov3(11, 8, 0), 2)
        shr16(e, 11, gap=2)
        e.em((CVT16 | 11, 0x200 | 11), 6)
        e.em((CVT16 | 9, 0x200 | 12), 6)
        e.em(A.mov3(13, 9, 0), 2)
        shr16(e, 13, gap=2)
        e.em((CVT16 | 13, 0x200 | 13), 6)
        e.gap(4)
        for r in (10, 11, 12, 13):
            f32op(e, 'mul', r, r, 27, gap=6)   # y = x * inv
        # hi256 = round_even(y/256)*256 via magic; lo = y - hi256
        for r in (10, 11, 12, 13):
            f32op(e, 'add', 14, r, 22, gap=6)       # y + 1.5*2^31
            f32op(e, 'sub', 14, 14, 22, gap=6)      # 256*hi (rounded)
            f32op(e, 'sub', r, r, 14, gap=6)        # lo = y - 256*hi
        for r in (10, 11, 12, 13):
            f32op(e, 'max', r, r, 25, gap=6)        # max(lo, -127)
        for r in (10, 11, 12, 13):
            f32op(e, 'min', r, r, 24, gap=6)        # min(lo, 127)
        for r in (10, 11, 12, 13):
            e.em(((0x07000000 | r) & 0xffffffff,
                  (0x00000200 | r) & 0xffffffff), 6)
        e.em(((0x08000000 | (11 << 11) | 10) & 0xffffffff,
               (0x00000600 | 14) & 0xffffffff), 6)
        e.em(((0x42000000 | (12 << 11) | 14) & 0xffffffff,
               (0x00000600 | 15) & 0xffffffff), 6)
        e.em(((0x22000000 | (13 << 11) | 15) & 0xffffffff,
               (0x00080600 | 14) & 0xffffffff), 6)
        e.em(ST(0, 26, 14, 64 * b), 8)
    return e.b


def build_kernel(K, C, bucket):
    body = build_body(K, C)
    sk = A.Skeleton('bin')
    tpl = sk.words(sk.assemble(body))
    k = M.build_packed_kernel_ext(bucket // 4, tpl)
    k.update(K=K, calls=C, bucket=bucket, body_len=len(body), tpl_len=len(tpl))
    return k


def carr(L, ctype, name, items, fmt):
    L.append("static const %s %s[%d] = {" % (ctype, name, len(items)))
    line = "    "
    for it in items:
        s = fmt(it) + ", "
        if len(line) + len(s) > 84:
            L.append(line.rstrip()); line = "    "
        line += s
    if line.strip():
        L.append(line.rstrip())
    L.append("};")


def emit_c(path):
    progs = []
    for (K, C, g, passes, bucket) in CFG:
        k = build_kernel(K, C, bucket)
        k['tag'] = 'K%d' % K
        k['passes'] = passes
        progs.append(k)
    L = []
    L.append("/* Generated by kernels/own/own_quant_mr2.py -- do not edit by hand. */")
    L.append('#include "s600own_quant_mr2.h"')
    L.append('#include "s600own_quant_mr.h"')
    L.append('#include "s600ops.h"')
    L.append('#include "s600vpu.h"')
    L.append('#include <string.h>')
    L.append('#include <stdlib.h>')
    L.append("")
    for k in progs:
        t = k['tag']
        carr(L, "uint8_t", "oql_img_" + t, list(k['image']), lambda x: "0x%02x" % x)
        carr(L, "uint8_t", "oql_blob_" + t, list(k['blob']), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t oql_bufs_%s[%d] = {" % (t, len(k['bufs'])))
        for (idx, size, usage) in k['bufs']:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        if k['patches']:
            L.append("static const s600_patch_t oql_patches_%s[%d] = {" % (t, len(k['patches'])))
            for (kind, off, buf, delta) in k['patches']:
                L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
            L.append("};")
        else:
            L.append("#define oql_patches_%s NULL" % t)
        if k['reloc']:
            L.append("static const s600_reloc_t oql_reloc_%s[%d] = {" % (t, len(k['reloc'])))
            for (off, kind) in k['reloc']:
                L.append("    { %du, %du }," % (off, kind))
            L.append("};")
        else:
            L.append("#define oql_reloc_%s NULL" % t)
        L.append("")
    L.append("typedef struct {")
    L.append("    const char *name; int K, calls, passes, bucket;")
    L.append("    const uint8_t *image, *blob; size_t image_len, blob_len;")
    L.append("    const s600_buf_desc_t *bufs; size_t nbufs;")
    L.append("    const s600_patch_t *patches; size_t npatches;")
    L.append("    const s600_reloc_t *reloc; size_t nreloc;")
    L.append("} oql_prog_t;")
    L.append("static const oql_prog_t oql_progs[] = {")
    for k in progs:
        t = k['tag']
        L.append('    { "own.quant.mr2lo.%s", %d, %d, %d, %d,' %
                 (t, k['K'], k['calls'], k['passes'], k['bucket']))
        L.append('      oql_img_%s, oql_blob_%s, sizeof(oql_img_%s), sizeof(oql_blob_%s),' %
                 (t, t, t, t))
        L.append('      oql_bufs_%s, %d, %s, %d, %s, %d },' % (
            t, len(k['bufs']),
            ("oql_patches_" + t) if k['patches'] else "NULL", len(k['patches']),
            ("oql_reloc_" + t) if k['reloc'] else "NULL", len(k['reloc'])))
    L.append("};")
    L.append("static const oql_prog_t *oql_pick(int K)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(oql_progs)/sizeof(oql_progs[0]); ++i)")
    L.append("        if (oql_progs[i].K == K) return &oql_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("int s600_own_quant_mr2_supported(int K)")
    L.append("{")
    L.append("    return (K > 0 && (K % 128) == 0 && oql_pick(K) != NULL) ? 1 : 0;")
    L.append("}")
    L.append("size_t s600_own_quant_mr2_in_bytes(int M, int K)")
    L.append("{")
    L.append("    const oql_prog_t *p = oql_pick(K);")
    L.append("    size_t a, b;")
    L.append("    if (!p || M <= 0 || (M % 16) != 0) return 0;")
    L.append("    a = s600_own_quant_mr_in_bytes(M, K);")
    L.append("    b = (size_t)(M - 16) * 2u * (size_t)K + (size_t)p->bucket;")
    L.append("    if (b < (size_t)M * 2u * (size_t)K) b = (size_t)M * 2u * (size_t)K;")
    L.append("    return a > b ? a : b;")
    L.append("}")
    L.append("/* per-4-head permutation p=[0,2,1,3,4,6,5,7,...] */")
    L.append("static int oql_permed(int h, int H)")
    L.append("{")
    L.append("    if (H < 4) return h;")
    L.append("    if ((h & 3) == 1) return h + 1;")
    L.append("    if ((h & 3) == 2) return h - 1;")
    L.append("    return h;")
    L.append("}")
    L.append("")
    L.append("static int oql_run(s600_ctx *ctx, int M, int K, float fixed_scale,")
    L.append("                     const void *x_dev, void *a_hi_dev, void *a_lo_dev,")
    L.append("                     double *us, int mode)")
    L.append("{")
    L.append("    const oql_prog_t *p = oql_pick(K);")
    L.append("    uint8_t *img = NULL, *bscr = NULL, *os = NULL;")
    L.append("    s600_kernel_t k;")
    L.append("    s600_stream *st = NULL;")
    L.append("    int row0, rc;")
    L.append("    double total = 0.0, ug;")
    L.append("    if (us) *us = 0.0;")
    L.append("    if (!ctx || !x_dev || !a_hi_dev || !a_lo_dev || !p || M <= 0 ||")
    L.append("        (M % 16) != 0 || !(fixed_scale > 0.0f)) return -1;")
    L.append("    /* hi: existing MR fixed kernel with scale' = 256*s */")
    L.append("    if (mode == 2) {")
    L.append("        size_t nb = (size_t)M * (size_t)K;")
    L.append("        uint8_t *htmp = (uint8_t *)s600_mem_alloc(nb, 0u, S600_MEM_CAT_ACTIVATION);")
    L.append("        s600_stream *hst;")
    L.append("        int H = K / 128, h;")
    L.append("        s600_copy_seg_t hsegs[32];")
    L.append("        if (!htmp) return -1;")
    L.append("        rc = s600_own_quant_f16_mr_hm(ctx, M, K, 256.0f * fixed_scale,")
    L.append("                                       x_dev, htmp, &ug);")
    L.append("        if (rc) { s600_mem_free(htmp); return rc; }")
    L.append("        total += ug;")
    L.append("        hst = s600_stream_create(ctx);")
    L.append("        if (!hst || H > 32) { if (hst) s600_stream_destroy(hst); s600_mem_free(htmp); return -1; }")
    L.append("        for (h = 0; h < H; ++h) {")
    L.append("            int oh = oql_permed(h, H);")
    L.append("            hsegs[h].dst = (uint8_t *)a_hi_dev + (size_t)oh * (size_t)M * 128u;")
    L.append("            hsegs[h].src = htmp + (size_t)h * (size_t)M * 128u;")
    L.append("            hsegs[h].bytes = (size_t)M * 128u;")
    L.append("        }")
    L.append("        s600_copy_segs_async(hst, hsegs, (size_t)H);")
    L.append("        rc = s600_stream_sync(hst);")
    L.append("        s600_stream_destroy(hst);")
    L.append("        s600_mem_free(htmp);")
    L.append("        if (rc) return rc;")
    L.append("    } else if (mode == 1) {")
    L.append("        rc = s600_own_quant_f16_mr_hm(ctx, M, K, 256.0f * fixed_scale,")
    L.append("                                       x_dev, a_hi_dev, &ug);")
    L.append("        if (rc != 0) return rc;")
    L.append("        total += ug;")
    L.append("    } else {")
    L.append("        rc = s600_own_quant_f16_mr(ctx, M, K, 256.0f * fixed_scale,")
    L.append("                                    x_dev, a_hi_dev, &ug);")
    L.append("        if (rc != 0) return rc;")
    L.append("        total += ug;")
    L.append("    }")
    L.append("    img = (uint8_t *)malloc(S600_VPU_IMAGE_LEN);")
    L.append("    bscr = (uint8_t *)s600_mem_alloc((size_t)p->bucket, 0u, S600_MEM_CAT_SCRATCH);")
    L.append("    os = (uint8_t *)s600_mem_alloc((size_t)p->bucket, 0u, S600_MEM_CAT_ACTIVATION);")
    L.append("    st = s600_stream_create(ctx);")
    L.append("    if (!img || !bscr || !os || !st) { rc = -1; goto out; }")
    L.append("    memset(bscr, 0, (size_t)p->bucket);")
    L.append("    {")
    L.append("        int pass; float inv = 1.0f / fixed_scale;")
    L.append("        for (pass = 0; pass < p->passes; ++pass)")
    L.append("            memcpy(bscr + (size_t)pass * 16384u + 63u * 4u, &inv, 4u);")
    L.append("    }")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, p->image, p->image_len);")
    L.append("    memset(&k, 0, sizeof(k));")
    L.append("    k.name = p->name; k.blob = p->blob; k.blob_len = p->blob_len;")
    L.append("    k.image = img; k.image_len = p->image_len;")
    L.append("    k.bufs = p->bufs; k.nbufs = p->nbufs;")
    L.append("    k.patches = p->patches; k.npatches = p->npatches;")
    L.append("    k.reloc = p->reloc; k.nreloc = p->nreloc;")
    L.append("    rc = 0;")
    L.append("    for (row0 = 0; row0 < M && rc == 0; row0 += 16) {")
    L.append("        const uint8_t *xg = (const uint8_t *)x_dev + (size_t)row0 * 2u * (size_t)K;")
    L.append("        s600_copy_seg_t segs[256];")
    L.append("        void *bufs[3]; int pass, c, n = 0;")
    L.append("        bufs[0] = (void *)xg; bufs[1] = bscr; bufs[2] = os;")
    L.append("        rc = s600_run_ext(ctx, &k, bufs, 3u, &ug);")
    L.append("        if (rc) break;")
    L.append("        total += ug;")
    L.append("        if (mode == 0) {")
    L.append("            for (pass = 0; pass < p->passes; ++pass)")
    L.append("                for (c = 0; c < p->calls; ++c, ++n) {")
    L.append("                    int row = pass * p->calls + c;")
    L.append("                    size_t slot = (size_t)pass * 16384u + (size_t)c * 2u * (size_t)K;")
    L.append("                    segs[n].dst = (uint8_t *)a_lo_dev + (size_t)(row0 + row) * (size_t)K;")
    L.append("                    segs[n].src = os + slot;")
    L.append("                    segs[n].bytes = (size_t)K;")
    L.append("                }")
    L.append("            if (n != 16) { rc = -1; break; }")
    L.append("        } else {")
    L.append("            int H = K / 128;")
    L.append("            for (pass = 0; pass < p->passes; ++pass)")
    L.append("                for (c = 0; c < p->calls; ++c) {")
    L.append("                    int row = pass * p->calls + c;")
    L.append("                    size_t slot = (size_t)pass * 16384u + (size_t)c * 2u * (size_t)K;")
    L.append("                    int h;")
    L.append("                    for (h = 0; h < H; ++h, ++n) {")
    L.append("                        int oh = (mode == 2) ? oql_permed(h, H) : h;")
    L.append("                        if (n >= 256) { rc = -1; break; }")
    L.append("                        segs[n].dst = (uint8_t *)a_lo_dev +")
    L.append("                            (size_t)oh * (size_t)M * 128u + (size_t)(row0 + row) * 128u;")
    L.append("                        segs[n].src = os + slot + (size_t)h * 128u;")
    L.append("                        segs[n].bytes = 128u;")
    L.append("                    }")
    L.append("                    if (rc) break;")
    L.append("                }")
    L.append("            if (rc || n != 16 * (K / 128)) { rc = rc ? rc : -1; break; }")
    L.append("        }")
    L.append("        s600_copy_segs_async(st, segs, (size_t)n);")
    L.append("        if (s600_stream_sync(st) != 0) { rc = -1; break; }")
    L.append("    }")
    L.append("    if (us) *us = total;")
    L.append("out:")
    L.append("    if (st) s600_stream_destroy(st);")
    L.append("    if (img) free(img);")
    L.append("    if (bscr) s600_mem_free(bscr);")
    L.append("    if (os) s600_mem_free(os);")
    L.append("    return rc;")
    L.append("}")
    L.append("")
    L.append("int s600_own_quant_f16_mr2(s600_ctx *ctx, int M, int K, float fixed_scale,")
    L.append("                            const void *x_dev, void *a_hi_dev,")
    L.append("                            void *a_lo_dev, double *us)")
    L.append("{")
    L.append("    return oql_run(ctx, M, K, fixed_scale, x_dev, a_hi_dev, a_lo_dev, us, 0);")
    L.append("}")
    L.append("int s600_own_quant_f16_mr2_hm(s600_ctx *ctx, int M, int K, float fixed_scale,")
    L.append("                               const void *x_dev, void *a_hi_dev,")
    L.append("                               void *a_lo_dev, double *us)")
    L.append("{")
    L.append("    return oql_run(ctx, M, K, fixed_scale, x_dev, a_hi_dev, a_lo_dev, us, 1);")
    L.append("}")
    L.append("int s600_own_quant_f16_mr2_hm_p(s600_ctx *ctx, int M, int K, float fixed_scale,")
    L.append("                                 const void *x_dev, void *a_hi_dev,")
    L.append("                                 void *a_lo_dev, double *us)")
    L.append("{")
    L.append("    return oql_run(ctx, M, K, fixed_scale, x_dev, a_hi_dev, a_lo_dev, us, 2);")
    L.append("}")
    L.append("int s600_own_quant_mr2_hm_supported(int K)")
    L.append("{")
    L.append("    return s600_own_quant_mr2_supported(K);")
    L.append("}")
    L.append("size_t s600_own_quant_mr2_hm_in_bytes(int M, int K)")
    L.append("{")
    L.append("    return s600_own_quant_mr2_in_bytes(M, K);")
    L.append("}")
    with open(path, 'w') as f:
        f.write("\n".join(L) + "\n")
    print("emitted %d MR2-lo kernels -> %s" % (len(progs), path))


if __name__ == '__main__':
    emit_c(os.path.join(ROOT, 'src', 'own', 'own_quant_mr2.c'))
