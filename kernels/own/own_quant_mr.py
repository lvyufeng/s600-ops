#!/usr/bin/env python3
"""own_quant_mr.py -- fixed-scale f16->dense int8 for 16 rows in ONE VPU task.

Per 16 KB pass the ACU runs 16 calls.  Row c (c < rpp) lives at L1 offset
c*2K; its dense output is written in-place to the first K bytes of that same
2K slot (write-behind-read inside the quantize block loop), so no call ever
touches another row's input or output.  This is the disjoint layout that the
per-row (1 row/task) kernel cannot provide across multiple calls in one task.

Configs (R = rpp*passes = 16 rows per task):
  K=128  rpp=16 passes=1 bucket=16384
  K=256  rpp=16 passes=1 bucket=16384
  K=512  rpp=16 passes=1 bucket=16384
  K=1024 rpp=8  passes=2 bucket=32768
  K=2048 rpp=4  passes=4 bucket=65536

Output memory of the task is `bucket` bytes of the scratch out buffer:
pass p, call c -> dense row p*rpp+c is at offset p*16384 + c*2K, first K bytes.
The wrapper compacts these 16 rows into the user's dense [M,K] buffer with one
copy job.  Input x: pass p reads rows p*rpp.. from x + row0*2K + p*16384, so
for K=128/256 (bucket > 16*2K) the last task needs tail padding; see
s600_own_quant_mr_in_bytes().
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
from own_quant import (shl, shr, shr16, add_small_const, build_const_pair)

# (K, calls_active_per_pass, rows_per_call, passes, bucket_bytes, R rows/task)
# R = calls * g * passes.  Each 16 KB pass consumes rows_per_pass*2K bytes:
#   K=256 g=2: 16 calls * 2 rows * 512 B = 16 KB per pass (R=64 over 4 passes)
#   K=512 g=1: 16 calls * 1 row  * 1 KB  = 16 KB per pass (R=64 over 4 passes)
#   K=1024 g=1: 8 calls * 1 row * 2 KB = 16 KB per pass (R=32 over 4 passes)
CFG = [
    (128, 16, 1, 1, 16384, 16),
    (256, 16, 1, 1, 16384, 16),
    (512, 16, 1, 1, 16384, 16),
    (1024, 8, 1, 2, 32768, 16),
    (2048, 4, 1, 4, 65536, 16),
    (1024, 8, 1, 4, 65536, 32),
    (512, 16, 1, 4, 65536, 64),
]


def build_body(K, C, g):
    # Per pass calls c=0..C-1 are active; each call handles g consecutive
    # rows.  Row slot = (c*g + j) * 2K; C*g*2K == 16384 for >1-pass configs
    # so passes align with input rows (v1/call index resets each pass).
    e = B()
    e.em(I(ISUB, 20, 6, 6), 4)                 # v20 = 0
    build_const_pair(e, 8, 0x3800, [10, 11, 12, 13, 14, 15, 16, 17, 18])
    e.gap(6)
    e.em((CVT16 | 8, 0x200 | 8), 6)           # 0.5f
    f32op(e, 'add', 9, 8, 8, gap=6)           # 1.0f
    e.em(A.mov3(10, 9, 0), 4)
    for _ in range(7):
        f32op(e, 'add', 10, 10, 10, gap=6)    # 128.0
    f32op(e, 'sub', 23, 10, 9, gap=8)         # 127.0
    f32op(e, 'sub', 24, 20, 23, gap=8)        # -127.0
    # call_base / c / 4*lane
    e.em(IC(IADD, 17, 20, U_M1, 0), 4)
    shl(e, 17, 10, gap=2)
    e.em(I(IAND, 30, 1, 17, 0), 4)            # v30 = call_base
    e.em(A.mov3(16, 1, 0), 2)
    shr(e, 16, 10, gap=2)                     # v16 = c
    e.em(I(ISUB, 31, 1, 30, 0), 6)            # v31 = 4*lane
    # mask = (c < rpp) ? -1 : 0
    e.em(IC(IADD, 8, 20, U_S1, 0), 4)
    for _ in range(C - 1):
        e.em(IC(IADD, 8, 8, U_S1, 0), 4)
    e.em(I(ISUB, 8, 8, 16, 0), 4)             # rpp - c
    e.em(IC(IASHR, 8, 8, U_S3F, 0), 4)
    e.em(IC(IXOR, 8, 8, U_M1, 0), 4)          # v8 mask
    e.em(A.mov3(18, 8, 0), 2)                 # v18 saved mask
    e.em(I(IAND, 10, 16, 8, 0), 4)            # v10 = row_eff = c & mask
    row_shift = (g * 2 * K).bit_length() - 1
    assert (1 << row_shift) == g * 2 * K
    shl(e, 10, row_shift, gap=2)              # call base = c*(g*2K)
    e.em(I(IADD, 19, 31, 10, 0), 6)           # v19 = active out base (unguarded)
    add_small_const(e, 16, 0xC000)
    e.em(I(IADD, 16, 16, 31, 0), 4)           # v16 = scratch base
    e.em(IC(IXOR, 14, 8, U_M1, 0), 4)         # ~mask
    # fixed scale inv from B word63 (B base = v5 - call_base)
    e.em(I(ISUB, 17, 5, 30, 0), 4)
    e.em(LD(0, 8, 17, 0), 8)
    e.em(SH(15, 8, 0x80, 1), 6)
    e.em(SH(27, 15, 0x80, 1), 8)
    for j in range(g):
        joff = j * 2 * K
        # v17 = joff (bytes); v29 = v19 + v17 (rowbase+4*lane) ; v28 = v29+v31
        if joff:
            e.em(A.mov3(17, 20, 0), 2)
            if joff & 0x80:
                e.em(IC(IADD, 17, 17, U_S80, 0), 4)
            if joff == 512:                # K=256, j=1
                shl(e, 17, 2, gap=2)       # 0x80 << 2 = 512
            elif joff != 0x80:
                assert False, joff
        e.em(A.mov3(29, 19, 0), 2)
        if joff:
            e.em(I(IADD, 29, 29, 17, 0), 6)
        e.em(I(IADD, 28, 29, 31, 0), 6)
        # v26 = guarded out: (v19+joff)&mask | scratch&~mask
        e.em(A.mov3(26, 19, 0), 2)
        if joff:
            e.em(I(IADD, 26, 26, 17, 0), 6)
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
                f32op(e, 'mul', r, r, 27, gap=6)
            for r in (10, 11, 12, 13):
                f32op(e, 'max', r, r, 24, gap=6)
            for r in (10, 11, 12, 13):
                f32op(e, 'min', r, r, 23, gap=6)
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


def build_kernel(K, C, g, bucket, R):
    body = build_body(K, C, g)
    sk = A.Skeleton('bin')
    tpl = sk.words(sk.assemble(body))
    k = M.build_packed_kernel_ext(bucket // 4, tpl)
    k.update(K=K, rpp=C, g=g, bucket=bucket, R=R, body_len=len(body),
             tpl_len=len(tpl))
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
    for (K, C, g, passes, bucket, R) in CFG:
        k = build_kernel(K, C, g, bucket, R)
        k['tag'] = 'K%dR%d' % (K, R)
        k['passes'] = passes
        progs.append(k)
    L = []
    L.append("/* Generated by kernels/own/own_quant_mr.py -- do not edit by hand. */")
    L.append('#include "s600own_quant_mr.h"')
    L.append('#include "s600ops.h"')
    L.append('#include "s600vpu.h"')
    L.append('#include <string.h>')
    L.append('#include <stdlib.h>')
    L.append("")
    for k in progs:
        t = k['tag']
        carr(L, "uint8_t", "oqm_img_" + t, list(k['image']), lambda x: "0x%02x" % x)
        carr(L, "uint8_t", "oqm_blob_" + t, list(k['blob']), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t oqm_bufs_%s[%d] = {" % (t, len(k['bufs'])))
        for (idx, size, usage) in k['bufs']:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        if k['patches']:
            L.append("static const s600_patch_t oqm_patches_%s[%d] = {" % (t, len(k['patches'])))
            for (kind, off, buf, delta) in k['patches']:
                L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
            L.append("};")
        else:
            L.append("#define oqm_patches_%s NULL" % t)
        if k['reloc']:
            L.append("static const s600_reloc_t oqm_reloc_%s[%d] = {" % (t, len(k['reloc'])))
            for (off, kind) in k['reloc']:
                L.append("    { %du, %du }," % (off, kind))
            L.append("};")
        else:
            L.append("#define oqm_reloc_%s NULL" % t)
        L.append("")
    L.append("typedef struct {")
    L.append("    const char *name; int K, rpp, g, passes, bucket, R;")
    L.append("    const uint8_t *image, *blob; size_t image_len, blob_len;")
    L.append("    const s600_buf_desc_t *bufs; size_t nbufs;")
    L.append("    const s600_patch_t *patches; size_t npatches;")
    L.append("    const s600_reloc_t *reloc; size_t nreloc;")
    L.append("} oqm_prog_t;")
    L.append("static const oqm_prog_t oqm_progs[] = {")
    for k in progs:
        t = k['tag']
        L.append('    { "own.quant.mr.%s", %d, %d, %d, %d, %d, %d,' %
                 (t, k['K'], k['rpp'], k['g'], k['passes'], k['bucket'], k['R']))
        L.append('      oqm_img_%s, oqm_blob_%s, sizeof(oqm_img_%s), sizeof(oqm_blob_%s),' %
                 (t, t, t, t))
        L.append('      oqm_bufs_%s, %d, %s, %d, %s, %d },' % (
            t, len(k['bufs']),
            ("oqm_patches_" + t) if k['patches'] else "NULL", len(k['patches']),
            ("oqm_reloc_" + t) if k['reloc'] else "NULL", len(k['reloc'])))
    L.append("};")
    L.append("static const oqm_prog_t *oqm_pick(int K, int R)")
    L.append("{")
    L.append("    const oqm_prog_t *best = NULL; size_t i;")
    L.append("    for (i = 0; i < sizeof(oqm_progs)/sizeof(oqm_progs[0]); ++i) {")
    L.append("        const oqm_prog_t *p = &oqm_progs[i];")
    L.append("        if (p->K != K) continue;")
    L.append("        if (R > 0) { if (p->R == R) return p; continue; }")
    L.append("        if (!best || p->R < best->R) best = p;")
    L.append("    }")
    L.append("    return best;")
    L.append("}")
    L.append("static const oqm_prog_t *oqm_pick_for_m(int K, int M)")
    L.append("{")
    L.append("    /* largest R that divides M and the smallest R for the tail */")
    L.append("    const oqm_prog_t *best = NULL, *small = NULL; size_t i;")
    L.append("    for (i = 0; i < sizeof(oqm_progs)/sizeof(oqm_progs[0]); ++i) {")
    L.append("        const oqm_prog_t *p = &oqm_progs[i];")
    L.append("        if (p->K != K) continue;")
    L.append("        if (!small || p->R < small->R) small = p;")
    L.append("        if (M % p->R == 0 && (!best || p->R > best->R)) best = p;")
    L.append("    }")
    L.append("    return best ? best : small;")
    L.append("}")
    L.append("int s600_own_quant_mr_supported(int K) { return oqm_pick(K, 0) != NULL; }")
    L.append("int s600_own_quant_mr_supported_r(int K, int R) { return oqm_pick(K, R) != NULL; }")
    L.append("size_t s600_own_quant_mr_in_bytes(int M, int K)")
    L.append("{")
    L.append("    const oqm_prog_t *p = oqm_pick_for_m(K, M);")
    L.append("    size_t need;")
    L.append("    if (!p || M <= 0) return 0;")
    L.append("    if ((M % p->R) != 0) return 0;")
    L.append("    need = (size_t)(M - p->R) * 2u * (size_t)K + (size_t)p->bucket;")
    L.append("    return need > (size_t)M * 2u * (size_t)K ? need : (size_t)M * 2u * (size_t)K;")
    L.append("}")
    L.append("static int oqm_run(s600_ctx *ctx, int M, int K, float fixed_scale,")
    L.append("                   const void *x_dev, void *a_i8_dev, double *us, int hm)")
    L.append("{")
    L.append("    const oqm_prog_t *p = NULL;")
    L.append("    uint8_t *img = NULL, *bscr = NULL, *os = NULL;")
    L.append("    s600_kernel_t k;")
    L.append("    s600_stream *st = NULL;")
    L.append("    int row0, rc = 0;")
    L.append("    double total = 0.0, ug;")
    L.append("    if (us) *us = 0.0;")
    L.append("    if (!ctx || !x_dev || !a_i8_dev || M <= 0) return -1;")
    L.append("    if (!(fixed_scale > 0.0f)) return -1;")
    L.append("    /* per-group R: use R=16 groups unless the wrapper was given M")
    L.append("     * divisible by a bigger R.  For M=256 K=256/512 this picks")
    L.append("     * R=128 (2 tasks) if available, else R=16. */")
    L.append("    p = oqm_pick_for_m(K, M);")
    L.append("    if (!p || (M % p->R) != 0) return -1;")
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
    L.append("    for (row0 = 0; row0 < M && rc == 0; row0 += p->R) {")
    L.append("        const uint8_t *xg = (const uint8_t *)x_dev + (size_t)row0 * 2u * (size_t)K;")
    L.append("        s600_copy_seg_t segs[256];")
    L.append("        void *bufs[3]; int pass, c, j, n = 0;")
    L.append("        bufs[0] = (void *)xg; bufs[1] = bscr; bufs[2] = os;")
    L.append("        rc = s600_run_ext(ctx, &k, bufs, 3u, &ug);")
    L.append("        if (rc) break;")
    L.append("        total += ug;")
    L.append("        if (!hm) {")
    L.append("            for (pass = 0; pass < p->passes; ++pass)")
    L.append("                for (c = 0; c < p->rpp; ++c)")
    L.append("                    for (j = 0; j < p->g; ++j, ++n) {")
    L.append("                        int row = pass * p->rpp * p->g + c * p->g + j;")
    L.append("                        size_t slot = (size_t)pass * 16384u + (size_t)(c * p->g + j) * 2u * (size_t)K;")
    L.append("                        segs[n].dst = (uint8_t *)a_i8_dev + (size_t)(row0 + row) * (size_t)K;")
    L.append("                        segs[n].src = os + slot;")
    L.append("                        segs[n].bytes = (size_t)K;")
    L.append("                    }")
    L.append("            if (n != p->R) { rc = -1; break; }")
    L.append("        } else {")
    L.append("            int H = K / 128;")
    L.append("            for (pass = 0; pass < p->passes; ++pass)")
    L.append("                for (c = 0; c < p->rpp; ++c)")
    L.append("                    for (j = 0; j < p->g; ++j) {")
    L.append("                        int row = pass * p->rpp * p->g + c * p->g + j;")
    L.append("                        size_t slot = (size_t)pass * 16384u + (size_t)(c * p->g + j) * 2u * (size_t)K;")
    L.append("                        int h;")
    L.append("                        for (h = 0; h < H; ++h, ++n) {")
    L.append("                            if (n >= 256) { rc = -1; break; }")
    L.append("                            segs[n].dst = (uint8_t *)a_i8_dev +")
    L.append("                                (size_t)h * (size_t)M * 128u + (size_t)(row0 + row) * 128u;")
    L.append("                            segs[n].src = os + slot + (size_t)h * 128u;")
    L.append("                            segs[n].bytes = 128u;")
    L.append("                        }")
    L.append("                        if (rc) break;")
    L.append("                    }")
    L.append("            if (rc || n != p->R * (K / 128)) { rc = rc ? rc : -1; break; }")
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
    L.append("int s600_own_quant_f16_mr(s600_ctx *ctx, int M, int K, float fixed_scale,")
    L.append("                         const void *x_dev, void *a_i8_dev, double *us)")
    L.append("{")
    L.append("    return oqm_run(ctx, M, K, fixed_scale, x_dev, a_i8_dev, us, 0);")
    L.append("}")
    L.append("")
    L.append("int s600_own_quant_f16_mr_hm(s600_ctx *ctx, int M, int K, float fixed_scale,")
    L.append("                            const void *x_dev, void *a_i8_dev, double *us)")
    L.append("{")
    L.append("    /* head-major output: [K/128][M][128] */")
    L.append("    return oqm_run(ctx, M, K, fixed_scale, x_dev, a_i8_dev, us, 1);")
    L.append("}")
    L.append("int s600_own_quant_mr_hm_supported(int K)")
    L.append("{")
    L.append("    return (K > 0 && (K % 128) == 0 && oqm_pick(K, 0) != NULL) ? 1 : 0;")
    L.append("}")
    L.append("size_t s600_own_quant_mr_hm_in_bytes(int M, int K)")
    L.append("{")
    L.append("    if ((K % 128) != 0) return 0;")
    L.append("    return s600_own_quant_mr_in_bytes(M, K);")
    L.append("}")
    with open(path, 'w') as f:
        f.write("\n".join(L) + "\n")
    print("emitted %d MR kernels -> %s" % (len(progs), path))


if __name__ == '__main__':
    emit_c(os.path.join(ROOT, 'src', 'own', 'own_quant_mr.c'))
