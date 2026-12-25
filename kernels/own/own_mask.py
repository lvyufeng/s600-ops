#!/usr/bin/env python3
"""Emit src/own/own_mask.c -- device causal-mask helpers for S600.

Two pieces:
  1. `s600_own_mask_tri_make`: a tiny own VPU kernel (bin256, 1 KiB) that
     writes the constant T=16 x 16 f32 upper-triangular causal block:
         tri[r][c] = 0.0f      if c <= r
                   = -inf      if c >  r
     It is generated once at init on device (no host table upload).
  2. `s600_own_causal_mask_f32(mask, T, kv_len, past)`: builds the standard
     prefill additive mask `[T, kv_len]` f32 for the current chunk:
         mask[r][c] = 0.0f   if c <= past + r
                    = -inf   otherwise
     using the runtime device copy engine: one zero-fill copy of the whole
     buffer + T short copies of the triangle rows into the last T columns.
     The host only passes addresses/offsets; no mask data is computed or
     copied by the calling thread.

The mask value is -inf (0xFF800000) to match the existing Python
`torch.full(-inf)` + `torch.where` semantics; the VPU softmax replaces -inf
with -1e30 internally and keeps all-masked-row NaN behaviour.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
import rmsnorm_gen as R  # noqa: E402
from rmsnorm_gen import (B, I, IC, ST, ISUB, IADD, ISHR, ISHL, IXOR, IAND,
                         IASHR, U_S7, U_S2, U_S3F, U_M1)  # noqa: E402

U_S1 = 7  # U[7] == 1 (value), used for add/sub by 1


def gen_tri_body():
    """16x16 f32 upper-triangle block, 1 KiB (4 vectors of 64 f32).

    The bin256 shape executes one ACU call, so v1[l] == 4*l and
    J = v1 >> 2 is the flat lane index 0..63.  Four vectors cover rows
    0..3, 4..7, 8..11, 12..15 respectively (row = J>>4, col = J&15).
    """
    e = B()
    # v20 = 0, v13 = -inf bits (0xFF800000 = (-1) << 23)
    e.em(I(ISUB, 20, 2, 2), 4)
    e.em(IC(IADD, 13, 20, U_M1), 4)          # -1
    e.em(IC(ISHL, 13, 13, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S7), 4)
    e.em(IC(ISHL, 13, 13, U_S2), 4)          # -1 << 23 = 0xFF800000
    # J = v1 >> 2
    e.em(IC(ISHR, 10, 1, U_S2), 4)
    # row_hi = J >> 4 (two shifts by 2)
    e.em(IC(ISHR, 11, 10, U_S2), 4)
    e.em(IC(ISHR, 11, 11, U_S2), 4)
    # col = J - ((J>>4)<<4)
    e.em(IC(ISHL, 15, 11, U_S2), 4)
    e.em(IC(ISHL, 15, 15, U_S2), 4)
    e.em(I(ISUB, 12, 10, 15), 4)
    # base rows 4, 8, 12 in v21..v23 (v20 is 0)
    e.em(IC(IADD, 21, 20, U_S1), 4)          # 1 (U[7] == 1)
    e.em(IC(ISHL, 21, 21, U_S2), 4)          # 4
    e.em(I(IADD, 22, 21, 21), 4)             # 8
    e.em(I(IADD, 23, 22, 21), 4)             # 12
    for j, base in enumerate((20, 21, 22, 23)):
        e.em(I(IADD, 14, 11, base), 4)       # row = row_hi + base
        e.em(I(ISUB, 15, 12, 14), 4)         # d = col - row
        e.em(IC(ISUB, 16, 15, U_S1), 4)      # d - 1 (U_S1 == 1)
        e.em(IC(IASHR, 17, 16, U_S3F), 4)    # -1 if d-1 < 0 (d <= 0)
        e.em(IC(IXOR, 18, 17, U_M1), 4)      # ~le0: -1 if d > 0
        e.em(I(IAND, 19, 18, 13), 6)         # bits: 0 or 0xFF800000
        e.em(ST(0, 1, 19, 0x40 * j), 4)
    return e.b


def build_tri():
    sk = A.Skeleton("bin")
    tpl = sk.words(sk.assemble(gen_tri_body()))
    k = R.build_kernel_big("bin256", tpl)
    k["cap"] = 256
    k["name"] = "own.mask.tri16x16.f32"
    return k


WRAPPER = r'''
/* ------------------------------------------------------------------ */
/* High-level causal-mask builder (runtime device copy engine).        */
/* ------------------------------------------------------------------ */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OWN_MASK_T 16
#define OWN_MASK_MAX_BYTES (16u * 2048u * 4u)
#define OWN_MASK_NEGINF_BYTES 8192u

typedef struct {
    int ready;
    s600_ctx *ctx;
    s600_stream *st;
    s600_kernel_t k;
    uint8_t *img;
    void *tri_dev;   /* 16x16 f32 triangle, 1 KiB */
    void *dummy_dev; /* 1 KiB dummy input buffer for the tri kernel */
    void *zero_dev;  /* OWN_MASK_MAX_BYTES zero bytes, init-time fill */
    void *neginf_dev;/* OWN_MASK_NEGINF_BYTES of -inf, init-time fill */
} own_mask_state;

static pthread_mutex_t g_mask_mu = PTHREAD_MUTEX_INITIALIZER;
static own_mask_state g_mask;

static int own_mask_init_locked(void)
{
    void *bufs[3];
    double us = 0.0;
    int rc;
    if (g_mask.ready) return 0;
    g_mask.img = (uint8_t *)calloc(1, S600_VPU_IMAGE_LEN);
    if (!g_mask.img) return -1;
    if (s600_own_mask_tri_make(&g_mask.k, g_mask.img) != 0) return -1;
    g_mask.ctx = s600_open();
    if (!g_mask.ctx) return -1;
    g_mask.st = s600_stream_create(g_mask.ctx);
    if (!g_mask.st) return -1;
    g_mask.tri_dev = s600_mem_alloc(1024u, S600_MEM_FLAG_NON_CACHEABLE,
                                    S600_MEM_CAT_USER);
    g_mask.dummy_dev = s600_mem_alloc(1024u, S600_MEM_FLAG_NON_CACHEABLE,
                                      S600_MEM_CAT_USER);
    g_mask.zero_dev = s600_mem_alloc(OWN_MASK_MAX_BYTES,
                                     S600_MEM_FLAG_NON_CACHEABLE,
                                     S600_MEM_CAT_USER);
    g_mask.neginf_dev = s600_mem_alloc(OWN_MASK_NEGINF_BYTES,
                                       S600_MEM_FLAG_NON_CACHEABLE,
                                       S600_MEM_CAT_USER);
    if (!g_mask.tri_dev || !g_mask.dummy_dev || !g_mask.zero_dev ||
        !g_mask.neginf_dev)
        return -1;
    memset(g_mask.zero_dev, 0, OWN_MASK_MAX_BYTES);
    {
        uint32_t *ni = (uint32_t *)g_mask.neginf_dev;
        size_t nw = OWN_MASK_NEGINF_BYTES / sizeof(uint32_t);
        for (size_t i = 0; i < nw; ++i) ni[i] = 0xFF800000u;
    }
    memset(g_mask.dummy_dev, 0, 1024u);
    /* Generate the constant triangle on device once. */
    bufs[0] = g_mask.dummy_dev;
    bufs[1] = g_mask.dummy_dev;
    bufs[2] = g_mask.tri_dev;
    rc = s600_run_ext(g_mask.ctx, &g_mask.k, bufs, 3, &us);
    if (rc != 0) return -1;
    (void)s600_ctx_sync(g_mask.ctx);
    g_mask.ready = 1;
    return 0;
}

size_t s600_own_causal_mask_bufsize(int T, int kv_len)
{
    if (T < 1 || T > OWN_MASK_T || kv_len < T) return 0;
    return (size_t)T * (size_t)kv_len * sizeof(float);
}

int s600_own_causal_mask_available(void)
{
    return 1;
}

int s600_own_causal_mask_f32(void *mask_dev, int T, int kv_len, int past)
{
    const size_t zero_cap = (size_t)OWN_MASK_MAX_BYTES;
    const size_t row_bytes = (size_t)T * sizeof(float);
    size_t total, off;
    int r, rc = 0;
    if (!mask_dev || T < 1 || T > OWN_MASK_T || kv_len < T ||
        past < 0 || past > kv_len - T)
        return -1;
    pthread_mutex_lock(&g_mask_mu);
    if (own_mask_init_locked() != 0) {
        pthread_mutex_unlock(&g_mask_mu);
        return -1;
    }
    total = (size_t)T * (size_t)kv_len * sizeof(float);
    for (off = 0; off < total; off += zero_cap) {
        size_t chunk = total - off;
        if (chunk > zero_cap) chunk = zero_cap;
        if (s600_copy_async(g_mask.st, (char *)mask_dev + off,
                            g_mask.zero_dev, chunk) != 0) {
            rc = -1;
            break;
        }
    }
    if (rc == 0) {
        for (r = 0; r < T; ++r) {
            char *dst = (char *)mask_dev +
                        ((size_t)r * (size_t)kv_len + (size_t)past) *
                            sizeof(float);
            const char *src = (const char *)g_mask.tri_dev +
                              (size_t)r * OWN_MASK_T * sizeof(float);
            if (s600_copy_async(g_mask.st, dst, src, row_bytes) != 0) {
                rc = -1;
                break;
            }
        }
    }
    /* Columns beyond past+T (if caller builds a max_seq-wide mask) are
     * future for every row in this chunk: fill them with -inf. */
    if (rc == 0 && past + T < kv_len) {
        size_t tail = (size_t)(kv_len - (past + T)) * sizeof(float);
        for (r = 0; r < T && rc == 0; ++r) {
            size_t toff = 0;
            char *dst = (char *)mask_dev +
                        ((size_t)r * (size_t)kv_len + (size_t)(past + T)) *
                            sizeof(float);
            while (toff < tail) {
                size_t chunk = tail - toff;
                if (chunk > OWN_MASK_NEGINF_BYTES)
                    chunk = OWN_MASK_NEGINF_BYTES;
                if (s600_copy_async(g_mask.st, dst + toff,
                                    g_mask.neginf_dev, chunk) != 0) {
                    rc = -1;
                    break;
                }
                toff += chunk;
            }
        }
    }
    if (s600_stream_sync(g_mask.st) != 0) rc = -1;
    pthread_mutex_unlock(&g_mask_mu);
    return rc;
}
'''


def carr(L, ctype, name, items, fmt):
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


def emit_c(path):
    k = build_tri()
    L = []
    L.append("/* Generated by kernels/own/own_mask.py -- do not edit by hand.")
    L.append(" * Device causal-mask helpers (own VPU triangle kernel + runtime")
    L.append(" * device copy engine). */")
    L.append('#include "s600own_mask.h"')
    L.append('#include "s600ops.h"')
    L.append('#include "s600vpu.h"')
    L.append('#include <string.h>')
    L.append("")
    carr(L, "uint8_t", "own_mask_tri_img", list(k["image"]), lambda x: "0x%02x" % x)
    carr(L, "uint8_t", "own_mask_tri_blob", list(k["blob"]), lambda x: "0x%02x" % x)
    L.append("static const s600_buf_desc_t own_mask_tri_bufs[%d] = {" % len(k["bufs"]))
    for (idx, size, usage) in k["bufs"]:
        L.append("    { %du, %du, %d }," % (idx, size, usage))
    L.append("};")
    if k["patches"]:
        L.append("static const s600_patch_t own_mask_tri_patches[%d] = {" % len(k["patches"]))
        for (kind, off, buf, delta) in k["patches"]:
            L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
        L.append("};")
    else:
        L.append("#define own_mask_tri_patches NULL")
    if k["reloc"]:
        L.append("static const s600_reloc_t own_mask_tri_reloc[%d] = {" % len(k["reloc"]))
        for (off, kind) in k["reloc"]:
            L.append("    { %du, %du }," % (off, kind))
        L.append("};")
    else:
        L.append("#define own_mask_tri_reloc NULL")
    L.append("")
    L.append("size_t s600_own_mask_tri_bufsize(void) { return %du; }" % k["bufs"][0][1])
    L.append("")
    L.append("int s600_own_mask_tri_make(s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    if (!out || !img) return -1;")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, own_mask_tri_img, %du);" % len(k["image"]))
    L.append("    memset(out, 0, sizeof(*out));")
    L.append('    out->name = "%s";' % k["name"])
    L.append("    out->blob = own_mask_tri_blob;")
    L.append("    out->blob_len = %du;" % len(k["blob"]))
    L.append("    out->image = img;")
    L.append("    out->image_len = %du;" % len(k["image"]))
    L.append("    out->bufs = own_mask_tri_bufs;")
    L.append("    out->nbufs = %du;" % len(k["bufs"]))
    L.append("    out->patches = own_mask_tri_patches;")
    L.append("    out->npatches = %du;" % len(k["patches"]))
    L.append("    out->reloc = own_mask_tri_reloc;")
    L.append("    out->nreloc = %du;" % len(k["reloc"]))
    L.append("    return 0;")
    L.append("}")
    L.append(WRAPPER)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L))
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-c", default=os.path.join(HERE, "..", "..", "src", "own", "own_mask.c"))
    a = ap.parse_args()
    k = emit_c(a.emit_c)
    print("emitted mask tri %s (img=%d blob=%d) -> %s" %
          (k["name"], len(k["image"]), len(k["blob"]), a.emit_c))


if __name__ == "__main__":
    main()
