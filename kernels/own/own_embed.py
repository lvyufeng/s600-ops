#!/usr/bin/env python3
"""own_embed.py -- emit src/own/own_embed.c: device embedding row copy kernel.

The VPU has no indirect load, so the row address is formed on the host from the
token id (weight + id*row_bytes) and the VPU task does the device->device copy:
  buf0 = weight + id*2048  (2048 B row, f16, hidden=1024)
  buf1 = same pointer (unused by the body, but the shape needs 2 inputs)
  buf2 = out row (2048 B, f16)
One task = one 2048 B row (shape bin512, 2 ACU calls, ~0.17 ms sync).
The body is an identity copy of the A stream (the out DMA reads the A L1
region, so the body only has to leave it intact; we still do an explicit
LD/ST so the template body is well-formed).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
import rmsnorm_gen as R  # noqa: E402
from rmsnorm_gen import B, LD, ST  # noqa: E402


def gen_body_embed():
    e = B()
    for s in range(4):
        off = 0x40 * s
        e.em(LD(0, 8, 1, off), 4)      # A chunk (4 x 64-word slots per call)
        e.em(ST(0, 1, 8, off), 6)      # write back in place (identity)
    return e.b


def build_embed_kernel(shape="bin512"):
    sk = A.Skeleton('bin')
    tpl = sk.words(sk.assemble(gen_body_embed()))
    k = R.build_kernel_big(shape, tpl)
    k['d'] = 1024
    k['name'] = 'own.embed.row2048'
    return k


HELPER_C = r"""
/* ------------------------------------------------------------------------ *
 * High-level device embedding lookup (batch state, VPU row-copy tasks).
 * ------------------------------------------------------------------------ */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef __has_include
# if __has_include(<hb_bpu_mem.h>)
#  include <hb_bpu_mem.h>
#  define S600_OWN_EMBED_HAVE_BPU_MEM 1
# endif
#endif

/* Optional runtime device-copy engine (present in newer runtime builds):
 * weak declarations so this file also links against an older libs600ops. */
extern int s600_gather_rows_async(s600_stream *st, void *dst, const void *table,
                                  const uint64_t *row_indices, size_t nrows,
                                  size_t row_bytes) __attribute__((weak));
extern int s600_copy_async(s600_stream *st, void *dst, const void *src,
                           size_t nbytes) __attribute__((weak));

struct s600_embed {
    s600_ctx *ctx;
    s600_kernel_t k;
    uint8_t *img;
    s600_stream *st;
    int32_t *ids;
    int ids_cap;
};

static double own_embed_now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void own_embed_flush_ids(const void *ids, size_t nbytes)
{
#ifdef S600_OWN_EMBED_HAVE_BPU_MEM
    bpu_addr_t a = (bpu_addr_t)(uintptr_t)ids;
    if (hb_bpu_mem_is_cacheable(a))
        hb_bpu_mem_cache_flush(a, (uint64_t)nbytes, BPU_MEM_INVALIDATE);
#else
    (void)ids; (void)nbytes;
#endif
}

int s600_own_embed_create(s600_ctx *ctx, s600_embed **out)
{
    s600_embed *e;
    if (!ctx || !out) return -1;
    e = (s600_embed *)calloc(1, sizeof(*e));
    if (!e) return -1;
    e->img = (uint8_t *)calloc(1, S600_VPU_IMAGE_LEN);
    if (!e->img) { free(e); return -1; }
    if (s600_own_embed_make(&e->k, e->img) != 0) {
        free(e->img); free(e); return -1;
    }
    e->st = s600_stream_create(ctx);
    if (!e->st) { free(e->img); free(e); return -1; }
    e->ctx = ctx;
    e->ids_cap = 64;
    e->ids = (int32_t *)malloc((size_t)e->ids_cap * sizeof(int32_t));
    if (!e->ids) { s600_stream_destroy(e->st); free(e->img); free(e); return -1; }
    *out = e;
    return 0;
}

void s600_own_embed_destroy(s600_embed *e)
{
    if (!e) return;
    if (e->st) s600_stream_destroy(e->st);
    free(e->ids);
    free(e->img);
    free(e);
}

int s600_own_embed_row(s600_embed *e, const void *row_src, void *row_dst,
                       double *us)
{
    void *bufs[3];
    int rc;
    if (!e || !row_src || !row_dst) return -1;
    bufs[0] = (void *)row_src;
    bufs[1] = (void *)row_src;
    bufs[2] = row_dst;
    rc = s600_run_ext(e->ctx, &e->k, bufs, 3, us);
    if (rc == 0) {
        /* caller may read the destination on the host: invalidate its cache */
#ifdef S600_OWN_EMBED_HAVE_BPU_MEM
        if (hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)row_dst))
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)row_dst, 2048,
                                   BPU_MEM_INVALIDATE);
#endif
    }
    return rc;
}

int s600_own_embedding_lookup(s600_embed *e, const void *weight,
                              const void *ids, int ids_from_device,
                              int ids_i64, int n, void *out,
                              int hidden, int vocab, double *us)
{
    size_t row_bytes;
    int i;
    double t0;
    if (!e || !weight || !ids || !out || n <= 0) return -1;
    if (hidden != 1024) return -1;           /* kernel copies a 2048 B row */
    row_bytes = (size_t)hidden * 2u;
    if (n > e->ids_cap) {
        int32_t *p = (int32_t *)realloc(e->ids, (size_t)n * sizeof(int32_t));
        if (!p) return -1;
        e->ids = p;
        e->ids_cap = n;
    }
    if (ids_from_device)
        own_embed_flush_ids(ids, (size_t)n * (ids_i64 ? 8u : 4u));
    for (i = 0; i < n; ++i) {
        int64_t id;
        if (ids_from_device)
            id = ids_i64 ? ((const int64_t *)ids)[i] : (int64_t)((const int32_t *)ids)[i];
        else
            id = (int64_t)((const int32_t *)ids)[i];
        if (id < 0 || id >= (int64_t)vocab) {
            fprintf(stderr, "s600_own_embedding_lookup: token id %lld out of range [0,%d)\n",
                    (long long)id, vocab);
            return -1;
        }
        e->ids[i] = (int32_t)id;
    }
    t0 = own_embed_now_us();
    /* Optional: runtime device-copy engine (one async gather = n DMA copies,
     * no VPU task at all).  Used automatically when available. */
    if (s600_gather_rows_async) {
        uint64_t *idx = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
        int rc;
        if (!idx) return -1;
        for (i = 0; i < n; ++i) idx[i] = (uint64_t)e->ids[i];
        rc = s600_gather_rows_async(e->st, out, weight, idx, (size_t)n, row_bytes);
        free(idx);
        if (rc == 0) {
            s600_stream_sync(e->st);
#ifdef S600_OWN_EMBED_HAVE_BPU_MEM
            {
                /* device copy engine wrote out in device memory; host reads
                 * are the caller's responsibility (invalidate below) */
                bpu_addr_t a = (bpu_addr_t)(uintptr_t)out;
                if (hb_bpu_mem_is_cacheable(a))
                    hb_bpu_mem_cache_flush(a, (uint64_t)n * row_bytes, BPU_MEM_INVALIDATE);
            }
#endif
            if (us) *us = own_embed_now_us() - t0;
            return 0;
        }
        /* fall through to the VPU row-copy path */
    }
    if (n == 1) {
        void *bufs[3];
        double tus = 0.0;
        int rc;
        bufs[0] = (void *)((const uint8_t *)weight + (size_t)e->ids[0] * row_bytes);
        bufs[1] = bufs[0];
        bufs[2] = out;
        rc = s600_run_ext(e->ctx, &e->k, bufs, 3, &tus);
        if (rc == 0) {
#ifdef S600_OWN_EMBED_HAVE_BPU_MEM
            if (hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)out))
                hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)out, row_bytes,
                                       BPU_MEM_INVALIDATE);
#endif
            if (us) *us = own_embed_now_us() - t0;
        }
        return rc;
    }
    for (i = 0; i < n; ++i) {
        void *bufs[3];
        int rc;
        bufs[0] = (void *)((const uint8_t *)weight + (size_t)e->ids[i] * row_bytes);
        bufs[1] = bufs[0];
        bufs[2] = (uint8_t *)out + (size_t)i * row_bytes;
        rc = s600_run_ext_async(e->st, &e->k, bufs, 3, 0x3u, 0x4u);
        if (rc != 0) {
            s600_stream_sync(e->st);
            return rc;
        }
    }
    if (s600_stream_sync(e->st) != 0) return -1;
#ifdef S600_OWN_EMBED_HAVE_BPU_MEM
    {
        bpu_addr_t a = (bpu_addr_t)(uintptr_t)out;
        if (hb_bpu_mem_is_cacheable(a))
            hb_bpu_mem_cache_flush(a, (uint64_t)n * row_bytes, BPU_MEM_INVALIDATE);
    }
#endif
    if (us) *us = own_embed_now_us() - t0;
    return 0;
}

int s600_own_embedding_lookup_host(s600_embed *e, const void *weight,
                                   const int32_t *ids, int n, void *out,
                                   int hidden, int vocab, double *us)
{
    return s600_own_embedding_lookup(e, weight, ids, 0, 0, n, out, hidden,
                                     vocab, us);
}
"""


def emit_c(path):
    k = build_embed_kernel("bin512")
    tag = "row2048"
    L = []
    L.append("/* Generated by kernels/own/own_embed.py -- do not edit by hand.")
    L.append(" * Device embedding row copy (2048 B f16 row, hidden=1024). */")
    L.append('#include "s600own_embed.h"')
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

    carr("uint8_t", "own_embed_img_%s" % tag, list(k["image"]), lambda x: "0x%02x" % x)
    carr("uint8_t", "own_embed_blob_%s" % tag, list(k["blob"]), lambda x: "0x%02x" % x)
    L.append("static const s600_buf_desc_t own_embed_bufs_%s[%d] = {" % (tag, len(k["bufs"])))
    for (idx, size, usage) in k["bufs"]:
        L.append("    { %du, %du, %d }," % (idx, size, usage))
    L.append("};")
    L.append("static const s600_patch_t own_embed_patches_%s[%d] = {" % (tag, len(k["patches"])))
    for (kind, off, buf, delta) in k["patches"]:
        L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
    L.append("};")
    if k["reloc"]:
        L.append("static const s600_reloc_t own_embed_reloc_%s[%d] = {" % (tag, len(k["reloc"])))
        for (off, kind) in k["reloc"]:
            L.append("    { %du, %du }," % (off, kind))
        L.append("};")
    else:
        L.append("#define own_embed_reloc_%s NULL" % tag)
    L.append("")
    L.append("size_t s600_own_embed_bufsize(void)")
    L.append("{")
    L.append("    return %du;" % k["bufs"][0][1])
    L.append("}")
    L.append("")
    L.append("int s600_own_embed_make(s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    if (!out || !img) return -1;")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, own_embed_img_%s, %du);" % (tag, len(k["image"])))
    L.append("    memset(out, 0, sizeof(*out));")
    L.append('    out->name = "%s";' % k["name"])
    L.append("    out->blob = own_embed_blob_%s;" % tag)
    L.append("    out->blob_len = %du;" % len(k["blob"]))
    L.append("    out->image = img;")
    L.append("    out->image_len = %du;" % len(k["image"]))
    L.append("    out->bufs = own_embed_bufs_%s;" % tag)
    L.append("    out->nbufs = %du;" % len(k["bufs"]))
    L.append("    out->patches = own_embed_patches_%s;" % tag)
    L.append("    out->npatches = %du;" % len(k["patches"]))
    L.append("    out->reloc = own_embed_reloc_%s;" % tag)
    L.append("    out->nreloc = %du;" % len(k["reloc"]))
    L.append("    return 0;")
    L.append("}")
    L.append("")
    L.append(HELPER_C)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-c", default=os.path.join(HERE, "..", "..", "src", "own", "own_embed.c"))
    a = ap.parse_args()
    n = emit_c(a.emit_c)
    print("emitted %d embed buckets -> %s" % (n, a.emit_c))


if __name__ == "__main__":
    main()
