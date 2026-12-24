/* s600 runtime: assemble blob+image in memory and submit a BPU task directly
 * through libbpu.  No hbdk/hbm, no file I/O.
 *
 * The sequence mirrors tools/mk_run.cpp of the research repo:
 *   alloc buffers -> load inputs -> alloc image + memcpy -> patch blob copy
 *   -> cache CLEAN -> task_alloc(TASK_TYPE_SYNC) -> task_pt_config
 *   -> core_open(mask 0xffffffff, CHOOSE_BY_CAP) -> core_process
 *   -> cache INVALIDATE output -> copy to caller.
 *
 * Resource reuse (ctx cache):
 *   - the BPU core handle is opened lazily once per ctx and kept until
 *     s600_close() (core_open is the expensive part: ~6 s on the board);
 *   - the last prepared session (task, patched blob copy, image, and for the
 *     copy API the BPU data buffers) is cached in ctx and reused when the
 *     kernel description and, for s600_run_ext(), the caller buffer pointers
 *     are unchanged.  s600_reset() drops the session; s600_close() drops both
 *     the session and the core.
 *   - the kernel bytes/blobs are treated as immutable while cached: if the
 *     caller mutates a blob/image/tables in place behind the same pointers
 *     it must call s600_reset() (or pass a new kernel).
 */
#define _POSIX_C_SOURCE 200809L

#include "s600ops.h"

#include <hb_bpu.h>
#include <hb_bpu_mem.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define S600_CTX_MAGIC 0x53363030u /* "S600" */

enum {
    SESSION_COPY = 1, /* s600_run/s600_bench: runtime owns BPU data buffers */
    SESSION_EXT  = 2, /* s600_run_ext: caller provides BPU data buffers */
};

typedef struct {
    size_t nbuf;      /* max buffer idx + 1 */
    size_t nin;       /* number of S600_USAGE_IN buffers */
    int out_idx;      /* first S600_USAGE_OUT buffer, -1 if none */
    uint64_t out_size;
} kinfo_t;

typedef struct s600_session {
    int mode;

    /* Kernel identity used for cache invalidation (shallow key). */
    const uint8_t *blob;
    size_t blob_len;
    const uint8_t *kimage;
    size_t image_len;
    const s600_buf_desc_t *bufs;
    size_t nbufs_k;
    const s600_patch_t *patches;
    size_t npatches_k;
    void **ext_ptrs;   /* SESSION_EXT: snapshot of caller pointers by idx */
    size_t ext_nbufs;  /* length of ext_ptrs */

    size_t nbuf;
    size_t nin;
    int out_idx;

    void **ptrs;       /* SESSION_COPY: owned BPU allocations; EXT: caller ptrs */
    uint64_t *buf_sz;  /* descriptor sizes */
    uint64_t *alloc_sz;/* BPU allocation / cache-flush sizes */
    int *usage;
    unsigned char *present;

    uint8_t *blob_copy;
    void *image;
    uint64_t img_alloc;
    hb_bpu_task_t task;
    int task_ok;
} s600_session;

struct s600_ctx {
    uint32_t magic;
    hb_bpu_core_t core;
    int core_ok;
    s600_session *session;
};

static int ctx_valid(const s600_ctx *ctx)
{
    return ctx && ctx->magic == S600_CTX_MAGIC;
}

static uint64_t mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* ------------------------------------------------------------------ */
/* kernel validation / analysis                                        */
/* ------------------------------------------------------------------ */

static int scan_kernel(const s600_kernel_t *k, kinfo_t *ki, const char *who)
{
    unsigned char *present = NULL;

    memset(ki, 0, sizeof(*ki));
    ki->out_idx = -1;

#define SCAN_FAIL(...)                                  \
    do {                                                \
        fprintf(stderr, "%s: ", who);                   \
        fprintf(stderr, __VA_ARGS__);                   \
        fprintf(stderr, "\n");                          \
        free(present);                                  \
        return -1;                                      \
    } while (0)

    if (!k)
        SCAN_FAIL("kernel is NULL");
    if (!k->blob || k->blob_len == 0)
        SCAN_FAIL("kernel blob is empty");
    if (k->blob_len > UINT32_MAX)
        SCAN_FAIL("kernel blob too large (%zu bytes)", k->blob_len);
    if (k->nbufs && !k->bufs)
        SCAN_FAIL("kernel bufs is NULL with nbufs=%zu", k->nbufs);
    if (k->npatches && !k->patches)
        SCAN_FAIL("kernel patches is NULL with npatches=%zu", k->npatches);
    if (k->image_len && !k->image)
        SCAN_FAIL("kernel image is NULL with image_len=%zu", k->image_len);

    size_t nbuf = 0;
    for (size_t i = 0; i < k->nbufs; ++i) {
        size_t need = (size_t)k->bufs[i].idx + 1;
        if (need > nbuf)
            nbuf = need;
    }
    if (nbuf > (1u << 20))
        SCAN_FAIL("too many buffers (max idx %zu)", nbuf - 1);

    present = calloc(nbuf ? nbuf : 1, 1);
    if (!present)
        SCAN_FAIL("out of memory allocating buffer table");

    for (size_t i = 0; i < k->nbufs; ++i) {
        const s600_buf_desc_t *d = &k->bufs[i];
        if (present[d->idx])
            SCAN_FAIL("duplicate buffer idx %u", d->idx);
        present[d->idx] = 1;
    }

    for (size_t i = 0; i < k->npatches; ++i) {
        const s600_patch_t *p = &k->patches[i];
        uint64_t width;
        switch (p->kind) {
        case S600_PATCH_CORE:
            width = 4;
            break;
        case S600_PATCH_ADDR:
        case S600_PATCH_DEV:
        case S600_PATCH_HOST:
            width = 8;
            if (p->buf < 0 || (size_t)p->buf >= nbuf || !present[p->buf])
                SCAN_FAIL("patch %zu: bad buffer index %d", i, p->buf);
            break;
        case S600_PATCH_IMGDEV:
        case S600_PATCH_IMGHOST:
        case S600_PATCH_IMGADDR:
            width = 8;
            break;
        default:
            SCAN_FAIL("patch %zu: unknown kind %u", i, (unsigned)p->kind);
        }
        if ((uint64_t)p->off + width > (uint64_t)k->blob_len)
            SCAN_FAIL("patch %zu: offset %u (+%llu) out of blob (len %zu)",
                      i, p->off, (unsigned long long)width, k->blob_len);
    }

    size_t nin = 0;
    int out_idx = -1;
    uint64_t out_size = 0;
    for (size_t j = 0; j < nbuf; ++j) {
        if (!present[j])
            continue;
        int u = 0;
        uint64_t sz = 0;
        for (size_t i = 0; i < k->nbufs; ++i) {
            if ((size_t)k->bufs[i].idx == j) {
                u = k->bufs[i].usage;
                sz = k->bufs[i].size;
                break;
            }
        }
        if (u == S600_USAGE_IN) {
            ++nin;
        } else if (u == S600_USAGE_OUT && out_idx < 0) {
            out_idx = (int)j;
            out_size = sz;
        }
    }
    free(present);

    ki->nbuf = nbuf;
    ki->nin = nin;
    ki->out_idx = out_idx;
    ki->out_size = out_size;
    return 0;
#undef SCAN_FAIL
}

/* ------------------------------------------------------------------ */
/* session lifecycle                                                   */
/* ------------------------------------------------------------------ */

static void session_free(s600_session *s)
{
    if (!s)
        return;
    if (s->task_ok)
        hb_bpu_task_free(s->task);
    free(s->blob_copy);
    if (s->image)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)s->image);
    if (s->mode == SESSION_COPY && s->ptrs) {
        for (size_t j = 0; j < s->nbuf; ++j) {
            if (s->present && s->present[j] && s->ptrs[j])
                hb_bpu_mem_free((bpu_addr_t)(uintptr_t)s->ptrs[j]);
        }
    }
    free(s->ext_ptrs);
    free(s->present);
    free(s->usage);
    free(s->alloc_sz);
    free(s->buf_sz);
    free(s->ptrs);
    free(s);
}

static int same_kernel_fields(const s600_session *s, const s600_kernel_t *k)
{
    return s->blob == k->blob && s->blob_len == k->blob_len &&
           s->kimage == k->image && s->image_len == k->image_len &&
           s->bufs == k->bufs && s->nbufs_k == k->nbufs &&
           s->patches == k->patches && s->npatches_k == k->npatches;
}

/* Build a fresh session.  On failure returns -1 (caller frees `s`).
 * `ext_bufs` is only used when mode == SESSION_EXT. */
static int session_build(s600_session *s, const s600_kernel_t *k,
                         const kinfo_t *ki, int mode,
                         void *const *ext_bufs, const char *who)
{
    size_t nalloc = ki->nbuf ? ki->nbuf : 1;
    uint64_t img_dev = 0, img_host = 0;

    s->mode = mode;
    s->blob = k->blob;
    s->blob_len = k->blob_len;
    s->kimage = k->image;
    s->image_len = k->image_len;
    s->bufs = k->bufs;
    s->nbufs_k = k->nbufs;
    s->patches = k->patches;
    s->npatches_k = k->npatches;
    s->nbuf = ki->nbuf;
    s->nin = ki->nin;
    s->out_idx = ki->out_idx;

    s->ptrs = calloc(nalloc, sizeof(*s->ptrs));
    s->buf_sz = calloc(nalloc, sizeof(*s->buf_sz));
    s->alloc_sz = calloc(nalloc, sizeof(*s->alloc_sz));
    s->usage = calloc(nalloc, sizeof(*s->usage));
    s->present = calloc(nalloc, sizeof(*s->present));
    if (!s->ptrs || !s->buf_sz || !s->alloc_sz || !s->usage || !s->present) {
        fprintf(stderr, "%s: out of memory allocating buffer tables\n", who);
        return -1;
    }
    if (mode == SESSION_EXT) {
        s->ext_ptrs = calloc(nalloc, sizeof(*s->ext_ptrs));
        if (!s->ext_ptrs) {
            fprintf(stderr, "%s: out of memory allocating ext pointers\n", who);
            return -1;
        }
        s->ext_nbufs = ki->nbuf;
    }

    for (size_t i = 0; i < k->nbufs; ++i) {
        const s600_buf_desc_t *d = &k->bufs[i];
        s->present[d->idx] = 1;
        s->buf_sz[d->idx] = d->size;
        s->usage[d->idx] = d->usage;
        if (mode == SESSION_COPY) {
            s->alloc_sz[d->idx] = d->size ? d->size : 4096u;
            uint64_t a = hb_bpu_mem_alloc(s->alloc_sz[d->idx], 0);
            if (!a) {
                fprintf(stderr, "%s: hb_bpu_mem_alloc(%llu) failed for buffer %u\n",
                        who, (unsigned long long)s->alloc_sz[d->idx], d->idx);
                return -1;
            }
            s->ptrs[d->idx] = (void *)(uintptr_t)a;
        } else {
            s->alloc_sz[d->idx] = d->size;
            s->ext_ptrs[d->idx] = (void *)ext_bufs[d->idx];
            s->ptrs[d->idx] = (void *)ext_bufs[d->idx];
        }
    }

    s->blob_copy = malloc(k->blob_len);
    if (!s->blob_copy) {
        fprintf(stderr, "%s: out of memory for blob copy (%zu bytes)\n",
                who, k->blob_len);
        return -1;
    }
    memcpy(s->blob_copy, k->blob, k->blob_len);

    /* Image: flag 513 = BPU_SHARED | BPU_CACHEABLE (as mk_run). */
    s->img_alloc = k->image_len ? k->image_len : 4096u;
    {
        uint64_t a = hb_bpu_mem_alloc(s->img_alloc, 513);
        if (!a) {
            fprintf(stderr, "%s: hb_bpu_mem_alloc(%llu, 513) failed for image\n",
                    who, (unsigned long long)s->img_alloc);
            return -1;
        }
        s->image = (void *)(uintptr_t)a;
    }
    if (k->image_len)
        memcpy(s->image, k->image, k->image_len);
    else
        memset(s->image, 0, s->img_alloc);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)s->image, s->img_alloc,
                           BPU_MEM_CLEAN);

    /* Patch the blob copy. */
    img_dev = hb_bpu_mem_device_iova((bpu_addr_t)(uintptr_t)s->image, 0);
    img_host = hb_bpu_mem_host_iova((bpu_addr_t)(uintptr_t)s->image, 0);
    for (size_t i = 0; i < k->npatches; ++i) {
        const s600_patch_t *p = &k->patches[i];
        uint8_t *dst = s->blob_copy + p->off;
        if (p->kind == S600_PATCH_CORE) {
            uint32_t v = 0;
            memcpy(dst, &v, 4);
        } else {
            uint64_t v = 0;
            switch (p->kind) {
            case S600_PATCH_ADDR:
                v = (uint64_t)(uintptr_t)s->ptrs[p->buf];
                break;
            case S600_PATCH_DEV:
                v = hb_bpu_mem_device_iova((bpu_addr_t)(uintptr_t)s->ptrs[p->buf], 0);
                break;
            case S600_PATCH_HOST:
                v = hb_bpu_mem_host_iova((bpu_addr_t)(uintptr_t)s->ptrs[p->buf], 0);
                break;
            case S600_PATCH_IMGDEV:
                v = img_dev + p->delta;
                break;
            case S600_PATCH_IMGHOST:
                v = img_host + p->delta;
                break;
            case S600_PATCH_IMGADDR:
                v = (uint64_t)(uintptr_t)s->image + p->delta;
                break;
            default:
                break; /* validated by scan_kernel */
            }
            memcpy(dst, &v, 8);
        }
    }

    {
        hb_bpu_err_t rc = hb_bpu_task_alloc(&s->task, TASK_TYPE_SYNC);
        if (rc != BPU_OK) {
            fprintf(stderr, "%s: hb_bpu_task_alloc failed rc=%d\n", who, (int)rc);
            return -1;
        }
        s->task_ok = 1;
    }
    {
        hb_bpu_err_t rc = hb_bpu_task_pt_config(s->task, s->blob_copy,
                                                (uint32_t)k->blob_len);
        if (rc != BPU_OK) {
            fprintf(stderr, "%s: hb_bpu_task_pt_config failed rc=%d\n",
                    who, (int)rc);
            return -1;
        }
    }
    return 0;
}

static int ensure_core(s600_ctx *ctx, const char *who)
{
    if (ctx->core_ok)
        return 0;
    memset(&ctx->core, 0, sizeof(ctx->core));
    hb_bpu_err_t rc = hb_bpu_core_open(&ctx->core, 0xffffffffu, CHOOSE_BY_CAP);
    if (rc != BPU_OK) {
        fprintf(stderr, "%s: hb_bpu_core_open failed rc=%d\n", who, (int)rc);
        return -1;
    }
    ctx->core_ok = 1;
    return 0;
}

static int session_matches_ext(const s600_session *s, const s600_kernel_t *k,
                               const kinfo_t *ki, void *const *ext_bufs)
{
    if (s->mode != SESSION_EXT || s->nbuf != ki->nbuf ||
        !same_kernel_fields(s, k))
        return 0;
    for (size_t j = 0; j < ki->nbuf; ++j) {
        if (!s->present[j])
            continue;
        if (s->ext_ptrs[j] != (void *)ext_bufs[j])
            return 0;
    }
    return 1;
}

static s600_session *ensure_session_copy(s600_ctx *ctx, const s600_kernel_t *k,
                                         const kinfo_t *ki, const char *who)
{
    s600_session *s = ctx->session;
    if (s && s->mode == SESSION_COPY && s->nbuf == ki->nbuf &&
        same_kernel_fields(s, k))
        return s;
    if (ctx->session) {
        session_free(ctx->session);
        ctx->session = NULL;
    }
    s = calloc(1, sizeof(*s));
    if (!s) {
        fprintf(stderr, "%s: out of memory allocating session\n", who);
        return NULL;
    }
    if (session_build(s, k, ki, SESSION_COPY, NULL, who) != 0) {
        session_free(s);
        return NULL;
    }
    ctx->session = s;
    return s;
}

static s600_session *ensure_session_ext(s600_ctx *ctx, const s600_kernel_t *k,
                                        const kinfo_t *ki,
                                        void *const *ext_bufs, const char *who)
{
    s600_session *s = ctx->session;
    if (s && session_matches_ext(s, k, ki, ext_bufs))
        return s;
    if (ctx->session) {
        session_free(ctx->session);
        ctx->session = NULL;
    }
    s = calloc(1, sizeof(*s));
    if (!s) {
        fprintf(stderr, "%s: out of memory allocating session\n", who);
        return NULL;
    }
    if (session_build(s, k, ki, SESSION_EXT, ext_bufs, who) != 0) {
        session_free(s);
        return NULL;
    }
    ctx->session = s;
    return s;
}

/* ------------------------------------------------------------------ */
/* execution helpers                                                   */
/* ------------------------------------------------------------------ */

/* Copy/zero inputs for SESSION_COPY and CLEAN every buffer. */
static int upload_copy_inputs(s600_session *s, const void *const *inputs,
                              size_t ninputs, const char *who)
{
    if (ninputs < s->nin) {
        fprintf(stderr, "%s: not enough inputs: need %zu, got %zu\n",
                who, s->nin, ninputs);
        return -1;
    }
    if (s->nin && !inputs) {
        fprintf(stderr, "%s: inputs is NULL with %zu input buffers\n",
                who, s->nin);
        return -1;
    }
    size_t in_i = 0;
    for (size_t j = 0; j < s->nbuf; ++j) {
        if (!s->present[j])
            continue;
        memset(s->ptrs[j], 0, s->alloc_sz[j]);
        if (s->usage[j] == S600_USAGE_IN) {
            const void *src = inputs[in_i++];
            if (src && s->buf_sz[j])
                memcpy(s->ptrs[j], src, (size_t)s->buf_sz[j]);
        }
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)s->ptrs[j],
                               s->alloc_sz[j], BPU_MEM_CLEAN);
    }
    return 0;
}

/* CLEAN all caller-provided buffers for SESSION_EXT. */
static void flush_ext_buffers(s600_session *s)
{
    for (size_t j = 0; j < s->nbuf; ++j) {
        if (!s->present[j] || !s->alloc_sz[j])
            continue;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)s->ptrs[j],
                               s->alloc_sz[j], BPU_MEM_CLEAN);
    }
}

static int process_loop(s600_ctx *ctx, s600_session *s, int iters,
                        double *out_us, const char *who)
{
    hb_bpu_err_t rc = BPU_OK;
    uint64_t t0 = mono_ns();
    for (int it = 0; it < iters; ++it) {
        rc = hb_bpu_core_process(ctx->core, s->task);
        if (rc != BPU_OK) {
            fprintf(stderr, "%s: hb_bpu_core_process failed rc=%d (iter %d/%d)\n",
                    who, (int)rc, it + 1, iters);
            return -1;
        }
    }
    uint64_t t1 = mono_ns();
    if (out_us)
        *out_us = (double)(t1 - t0) / 1000.0 / (double)iters;
    return 0;
}

static void invalidate_output(s600_session *s)
{
    if (s->out_idx < 0)
        return;
    uint64_t sz = s->alloc_sz[s->out_idx];
    if (!sz)
        return;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)s->ptrs[s->out_idx], sz,
                           BPU_MEM_INVALIDATE);
}

/* ------------------------------------------------------------------ */
/* public API                                                          */
/* ------------------------------------------------------------------ */

s600_ctx *s600_open(void)
{
    s600_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        fprintf(stderr, "s600_open: out of memory\n");
        return NULL;
    }
    ctx->magic = S600_CTX_MAGIC;
    return ctx;
}

void s600_reset(s600_ctx *ctx)
{
    if (!ctx_valid(ctx))
        return;
    if (ctx->session) {
        session_free(ctx->session);
        ctx->session = NULL;
    }
}

void s600_close(s600_ctx *ctx)
{
    if (!ctx)
        return;
    if (ctx->magic == S600_CTX_MAGIC) {
        if (ctx->session) {
            session_free(ctx->session);
            ctx->session = NULL;
        }
        if (ctx->core_ok) {
            hb_bpu_core_close(ctx->core);
            ctx->core_ok = 0;
        }
        ctx->magic = 0;
    }
    free(ctx);
}

static int run_copy_impl(s600_ctx *ctx, const s600_kernel_t *k,
                         const void *const *inputs, size_t ninputs,
                         void *output, size_t output_size,
                         int iters, double *out_us, const char *who)
{
    kinfo_t ki;

    if (out_us)
        *out_us = 0.0;
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "%s: invalid context (NULL or closed)\n", who);
        return -1;
    }
    if (scan_kernel(k, &ki, who) != 0)
        return -1;
    if (ninputs < ki.nin) {
        fprintf(stderr, "%s: not enough inputs: need %zu, got %zu\n",
                who, ki.nin, ninputs);
        return -1;
    }
    if (ki.nin && !inputs) {
        fprintf(stderr, "%s: inputs is NULL with %zu input buffers\n",
                who, ki.nin);
        return -1;
    }
    if (ki.out_idx >= 0) {
        if (!output) {
            fprintf(stderr, "%s: output is NULL but kernel has an OUT buffer "
                            "(idx %d, %llu bytes)\n",
                    who, ki.out_idx, (unsigned long long)ki.out_size);
            return -1;
        }
        if (output_size < (size_t)ki.out_size) {
            fprintf(stderr, "%s: output_size %zu smaller than OUT buffer size "
                            "%llu (idx %d)\n",
                    who, output_size, (unsigned long long)ki.out_size,
                    ki.out_idx);
            return -1;
        }
    }
    if (ensure_core(ctx, who) != 0)
        return -1;
    s600_session *s = ensure_session_copy(ctx, k, &ki, who);
    if (!s)
        return -1;
    if (upload_copy_inputs(s, inputs, ninputs, who) != 0)
        return -1;
    if (process_loop(ctx, s, iters, out_us, who) != 0)
        return -1;
    invalidate_output(s);
    if (s->out_idx >= 0 && s->buf_sz[s->out_idx])
        memcpy(output, s->ptrs[s->out_idx], (size_t)s->buf_sz[s->out_idx]);
    return 0;
}

int s600_run(s600_ctx *ctx, const s600_kernel_t *k,
             const void *const *inputs, size_t ninputs,
             void *output, size_t output_size,
             double *time_us)
{
    return run_copy_impl(ctx, k, inputs, ninputs, output, output_size,
                         1, time_us, "s600_run");
}

int s600_bench(s600_ctx *ctx, const s600_kernel_t *k,
               const void *const *inputs, size_t ninputs,
               void *output, size_t output_size,
               int iters, double *avg_us)
{
    if (avg_us)
        *avg_us = 0.0;
    if (iters < 1) {
        fprintf(stderr, "s600_bench: iters must be >= 1 (got %d)\n", iters);
        return -1;
    }
    return run_copy_impl(ctx, k, inputs, ninputs, output, output_size,
                         iters, avg_us, "s600_bench");
}

int s600_run_ext(s600_ctx *ctx, const s600_kernel_t *k,
                 void *const *bufs, size_t nbufs, double *time_us)
{
    const char *who = "s600_run_ext";
    kinfo_t ki;

    if (time_us)
        *time_us = 0.0;
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "%s: invalid context (NULL or closed)\n", who);
        return -1;
    }
    if (scan_kernel(k, &ki, who) != 0)
        return -1;
    if (ki.nbuf) {
        if (!bufs) {
            fprintf(stderr, "%s: bufs is NULL with %zu buffers\n",
                    who, ki.nbuf);
            return -1;
        }
        if (nbufs < ki.nbuf) {
            fprintf(stderr, "%s: nbufs %zu smaller than needed %zu\n",
                    who, nbufs, ki.nbuf);
            return -1;
        }
        for (size_t i = 0; i < k->nbufs; ++i) {
            uint32_t idx = k->bufs[i].idx;
            if (!bufs[idx]) {
                fprintf(stderr, "%s: bufs[%u] is NULL\n", who, idx);
                return -1;
            }
        }
    }
    if (ensure_core(ctx, who) != 0)
        return -1;
    s600_session *s = ensure_session_ext(ctx, k, &ki, bufs, who);
    if (!s)
        return -1;

    flush_ext_buffers(s);
    if (process_loop(ctx, s, 1, time_us, who) != 0)
        return -1;
    invalidate_output(s);
    return 0;
}
