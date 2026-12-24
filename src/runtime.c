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
 *     s600_close() (core_open is the expensive part: seconds on the board);
 *   - a bounded LRU cache (S600_MAX_SESSIONS slots, default 256) of prepared
 *     sessions keyed by (mode, kernel identity) is kept in ctx.  Alternating
 *     kernels (Qwen3 projections, torchfl ops) hit cached sessions instead of
 *     rebuilding.
 *   - all sessions in the process share ONE image allocation
 *     (S600_SHARED_IMAGE_SIZE, default 8 MiB).  The BPU firmware/libbpu only
 *     honours the image address of the first task configured in the process;
 *     later tasks execute with a different image base fail.  Sharing one image
 *     address and copying the active kernel's image bytes into it before each
 *     run keeps every task on the same image mapping.  The shared image is
 *     allocated once and kept until process exit (address stability).
 *   - SESSION_COPY owns BPU data buffers and has exactly one task binding.
 *   - SESSION_EXT does not own data buffers.  Each EXT session keeps up to
 *     S600_MAX_BINDINGS task bindings (blob copy + task) sharing the image.
 *     A binding is selected by exact caller pointer set.  A new pointer set
 *     allocates only a binding (no image alloc/copy).  When all bindings are
 *     in use the LRU binding is retargeted in place: re-patch the existing
 *     blob_copy and call hb_bpu_task_pt_config() on the existing task (with a
 *     task-only rebuild fallback if pt_config fails).  This makes TAE's
 *     3-term hi/lo pattern (3 fixed pointer sets per kernel) zero-rebind
 *     after warmup while still supporting dynamic pointers.
 *   - A context-wide task budget (S600_MAX_TASKS, default 900, below the
 *     measured ~1010 hb_bpu_task_alloc process limit) bounds the total number
 *     of live task handles.  When the budget is full, a new binding first
 *     retargets its own session's LRU binding; if that session has no binding
 *     to give up, the global LRU binding is detached from its session and
 *     retargeted to the new kernel (freeing/rebuilding the blob and task if
 *     needed).  A session that loses its last binding is removed from the
 *     session cache.
 *   - s600_reset() drops all cached sessions; s600_close() drops both the
 *     sessions and the core.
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

#if defined(__linux__)
#include <sys/resource.h>
#endif

#define S600_CTX_MAGIC 0x53363030u /* "S600" */

#if S600_MAX_SESSIONS < 1
#error "S600_MAX_SESSIONS must be >= 1"
#endif
#if S600_MAX_BINDINGS < 1
#error "S600_MAX_BINDINGS must be >= 1"
#endif
#if S600_MAX_TASKS < 1
#error "S600_MAX_TASKS must be >= 1"
#endif

enum {
    SESSION_COPY = 1, /* s600_run/s600_bench: runtime owns BPU data buffers */
    SESSION_EXT  = 2, /* s600_run_ext: caller provides them */
};

typedef struct {
    size_t nbuf;      /* max buffer idx + 1 */
    size_t nin;       /* number of S600_USAGE_IN buffers */
    int out_idx;      /* first S600_USAGE_OUT buffer, -1 if none */
    uint64_t out_size;
} kinfo_t;

typedef struct {
    void **ext_ptrs;    /* EXT: snapshot of caller pointers by idx; COPY: NULL */
    uint8_t *blob_copy;
    hb_bpu_task_t task;
    int task_ok;
    uint64_t last_used; /* LRU stamp within session/ctx */
    uint32_t blob_cap;  /* allocated bytes in blob_copy */
    uint32_t ext_cap;   /* allocated entries in ext_ptrs */
} s600_binding;

typedef struct s600_session {
    int mode;

    /* Kernel identity used for cache lookup (shallow key). */
    const uint8_t *blob;
    size_t blob_len;
    const uint8_t *kimage;
    size_t image_len;
    const s600_buf_desc_t *bufs;
    size_t nbufs_k;
    const s600_patch_t *patches;
    size_t npatches_k;
    uint64_t last_used; /* LRU stamp within ctx */

    size_t nbuf;
    size_t nin;
    int out_idx;

    void **ptrs;       /* SESSION_COPY: owned BPU allocations; EXT: NULL */
    uint64_t *buf_sz;  /* descriptor sizes */
    uint64_t *alloc_sz;/* COPY allocation / cache-flush sizes; EXT descriptor size */
    int *usage;
    unsigned char *present;

    size_t nbindings;
    s600_binding bindings[S600_MAX_BINDINGS];
} s600_session;

struct s600_ctx {
    uint32_t magic;
    hb_bpu_core_t core;
    int core_ok;
    s600_session *sessions[S600_MAX_SESSIONS];
    uint32_t nsessions;
    uint32_t ntasks; /* live task handles across all sessions */
    uint64_t clock;
    s600_cache_stats_t stats;
};

/* Process-wide image buffer.  The BPU image mapping is effectively latched by
 * the first task configured in the process, so every session's task data must
 * point at this one allocation; the active kernel's image bytes are copied in
 * before the task runs (and CLEANed). */
typedef struct {
    int state; /* 0 = uninitialised, 1 = ready, -1 = failed */
    void *base;
    uint64_t dev;
    uint64_t host;
    size_t size;
    const uint8_t *active_src;
    size_t active_len;
} s600_shared_image_t;

static s600_shared_image_t g_shared_image;

static int shared_image_acquire(const s600_kernel_t *k, const char *who)
{
    if (k->image_len > S600_SHARED_IMAGE_SIZE) {
        fprintf(stderr, "%s: kernel image %zu bytes exceeds shared image size "
                        "%u (compile with -DS600_SHARED_IMAGE_SIZE=...)\n",
                who, k->image_len, (unsigned)S600_SHARED_IMAGE_SIZE);
        return -1;
    }
    if (g_shared_image.state > 0)
        return 0;
    if (g_shared_image.state < 0) {
        fprintf(stderr, "%s: shared image allocation previously failed\n", who);
        return -1;
    }
    uint64_t a = hb_bpu_mem_alloc(S600_SHARED_IMAGE_SIZE, 513);
    if (!a) {
        g_shared_image.state = -1;
        fprintf(stderr, "%s: hb_bpu_mem_alloc(%u, 513) failed for shared image\n",
                who, (unsigned)S600_SHARED_IMAGE_SIZE);
        return -1;
    }
    g_shared_image.base = (void *)(uintptr_t)a;
    g_shared_image.dev = hb_bpu_mem_device_iova(a, 0);
    g_shared_image.host = hb_bpu_mem_host_iova(a, 0);
    g_shared_image.size = S600_SHARED_IMAGE_SIZE;
    g_shared_image.state = 1;
    return 0;
}

static int shared_image_activate(const s600_kernel_t *k, const char *who)
{
    if (shared_image_acquire(k, who) != 0)
        return -1;
    if (g_shared_image.active_src == k->image &&
        g_shared_image.active_len == k->image_len)
        return 0;
    size_t n = k->image_len ? k->image_len : 4096u;
    if (k->image_len)
        memcpy(g_shared_image.base, k->image, k->image_len);
    else
        memset(g_shared_image.base, 0, 4096u);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_shared_image.base, n,
                           BPU_MEM_CLEAN);
    g_shared_image.active_src = k->image;
    g_shared_image.active_len = k->image_len;
    return 0;
}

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
/* bindings (blob copy + task)                                         */
/* ------------------------------------------------------------------ */

static void **binding_ptrs(s600_session *s, s600_binding *b)
{
    return s->mode == SESSION_EXT ? b->ext_ptrs : s->ptrs;
}

static void binding_task_free(s600_ctx *ctx, s600_binding *b)
{
    if (!b || !b->task_ok)
        return;
    hb_bpu_task_free(b->task);
    b->task_ok = 0;
    memset(&b->task, 0, sizeof(b->task));
    if (ctx->ntasks)
        ctx->ntasks--;
}

static int binding_task_alloc(s600_ctx *ctx, s600_binding *b, const char *who)
{
    if (ctx->ntasks >= S600_MAX_TASKS) {
        fprintf(stderr, "%s: internal error: task budget exceeded (%u/%u)\n",
                who, ctx->ntasks, (unsigned)S600_MAX_TASKS);
        return -1;
    }
    hb_bpu_err_t rc = hb_bpu_task_alloc(&b->task, TASK_TYPE_SYNC);
    if (rc != BPU_OK) {
        fprintf(stderr, "%s: hb_bpu_task_alloc failed rc=%d (ntasks=%u)\n",
                who, (int)rc, ctx->ntasks);
        return -1;
    }
    b->task_ok = 1;
    ctx->ntasks++;
    return 0;
}

static void binding_free(s600_ctx *ctx, s600_binding *b)
{
    if (!b)
        return;
    binding_task_free(ctx, b);
    if (b->blob_copy)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b->blob_copy);
    free(b->ext_ptrs);
    memset(b, 0, sizeof(*b));
}

/* The blob copy must live in BPU-accessible memory: when pt_config gets a
 * BPU-resident blob, hbdk_task_parse references it directly instead of
 * allocating a per-core task-data buffer for every task (which costs 4 fds and
 * 4 IOMMU mappings per task, exhausting the process around ~250-500 tasks).
 * With a BPU blob 900+ tasks fit comfortably and only one BPU handle is used
 * per binding. */
static int binding_ensure_blob(s600_binding *b, size_t n, const char *who)
{
    if (n > UINT32_MAX) {
        fprintf(stderr, "%s: blob_len %zu too large\n", who, n);
        return -1;
    }
    size_t need = n ? n : 1;
    if (b->blob_copy && b->blob_cap >= need)
        return 0;
    if (b->blob_copy) {
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)b->blob_copy);
        b->blob_copy = NULL;
        b->blob_cap = 0;
    }
    bpu_addr_t a = hb_bpu_mem_alloc((uint64_t)need, BPU_CACHEABLE);
    if (!a) {
        fprintf(stderr, "%s: hb_bpu_mem_alloc(%zu, BPU_CACHEABLE) failed for blob\n",
                who, need);
        return -1;
    }
    b->blob_copy = (uint8_t *)(uintptr_t)a;
    b->blob_cap = (uint32_t)need;
    return 0;
}

static int binding_ensure_ext(s600_binding *b, size_t n, const char *who)
{
    if (n > UINT32_MAX) {
        fprintf(stderr, "%s: too many ext pointers (%zu)\n", who, n);
        return -1;
    }
    size_t need = n ? n : 1;
    if (b->ext_ptrs && b->ext_cap >= need)
        return 0;
    void **p = realloc(b->ext_ptrs, need * sizeof(*p));
    if (!p) {
        fprintf(stderr, "%s: out of memory allocating ext pointers (%zu)\n",
                who, n);
        return -1;
    }
    b->ext_ptrs = p;
    b->ext_cap = (uint32_t)need;
    return 0;
}

/* Write all patches into b->blob_copy from the binding's buffer pointers and
 * the process-wide shared image. */
static void patch_binding_blob(s600_session *s, s600_binding *b,
                               const s600_kernel_t *k)
{
    void **ptrs = binding_ptrs(s, b);
    for (size_t i = 0; i < k->npatches; ++i) {
        const s600_patch_t *p = &k->patches[i];
        uint8_t *dst = b->blob_copy + p->off;
        if (p->kind == S600_PATCH_CORE) {
            uint32_t v = 0;
            memcpy(dst, &v, 4);
        } else {
            uint64_t v = 0;
            switch (p->kind) {
            case S600_PATCH_ADDR:
                v = (uint64_t)(uintptr_t)ptrs[p->buf];
                break;
            case S600_PATCH_DEV:
                v = hb_bpu_mem_device_iova((bpu_addr_t)(uintptr_t)ptrs[p->buf], 0);
                break;
            case S600_PATCH_HOST:
                v = hb_bpu_mem_host_iova((bpu_addr_t)(uintptr_t)ptrs[p->buf], 0);
                break;
            case S600_PATCH_IMGDEV:
                v = g_shared_image.dev + p->delta;
                break;
            case S600_PATCH_IMGHOST:
                v = g_shared_image.host + p->delta;
                break;
            case S600_PATCH_IMGADDR:
                v = (uint64_t)(uintptr_t)g_shared_image.base + p->delta;
                break;
            default:
                break; /* validated by scan_kernel */
            }
            memcpy(dst, &v, 8);
        }
    }
}

/* Prepare dst's binding data (blob copy + patches + ext pointer snapshot)
 * without touching the task handle.  `ext_bufs` is only used for EXT. */
static int binding_prepare(s600_session *dst, s600_binding *b,
                           const s600_kernel_t *k, const kinfo_t *ki,
                           void *const *ext_bufs, const char *who)
{
    if (dst->mode == SESSION_EXT) {
        size_t nalloc = ki->nbuf ? ki->nbuf : 1;
        if (!ext_bufs) {
            fprintf(stderr, "%s: internal error: EXT binding without bufs\n", who);
            return -1;
        }
        if (binding_ensure_ext(b, nalloc, who) != 0)
            return -1;
        memset(b->ext_ptrs, 0, nalloc * sizeof(*b->ext_ptrs));
        for (size_t i = 0; i < k->nbufs; ++i) {
            uint32_t idx = k->bufs[i].idx;
            b->ext_ptrs[idx] = (void *)ext_bufs[idx];
        }
    } else if (b->ext_ptrs) {
        free(b->ext_ptrs);
        b->ext_ptrs = NULL;
        b->ext_cap = 0;
    }

    if (binding_ensure_blob(b, k->blob_len, who) != 0)
        return -1;
    memcpy(b->blob_copy, k->blob, k->blob_len);
    patch_binding_blob(dst, b, k);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b->blob_copy, k->blob_len,
                           BPU_MEM_CLEAN);
    return 0;
}

/* Build a brand-new binding (blob copy + task + pt_config).  No image work.
 * On failure the slot is left zeroed. */
static int binding_build_fresh(s600_ctx *ctx, s600_session *s,
                               s600_binding *b, const s600_kernel_t *k,
                               const kinfo_t *ki, void *const *ext_bufs,
                               const char *who)
{
    memset(b, 0, sizeof(*b));
    if (binding_prepare(s, b, k, ki, ext_bufs, who) != 0) {
        binding_free(ctx, b);
        return -1;
    }
    if (binding_task_alloc(ctx, b, who) != 0) {
        binding_free(ctx, b);
        return -1;
    }
    hb_bpu_err_t rc = hb_bpu_task_pt_config(b->task, b->blob_copy,
                                            (uint32_t)k->blob_len);
    if (rc != BPU_OK) {
        fprintf(stderr, "%s: hb_bpu_task_pt_config failed rc=%d\n",
                who, (int)rc);
        binding_free(ctx, b);
        return -1;
    }
    return 0;
}

/* Retarget an existing binding to a (possibly different) destination session's
 * kernel and pointer set.  Reuses the task if pt_config succeeds; frees and
 * rebuilds the task if pt_config fails or no task exists. */
static int binding_retarget(s600_ctx *ctx, s600_session *dst,
                            s600_binding *b, const s600_kernel_t *k,
                            const kinfo_t *ki, void *const *ext_bufs,
                            const char *who)
{
    if (binding_prepare(dst, b, k, ki, ext_bufs, who) != 0)
        return -1;

    if (b->task_ok) {
        hb_bpu_err_t rc = hb_bpu_task_pt_config(b->task, b->blob_copy,
                                                (uint32_t)k->blob_len);
        if (rc == BPU_OK)
            return 0;
        fprintf(stderr, "%s: pt_config on existing task failed rc=%d; "
                        "rebuilding task only\n", who, (int)rc);
        binding_task_free(ctx, b);
    }
    if (binding_task_alloc(ctx, b, who) != 0)
        return -1;
    hb_bpu_err_t rc = hb_bpu_task_pt_config(b->task, b->blob_copy,
                                            (uint32_t)k->blob_len);
    if (rc != BPU_OK) {
        fprintf(stderr, "%s: pt_config (retarget fallback) failed rc=%d\n",
                who, (int)rc);
        binding_task_free(ctx, b);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* sessions                                                            */
/* ------------------------------------------------------------------ */

static void session_free(s600_ctx *ctx, s600_session *s)
{
    if (!s)
        return;
    for (size_t i = 0; i < s->nbindings && i < S600_MAX_BINDINGS; ++i)
        binding_free(ctx, &s->bindings[i]);
    if (s->mode == SESSION_COPY && s->ptrs) {
        for (size_t j = 0; j < s->nbuf; ++j) {
            if (s->present && s->present[j] && s->ptrs[j])
                hb_bpu_mem_free((bpu_addr_t)(uintptr_t)s->ptrs[j]);
        }
    }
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

/* Build the shared per-kernel part of a session: buffer metadata and (for
 * COPY) owned BPU data buffers.  Bindings are built separately. */
static int session_build_shared(s600_session *s, const s600_kernel_t *k,
                                const kinfo_t *ki, int mode, const char *who)
{
    size_t nalloc = ki->nbuf ? ki->nbuf : 1;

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

/* ------------------------------------------------------------------ */
/* session cache (bounded LRU + global task budget)                    */
/* ------------------------------------------------------------------ */

static s600_session *session_find(s600_ctx *ctx, int mode,
                                  const s600_kernel_t *k, const kinfo_t *ki)
{
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s)
            continue;
        if (s->mode == mode && s->nbuf == ki->nbuf && same_kernel_fields(s, k)) {
            s->last_used = ++ctx->clock;
            ctx->stats.hits++;
            return s;
        }
    }
    return NULL;
}

static void session_unlink(s600_ctx *ctx, s600_session *victim)
{
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        if (ctx->sessions[i] == victim) {
            ctx->sessions[i] = NULL;
            if (ctx->nsessions)
                ctx->nsessions--;
            return;
        }
    }
}

static void session_evict_specific(s600_ctx *ctx, s600_session *victim)
{
    if (!victim)
        return;
    session_unlink(ctx, victim);
    session_free(ctx, victim);
    ctx->stats.evictions++;
}

/* Free the least-recently-used session.  Returns 1 if one was evicted. */
static int session_evict_lru(s600_ctx *ctx)
{
    s600_session *victim = NULL;
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s)
            continue;
        if (!victim || s->last_used < victim->last_used)
            victim = s;
    }
    if (!victim)
        return 0;
    session_evict_specific(ctx, victim);
    return 1;
}

/* Evict the LRU session other than `exclude` (used when a binding build hits
 * task/memory pressure).  Returns 1 if a session was evicted. */
static int session_evict_other_lru(s600_ctx *ctx, s600_session *exclude)
{
    s600_session *victim = NULL;
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s || s == exclude)
            continue;
        if (!victim || s->last_used < victim->last_used)
            victim = s;
    }
    if (!victim)
        return 0;
    session_evict_specific(ctx, victim);
    return 1;
}

static size_t binding_lru_index(const s600_session *s)
{
    size_t victim = 0;
    for (size_t i = 1; i < s->nbindings; ++i) {
        if (s->bindings[i].last_used < s->bindings[victim].last_used)
            victim = i;
    }
    return victim;
}

/* Detach binding `idx` from s, swapping the last binding into its slot.  The
 * caller receives ownership of the returned binding (task included). */
static s600_binding session_take_binding(s600_session *s, size_t idx)
{
    s600_binding b = s->bindings[idx];
    s->nbindings--;
    if (idx != s->nbindings)
        s->bindings[idx] = s->bindings[s->nbindings];
    memset(&s->bindings[s->nbindings], 0, sizeof(s600_binding));
    return b;
}

static int find_global_lru_binding(s600_ctx *ctx, const s600_session *exclude,
                                   s600_session **out_s, size_t *out_i)
{
    s600_session *vs = NULL;
    size_t vi = 0;
    uint64_t best = 0;
    int found = 0;
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s || s == exclude)
            continue;
        for (size_t j = 0; j < s->nbindings; ++j) {
            if (!s->bindings[j].task_ok)
                continue;
            uint64_t lu = s->bindings[j].last_used;
            if (!found || lu < best) {
                found = 1;
                best = lu;
                vs = s;
                vi = j;
            }
        }
    }
    if (!found)
        return 0;
    *out_s = vs;
    *out_i = vi;
    return 1;
}

/* Acquire a binding for pointer set `ext_bufs` in session s.  The exact-match
 * lookup has already been done by the caller for EXT.  Handles the per-session
 * binding cap and the ctx-wide S600_MAX_TASKS budget.
 *
 * Budget policy: this session's LRU binding is always considered first; when
 * the global LRU binding of another session is strictly older, that binding is
 * reclaimed instead so a newly-used session cannot be starved down to one
 * binding (pure own-session-first thrashing under a mixed M=1/M=16 workload).
 * Ties prefer the requesting session. */
static s600_binding *session_acquire_binding(s600_ctx *ctx, s600_session *s,
                                             const s600_kernel_t *k,
                                             const kinfo_t *ki,
                                             void *const *ext_bufs,
                                             const char *who)
{
    unsigned max_tries = (unsigned)S600_MAX_SESSIONS +
                         (unsigned)S600_MAX_TASKS + 8u;
    for (unsigned tries = 0; tries < max_tries; ++tries) {
        int has_room = s->nbindings < S600_MAX_BINDINGS;
        int has_budget = ctx->ntasks < S600_MAX_TASKS;

        if (has_room && has_budget) {
            s600_binding *b = &s->bindings[s->nbindings];
            if (binding_build_fresh(ctx, s, b, k, ki, ext_bufs, who) == 0) {
                b->last_used = ++ctx->clock;
                s->nbindings++;
                ctx->stats.binding_builds++;
                return b;
            }
            if (s->nbindings == 0) {
                if (session_evict_other_lru(ctx, s))
                    continue;
                return NULL;
            }
            /* Build failed: retarget one of this session's existing bindings. */
            size_t oi = binding_lru_index(s);
            if (binding_retarget(ctx, s, &s->bindings[oi], k, ki, ext_bufs,
                                 who) == 0) {
                s->bindings[oi].last_used = ++ctx->clock;
                ctx->stats.rebinds++;
                return &s->bindings[oi];
            }
            s600_binding dead = session_take_binding(s, oi);
            binding_free(ctx, &dead);
            continue;
        }

        if (!has_room) {
            /* Per-session binding cap: retarget this session's LRU binding. */
            size_t oi = binding_lru_index(s);
            int budget_full = ctx->ntasks >= S600_MAX_TASKS;
            if (binding_retarget(ctx, s, &s->bindings[oi], k, ki, ext_bufs,
                                 who) == 0) {
                s->bindings[oi].last_used = ++ctx->clock;
                ctx->stats.rebinds++;
                if (budget_full)
                    ctx->stats.task_evictions++;
                return &s->bindings[oi];
            }
            s600_binding dead = session_take_binding(s, oi);
            binding_free(ctx, &dead);
            continue;
        }

        /* Global budget is full and this session has room: pick the LRU
         * between this session's own binding and other sessions' bindings. */
        s600_session *vs = NULL;
        size_t vi = 0;
        int have_glob = find_global_lru_binding(ctx, s, &vs, &vi);
        if (s->nbindings > 0) {
            size_t oi = binding_lru_index(s);
            if (!have_glob ||
                s->bindings[oi].last_used <= vs->bindings[vi].last_used) {
                if (binding_retarget(ctx, s, &s->bindings[oi], k, ki,
                                     ext_bufs, who) == 0) {
                    s->bindings[oi].last_used = ++ctx->clock;
                    ctx->stats.rebinds++;
                    ctx->stats.task_evictions++;
                    return &s->bindings[oi];
                }
                s600_binding dead = session_take_binding(s, oi);
                binding_free(ctx, &dead);
                continue;
            }
        }
        if (!have_glob)
            return NULL;
        s600_binding moved;
        if (vs->nbindings == 1) {
            moved = session_take_binding(vs, 0);
            session_unlink(ctx, vs);
            session_free(ctx, vs); /* nbindings == 0: only shared resources */
            ctx->stats.evictions++;
        } else {
            moved = session_take_binding(vs, vi);
        }
        if (binding_retarget(ctx, s, &moved, k, ki, ext_bufs, who) == 0) {
            moved.last_used = ++ctx->clock;
            s->bindings[s->nbindings++] = moved;
            ctx->stats.task_evictions++;
            return &s->bindings[s->nbindings - 1];
        }
        binding_free(ctx, &moved);
        /* The failed retarget may have freed a task; loop and retry. */
    }
    fprintf(stderr, "%s: binding acquisition failed after %u attempts\n",
            who, max_tries);
    return NULL;
}

/* Build and insert a new session (shared resources + first binding).  If the
 * cache is full or a build fails while older sessions exist (e.g. BPU task /
 * memory pressure), evict LRU and retry. */
static s600_session *session_create(s600_ctx *ctx, const s600_kernel_t *k,
                                    const kinfo_t *ki, int mode,
                                    void *const *ext_bufs, const char *who)
{
    for (;;) {
        size_t slot = S600_MAX_SESSIONS;
        for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
            if (!ctx->sessions[i]) {
                slot = i;
                break;
            }
        }
        if (slot == S600_MAX_SESSIONS) {
            if (!session_evict_lru(ctx))
                return NULL;
            continue;
        }
        s600_session *s = calloc(1, sizeof(*s));
        if (!s) {
            fprintf(stderr, "%s: out of memory allocating session\n", who);
            return NULL;
        }
        if (session_build_shared(s, k, ki, mode, who) != 0) {
            session_free(ctx, s);
            if (session_evict_lru(ctx))
                continue;
            return NULL;
        }
        s600_binding *b = session_acquire_binding(ctx, s, k, ki, ext_bufs, who);
        if (!b) {
            session_free(ctx, s);
            if (session_evict_lru(ctx))
                continue;
            return NULL;
        }
        (void)b;
        s->last_used = ++ctx->clock;
        ctx->sessions[slot] = s;
        ctx->nsessions++;
        ctx->stats.builds++;
        return s;
    }
}

static s600_session *get_session_copy(s600_ctx *ctx, const s600_kernel_t *k,
                                      const kinfo_t *ki, const char *who)
{
    s600_session *s = session_find(ctx, SESSION_COPY, k, ki);
    if (s)
        return s;
    ctx->stats.misses++;
    return session_create(ctx, k, ki, SESSION_COPY, NULL, who);
}

static int binding_ptrs_match(const s600_session *s, const s600_binding *b,
                              const kinfo_t *ki, void *const *ext_bufs)
{
    if (s->nbuf != ki->nbuf || !b->ext_ptrs)
        return 0;
    for (size_t j = 0; j < ki->nbuf; ++j) {
        if (!s->present[j])
            continue;
        if (b->ext_ptrs[j] != (void *)ext_bufs[j])
            return 0;
    }
    return 1;
}

/* Find (or create/rebind) the EXT binding matching ext_bufs for session s. */
static s600_binding *get_ext_binding(s600_ctx *ctx, s600_session *s,
                                     const s600_kernel_t *k, const kinfo_t *ki,
                                     void *const *ext_bufs, const char *who)
{
    /* 1) exact pointer-set hit */
    for (size_t i = 0; i < s->nbindings; ++i) {
        s600_binding *b = &s->bindings[i];
        if (binding_ptrs_match(s, b, ki, ext_bufs)) {
            b->last_used = ++ctx->clock;
            return b;
        }
    }
    /* 2) build a new binding, or retarget under binding/task budget */
    return session_acquire_binding(ctx, s, k, ki, ext_bufs, who);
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

static void clean_ext_all(s600_session *s, s600_binding *b)
{
    void **ptrs = binding_ptrs(s, b);
    for (size_t j = 0; j < s->nbuf; ++j) {
        if (!s->present[j] || !s->alloc_sz[j])
            continue;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ptrs[j],
                               s->alloc_sz[j], BPU_MEM_CLEAN);
    }
}

static void clean_ext_mask(s600_session *s, s600_binding *b, uint64_t mask)
{
    void **ptrs = binding_ptrs(s, b);
    size_t lim = s->nbuf < 64 ? s->nbuf : 64;
    for (size_t j = 0; j < lim; ++j) {
        if (!s->present[j] || !s->alloc_sz[j])
            continue;
        if (!((mask >> j) & 1ull))
            continue;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ptrs[j],
                               s->alloc_sz[j], BPU_MEM_CLEAN);
    }
}

static int process_loop(s600_ctx *ctx, hb_bpu_task_t task, int iters,
                        double *out_us, const char *who)
{
    hb_bpu_err_t rc = BPU_OK;
    uint64_t t0 = mono_ns();
    for (int it = 0; it < iters; ++it) {
        rc = hb_bpu_core_process(ctx->core, task);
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

/* Copy path: invalidate the first OUT buffer (existing semantics). */
static void invalidate_first_out(s600_session *s)
{
    if (s->out_idx < 0)
        return;
    uint64_t sz = s->alloc_sz[s->out_idx];
    if (!sz)
        return;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)s->ptrs[s->out_idx], sz,
                           BPU_MEM_INVALIDATE);
}

/* EXT default: invalidate every OUT-type buffer (multi-output correctness). */
static void invalidate_all_out(s600_session *s, s600_binding *b)
{
    void **ptrs = binding_ptrs(s, b);
    for (size_t j = 0; j < s->nbuf; ++j) {
        if (!s->present[j] || s->usage[j] != S600_USAGE_OUT || !s->alloc_sz[j])
            continue;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ptrs[j],
                               s->alloc_sz[j], BPU_MEM_INVALIDATE);
    }
}

static void invalidate_mask(s600_session *s, s600_binding *b, uint64_t mask)
{
    void **ptrs = binding_ptrs(s, b);
    size_t lim = s->nbuf < 64 ? s->nbuf : 64;
    for (size_t j = 0; j < lim; ++j) {
        if (!s->present[j] || !s->alloc_sz[j])
            continue;
        if (!((mask >> j) & 1ull))
            continue;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ptrs[j],
                               s->alloc_sz[j], BPU_MEM_INVALIDATE);
    }
}

/* ------------------------------------------------------------------ */
/* public API                                                          */
/* ------------------------------------------------------------------ */

/* Each configured BPU task holds one task-data buffer per core (4 fds on
 * S600), so a 900-task budget needs a larger RLIMIT_NOFILE than the common
 * 1024 default.  Raise the soft limit once per process (never above the hard
 * limit); failure is non-fatal, the budget still protects hb_bpu_task_alloc. */
static void runtime_raise_nofile(void)
{
#if defined(RLIMIT_NOFILE)
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0)
        return;
    rlim_t want = (rlim_t)S600_MAX_TASKS * 4u + 1024u;
    if (rl.rlim_cur >= want)
        return;
    rlim_t target = want;
    if (rl.rlim_max != RLIM_INFINITY && target > rl.rlim_max)
        target = rl.rlim_max;
    if (target <= rl.rlim_cur)
        return;
    rl.rlim_cur = target;
    if (setrlimit(RLIMIT_NOFILE, &rl) != 0) {
        fprintf(stderr, "s600: warning: setrlimit(RLIMIT_NOFILE, %llu) failed; "
                        "the per-task fd usage (4/task) may limit the effective "
                        "task budget below %d\n",
                (unsigned long long)target, S600_MAX_TASKS);
    }
#endif
}

s600_ctx *s600_open(void)
{
    s600_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        fprintf(stderr, "s600_open: out of memory\n");
        return NULL;
    }
    runtime_raise_nofile();
    ctx->magic = S600_CTX_MAGIC;
    return ctx;
}

void s600_reset(s600_ctx *ctx)
{
    if (!ctx_valid(ctx))
        return;
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        if (ctx->sessions[i]) {
            session_free(ctx, ctx->sessions[i]);
            ctx->sessions[i] = NULL;
        }
    }
    ctx->nsessions = 0;
    /* Force the next run to re-copy the active kernel image, in case the
     * caller changed kernel image bytes in place and called reset(). */
    g_shared_image.active_src = NULL;
    g_shared_image.active_len = 0;
}

void s600_close(s600_ctx *ctx)
{
    if (!ctx)
        return;
    if (ctx->magic == S600_CTX_MAGIC) {
        for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
            if (ctx->sessions[i]) {
                session_free(ctx, ctx->sessions[i]);
                ctx->sessions[i] = NULL;
            }
        }
        ctx->nsessions = 0;
        if (ctx->core_ok) {
            hb_bpu_core_close(ctx->core);
            ctx->core_ok = 0;
        }
        /* Shared image is process-wide and intentionally kept until process
         * exit; clearing the active marker only forces a recopy next run. */
        g_shared_image.active_src = NULL;
        g_shared_image.active_len = 0;
        ctx->magic = 0;
    }
    free(ctx);
}

int s600_get_cache_stats(s600_ctx *ctx, s600_cache_stats_t *stats)
{
    if (!stats) {
        fprintf(stderr, "s600_get_cache_stats: stats is NULL\n");
        return -1;
    }
    memset(stats, 0, sizeof(*stats));
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_get_cache_stats: invalid context (NULL or closed)\n");
        return -1;
    }
    *stats = ctx->stats;
    stats->nsessions = ctx->nsessions;
    stats->ntasks = ctx->ntasks;
    return 0;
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
    if (shared_image_activate(k, who) != 0)
        return -1;
    s600_session *s = get_session_copy(ctx, k, &ki, who);
    if (!s)
        return -1;
    if (s->nbindings < 1) {
        fprintf(stderr, "%s: internal error: copy session has no binding\n", who);
        return -1;
    }
    if (upload_copy_inputs(s, inputs, ninputs, who) != 0)
        return -1;
    if (process_loop(ctx, s->bindings[0].task, iters, out_us, who) != 0)
        return -1;
    invalidate_first_out(s);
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

static int validate_ext_args(const s600_kernel_t *k, const kinfo_t *ki,
                             void *const *bufs, size_t nbufs, const char *who)
{
    if (!ki->nbuf)
        return 0;
    if (!bufs) {
        fprintf(stderr, "%s: bufs is NULL with %zu buffers\n", who, ki->nbuf);
        return -1;
    }
    if (nbufs < ki->nbuf) {
        fprintf(stderr, "%s: nbufs %zu smaller than needed %zu\n",
                who, nbufs, ki->nbuf);
        return -1;
    }
    for (size_t i = 0; i < k->nbufs; ++i) {
        uint32_t idx = k->bufs[i].idx;
        if (!bufs[idx]) {
            fprintf(stderr, "%s: bufs[%u] is NULL\n", who, idx);
            return -1;
        }
    }
    return 0;
}

static int run_ext_impl(s600_ctx *ctx, const s600_kernel_t *k,
                        void *const *bufs, size_t nbufs,
                        int use_masks, uint64_t clean_mask,
                        uint64_t invalidate_mask_bits,
                        double *time_us, const char *who)
{
    kinfo_t ki;

    if (time_us)
        *time_us = 0.0;
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "%s: invalid context (NULL or closed)\n", who);
        return -1;
    }
    if (scan_kernel(k, &ki, who) != 0)
        return -1;
    if (validate_ext_args(k, &ki, bufs, nbufs, who) != 0)
        return -1;
    if (ensure_core(ctx, who) != 0)
        return -1;
    if (shared_image_activate(k, who) != 0)
        return -1;
    s600_session *s = session_find(ctx, SESSION_EXT, k, &ki);
    if (!s) {
        ctx->stats.misses++;
        s = session_create(ctx, k, &ki, SESSION_EXT, bufs, who);
        if (!s)
            return -1;
    }
    s600_binding *b = get_ext_binding(ctx, s, k, &ki, bufs, who);
    if (!b)
        return -1;

    if (use_masks)
        clean_ext_mask(s, b, clean_mask);
    else
        clean_ext_all(s, b);

    if (process_loop(ctx, b->task, 1, time_us, who) != 0)
        return -1;

    if (use_masks)
        invalidate_mask(s, b, invalidate_mask_bits);
    else
        invalidate_all_out(s, b);
    return 0;
}

int s600_run_ext(s600_ctx *ctx, const s600_kernel_t *k,
                 void *const *bufs, size_t nbufs, double *time_us)
{
    return run_ext_impl(ctx, k, bufs, nbufs, 0, 0, 0, time_us,
                        "s600_run_ext");
}

int s600_run_ext_ex(s600_ctx *ctx, const s600_kernel_t *k,
                    void *const *bufs, size_t nbufs,
                    uint64_t clean_mask, uint64_t invalidate_mask_bits,
                    double *time_us)
{
    return run_ext_impl(ctx, k, bufs, nbufs, 1, clean_mask,
                        invalidate_mask_bits, time_us, "s600_run_ext_ex");
}
