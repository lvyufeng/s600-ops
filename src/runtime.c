/* s600 runtime: assemble blob+image in memory and submit a BPU task directly
 * through libbpu.  No hbdk/hbm, no file I/O.
 *
 * The sequence mirrors tools/mk_run.cpp of the research repo:
 *   alloc buffers -> load inputs -> alloc image + memcpy -> patch blob copy
 *   -> cache CLEAN -> task_alloc(TASK_TYPE_SYNC) -> task_pt_config
 *   -> core_open(1 << core_index, CHOOSE_BY_CAP) -> core_process
 *      (one ctx per core; s600_open() binds core0, s600_open_on_core(i)/
 *       s600_open_multi() bind each core with its own SMMU/IOVA domain)
 *   -> cache INVALIDATE output -> copy to caller.
 *
 * Resource reuse (ctx cache):
 *   - the BPU core handle is opened lazily once per ctx and kept until
 *     s600_close() (core_open is the expensive part: seconds on the board);
 *     each ctx is bound to one core index, so its session patches use that
 *     core's device/host IOVA (each BPU core has its own SMMU);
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

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <sys/resource.h>
#endif

#define S600_CTX_MAGIC 0x53363030u /* "S600" */

#if S600_MAX_CORES < 1
#error "S600_MAX_CORES must be >= 1"
#endif
#if S600_MAX_SESSIONS < 1
#error "S600_MAX_SESSIONS must be >= 1"
#endif
#if S600_MAX_BINDINGS < 1
#error "S600_MAX_BINDINGS must be >= 1"
#endif
#if S600_MAX_TASKS < 1
#error "S600_MAX_TASKS must be >= 1"
#endif
#if S600_MAX_INFLIGHT < 1
#error "S600_MAX_INFLIGHT must be >= 1"
#endif

/* Hardware/queue limit observed on S600 with libbpu 2.2.15: the per-core
 * TRIG_TASK queue accepts 64 tasks; the 65th hb_bpu_core_process() returns
 * BPU_INVAL (-2).  Keep a margin below 64 and never let a compile-time
 * override push the effective in-flight limit above the safe value. */
#define S600_HW_QUEUE_DEPTH 64u
#define S600_SAFE_INFLIGHT 56u

/* Automatic stale-EXT-binding IOVA validation level (see binding_iova_stale):
 *   2 (default): compare the patched IOVA for every unique (buffer, DEV/HOST)
 *                patch pair - catches device and host IOVA changes separately.
 *   1: one libbpu mapping lookup per buffer (DEV if the buffer has a DEV
 *      patch, else HOST); lower host overhead for hot async enqueue paths.
 *   0: disable automatic validation; callers MUST call s600_purge_bindings()
 *      before freeing BPU buffers that were passed to the EXT API.
 * Runtime-only build knob: -DS600_BINDING_IOVA_CHECK=0/1/2. */
#ifndef S600_BINDING_IOVA_CHECK
#define S600_BINDING_IOVA_CHECK 2
#endif
#if S600_BINDING_IOVA_CHECK < 0 || S600_BINDING_IOVA_CHECK > 2
#error "S600_BINDING_IOVA_CHECK must be 0, 1 or 2"
#endif
#define S600_INFLIGHT_LIMIT     ((uint32_t)(S600_MAX_INFLIGHT) < S600_SAFE_INFLIGHT ? \
     (uint32_t)(S600_MAX_INFLIGHT) : S600_SAFE_INFLIGHT)
#if S600_COPY_RING_SLOTS < 1
#error "S600_COPY_RING_SLOTS must be >= 1"
#endif
#if S600_ARENA_ALIGN < 4 || (S600_ARENA_ALIGN & (S600_ARENA_ALIGN - 1)) != 0
#error "S600_ARENA_ALIGN must be a power of two >= 4"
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
    uint32_t off;       /* byte offset in shared image arena/base */
    int legacy;         /* 1: base-0 single-image path */
    uint32_t slot_idx;  /* arena slot index when !legacy */
} image_place_t;

struct s600_session;
typedef struct s600_blob_chunk {
    struct s600_blob_chunk *next;
    uint8_t *base;     /* BPU allocation base (host mapping) */
    size_t cap;        /* total bytes in base */
    size_t used;       /* bump offset for next slice */
} s600_blob_chunk;

typedef struct {
    void **ext_ptrs;    /* EXT: snapshot of caller pointers by idx; COPY: NULL */
    struct s600_session *owner; /* session owning this binding's pooled blob */
    uint8_t *blob_copy;
    hb_bpu_task_t task;
    int task_ok;
    int inflight;       /* 1 while an async job owns this task handle */
    uint32_t pins;      /* live graph nodes pinning this cached binding */
    uint64_t id;        /* stable id, used to find the binding on completion */
    uint64_t last_used; /* LRU stamp within session/ctx */
    uint32_t blob_cap;  /* allocated bytes in blob_copy */
    uint32_t ext_cap;   /* allocated entries in ext_ptrs */
    int blob_pooled;    /* 1: blob_copy is a slice of owner's BPU pool */
    uint64_t cache_bits;/* bit j: buffer j needs cache maintenance (cacheable
                         * or unknown); 0: BPU_NON_CACHEABLE (flag 0) */
} s600_binding;

/* One unique (buffer, patch-kind) pair whose patched value depends on the
 * buffer's BPU IOVA mapping.  Cached EXT bindings validate these against the
 * current hb_bpu_mem_device_iova()/hb_bpu_mem_host_iova() mappings so a
 * caller that hb_bpu_mem_free()s and reallocates the same CPU VA at a new IOVA
 * cannot silently reuse a stale binding.  The expected value is read back
 * from the binding's patched blob at `.off` (written by patch_binding_blob). */
typedef struct {
    uint32_t off;   /* first patch offset in blob_copy (8-byte IOVA value) */
    uint32_t buf;   /* buffer index */
    uint8_t kind;   /* S600_PATCH_DEV or S600_PATCH_HOST */
} s600_iova_check;

typedef struct s600_session {
    int mode;
    int copy_slot;     /* COPY: ring slot 0..S600_COPY_RING_SLOTS-1; EXT: 0 */

    /* Kernel identity used for cache lookup (shallow key). */
    const uint8_t *blob;
    size_t blob_len;
    const uint8_t *kimage;
    size_t image_len;
    const s600_buf_desc_t *bufs;
    size_t nbufs_k;
    const s600_patch_t *patches;
    size_t npatches_k;
    const s600_reloc_t *reloc;
    size_t nreloc_k;
    uint64_t kernel_hash; /* content fingerprint of the kernel (see kernel_content_hash) */
    uint32_t image_off;   /* byte offset of this kernel's image in shared arena */
    int image_legacy;     /* 1: legacy base-0 single-image path */
    uint32_t slot_idx;    /* arena slot index when !image_legacy */
    uint32_t core_index;  /* BPU core this session's bindings are patched for */
    uint64_t last_used;   /* LRU stamp within ctx */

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

    /* Binding blobs are pooled in a few larger BPU allocations instead of
     * one hb_bpu_mem_alloc() per binding.  The S600 process has a hard limit
     * of 2048 BPU memory/IOMMU mappings; per-binding blobs would cap total
     * bindings across all cores at <2048, defeating independent per-core
     * task budgets.  Slices are fixed-stride and recycled via blob_free. */
    s600_iova_check *iova_checks; /* EXT: unique (buf, DEV/HOST) patch checks */
    size_t niova_checks;

    uint32_t blob_stride;
    s600_blob_chunk *blob_chunks;
    s600_blob_chunk *blob_cur;
    void *blob_free;    /* singly-linked list of free slices */
} s600_session;

#define S600_STREAM_MAGIC 0x53365054u /* "S6PT" */
#define S600_JOB_MAGIC    0x53364A42u /* "S6JB" */

struct s600_stream {
    uint32_t magic;
    s600_ctx *ctx;
    uint64_t last_seq; /* last global submission sequence assigned to this stream */
    uint64_t pending;  /* async jobs of this stream not yet completed */
    s600_stream *next;
};

struct s600_event;
struct s600_graph;
struct s600_copy_job;

typedef struct {
    uint32_t off;
    uint32_t width;
    uint64_t value;
} s600_graph_scalar;

typedef struct {
    const s600_kernel_t *kernel;
    void **bufs;          /* copied pointer array */
    size_t nbufs;
    uint64_t clean_mask;
    uint64_t invalidate_mask;
    uint64_t retarget_mask; /* bits of args allowed to change per launch */
    s600_graph_scalar *scalars;
    size_t nscalars;
    size_t scalar_cap;
    int scalar_dirty;
    s600_session *session;/* pinned EXT session */
    uint64_t binding_id;  /* pinned binding id within session */
    kinfo_t ki;
    int pinned;
    int dirty;            /* an arg changed after finalize; retarget at launch */
    uint64_t dirty_mask;  /* which arg indices changed since last retarget */
    int is_copy;          /* 1: DMA copy node, kernel/session unused */
    void *copy_dst;
    const void *copy_src;
    size_t copy_bytes;
} s600_graph_node;

struct s600_graph {
    uint32_t magic;
    s600_ctx *ctx;        /* NULL after reset/purge/close invalidation */
    struct s600_graph *next;
    s600_graph_node *nodes;
    size_t nnodes;
    size_t cap;
    int finalized;
    uint64_t pending;     /* launched BPU jobs not yet completed */
    int has_copy;         /* graph contains at least one copy node */
    int last_error;
};

typedef struct s600_job {
    uint32_t magic;
    struct s600_job *next;
    uint64_t seq;              /* global ctx submission sequence (1-based) */
    s600_stream *stream;       /* owning stream */
    s600_session *session;     /* session owning the task (kept alive while inflight) */
    uint64_t binding_id;       /* s600_binding.id at submit time */
    hb_bpu_task_t task;        /* task handle */
    int is_copy;               /* 1: copy-path job, 0: ext-path job */
    uint64_t invalidate_mask;  /* ext: post-completion INVALIDATE mask */
    void *copy_out;            /* copy: caller output buffer */
    size_t copy_out_size;      /* copy: bytes caller can accept */
    uint64_t copy_out_buf_sz;  /* copy: OUT buffer size at submit time */
    int image_legacy;          /* image placement at submit time */
    uint32_t slot_idx;         /* arena slot index at submit time */
    struct s600_graph *graph;  /* non-NULL for graph-launched jobs */
} s600_job;

/* Small direct-mapped cache of kernel validation results (scan_kernel()).
 * The kernel identity tuple below is the same key the session cache uses;
 * every call to a run API used to re-walk all buffer/patch/reloc tables and
 * calloc/free a presence bitmap even when the session was a cache hit. */
#define S600_KINFO_CACHE 32
typedef struct {
    int valid;
    const uint8_t *blob;
    size_t blob_len;
    const uint8_t *image;
    size_t image_len;
    const s600_buf_desc_t *bufs;
    size_t nbufs;
    const s600_patch_t *patches;
    size_t npatches;
    const s600_reloc_t *reloc;
    size_t nreloc;
    kinfo_t ki;
} s600_kinfo_cache_t;

struct s600_ctx {
    uint32_t magic;
    uint32_t core_index; /* logical BPU core 0..S600_MAX_CORES-1 */
    hb_bpu_core_t core;
    int core_ok;
    s600_session *sessions[S600_MAX_SESSIONS];
    uint32_t nsessions;
    uint32_t ntasks; /* live task handles across all sessions */
    uint64_t clock;
    s600_cache_stats_t stats;

    /* Async submission state: one ordered FIFO for the ctx. */
    s600_stream default_stream; /* implicit stream used by sync APIs */
    s600_stream *streams;       /* list of user-created streams (not default) */
    s600_job *jobs_head;
    s600_job *jobs_tail;
    uint64_t next_seq;
    uint64_t drained_seq;
    uint32_t ninflight;
    uint64_t next_binding_id;
    s600_kinfo_cache_t kinfo_cache[S600_KINFO_CACHE];
    s600_job *job_free; /* recycled async job descriptors */

    /* Event / copy completion state (cross-thread wait support). */
    pthread_mutex_t sync_mu;
    pthread_cond_t sync_cv;
    pthread_t owner_thread;
    int owner_valid;

    /* Device copy engine: per-ctx worker + FIFO of DMA jobs. */
    pthread_t copy_thread;
    int copy_thread_started;
    int copy_stop;
    struct s600_copy_job *copy_head;
    struct s600_copy_job *copy_tail;
    uint64_t copy_issued;       /* jobs queued so far */
    uint64_t copy_done;         /* jobs completed (in order) */
    uint64_t copy_errors;       /* cumulative failed jobs */
    uint64_t copy_last_fail_seq;/* copy_done value of last failed job */

    /* Live graphs bound to this ctx (invalidated by reset/purge/close). */
    struct s600_graph *graphs;
    struct s600_graph *capture_graph; /* non-NULL while graph capture active */
};

/* Process-wide packed image arena.  The BPU firmware latches the image
 * mapping base of the process; image code is position-dependent, so each
 * kernel image gets a fixed slot inside this one allocation and its reloc
 * table is applied for that slot offset.  All tasks reference the same image
 * base, so different kernels can be queued back-to-back without draining.
 * Kernels with reloc == NULL use the legacy path: their image is copied to
 * base offset 0 (after draining in-flight tasks) and all arena slots are
 * marked invalid; reloading an arena slot on a later session hit refreshes it
 * in place. */
typedef struct {
    int valid;
    uint32_t off;       /* byte offset in shared image */
    uint32_t size;      /* aligned bytes reserved at off */
    const uint8_t *image;
    size_t image_len;
    const uint8_t *blob;
    size_t blob_len;
    const s600_reloc_t *reloc;
    size_t nreloc;
    uint64_t hash;
    uint32_t inflight;  /* tasks currently queued using this slot */
} s600_arena_slot_t;

typedef struct {
    int state; /* 0 = uninitialised, 1 = ready, -1 = failed */
    void *base;
    uint64_t dev[S600_MAX_CORES];
    uint64_t host[S600_MAX_CORES];
    size_t size;
    /* Legacy (reloc == NULL) image at base offset 0. */
    int legacy_active;
    const uint8_t *active_src;
    size_t active_len;
    size_t legacy_bytes;
    uint32_t legacy_inflight;
    /* Arena slots (bump-allocated; slots are never moved or reused). */
    s600_arena_slot_t *slots;
    size_t nslots;
    size_t cap_slots;
    uint32_t next_off;
} s600_shared_image_t;

static s600_shared_image_t g_shared_image;
/* Serialises image arena metadata/publication across contexts and threads.
 * Normal arena hits are revalidated under this lock; slot table reallocation
 * and legacy base-0 writes also happen under it. */
static pthread_mutex_t g_image_lock = PTHREAD_MUTEX_INITIALIZER;

/* Number of async tasks in flight across all ctxs in this process.  Multiple
 * core-bound contexts may have tasks in flight in parallel; image writes that
 * would overwrite shared data (legacy base-0, stale slot refresh) still check
 * this counter and refuse/cross-drain conservatively. */
static uint64_t g_inflight_total;
static uint64_t g_live_tasks;       /* process-wide live hb_bpu task handles */

/* ------------------------------------------------------------------ */
/* Unified BPU memory manager                                          */
/* ------------------------------------------------------------------ */
/* All runtime-owned BPU allocations and s600_mem_alloc() blocks are tracked
 * by one process-wide manager.  Freed blocks enter a bounded reuse pool by
 * default; s600_mem_purge_pool() returns them to libbpu.  Per-category
 * accounting covers weights/KV/activations/tables allocated through the
 * public API (TAE/own pools that still call hb_bpu_mem_alloc directly are not
 * tracked until they migrate). */
#ifndef S600_MEM_POOL_LIMIT
#define S600_MEM_POOL_LIMIT (16u * 1024u * 1024u)
#endif
#define S600_MEM_POOL_MAX_BLOCKS 256u

typedef struct {
    void *ptr;
    size_t bytes;
    uint32_t flags;
    uint8_t cat;
    uint8_t pooled; /* 1: owned by manager but free in reuse pool */
} s600_mem_rec;

static pthread_mutex_t g_mem_lock = PTHREAD_MUTEX_INITIALIZER;
static s600_mem_rec *g_mem_recs;
static size_t g_mem_nrecs;
static size_t g_mem_cap;
static s600_mem_stats_t g_mem_stats = {
    .pool_limit_bytes = S600_MEM_POOL_LIMIT,
};

static void mem_update_peaks_locked(uint8_t cat)
{
    if (g_mem_stats.in_use_bytes > g_mem_stats.peak_in_use_bytes)
        g_mem_stats.peak_in_use_bytes = g_mem_stats.in_use_bytes;
    if (g_mem_stats.mapped_bytes > g_mem_stats.peak_mapped_bytes)
        g_mem_stats.peak_mapped_bytes = g_mem_stats.mapped_bytes;
    if (cat < S600_MEM_CAT_COUNT) {
        uint64_t cur = g_mem_stats.cat[cat].in_use_bytes +
                       g_mem_stats.cat[cat].pooled_bytes;
        if (cur > g_mem_stats.cat[cat].peak_bytes)
            g_mem_stats.cat[cat].peak_bytes = cur;
    }
}

static s600_mem_rec *mem_find_locked(const void *ptr)
{
    for (size_t i = 0; i < g_mem_nrecs; ++i) {
        if (g_mem_recs[i].ptr == ptr)
            return &g_mem_recs[i];
    }
    return NULL;
}

static void mem_remove_locked(size_t idx)
{
    if (idx != g_mem_nrecs - 1)
        g_mem_recs[idx] = g_mem_recs[g_mem_nrecs - 1];
    g_mem_nrecs--;
}

/* Return one pooled record to libbpu.  Caller holds g_mem_lock. */
static void mem_evict_one_locked(size_t idx)
{
    s600_mem_rec r = g_mem_recs[idx];
    mem_remove_locked(idx);
    if (r.bytes <= g_mem_stats.pooled_bytes)
        g_mem_stats.pooled_bytes -= r.bytes;
    else
        g_mem_stats.pooled_bytes = 0;
    if (r.bytes <= g_mem_stats.mapped_bytes)
        g_mem_stats.mapped_bytes -= r.bytes;
    else
        g_mem_stats.mapped_bytes = 0;
    if (r.cat < S600_MEM_CAT_COUNT) {
        if (r.bytes <= g_mem_stats.cat[r.cat].pooled_bytes)
            g_mem_stats.cat[r.cat].pooled_bytes -= r.bytes;
        else
            g_mem_stats.cat[r.cat].pooled_bytes = 0;
    }
    g_mem_stats.n_pool_frees++;
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)r.ptr);
}

static void mem_evict_all_pool_locked(void)
{
    for (size_t i = g_mem_nrecs; i > 0; --i) {
        if (g_mem_recs[i - 1].pooled)
            mem_evict_one_locked(i - 1);
    }
}

static int mem_evict_until_fits_locked(uint64_t bytes)
{
    while (g_mem_stats.limit_bytes &&
           g_mem_stats.mapped_bytes + bytes > g_mem_stats.limit_bytes) {
        size_t idx = SIZE_MAX;
        for (size_t i = 0; i < g_mem_nrecs; ++i) {
            if (g_mem_recs[i].pooled) {
                idx = i;
                break;
            }
        }
        if (idx == SIZE_MAX)
            break;
        mem_evict_one_locked(idx);
    }
    return (g_mem_stats.limit_bytes == 0 ||
            g_mem_stats.mapped_bytes + bytes <= g_mem_stats.limit_bytes) ? 0 : -1;
}

static void *mem_alloc_internal(size_t bytes, uint32_t flags, uint8_t cat)
{
    if (bytes == 0) {
        fprintf(stderr, "s600_mem_alloc: bytes must be > 0\n");
        return NULL;
    }
    if (cat >= S600_MEM_CAT_COUNT) {
        fprintf(stderr, "s600_mem_alloc: invalid category %u\n", (unsigned)cat);
        return NULL;
    }
    pthread_mutex_lock(&g_mem_lock);
    if ((uint64_t)bytes > UINT64_MAX - g_mem_stats.mapped_bytes) {
        pthread_mutex_unlock(&g_mem_lock);
        fprintf(stderr, "s600_mem_alloc: size overflow (%zu bytes)\n", bytes);
        return NULL;
    }
    /* 1) reuse the smallest pooled block that satisfies the request */
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < g_mem_nrecs; ++i) {
        s600_mem_rec *r = &g_mem_recs[i];
        if (!r->pooled || r->flags != flags || r->bytes < bytes)
            continue;
        if (best == SIZE_MAX || r->bytes < g_mem_recs[best].bytes)
            best = i;
    }
    if (best != SIZE_MAX) {
        s600_mem_rec *r = &g_mem_recs[best];
        uint64_t actual = (uint64_t)r->bytes;
        if (actual <= g_mem_stats.pooled_bytes)
            g_mem_stats.pooled_bytes -= actual;
        else
            g_mem_stats.pooled_bytes = 0;
        if (r->cat < S600_MEM_CAT_COUNT) {
            if (actual <= g_mem_stats.cat[r->cat].pooled_bytes)
                g_mem_stats.cat[r->cat].pooled_bytes -= actual;
            else
                g_mem_stats.cat[r->cat].pooled_bytes = 0;
        }
        r->pooled = 0;
        r->cat = cat;
        g_mem_stats.in_use_bytes += actual;
        g_mem_stats.total_alloc_bytes += actual;
        g_mem_stats.n_allocs++;
        g_mem_stats.n_reuses++;
        g_mem_stats.cat[cat].in_use_bytes += actual;
        g_mem_stats.cat[cat].n_allocs++;
        mem_update_peaks_locked(cat);
        void *ptr = r->ptr;
        pthread_mutex_unlock(&g_mem_lock);
        return ptr;
    }
    /* 2) enforce the mapped-bytes limit by dropping pooled blocks first */
    if (mem_evict_until_fits_locked((uint64_t)bytes) != 0) {
        g_mem_stats.n_oom++;
        fprintf(stderr, "s600_mem_alloc: OOM: request %zu bytes (cat=%u flags=0x%x) "
                        "would exceed limit %llu (in_use=%llu pooled=%llu)\n",
                bytes, (unsigned)cat, flags,
                (unsigned long long)g_mem_stats.limit_bytes,
                (unsigned long long)g_mem_stats.in_use_bytes,
                (unsigned long long)g_mem_stats.pooled_bytes);
        pthread_mutex_unlock(&g_mem_lock);
        return NULL;
    }
    if (g_mem_nrecs == g_mem_cap) {
        size_t ncap = g_mem_cap ? g_mem_cap * 2u : 64u;
        s600_mem_rec *nr = realloc(g_mem_recs, ncap * sizeof(*nr));
        if (!nr) {
            g_mem_stats.n_oom++;
            fprintf(stderr, "s600_mem_alloc: out of host memory for tracking table\n");
            pthread_mutex_unlock(&g_mem_lock);
            return NULL;
        }
        g_mem_recs = nr;
        g_mem_cap = ncap;
    }
    bpu_addr_t a = hb_bpu_mem_alloc((uint64_t)bytes, flags);
    if (!a) {
        g_mem_stats.n_oom++;
        fprintf(stderr, "s600_mem_alloc: hb_bpu_mem_alloc(%zu, 0x%x) failed "
                        "(cat=%u in_use=%llu pooled=%llu limit=%llu)\n",
                bytes, flags, (unsigned)cat,
                (unsigned long long)g_mem_stats.in_use_bytes,
                (unsigned long long)g_mem_stats.pooled_bytes,
                (unsigned long long)g_mem_stats.limit_bytes);
        pthread_mutex_unlock(&g_mem_lock);
        return NULL;
    }
    s600_mem_rec *r = &g_mem_recs[g_mem_nrecs++];
    r->ptr = (void *)(uintptr_t)a;
    r->bytes = bytes;
    r->flags = flags;
    r->cat = cat;
    r->pooled = 0;
    g_mem_stats.in_use_bytes += bytes;
    g_mem_stats.mapped_bytes += bytes;
    g_mem_stats.total_alloc_bytes += bytes;
    g_mem_stats.n_allocs++;
    g_mem_stats.cat[cat].in_use_bytes += bytes;
    g_mem_stats.cat[cat].n_allocs++;
    mem_update_peaks_locked(cat);
    pthread_mutex_unlock(&g_mem_lock);
    return (void *)(uintptr_t)a;
}

void *s600_mem_alloc(size_t bytes, uint32_t flags, s600_mem_category_t cat)
{
    return mem_alloc_internal(bytes, flags, (uint8_t)cat);
}

int s600_mem_free(void *ptr)
{
    if (!ptr) {
        fprintf(stderr, "s600_mem_free: NULL pointer\n");
        return -1;
    }
    pthread_mutex_lock(&g_mem_lock);
    s600_mem_rec *r = mem_find_locked(ptr);
    if (!r || r->pooled) {
        pthread_mutex_unlock(&g_mem_lock);
        fprintf(stderr, "s600_mem_free: %p was not allocated by s600_mem_alloc "
                        "(use hb_bpu_mem_free for raw libbpu allocations)\n", ptr);
        return -1;
    }
    size_t bytes = r->bytes;
    uint8_t cat = r->cat;
    uint32_t flags = r->flags;
    if ((uint64_t)bytes > g_mem_stats.in_use_bytes)
        g_mem_stats.in_use_bytes = 0;
    else
        g_mem_stats.in_use_bytes -= bytes;
    if (cat < S600_MEM_CAT_COUNT) {
        if ((uint64_t)bytes > g_mem_stats.cat[cat].in_use_bytes)
            g_mem_stats.cat[cat].in_use_bytes = 0;
        else
            g_mem_stats.cat[cat].in_use_bytes -= bytes;
    }
    g_mem_stats.total_free_bytes += bytes;
    g_mem_stats.n_frees++;
    int can_pool = g_mem_stats.pool_limit_bytes >= bytes &&
                   g_mem_stats.pooled_bytes + bytes <= g_mem_stats.pool_limit_bytes;
    if (can_pool) {
        /* Count pooled blocks to bound tracking-table growth. */
        size_t np = 0;
        for (size_t i = 0; i < g_mem_nrecs; ++i)
            if (g_mem_recs[i].pooled)
                np++;
        can_pool = np < S600_MEM_POOL_MAX_BLOCKS;
    }
    if (can_pool) {
        r->pooled = 1;
        g_mem_stats.pooled_bytes += bytes;
        if (cat < S600_MEM_CAT_COUNT)
            g_mem_stats.cat[cat].pooled_bytes += bytes;
        pthread_mutex_unlock(&g_mem_lock);
        return 0;
    }
    (void)flags;
    mem_remove_locked((size_t)(r - g_mem_recs));
    if ((uint64_t)bytes <= g_mem_stats.mapped_bytes)
        g_mem_stats.mapped_bytes -= bytes;
    else
        g_mem_stats.mapped_bytes = 0;
    pthread_mutex_unlock(&g_mem_lock);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ptr);
    return 0;
}

int s600_mem_set_limit(uint64_t bytes)
{
    pthread_mutex_lock(&g_mem_lock);
    g_mem_stats.limit_bytes = bytes;
    pthread_mutex_unlock(&g_mem_lock);
    return 0;
}

int s600_mem_set_pool_limit(uint64_t bytes)
{
    pthread_mutex_lock(&g_mem_lock);
    g_mem_stats.pool_limit_bytes = bytes;
    while (g_mem_stats.pooled_bytes > bytes) {
        size_t idx = SIZE_MAX;
        for (size_t i = 0; i < g_mem_nrecs; ++i) {
            if (g_mem_recs[i].pooled) {
                idx = i;
                break;
            }
        }
        if (idx == SIZE_MAX)
            break;
        mem_evict_one_locked(idx);
    }
    pthread_mutex_unlock(&g_mem_lock);
    return 0;
}

int s600_mem_purge_pool(void)
{
    pthread_mutex_lock(&g_mem_lock);
    mem_evict_all_pool_locked();
    pthread_mutex_unlock(&g_mem_lock);
    return 0;
}

int s600_mem_stats(s600_mem_stats_t *stats)
{
    if (!stats) {
        fprintf(stderr, "s600_mem_stats: stats is NULL\n");
        return -1;
    }
    pthread_mutex_lock(&g_mem_lock);
    *stats = g_mem_stats;
    pthread_mutex_unlock(&g_mem_lock);
    return 0;
}

static uint64_t inflight_total_load(void)
{
    return __atomic_load_n(&g_inflight_total, __ATOMIC_RELAXED);
}

static int ctx_drain_one(s600_ctx *ctx);
static int ctx_drain_all(s600_ctx *ctx);
static int ctx_drain_until_seq(s600_ctx *ctx, uint64_t seq);
static int ctx_wait_copies_upto(s600_ctx *ctx, uint64_t target, const char *who);
static void ctx_note_owner(s600_ctx *ctx);
static void ctx_invalidate_graphs(s600_ctx *ctx);
static void graph_job_done(struct s600_graph *g);
static int graph_capture_record(s600_ctx *ctx, const s600_kernel_t *k,
                                void *const *bufs, size_t nbufs,
                                uint64_t clean_mask, uint64_t invalidate_mask);

static size_t arena_align_up(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static uint64_t arena_mix64(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static uint64_t arena_kernel_hash(const s600_kernel_t *k)
{
    /* Word-wise FNV-1a is not enough here: image templates differ only in a
     * few high bytes and that construction collides on real VPU images
     * (e.g. exp2 vs sinpi at n=32/512).  Use a SplitMix64-style avalanche per
     * word so any changed byte changes the fingerprint.  Computed only when a
     * new kernel tuple is first seen (session miss/refresh), not on the hot
     * path. */
    uint64_t h = 0x243f6a8885a308d3ull;
    const uint8_t *p = k->image;
    size_t n = p ? k->image_len : 0u;
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = arena_mix64(h ^ w) + 0x9e3779b97f4a7c15ull;
    }
    if (i < n) {
        uint64_t w = 0;
        for (size_t b = 0; i < n; ++i, ++b)
            w |= (uint64_t)p[i] << (8u * b);
        h = arena_mix64(h ^ w);
    }
    h = arena_mix64(h ^ (uint64_t)n);
    for (size_t r = 0; k->reloc && r < k->nreloc; ++r) {
        uint64_t e = (uint64_t)k->reloc[r].off |
                     ((uint64_t)k->reloc[r].kind << 32);
        h = arena_mix64(h ^ e);
    }
    return h ? h : 1u;
}

/* Fast 4-lane content hash used to validate cached sessions on a hit. */
static uint64_t kernel_hash_bytes(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t i = 0;
    uint64_t h1 = h ^ 0x243f6a8885a308d3ull;
    uint64_t h2 = h ^ 0x13198a2e03707344ull;
    uint64_t h3 = h ^ 0xa4093822299f31d0ull;
    uint64_t h4 = h ^ 0x082efa98ec4e6c89ull;
    for (; i + 32 <= n; i += 32) {
        uint64_t a, b, c, d;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + i + 8, 8);
        memcpy(&c, p + i + 16, 8);
        memcpy(&d, p + i + 24, 8);
        h1 = (h1 ^ a) * 0x9e3779b97f4a7c15ull;
        h1 ^= h1 >> 29;
        h2 = (h2 ^ b) * 0xc2b2ae3d27d4eb4full;
        h2 ^= h2 >> 31;
        h3 = (h3 ^ c) * 0x165667b19e3779f9ull;
        h3 ^= h3 >> 27;
        h4 = (h4 ^ d) * 0x85ebca77c2b2ae63ull;
        h4 ^= h4 >> 33;
    }
    uint64_t hh = h1 ^ (h2 << 1) ^ (h3 << 2) ^ (h4 << 3);
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        hh = arena_mix64(hh ^ w);
    }
    if (i < n) {
        uint64_t w = 0;
        for (size_t b = 0; i < n; ++i, ++b)
            w |= (uint64_t)p[i] << (8u * b);
        hh = arena_mix64(hh ^ w);
    }
    return arena_mix64(hh ^ (uint64_t)n);
}

/* Content fingerprint of a kernel template, used on session hits so that a
 * caller freeing and reallocating kernel image/blob/patches/reloc at the same
 * addresses with different content cannot accidentally reuse an old session
 * (tae w8 per-weight compact kernels are the motivating case).  Image bytes
 * are included up to S600_SESSION_HASH_MAX; larger images hash metadata,
 * blob and tables plus a head/tail sample, so their image storage must remain
 * stable while cached (documented). */
static uint64_t kernel_content_hash(const s600_kernel_t *k)
{
    if (!k)
        return 1;
    uint64_t h = 0x6a09e667f3bcc909ull;
    size_t ilen = k->image_len, blen = k->blob_len;
    h = kernel_hash_bytes(h, &ilen, sizeof(ilen));
    h = kernel_hash_bytes(h, &blen, sizeof(blen));
    h = kernel_hash_bytes(h, &k->nbufs, sizeof(k->nbufs));
    h = kernel_hash_bytes(h, &k->npatches, sizeof(k->npatches));
    h = kernel_hash_bytes(h, &k->nreloc, sizeof(k->nreloc));
    if (k->image && ilen) {
        if (ilen <= (size_t)S600_SESSION_HASH_MAX) {
            h = kernel_hash_bytes(h, k->image, ilen);
        } else {
            size_t s = ilen < 64u ? ilen : 64u;
            h = kernel_hash_bytes(h, k->image, s);
            h = kernel_hash_bytes(h, k->image + ilen - s, s);
        }
    }
    if (k->blob && blen)
        h = kernel_hash_bytes(h, k->blob, blen);
    if (k->bufs && k->nbufs)
        h = kernel_hash_bytes(h, k->bufs, k->nbufs * sizeof(*k->bufs));
    if (k->patches && k->npatches)
        h = kernel_hash_bytes(h, k->patches, k->npatches * sizeof(*k->patches));
    if (k->reloc && k->nreloc)
        h = kernel_hash_bytes(h, k->reloc, k->nreloc * sizeof(*k->reloc));
    return h ? h : 1u;
}

/* Apply relocation entries for a copy of k->image placed at `slot` bytes
 * from the shared-image base. */
static int arena_apply_relocs(const s600_kernel_t *k, uint8_t *dst,
                              uint32_t slot, const char *who)
{
    if (!k->reloc || !k->nreloc)
        return 0;
    for (size_t i = 0; i < k->nreloc; ++i) {
        const s600_reloc_t *r = &k->reloc[i];
        if ((uint64_t)r->off + 4u > (uint64_t)k->image_len) {
            fprintf(stderr, "%s: reloc %zu off %u out of image (%zu bytes)\n",
                    who, i, r->off, k->image_len);
            return -1;
        }
        uint32_t w;
        memcpy(&w, dst + r->off, 4);
        switch (r->kind) {
        case 0: {
            uint32_t addr = (w & 0x0FFFFFFFu) << 4;
            w = (w & 0xF0000000u) | ((addr + slot) >> 4);
            break;
        }
        case 1: {
            uint32_t addr = (w & 0x00FFFFFFu) << 8;
            w = (w & 0xFF000000u) | ((addr + slot) >> 8);
            break;
        }
        case 2:
            w += slot;
            break;
        default:
            fprintf(stderr, "%s: reloc %zu unknown kind %u\n", who, i,
                    r->kind);
            return -1;
        }
        memcpy(dst + r->off, &w, 4);
    }
    return 0;
}

static int shared_image_acquire(const s600_kernel_t *k, const char *who)
{
    if (g_shared_image.state > 0)
        return 0;
    if (g_shared_image.state < 0) {
        fprintf(stderr, "%s: shared image allocation previously failed\n", who);
        return -1;
    }
    size_t need = k ? (k->image_len ? k->image_len : 4096u) : 0u;
    size_t sizes[8];
    size_t nsizes = 0;
    sizes[nsizes++] = (size_t)S600_SHARED_IMAGE_SIZE;
    size_t half = (size_t)S600_SHARED_IMAGE_SIZE;
    if (half > (64u * 1024u * 1024u))
        half = 64u * 1024u * 1024u;
    while (nsizes < sizeof(sizes) / sizeof(sizes[0]) && half > (4u * 1024u * 1024u)) {
        half /= 2u;
        sizes[nsizes++] = half;
    }
    uint64_t a = 0;
    size_t got = 0;
    for (size_t i = 0; i < nsizes; ++i) {
        size_t sz = sizes[i];
        if (sz < need || sz < 4096u)
            continue;
        a = (bpu_addr_t)(uintptr_t)s600_mem_alloc(sz, 513u,
                                                  S600_MEM_CAT_ARENA);
        if (a) {
            got = sz;
            break;
        }
    }
    if (!a) {
        g_shared_image.state = -1;
        fprintf(stderr, "%s: hb_bpu_mem_alloc failed for shared image "
                        "(wanted %u bytes, tried fallbacks)\n",
                who, (unsigned)S600_SHARED_IMAGE_SIZE);
        return -1;
    }
    if (got < (size_t)S600_SHARED_IMAGE_SIZE) {
        fprintf(stderr, "%s: warning: shared image allocation downgraded "
                        "from %u to %zu bytes\n", who,
                (unsigned)S600_SHARED_IMAGE_SIZE, got);
    }
    g_shared_image.base = (void *)(uintptr_t)a;
    {
        uint32_t ncores = hb_bpu_core_num();
        if (ncores > S600_MAX_CORES)
            ncores = S600_MAX_CORES;
        for (uint32_t i = 0; i < S600_MAX_CORES; ++i) {
            if (i < ncores) {
                g_shared_image.dev[i] = hb_bpu_mem_device_iova(a, i);
                g_shared_image.host[i] = hb_bpu_mem_host_iova(a, i);
            } else {
                g_shared_image.dev[i] = 0;
                g_shared_image.host[i] = 0;
            }
        }
    }
    g_shared_image.size = got;
    size_t start = arena_align_up(S600_ARENA_START, S600_ARENA_ALIGN);
    if (start > got)
        start = got;
    g_shared_image.next_off = (uint32_t)start;
    g_shared_image.slots = NULL;
    g_shared_image.nslots = 0;
    g_shared_image.cap_slots = 0;
    g_shared_image.legacy_active = 0;
    g_shared_image.active_src = NULL;
    g_shared_image.active_len = 0;
    g_shared_image.legacy_bytes = 0;
    g_shared_image.legacy_inflight = 0;
    g_shared_image.state = 1;
    return 0;
}

/* Drain the ctx queue before an image write that could affect in-flight
 * tasks.  Other contexts with in-flight tasks are not supported while
 * overwriting shared image bytes; fresh arena slot allocation does not take
 * this path, so independent core-bound contexts can otherwise run in
 * parallel. */
static int arena_drain_for_write(s600_ctx *ctx, const char *who)
{
    if (inflight_total_load() != ctx->ninflight) {
        fprintf(stderr, "%s: another context has async tasks in flight; "
                        "call s600_ctx_sync() on it first\n", who);
        return -1;
    }
    return ctx_drain_all(ctx);
}

/* Legacy base-0 path: used for kernels with reloc == NULL and as an arena-full
 * fallback.  Switching to a different base-0 image (or refreshing it after an
 * arena write invalidated it) drains the whole ctx first. */
static int legacy_image_activate(s600_ctx *ctx, const s600_kernel_t *k,
                                 const char *who)
{
    if (shared_image_acquire(k, who) != 0)
        return -1;
    if (g_shared_image.legacy_active &&
        g_shared_image.active_src == k->image &&
        g_shared_image.active_len == k->image_len)
        return 0;
    size_t n = k->image_len ? k->image_len : 4096u;
    if (n > g_shared_image.size) {
        fprintf(stderr, "%s: kernel image %zu bytes exceeds shared image %zu\n",
                who, n, g_shared_image.size);
        return -1;
    }
    if (arena_drain_for_write(ctx, who) != 0)
        return -1;
    if (k->image_len)
        memcpy(g_shared_image.base, k->image, k->image_len);
    else
        memset(g_shared_image.base, 0, 4096u);
    if (arena_apply_relocs(k, (uint8_t *)g_shared_image.base, 0u, who) != 0)
        return -1;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_shared_image.base, n,
                           BPU_MEM_CLEAN);
    g_shared_image.legacy_active = 1;
    g_shared_image.active_src = k->image;
    g_shared_image.active_len = k->image_len;
    g_shared_image.legacy_bytes = n;
    /* Base-0 bytes overlap the start of the arena; invalidate every slot so
     * a later session hit refreshes its slot in place. */
    for (size_t i = 0; i < g_shared_image.nslots; ++i)
        g_shared_image.slots[i].valid = 0;
    return 0;
}

/* Copy/relocate k's image into arena slot `idx` (same offset; refresh or
 * initial fill).  Caller holds g_image_lock. */
static int arena_write_slot(s600_ctx *ctx, size_t idx, const s600_kernel_t *k,
                            uint64_t hash, const char *who)
{
    if (shared_image_acquire(k, who) != 0)
        return -1;
    if (idx >= g_shared_image.nslots) {
        fprintf(stderr, "%s: internal error: bad arena slot %zu\n", who, idx);
        return -1;
    }
    s600_arena_slot_t *sl = &g_shared_image.slots[idx];
    size_t n = k->image_len ? k->image_len : 4096u;
    if (n > sl->size) {
        fprintf(stderr, "%s: image %zu exceeds arena slot size %u\n",
                who, n, sl->size);
        return -1;
    }
    /* Writing into the arena can corrupt the legacy base-0 image if the slot
     * overlaps [0, legacy_bytes); if a legacy task is still in flight we must
     * drain before touching it. */
    if (g_shared_image.legacy_inflight > 0 ||
        (sl->inflight > 0 && inflight_total_load() > 0)) {
        if (arena_drain_for_write(ctx, who) != 0)
            return -1;
    }
    if (g_shared_image.legacy_active &&
        (size_t)sl->off < g_shared_image.legacy_bytes)
        g_shared_image.legacy_active = 0;
    uint8_t *dst = (uint8_t *)g_shared_image.base + sl->off;
    if (k->image_len)
        memcpy(dst, k->image, k->image_len);
    else
        memset(dst, 0, 4096u);
    if (arena_apply_relocs(k, dst, sl->off, who) != 0)
        return -1;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)dst, n, BPU_MEM_CLEAN);
    sl->valid = 1;
    sl->hash = hash;
    return 0;
}

/* Ensure k's image is valid somewhere in the shared arena (or legacy base 0
 * for reloc==NULL / arena-full fallback).  On a session miss this is the only
 * place where the image hash is computed and compared against an existing
 * slot.  Caller holds g_image_lock.
 *
 * A matching identity+hash valid slot is reused.  If the same identity exists
 * but image bytes changed, the slot is refreshed in place when it has no
 * in-flight users; if another context is using it, a new slot is allocated so
 * existing bindings keep their original bytes. */
static int arena_ensure_kernel_locked(s600_ctx *ctx, const s600_kernel_t *k,
                                      uint32_t *out_off, int *out_legacy,
                                      uint32_t *out_slot_idx, const char *who)
{
    if (shared_image_acquire(k, who) != 0)
        return -1;
    if (k->reloc == NULL) {
        if (legacy_image_activate(ctx, k, who) != 0)
            return -1;
        *out_off = 0;
        *out_legacy = 1;
        *out_slot_idx = 0;
        return 0;
    }
    if (k->image_len == 0 || k->image_len > g_shared_image.size) {
        fprintf(stderr, "%s: invalid image length %zu for shared image %zu\n",
                who, k->image_len, g_shared_image.size);
        return -1;
    }
    uint64_t hash = arena_kernel_hash(k);
    int found = -1, stale = -1;
    for (size_t i = 0; i < g_shared_image.nslots; ++i) {
        s600_arena_slot_t *sl = &g_shared_image.slots[i];
        if (sl->image != k->image || sl->image_len != k->image_len ||
            sl->blob != k->blob || sl->blob_len != k->blob_len ||
            sl->reloc != k->reloc || sl->nreloc != k->nreloc)
            continue;
        if (sl->valid && sl->hash == hash) {
            found = (int)i;
            break;
        }
        if (stale < 0)
            stale = (int)i;
    }
    if (found < 0 && stale >= 0) {
        s600_arena_slot_t *sl = &g_shared_image.slots[stale];
        int other_inflight = (sl->inflight > 0 &&
                              inflight_total_load() != ctx->ninflight);
        if (!other_inflight) {
            if (arena_write_slot(ctx, (size_t)stale, k, hash, who) != 0)
                return -1;
            found = stale;
        }
    }
    if (found >= 0) {
        s600_arena_slot_t *sl = &g_shared_image.slots[found];
        *out_off = sl->off;
        *out_legacy = 0;
        *out_slot_idx = (uint32_t)found;
        return 0;
    }

    size_t n = k->image_len;
    size_t aligned = arena_align_up(n, S600_ARENA_ALIGN);
    size_t start = arena_align_up(S600_ARENA_START, S600_ARENA_ALIGN);
    if (g_shared_image.next_off < (uint32_t)start)
        g_shared_image.next_off = (uint32_t)start;
    if ((size_t)g_shared_image.next_off + aligned <= g_shared_image.size) {
        if (g_shared_image.nslots == g_shared_image.cap_slots) {
            size_t ncap = g_shared_image.cap_slots ?
                          g_shared_image.cap_slots * 2u : 16u;
            s600_arena_slot_t *ns = realloc(g_shared_image.slots,
                                            ncap * sizeof(*ns));
            if (!ns) {
                fprintf(stderr, "%s: out of memory growing arena slot table\n",
                        who);
                return -1;
            }
            g_shared_image.slots = ns;
            g_shared_image.cap_slots = ncap;
        }
        size_t idx = g_shared_image.nslots++;
        s600_arena_slot_t *sl = &g_shared_image.slots[idx];
        memset(sl, 0, sizeof(*sl));
        sl->off = g_shared_image.next_off;
        sl->size = (uint32_t)aligned;
        sl->image = k->image;
        sl->image_len = k->image_len;
        sl->blob = k->blob;
        sl->blob_len = k->blob_len;
        sl->reloc = k->reloc;
        sl->nreloc = k->nreloc;
        sl->valid = 0;
        g_shared_image.next_off += (uint32_t)aligned;
        if (arena_write_slot(ctx, idx, k, hash, who) != 0) {
            g_shared_image.next_off = sl->off;
            g_shared_image.nslots--;
            return -1;
        }
        *out_off = sl->off;
        *out_legacy = 0;
        *out_slot_idx = (uint32_t)idx;
        return 0;
    }

    /* Arena full (e.g. smaller fallback allocation): fall back to base 0 for
     * this kernel.  Its reloc table is applied with slot 0, which is the
     * canonical image; correctness is preserved, switching becomes drain-y. */
    fprintf(stderr, "%s: warning: image arena full (%zu slots, %u/%zu bytes); "
                    "falling back to base-0 image for this kernel\n",
            who, g_shared_image.nslots, g_shared_image.next_off,
            g_shared_image.size);
    if (legacy_image_activate(ctx, k, who) != 0)
        return -1;
    *out_off = 0;
    *out_legacy = 1;
    *out_slot_idx = 0;
    return 0;
}

/* Locked session-image validation.  Caller holds g_image_lock. */
static int arena_validate_session_locked(s600_ctx *ctx, s600_session *s,
                                         const s600_kernel_t *k,
                                         const char *who)
{
    if (s->image_legacy) {
        if (g_shared_image.legacy_active &&
            g_shared_image.active_src == k->image &&
            g_shared_image.active_len == k->image_len)
            return 0;
        return legacy_image_activate(ctx, k, who);
    }
    if (s->slot_idx >= g_shared_image.nslots) {
        fprintf(stderr, "%s: internal error: session slot %u out of range\n",
                who, s->slot_idx);
        return -1;
    }
    s600_arena_slot_t *sl = &g_shared_image.slots[s->slot_idx];
    if (sl->valid && sl->off == s->image_off)
        return 0;
    uint64_t hash = arena_kernel_hash(k);
    return arena_write_slot(ctx, s->slot_idx, k, hash, who);
}

static int arena_ensure_kernel(s600_ctx *ctx, const s600_kernel_t *k,
                               uint32_t *out_off, int *out_legacy,
                               uint32_t *out_slot_idx, const char *who)
{
    pthread_mutex_lock(&g_image_lock);
    int rc = arena_ensure_kernel_locked(ctx, k, out_off, out_legacy,
                                        out_slot_idx, who);
    pthread_mutex_unlock(&g_image_lock);
    return rc;
}

static int arena_validate_session(s600_ctx *ctx, s600_session *s,
                                  const s600_kernel_t *k, const char *who)
{
    pthread_mutex_lock(&g_image_lock);
    int rc = arena_validate_session_locked(ctx, s, k, who);
    pthread_mutex_unlock(&g_image_lock);
    return rc;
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
    if (k->nreloc && !k->reloc)
        SCAN_FAIL("kernel reloc is NULL with nreloc=%zu", k->nreloc);
    if (k->reloc && k->nreloc) {
        if (k->image_len == 0)
            SCAN_FAIL("kernel has %zu relocations but empty image", k->nreloc);
        for (size_t i = 0; i < k->nreloc; ++i) {
            const s600_reloc_t *r = &k->reloc[i];
            if (r->kind > 2)
                SCAN_FAIL("reloc %zu: unknown kind %u", i, r->kind);
            if ((uint64_t)r->off + 4u > (uint64_t)k->image_len)
                SCAN_FAIL("reloc %zu: off %u out of image (len %zu)", i,
                          r->off, k->image_len);
        }
    }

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

static uint64_t kinfo_hash(const s600_kernel_t *k)
{
    uint64_t h = 0x9e3779b97f4a7c15ull;
    h = arena_mix64(h ^ (uint64_t)(uintptr_t)k->blob);
    h = arena_mix64(h ^ (uint64_t)k->blob_len);
    h = arena_mix64(h ^ (uint64_t)(uintptr_t)k->image);
    h = arena_mix64(h ^ (uint64_t)k->image_len);
    h = arena_mix64(h ^ (uint64_t)(uintptr_t)k->bufs);
    h = arena_mix64(h ^ (uint64_t)k->nbufs);
    h = arena_mix64(h ^ (uint64_t)(uintptr_t)k->patches);
    h = arena_mix64(h ^ (uint64_t)k->npatches);
    h = arena_mix64(h ^ (uint64_t)(uintptr_t)k->reloc);
    h = arena_mix64(h ^ (uint64_t)k->nreloc);
    return h;
}

static int kinfo_same(const s600_kinfo_cache_t *e, const s600_kernel_t *k)
{
    return e->blob == k->blob && e->blob_len == k->blob_len &&
           e->image == k->image && e->image_len == k->image_len &&
           e->bufs == k->bufs && e->nbufs == k->nbufs &&
           e->patches == k->patches && e->npatches == k->npatches &&
           e->reloc == k->reloc && e->nreloc == k->nreloc;
}

/* scan_kernel() with a per-ctx direct-mapped memo.  A hit costs one hash and
 * a pointer/len compare instead of walking all patch/reloc tables, and
 * avoids the per-call alloc/free of the presence bitmap.  s600_reset()
 * clears the cache so in-place kernel edits are re-validated. */
static int scan_kernel_cached(s600_ctx *ctx, const s600_kernel_t *k,
                              kinfo_t *ki, const char *who)
{
    if (!k)
        return scan_kernel(k, ki, who);
    s600_kinfo_cache_t *e = &ctx->kinfo_cache[kinfo_hash(k) &
                                             (S600_KINFO_CACHE - 1)];
    if (e->valid && kinfo_same(e, k)) {
        *ki = e->ki;
        return 0;
    }
    if (scan_kernel(k, ki, who) != 0)
        return -1;
    e->valid = 1;
    e->blob = k->blob;
    e->blob_len = k->blob_len;
    e->image = k->image;
    e->image_len = k->image_len;
    e->bufs = k->bufs;
    e->nbufs = k->nbufs;
    e->patches = k->patches;
    e->npatches = k->npatches;
    e->reloc = k->reloc;
    e->nreloc = k->nreloc;
    e->ki = *ki;
    return 0;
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
    uint64_t prev = __atomic_load_n(&g_live_tasks, __ATOMIC_RELAXED);
    if (prev)
        __atomic_sub_fetch(&g_live_tasks, 1, __ATOMIC_RELAXED);
}

/* True while a fresh hb_bpu_task_alloc is allowed by both the per-ctx and the
 * process-wide budget.  When this is false, callers must retarget/recycle an
 * existing free binding instead of touching hb_bpu_task_alloc (which would
 * fail with -3 near the ~1016 process limit). */
static int task_budget_available(const s600_ctx *ctx)
{
    if (ctx->ntasks >= (uint32_t)S600_MAX_TASKS)
        return 0;
    uint64_t live = __atomic_load_n(&g_live_tasks, __ATOMIC_RELAXED);
    return live < (uint64_t)S600_MAX_TASKS_GLOBAL;
}

static int binding_task_alloc(s600_ctx *ctx, s600_binding *b, const char *who)
{
    uint64_t live = __atomic_load_n(&g_live_tasks, __ATOMIC_RELAXED);
    if (ctx->ntasks >= (uint32_t)S600_MAX_TASKS ||
        live >= (uint64_t)S600_MAX_TASKS_GLOBAL) {
        fprintf(stderr, "%s: internal error: task budget exceeded "
                        "(ctx=%u/%u global=%llu/%u)\n",
                who, ctx->ntasks, (unsigned)S600_MAX_TASKS,
                (unsigned long long)live, (unsigned)S600_MAX_TASKS_GLOBAL);
        return -1;
    }
    hb_bpu_err_t rc = hb_bpu_task_alloc(&b->task, TASK_TYPE_TRIG_TASK);
    if (rc != BPU_OK) {
        fprintf(stderr, "%s: hb_bpu_task_alloc failed rc=%d (ctx_tasks=%u "
                        "global_tasks=%llu)\n",
                who, (int)rc, ctx->ntasks, (unsigned long long)live);
        return -1;
    }
    b->task_ok = 1;
    ctx->ntasks++;
    __atomic_add_fetch(&g_live_tasks, 1, __ATOMIC_RELAXED);
    return 0;
}

/* Allocate one fixed-stride blob slice from the session's BPU blob pool.
 * The first 8 bytes of a free slice hold the next free-list pointer. */
static uint8_t *session_alloc_blob(s600_session *s, size_t need,
                                   const char *who)
{
    if (need > s->blob_stride) {
        fprintf(stderr, "%s: blob %zu exceeds session stride %u\n",
                who, need, s->blob_stride);
        return NULL;
    }
    if (s->blob_free) {
        uint8_t *p = (uint8_t *)s->blob_free;
        memcpy(&s->blob_free, p, sizeof(void *));
        return p;
    }
    if (!s->blob_cur || s->blob_cur->used + s->blob_stride > s->blob_cur->cap) {
        size_t slots = 65536u / (s->blob_stride ? s->blob_stride : 1u);
        if (slots < 4)
            slots = 4;
        if (slots > 256)
            slots = 256;
        size_t cap = slots * (size_t)s->blob_stride;
        bpu_addr_t a = (bpu_addr_t)(uintptr_t)s600_mem_alloc(
            cap, S600_MEM_FLAG_CACHEABLE, S600_MEM_CAT_BLOB);
        if (!a) {
            fprintf(stderr, "%s: s600_mem_alloc(%zu, CACHEABLE) failed "
                            "for blob pool\n", who, cap);
            return NULL;
        }
        s600_blob_chunk *ch = calloc(1, sizeof(*ch));
        if (!ch) {
            s600_mem_free((void *)(uintptr_t)a);
            fprintf(stderr, "%s: out of memory allocating blob chunk\n", who);
            return NULL;
        }
        ch->base = (uint8_t *)(uintptr_t)a;
        ch->cap = cap;
        ch->used = 0;
        ch->next = s->blob_chunks;
        s->blob_chunks = ch;
        s->blob_cur = ch;
    }
    uint8_t *p = s->blob_cur->base + s->blob_cur->used;
    s->blob_cur->used += s->blob_stride;
    return p;
}

static void session_free_blob(s600_session *s, uint8_t *p)
{
    if (!p || !s)
        return;
    memcpy(p, &s->blob_free, sizeof(void *));
    s->blob_free = p;
}

/* Give up a binding's blob without touching its task.  Used when a binding is
 * moved between sessions (its pooled slice must go back to the old owner
 * before that session is freed) and on resize/free. */
static void binding_release_blob(s600_binding *b)
{
    if (!b || !b->blob_copy)
        return;
    if (b->blob_pooled && b->owner)
        session_free_blob(b->owner, b->blob_copy);
    else
        s600_mem_free(b->blob_copy);
    b->blob_copy = NULL;
    b->blob_cap = 0;
    b->blob_pooled = 0;
    b->owner = NULL;
}

static void binding_free(s600_ctx *ctx, s600_binding *b)
{
    if (!b)
        return;
    if (b->inflight) {
        fprintf(stderr, "s600: internal error: freeing an in-flight binding\n");
        b->inflight = 0;
    }
    if (b->pins) {
        fprintf(stderr, "s600: internal error: freeing a binding pinned by %u graph node(s)\n",
                (unsigned)b->pins);
        b->pins = 0;
    }
    binding_task_free(ctx, b);
    binding_release_blob(b);
    free(b->ext_ptrs);
    memset(b, 0, sizeof(*b));
}

/* The blob copy must live in BPU-accessible memory: when pt_config gets a
 * BPU-resident blob, hbdk_task_parse references it directly instead of
 * allocating a per-core task-data buffer for every task (which costs 4 fds and
 * 4 IOMMU mappings per task, exhausting the process around ~250-500 tasks).
 * With a BPU blob 900+ tasks fit comfortably and only one BPU handle is used
 * per binding. */
static int binding_ensure_blob(s600_session *s, s600_binding *b, size_t n,
                               const char *who)
{
    if (n > UINT32_MAX) {
        fprintf(stderr, "%s: blob_len %zu too large\n", who, n);
        return -1;
    }
    size_t need = n ? n : 1;
    if (b->blob_copy && b->owner == s && b->blob_cap >= need)
        return 0;
    binding_release_blob(b);
    uint8_t *p = session_alloc_blob(s, need, who);
    if (!p)
        return -1;
    b->owner = s;
    b->blob_copy = p;
    b->blob_pooled = 1;
    b->blob_cap = s->blob_stride;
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

/* Query which buffers of a binding are cacheable.  hb_bpu_mem_alloc(size, 0)
 * (the flag the runtime and torchfl use for data tensors) returns
 * BPU_NON_CACHEABLE: such buffers need CLEAN for data the device reads, but
 * need neither CLEAN nor INVALIDATE for a write-only OUT buffer (verified on
 * the board: CPU reads are coherent with device writes).  Cacheable buffers
 * (e.g. TAE's hi/lo weights, image) keep the full maintenance.  Any lookup
 * error (-1) is treated as cacheable (conservative: keep flushing).  The
 * answer is cached per binding and only recomputed when the pointer set
 * changes. */
static uint64_t binding_cache_bits(s600_session *s, s600_binding *b)
{
    void **ptrs = binding_ptrs(s, b);
    uint64_t bits = 0;
    size_t lim = s->nbuf < 64 ? s->nbuf : 64;
    for (size_t j = 0; j < lim; ++j) {
        if (!s->present[j] || !s->alloc_sz[j] || !ptrs[j]) {
            bits |= 1ull << j;
            continue;
        }
        int32_t c = hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)ptrs[j]);
        if (c != 0)
            bits |= 1ull << j;
    }
    return bits;
}

static int binding_buf_cacheable(const s600_binding *b, size_t j)
{
    if (!b || j >= 64)
        return 1;
    return (int)((b->cache_bits >> j) & 1ull);
}

/* Write all patches into b->blob_copy from the binding's buffer pointers and
 * the process-wide shared image. */
static void patch_binding_blob(s600_session *s, s600_binding *b,
                               const s600_kernel_t *k)
{
    void **ptrs = binding_ptrs(s, b);
    uint32_t ci = s->core_index < S600_MAX_CORES ? s->core_index : 0u;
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
                v = hb_bpu_mem_device_iova((bpu_addr_t)(uintptr_t)ptrs[p->buf], ci);
                break;
            case S600_PATCH_HOST:
                v = hb_bpu_mem_host_iova((bpu_addr_t)(uintptr_t)ptrs[p->buf], ci);
                break;
            case S600_PATCH_IMGDEV:
                v = g_shared_image.dev[ci] + (uint64_t)s->image_off + p->delta;
                break;
            case S600_PATCH_IMGHOST:
                v = g_shared_image.host[ci] + (uint64_t)s->image_off + p->delta;
                break;
            case S600_PATCH_IMGADDR:
                v = (uint64_t)(uintptr_t)g_shared_image.base +
                    (uint64_t)s->image_off + p->delta;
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
    b->cache_bits = binding_cache_bits(dst, b);

    if (binding_ensure_blob(dst, b, k->blob_len, who) != 0)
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
    b->id = ++ctx->next_binding_id;
    if (!b->id)
        b->id = ++ctx->next_binding_id;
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

/* Incremental retarget for a graph node whose buffer args changed after
 * finalize: update only the changed ext pointers, cache bits and blob patch
 * entries (ADDR/DEV/HOST) that reference changed buffers, without recopying
 * the whole template or recomputing IOVAs for unchanged buffers.  The caller
 * still performs one CLEAN + hb_bpu_task_pt_config (and re-applies scalar
 * patches) on b->blob_copy.  Returns -1 if the fast path is not applicable
 * (caller falls back to binding_retarget). */
static int binding_patch_changed_args(s600_session *s, s600_binding *b,
                                      const s600_kernel_t *k,
                                      void *const *ext_bufs,
                                      uint64_t changed_mask,
                                      const char *who)
{
    if (!s || !b || !k || !ext_bufs || s->mode != SESSION_EXT ||
        !b->ext_ptrs || !b->blob_copy || !b->task_ok)
        return -1;
    for (size_t i = 0; i < k->nbufs; ++i) {
        uint32_t idx = k->bufs[i].idx;
        if (idx < 64 && (changed_mask & (1ULL << idx))) {
            if (idx >= b->ext_cap)
                return -1;
            b->ext_ptrs[idx] = (void *)ext_bufs[idx];
        }
    }
    b->cache_bits = binding_cache_bits(s, b);
    void **ptrs = binding_ptrs(s, b);
    uint32_t ci = s->core_index < S600_MAX_CORES ? s->core_index : 0u;
    uint64_t dev_done = 0, host_done = 0;
    uint64_t dev_vals[64], host_vals[64];
    for (size_t i = 0; i < k->npatches; ++i) {
        const s600_patch_t *p = &k->patches[i];
        if (p->buf < 0 || p->buf >= 64)
            continue;
        if (!(changed_mask & (1ULL << (uint32_t)p->buf)))
            continue;
        if (p->kind != S600_PATCH_ADDR && p->kind != S600_PATCH_DEV &&
            p->kind != S600_PATCH_HOST)
            continue;
        if ((uint64_t)p->off + 8u > (uint64_t)k->blob_len)
            return -1;
        uint32_t bi = (uint32_t)p->buf;
        uint64_t v = 0;
        if (p->kind == S600_PATCH_ADDR) {
            v = (uint64_t)(uintptr_t)ptrs[bi];
        } else if (p->kind == S600_PATCH_DEV) {
            if (!(dev_done & (1ULL << bi))) {
                dev_vals[bi] = hb_bpu_mem_device_iova(
                    (bpu_addr_t)(uintptr_t)ptrs[bi], ci);
                dev_done |= 1ULL << bi;
            }
            v = dev_vals[bi];
        } else {
            if (!(host_done & (1ULL << bi))) {
                host_vals[bi] = hb_bpu_mem_host_iova(
                    (bpu_addr_t)(uintptr_t)ptrs[bi], ci);
                host_done |= 1ULL << bi;
            }
            v = host_vals[bi];
        }
        memcpy(b->blob_copy + p->off, &v, 8);
    }
    (void)who;
    return 0;
}

static int binding_is_free(const s600_binding *b)
{
    return b && b->task_ok && !b->inflight && b->pins == 0;
}

static int session_has_inflight(const s600_session *s)
{
    if (!s)
        return 0;
    for (size_t i = 0; i < s->nbindings; ++i) {
        if (s->bindings[i].inflight || s->bindings[i].pins)
            return 1;
    }
    return 0;
}

static s600_binding *find_binding_by_id(s600_session *s, uint64_t id)
{
    if (!s || !id)
        return NULL;
    for (size_t i = 0; i < s->nbindings; ++i) {
        if (s->bindings[i].id == id)
            return &s->bindings[i];
    }
    return NULL;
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
    s600_blob_chunk *ch = s->blob_chunks;
    while (ch) {
        s600_blob_chunk *next = ch->next;
        s600_mem_free(ch->base);
        free(ch);
        ch = next;
    }
    s->blob_chunks = NULL;
    s->blob_cur = NULL;
    s->blob_free = NULL;
    if (s->mode == SESSION_COPY && s->ptrs) {
        for (size_t j = 0; j < s->nbuf; ++j) {
            if (s->present && s->present[j] && s->ptrs[j])
                s600_mem_free(s->ptrs[j]);
        }
    }
    free(s->iova_checks);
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
           s->patches == k->patches && s->npatches_k == k->npatches &&
           s->reloc == k->reloc && s->nreloc_k == k->nreloc;
}

/* Build the shared per-kernel part of a session: buffer metadata and (for
 * COPY) owned BPU data buffers.  Bindings are built separately. */
static int session_build_shared(s600_session *s, const s600_kernel_t *k,
                                const kinfo_t *ki, int mode, int copy_slot,
                                uint32_t image_off, int image_legacy,
                                uint32_t slot_idx, const char *who)
{
    size_t nalloc = ki->nbuf ? ki->nbuf : 1;

    s->mode = mode;
    s->copy_slot = copy_slot;
    s->blob_stride = (uint32_t)arena_align_up(k->blob_len ? k->blob_len : 1u,
                                              64u);
    s->blob = k->blob;
    s->blob_len = k->blob_len;
    s->kimage = k->image;
    s->image_len = k->image_len;
    s->bufs = k->bufs;
    s->nbufs_k = k->nbufs;
    s->patches = k->patches;
    s->npatches_k = k->npatches;
    s->reloc = k->reloc;
    s->nreloc_k = k->nreloc;
    s->image_off = image_off;
    s->image_legacy = image_legacy;
    s->slot_idx = slot_idx;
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
            void *a = s600_mem_alloc(s->alloc_sz[d->idx], 0,
                                     S600_MEM_CAT_COPY);
            if (!a) {
                fprintf(stderr, "%s: s600_mem_alloc(%llu) failed for buffer %u\n",
                        who, (unsigned long long)s->alloc_sz[d->idx], d->idx);
                return -1;
            }
            s->ptrs[d->idx] = a;
        } else {
            s->alloc_sz[d->idx] = d->size;
        }
    }

#if S600_BINDING_IOVA_CHECK != 0
    if (mode == SESSION_EXT && k->npatches) {
        s->iova_checks = calloc(k->npatches, sizeof(*s->iova_checks));
        if (!s->iova_checks) {
            fprintf(stderr, "%s: out of memory allocating IOVA check table\n",
                    who);
            return -1;
        }
        for (size_t i = 0; i < k->npatches; ++i) {
            const s600_patch_t *p = &k->patches[i];
            if (p->kind != S600_PATCH_DEV && p->kind != S600_PATCH_HOST)
                continue;
            if (p->buf < 0 || (size_t)p->buf >= s->nbuf ||
                !s->present[p->buf])
                continue;
            if (p->off > k->blob_len || k->blob_len - p->off < sizeof(uint64_t))
                continue; /* scan_kernel already rejects this */
            int seen = 0;
            for (size_t j = 0; j < s->niova_checks; ++j) {
                if (s->iova_checks[j].buf != (uint32_t)p->buf)
                    continue;
#if S600_BINDING_IOVA_CHECK == 1
                if (s->iova_checks[j].kind == S600_PATCH_DEV ||
                    p->kind == S600_PATCH_HOST) {
                    seen = 1;
                } else {
                    /* Prefer DEV over HOST for the single per-buffer check. */
                    s->iova_checks[j].kind = p->kind;
                    s->iova_checks[j].off = p->off;
                    seen = 1;
                }
#else
                if (s->iova_checks[j].kind == p->kind)
                    seen = 1;
#endif
                if (seen)
                    break;
            }
            if (seen)
                continue;
            s600_iova_check *c = &s->iova_checks[s->niova_checks++];
            c->off = p->off;
            c->buf = (uint32_t)p->buf;
            c->kind = p->kind;
        }
        if (s->niova_checks == 0) {
            free(s->iova_checks);
            s->iova_checks = NULL;
        }
    }
#endif
    return 0;
}

static int ensure_core(s600_ctx *ctx, const char *who)
{
    if (ctx->core_ok)
        return 0;
    if (ctx->core_index >= S600_MAX_CORES) {
        fprintf(stderr, "%s: invalid core index %u\n", who, ctx->core_index);
        return -1;
    }
    memset(&ctx->core, 0, sizeof(ctx->core));
    uint32_t mask = 1u << ctx->core_index;
    hb_bpu_err_t rc = hb_bpu_core_open(&ctx->core, mask, CHOOSE_BY_CAP);
    if (rc != BPU_OK) {
        fprintf(stderr, "%s: hb_bpu_core_open(mask=0x%x) failed rc=%d\n",
                who, mask, (int)rc);
        return -1;
    }
    ctx->core_ok = 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* session cache (bounded LRU + global task budget)                    */
/* ------------------------------------------------------------------ */

static void session_evict_specific(s600_ctx *ctx, s600_session *victim);

static s600_session *session_lookup(s600_ctx *ctx, int mode,
                                    const s600_kernel_t *k, const kinfo_t *ki,
                                    int copy_slot)
{
    uint64_t cur_hash = 0;
    int have_hash = 0;
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s)
            continue;
        if (s->mode != mode || s->copy_slot != copy_slot ||
            s->nbuf != ki->nbuf || !same_kernel_fields(s, k))
            continue;
        if (!have_hash) {
            cur_hash = kernel_content_hash(k);
            have_hash = 1;
        }
        if (s->kernel_hash == cur_hash)
            return s;
        /* Same pointer identity, different content (e.g. caller freed and
         * reallocated image/blob/patches at the same addresses): never reuse
         * the stale session.  Evict it when idle so repeated reuse does not
         * accumulate dead entries; leave in-flight sessions for later. */
        if (!session_has_inflight(s))
            session_evict_specific(ctx, s);
    }
    return NULL;
}

static s600_session *session_find(s600_ctx *ctx, int mode,
                                  const s600_kernel_t *k, const kinfo_t *ki,
                                  int copy_slot)
{
    s600_session *s = session_lookup(ctx, mode, k, ki, copy_slot);
    if (s) {
        s->last_used = ++ctx->clock;
        ctx->stats.hits++;
    }
    return s;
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
        if (!s || session_has_inflight(s))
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
        if (!s || s == exclude || session_has_inflight(s))
            continue;
        if (!victim || s->last_used < victim->last_used)
            victim = s;
    }
    if (!victim)
        return 0;
    session_evict_specific(ctx, victim);
    return 1;
}

/* LRU index among free (not in-flight) bindings; SIZE_MAX if none. */
static size_t binding_lru_free_index(const s600_session *s)
{
    size_t victim = SIZE_MAX;
    for (size_t i = 0; i < s->nbindings; ++i) {
        if (!binding_is_free(&s->bindings[i]))
            continue;
        if (victim == SIZE_MAX ||
            s->bindings[i].last_used < s->bindings[victim].last_used)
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

/* Drop binding idx from a session, freeing its task/blob/pointers.  The
 * binding must not be in flight. */
static void session_drop_binding(s600_ctx *ctx, s600_session *s, size_t idx)
{
    s600_binding dead = session_take_binding(s, idx);
    binding_free(ctx, &dead);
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
            if (!binding_is_free(&s->bindings[j]))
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
    for (unsigned tries = 0; tries < 1000000u; ++tries) {
        int has_room = s->nbindings < S600_MAX_BINDINGS;
        int has_budget = task_budget_available(ctx);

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
                if (ctx_drain_one(ctx) == 1)
                    continue;
                return NULL;
            }
            /* Build failed: retarget one of this session's free bindings. */
            size_t oi = binding_lru_free_index(s);
            if (oi == SIZE_MAX) {
                if (ctx_drain_one(ctx) == 1)
                    continue;
                return NULL;
            }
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
            /* Per-session binding cap: retarget this session's free LRU. */
            size_t oi = binding_lru_free_index(s);
            if (oi == SIZE_MAX) {
                if (ctx_drain_one(ctx) == 1)
                    continue;
                return NULL;
            }
            int budget_full = !task_budget_available(ctx);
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
         * between this session's free bindings and other sessions' free
         * bindings.  In-flight bindings are never retargeted/evicted. */
        s600_session *vs = NULL;
        size_t vi = 0;
        int have_glob = find_global_lru_binding(ctx, s, &vs, &vi);
        size_t oi = binding_lru_free_index(s);
        if (oi != SIZE_MAX &&
            (!have_glob ||
             s->bindings[oi].last_used <= vs->bindings[vi].last_used)) {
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
        if (!have_glob) {
            if (ctx_drain_one(ctx) == 1)
                continue;
            return NULL;
        }
        s600_binding moved;
        if (vs->nbindings == 1) {
            moved = session_take_binding(vs, 0);
            binding_release_blob(&moved); /* return slice before vs is freed */
            session_unlink(ctx, vs);
            session_free(ctx, vs); /* nbindings == 0: only shared resources */
            ctx->stats.evictions++;
        } else {
            moved = session_take_binding(vs, vi);
            binding_release_blob(&moved);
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
    fprintf(stderr, "%s: binding acquisition failed after retries\n", who);
    return NULL;
}

/* Build and insert a new session (shared resources + first binding).  If the
 * cache is full or a build fails while older sessions exist (e.g. BPU task /
 * memory pressure), evict LRU and retry. */
static s600_session *session_create(s600_ctx *ctx, const s600_kernel_t *k,
                                    const kinfo_t *ki, int mode, int copy_slot,
                                    const image_place_t *place,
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
            if (!session_evict_lru(ctx) && ctx_drain_one(ctx) != 1)
                return NULL;
            continue;
        }
        s600_session *s = calloc(1, sizeof(*s));
        if (!s) {
            fprintf(stderr, "%s: out of memory allocating session\n", who);
            return NULL;
        }
        s->core_index = ctx->core_index;
        s->kernel_hash = kernel_content_hash(k);
        if (session_build_shared(s, k, ki, mode, copy_slot, place->off,
                                 place->legacy, place->slot_idx, who) != 0) {
            session_free(ctx, s);
            if (session_evict_lru(ctx) || ctx_drain_one(ctx) == 1)
                continue;
            return NULL;
        }
        s600_binding *b = session_acquire_binding(ctx, s, k, ki, ext_bufs, who);
        if (!b) {
            session_free(ctx, s);
            if (session_evict_lru(ctx) || ctx_drain_one(ctx) == 1)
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

static int arena_ensure_kernel(s600_ctx *ctx, const s600_kernel_t *k,
                               uint32_t *out_off, int *out_legacy,
                               uint32_t *out_slot_idx, const char *who);

static s600_session *get_session_copy(s600_ctx *ctx, const s600_kernel_t *k,
                                      const kinfo_t *ki, const char *who)
{
    s600_session *s = session_find(ctx, SESSION_COPY, k, ki, 0);
    if (s) {
        if (arena_validate_session(ctx, s, k, who) != 0)
            return NULL;
        return s;
    }
    ctx->stats.misses++;
    image_place_t place;
    if (arena_ensure_kernel(ctx, k, &place.off, &place.legacy,
                            &place.slot_idx, who) != 0)
        return NULL;
    return session_create(ctx, k, ki, SESSION_COPY, 0, &place, NULL, who);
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

/* Check whether a cached EXT binding's patched DEV/HOST IOVAs still match the
 * current BPU mappings.  This catches the dangerous case where the caller
 * hb_bpu_mem_free()d a block and a later hb_bpu_mem_alloc() returned the same
 * CPU VA with a different IOVA: the pointer set still matches, but the blob
 * would otherwise keep using the old device address.  The expected values are
 * the 8-byte words already written into blob_copy by patch_binding_blob(), so
 * this only needs one libbpu mapping lookup and one integer compare per unique
 * (buffer, DEV/HOST) pair (typically 6 for VPU/TAE kernels; no string work).
 * Returns 1 if a mapping changed to another valid IOVA (refreshable),
 * -1 if a previously valid mapping now resolves to 0 (buffer was freed and
 * not reallocated; caller error), or 0 if everything still matches. */
static int binding_iova_stale(const s600_session *s, const s600_binding *b,
                              uint32_t core_index)
{
#if S600_BINDING_IOVA_CHECK == 0
    (void)s; (void)b; (void)core_index;
    return 0;
#else
    if (!s || !b || s->mode != SESSION_EXT || !s->niova_checks ||
        !b->ext_ptrs || !b->blob_copy)
        return 0;
    uint32_t ci = core_index < S600_MAX_CORES ? core_index : 0u;
    for (size_t i = 0; i < s->niova_checks; ++i) {
        const s600_iova_check *c = &s->iova_checks[i];
        void *ptr = b->ext_ptrs[c->buf];
        if (!ptr)
            continue;
        uint64_t cur;
        if (c->kind == S600_PATCH_DEV)
            cur = hb_bpu_mem_device_iova((bpu_addr_t)(uintptr_t)ptr, ci);
        else
            cur = hb_bpu_mem_host_iova((bpu_addr_t)(uintptr_t)ptr, ci);
        uint64_t old;
        memcpy(&old, b->blob_copy + c->off, sizeof(old));
        if (cur != old)
            return (old != 0 && cur == 0) ? -1 : 1;
    }
    return 0;
#endif
}

/* Find (or create/rebind) the EXT binding matching ext_bufs for session s. */
static s600_binding *get_ext_binding(s600_ctx *ctx, s600_session *s,
                                     const s600_kernel_t *k, const kinfo_t *ki,
                                     void *const *ext_bufs, const char *who)
{
    /* 1) exact pointer-set hit; validate cached IOVAs before reuse.  Sync
     * callers have already drained this ctx in ctx_prepare_sync(), so the
     * matching binding is free and can be safely retargeted in place. */
    for (size_t i = 0; i < s->nbindings; ) {
        s600_binding *b = &s->bindings[i];
        if (!binding_ptrs_match(s, b, ki, ext_bufs)) {
            ++i;
            continue;
        }
        if (b->inflight) {
            /* Sync callers drained the ctx in ctx_prepare_sync(); keep this
             * defensive so a busy binding is never retargeted/freed. */
            uint64_t id = b->id;
            while (b && b->inflight) {
                if (ctx_drain_one(ctx) != 1) {
                    fprintf(stderr, "%s: failed draining in-flight binding\n",
                            who);
                    return NULL;
                }
                b = find_binding_by_id(s, id);
            }
            if (!b) {
                i = 0;
                continue;
            }
        }
        int stale = binding_iova_stale(s, b, ctx->core_index);
        if (stale < 0) {
            fprintf(stderr, "%s: cached EXT binding buffer mapping is gone "
                            "(freed BPU buffer not reallocated); call "
                            "s600_purge_bindings() after freeing BPU buffers\n",
                    who);
            return NULL;
        }
        if (stale > 0) {
            if (binding_retarget(ctx, s, b, k, ki, ext_bufs, who) == 0) {
                b->last_used = ++ctx->clock;
                ctx->stats.rebinds++;
                return b;
            }
            session_drop_binding(ctx, s, i);
            continue; /* swapped-in binding now lives at i */
        }
        b->last_used = ++ctx->clock;
        return b;
    }
    /* 2) build a new binding, or retarget under binding/task budget */
    return session_acquire_binding(ctx, s, k, ki, ext_bufs, who);
}

/* ------------------------------------------------------------------ */
/* execution helpers                                                   */
/* ------------------------------------------------------------------ */

/* Copy/zero inputs for SESSION_COPY and CLEAN every buffer. */
static int upload_copy_inputs(s600_session *s, s600_binding *b,
                              const void *const *inputs,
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
        int is_in = (s->usage[j] == S600_USAGE_IN);
        const void *src = is_in ? inputs[in_i++] : NULL;
        if (is_in && src && s->buf_sz[j]) {
            /* memcpy covers the full descriptor size; only zero a tail if
             * the allocation is larger than the logical buffer. */
            memcpy(s->ptrs[j], src, (size_t)s->buf_sz[j]);
            if (s->alloc_sz[j] > s->buf_sz[j])
                memset((uint8_t *)s->ptrs[j] + s->buf_sz[j], 0,
                       (size_t)(s->alloc_sz[j] - s->buf_sz[j]));
        } else {
            memset(s->ptrs[j], 0, s->alloc_sz[j]);
        }
        /* Only buffers the device reads (IN and WORKSPACE) need a CLEAN;
         * the OUT buffer is write-only for the kernel and the caller's
         * output is copied out after completion, so no INVALIDATE is needed
         * either (see invalidate_first_out).  Non-cacheable buffers skip the
         * remaining CLEAN too: the device sees CPU writes to them directly. */
        if ((s->usage[j] == S600_USAGE_IN ||
             s->usage[j] == S600_USAGE_WORKSPACE) &&
            binding_buf_cacheable(b, j))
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
        if (!binding_buf_cacheable(b, j))
            continue; /* non-cacheable: CPU writes are visible to the device */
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
        if (!binding_buf_cacheable(b, j))
            continue; /* non-cacheable: no CLEAN needed */
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ptrs[j],
                               s->alloc_sz[j], BPU_MEM_CLEAN);
    }
}

/* Blocking submit+wait used by the synchronous APIs.  All tasks are
 * TASK_TYPE_TRIG_TASK so the same binding/task can also be submitted
 * asynchronously; blocking semantics are restored by waiting for this task
 * immediately after hb_bpu_core_process(). */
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
        rc = hb_bpu_task_wait(task, -1);
        if (rc != BPU_OK) {
            fprintf(stderr, "%s: hb_bpu_task_wait failed rc=%d (iter %d/%d)\n",
                    who, (int)rc, it + 1, iters);
            return -1;
        }
    }
    uint64_t t1 = mono_ns();
    if (out_us)
        *out_us = (double)(t1 - t0) / 1000.0 / (double)iters;
    return 0;
}

/* Copy path: invalidate the first OUT buffer (existing semantics).
 *
 * The COPY path allocates its data buffers with flag 0 (BPU_NON_CACHEABLE).
 * On this stack a non-cacheable buffer needs no INVALIDATE for the CPU to
 * observe device writes (and no CLEAN for a write-only OUT buffer): verified
 * on the board with flag-0 buffers that were dirtied by the CPU, written by
 * the device and read back without any cache maintenance.  Only cacheable
 * buffers need INVALIDATE after a device write.  Keeping this as a no-op for
 * COPY sessions removes one cache-flush call per copy-path task. */
static void invalidate_first_out(s600_session *s)
{
    (void)s;
}

/* EXT default: invalidate every OUT-type buffer (multi-output correctness). */
static void invalidate_all_out(s600_session *s, s600_binding *b)
{
    void **ptrs = binding_ptrs(s, b);
    for (size_t j = 0; j < s->nbuf; ++j) {
        if (!s->present[j] || s->usage[j] != S600_USAGE_OUT || !s->alloc_sz[j])
            continue;
        if (!binding_buf_cacheable(b, j))
            continue; /* non-cacheable output: CPU reads are coherent */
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
        if (!binding_buf_cacheable(b, j))
            continue; /* non-cacheable: INVALIDATE is not needed */
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ptrs[j],
                               s->alloc_sz[j], BPU_MEM_INVALIDATE);
    }
}

/* ------------------------------------------------------------------ */
/* async jobs and streams                                              */
/* ------------------------------------------------------------------ */

static int stream_valid(const s600_stream *st)
{
    return st && st->magic == S600_STREAM_MAGIC && st->ctx &&
           ctx_valid(st->ctx);
}

static void binding_apply_invalidate(s600_session *s, s600_binding *b,
                                     uint64_t mask)
{
    if (mask)
        invalidate_mask(s, b, mask);
}

/* Async job descriptors are allocated/freed once per submission; keep a
 * per-ctx free list so a steady stream of ops does not hit malloc/free. */
static s600_job *job_alloc(s600_ctx *ctx)
{
    s600_job *job = ctx->job_free;
    if (job) {
        ctx->job_free = job->next;
        memset(job, 0, sizeof(*job));
        return job;
    }
    return calloc(1, sizeof(*job));
}

static void job_release(s600_ctx *ctx, s600_job *job)
{
    if (!job)
        return;
    job->magic = 0;
    job->next = ctx->job_free;
    ctx->job_free = job;
}

/* Complete the oldest in-flight job: wait for its task, apply post-completion
 * cache maintenance/copy-out, release the binding and accounting.  Returns
 * 1 if a job was completed, 0 if the queue was empty, -1 if the wait failed
 * (the job is still retired). */
static int ctx_drain_one(s600_ctx *ctx)
{
    if (!ctx_valid(ctx) || !ctx->jobs_head)
        return 0;
    s600_job *job = ctx->jobs_head;
    int err = 0;
    hb_bpu_err_t rc = hb_bpu_task_wait(job->task, -1);
    if (rc != BPU_OK) {
        fprintf(stderr, "s600: async task wait failed rc=%d (seq=%llu)\\n",
                (int)rc, (unsigned long long)job->seq);
        err = -1;
    }
    ctx->jobs_head = job->next;
    if (!ctx->jobs_head)
        ctx->jobs_tail = NULL;

    s600_session *s = job->session;
    s600_binding *b = find_binding_by_id(s, job->binding_id);
    if (b)
        b->inflight = 0;

    if (job->is_copy) {
        if (s) {
            invalidate_first_out(s);
            if (s->out_idx >= 0 && job->copy_out && s->buf_sz[s->out_idx]) {
                size_t n = (size_t)s->buf_sz[s->out_idx];
                if (n > job->copy_out_size)
                    n = job->copy_out_size;
                if (n)
                    memcpy(job->copy_out, s->ptrs[s->out_idx], n);
            }
        }
    } else if (b && s) {
        binding_apply_invalidate(s, b, job->invalidate_mask);
    } else {
        fprintf(stderr, "s600: async job binding id %llu vanished (seq=%llu)\\n",
                (unsigned long long)job->binding_id,
                (unsigned long long)job->seq);
        err = -1;
    }

    if (job->image_legacy) {
        if (g_shared_image.legacy_inflight)
            g_shared_image.legacy_inflight--;
    } else if (job->slot_idx < g_shared_image.nslots &&
               g_shared_image.slots[job->slot_idx].inflight) {
        g_shared_image.slots[job->slot_idx].inflight--;
    }
    struct s600_graph *jg = job->graph;
    uint64_t seq = job->seq;
    if (ctx->ninflight)
        ctx->ninflight--;
    if (g_inflight_total)
        __atomic_sub_fetch(&g_inflight_total, 1, __ATOMIC_RELAXED);
    if (job->stream && job->stream->pending)
        job->stream->pending--;
    job_release(ctx, job);
    if (jg) {
        if (err)
            jg->last_error = -1;
        graph_job_done(jg);
    }
    pthread_mutex_lock(&ctx->sync_mu);
    __atomic_store_n(&ctx->drained_seq, seq, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&ctx->sync_cv);
    pthread_mutex_unlock(&ctx->sync_mu);
    return err ? -1 : 1;
}

static int ctx_drain_all(s600_ctx *ctx)
{
    int err = 0;
    while (ctx->jobs_head) {
        if (ctx_drain_one(ctx) != 1)
            err = -1;
    }
    return err;
}

static int ctx_drain_until_seq(s600_ctx *ctx, uint64_t seq)
{
    int err = 0;
    while (ctx->jobs_head && ctx->jobs_head->seq <= seq) {
        if (ctx_drain_one(ctx) != 1)
            err = -1;
    }
    return err;
}

/* ------------------------------------------------------------------ */
/* Device copy engine (DMA between BPU device addresses)               */
/* ------------------------------------------------------------------ */
typedef s600_copy_seg_t s600_copy_seg;

typedef struct s600_copy_job {
    struct s600_copy_job *next;
    uint64_t seq;      /* 1-based copy order within ctx */
    uint64_t wait_seq; /* wait until ctx->drained_seq >= wait_seq */
    size_t nsegs;
    s600_copy_seg segs[]; /* flexible array */
} s600_copy_job;

#ifndef S600_COPY_CPU_FAST_DEFAULT
#define S600_COPY_CPU_FAST_DEFAULT 1
#endif

/* CPU fast path for host-mapped BPU memory (s600_mem_alloc /
 * hb_bpu_mem_alloc).  Controlled by S600_COPY_CPU_FAST: unset/1/auto =
 * enabled (default), 0 = always use the DMA engine.  For cacheable memory the
 * source is invalidated before the CPU read and the destination cleaned after
 * the CPU write, mirroring the caller-side cache rules of the DMA path:
 * cacheable source written by the CPU must be CLEANed before the copy. */
static int copy_cpu_fast_mode(void)
{
    static int cached = -1;
    int m = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (m >= 0)
        return m;
    const char *e = getenv("S600_COPY_CPU_FAST");
    if (e && e[0] == '0' && e[1] == '\0')
        m = 0;
    else if (e && (e[0] == 'a' || e[0] == 'A'))
        m = 1;
    else
        m = S600_COPY_CPU_FAST_DEFAULT;
    __atomic_store_n(&cached, m, __ATOMIC_RELEASE);
    return m;
}

/* True when `b` starts exactly where `a` ends in both dst and src order
 * (overflow-safe; zero-byte segments never merge). */
static int copy_segs_contiguous(const s600_copy_seg *a, const s600_copy_seg *b)
{
    if (!a->bytes || !b->bytes)
        return 0;
    uintptr_t ad = (uintptr_t)a->dst;
    uintptr_t as = (uintptr_t)a->src;
    if (a->bytes > (size_t)(UINTPTR_MAX - ad) ||
        a->bytes > (size_t)(UINTPTR_MAX - as) ||
        a->bytes > SIZE_MAX - b->bytes)
        return 0;
    return ad + a->bytes == (uintptr_t)b->dst &&
           as + a->bytes == (uintptr_t)b->src;
}

/* Merge adjacent segments that are contiguous in both dst and src order so a
 * run of small segments becomes one copy (one hb_bpu_memcpy call or one CPU
 * memcpy).  Zero-byte segments are dropped.  Returns the compacted count. */
static size_t copy_coalesce_segs(s600_copy_seg *segs, size_t nsegs)
{
    size_t out = 0;
    for (size_t i = 0; i < nsegs; ++i) {
        s600_copy_seg sg = segs[i];
        if (!sg.bytes)
            continue;
        if (out && copy_segs_contiguous(&segs[out - 1], &sg)) {
            segs[out - 1].bytes += sg.bytes;
            continue;
        }
        if (out != i)
            segs[out] = sg;
        out++;
    }
    return out;
}

static int copy_seg_exec(const s600_copy_seg *sg, int cpu_fast);

/* Coalesce + execute a segment list directly (used for the inline quiescent
 * path); merges without modifying the caller's array. */
static int copy_exec_segs_direct(const s600_copy_seg *segs, size_t nsegs,
                                 int cpu_fast)
{
    s600_copy_seg cur = { NULL, NULL, 0 };
    for (size_t i = 0; i < nsegs; ++i) {
        s600_copy_seg sg = segs[i];
        if (!sg.bytes)
            continue;
        if (cur.bytes && copy_segs_contiguous(&cur, &sg)) {
            cur.bytes += sg.bytes;
            continue;
        }
        if (cur.bytes && copy_seg_exec(&cur, cpu_fast) != 0)
            return -1;
        cur = sg;
    }
    if (cur.bytes && copy_seg_exec(&cur, cpu_fast) != 0)
        return -1;
    return 0;
}

/* Execute one copy segment: CPU fast path when enabled and both endpoints are
 * recognized host-mapped BPU memory, otherwise the DMA engine.  Returns 0 on
 * success, -1 on failure. */
static int copy_seg_exec(const s600_copy_seg *sg, int cpu_fast)
{
    if (!sg || !sg->bytes)
        return 0;
    if (cpu_fast && sg->dst != sg->src) {
        int sc = hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)sg->src);
        int dc = hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)sg->dst);
        if (sc >= 0 && dc >= 0) {
            if (sc > 0)
                hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sg->src,
                                       (uint64_t)sg->bytes, BPU_MEM_INVALIDATE);
            memcpy(sg->dst, sg->src, sg->bytes);
            if (dc > 0)
                hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sg->dst,
                                       (uint64_t)sg->bytes, BPU_MEM_CLEAN);
            return 0;
        }
    }
    int32_t r = hb_bpu_memcpy((bpu_addr_t)(uintptr_t)sg->dst,
                              (bpu_addr_t)(uintptr_t)sg->src,
                              (uint64_t)sg->bytes, CPU_TO_BPU);
    return r == 0 ? 0 : -1;
}

static void *copy_worker_main(void *arg)
{
    s600_ctx *ctx = (s600_ctx *)arg;
    pthread_mutex_lock(&ctx->sync_mu);
    for (;;) {
        while (!ctx->copy_stop && !ctx->copy_head)
            pthread_cond_wait(&ctx->sync_cv, &ctx->sync_mu);
        if (ctx->copy_stop && !ctx->copy_head)
            break;
        s600_copy_job *job = ctx->copy_head;
        while (!ctx->copy_stop &&
               __atomic_load_n(&ctx->drained_seq, __ATOMIC_ACQUIRE) <
                   job->wait_seq)
            pthread_cond_wait(&ctx->sync_cv, &ctx->sync_mu);
        if (ctx->copy_stop)
            break;
        ctx->copy_head = job->next;
        if (!ctx->copy_head)
            ctx->copy_tail = NULL;
        pthread_mutex_unlock(&ctx->sync_mu);

        int rc = 0;
        int cpu_fast = copy_cpu_fast_mode();
        job->nsegs = copy_coalesce_segs(job->segs, job->nsegs);
        for (size_t i = 0; i < job->nsegs; ++i) {
            if (copy_seg_exec(&job->segs[i], cpu_fast) != 0) {
                rc = -1;
                break;
            }
        }
        pthread_mutex_lock(&ctx->sync_mu);
        ctx->copy_done++;
        if (rc != 0) {
            ctx->copy_errors++;
            ctx->copy_last_fail_seq = ctx->copy_done;
            fprintf(stderr, "s600_copy: DMA copy job %llu failed (src=%p dst=%p "
                            "nsegs=%zu)\n",
                    (unsigned long long)job->seq, (void *)job->segs[0].src,
                    job->segs[0].dst, job->nsegs);
        }
        free(job);
        pthread_cond_broadcast(&ctx->sync_cv);
    }
    pthread_mutex_unlock(&ctx->sync_mu);
    return NULL;
}

static int ctx_copy_start_locked(s600_ctx *ctx, const char *who)
{
    if (ctx->copy_thread_started)
        return 0;
    ctx->copy_stop = 0;
    int rc = pthread_create(&ctx->copy_thread, NULL, copy_worker_main, ctx);
    if (rc != 0) {
        fprintf(stderr, "%s: failed to create copy worker thread rc=%d\n",
                who, rc);
        return -1;
    }
    ctx->copy_thread_started = 1;
    return 0;
}

/* Wait until the first `target` copy jobs of ctx have completed.  May be
 * called by the ctx owner thread only (it may drain BPU jobs that copy jobs
 * depend on); copy worker never touches the BPU job queue. */
static int ctx_wait_copies_upto(s600_ctx *ctx, uint64_t target, const char *who)
{
    int rc = 0;
    pthread_mutex_lock(&ctx->sync_mu);
    while (ctx->copy_done < target) {
        if (ctx->jobs_head) {
            pthread_mutex_unlock(&ctx->sync_mu);
            int drc = ctx_drain_all(ctx);
            if (drc != 0)
                rc = -1;
            pthread_mutex_lock(&ctx->sync_mu);
            if (ctx->copy_done < target)
                pthread_cond_wait(&ctx->sync_cv, &ctx->sync_mu);
        } else {
            pthread_cond_wait(&ctx->sync_cv, &ctx->sync_mu);
        }
    }
    if (ctx->copy_last_fail_seq && ctx->copy_last_fail_seq <= target) {
        ctx->copy_last_fail_seq = 0;
        rc = -1;
    }
    pthread_mutex_unlock(&ctx->sync_mu);
    if (rc != 0 && who)
        fprintf(stderr, "%s: device copy job failed\n", who);
    return rc;
}

static int ctx_flush_copies(s600_ctx *ctx, const char *who)
{
    uint64_t target;
    pthread_mutex_lock(&ctx->sync_mu);
    target = ctx->copy_issued;
    pthread_mutex_unlock(&ctx->sync_mu);
    if (target == 0)
        return 0;
    return ctx_wait_copies_upto(ctx, target, who);
}

static int ctx_prepare_sync(s600_ctx *ctx, const char *who)
{
    ctx_note_owner(ctx);
    int rc = ctx_drain_all(ctx);
    if (ctx_flush_copies(ctx, who) != 0)
        rc = -1;
    return rc;
}

static int async_check_owner(s600_ctx *ctx, const char *who)
{
    (void)who;
    ctx_note_owner(ctx);
    return 0;
}

static int ctx_enqueue_job(s600_ctx *ctx, s600_stream *st, s600_job *job,
                           s600_session *s, s600_binding *b)
{
    /* Backpressure: the per-core hardware TRIG_TASK queue is finite (64 on
     * S600).  The callers cap ctx->ninflight at S600_INFLIGHT_LIMIT (<=56),
     * but if hb_bpu_core_process() still reports a failure (e.g. BPU_INVAL
     * -2 when the queue is full, or a transient error), drain the oldest
     * in-flight job and retry rather than returning an unenqueued task. */
    unsigned drained = 0;
    hb_bpu_err_t rc;
    for (;;) {
        rc = hb_bpu_core_process(ctx->core, b->task);
        if (rc == BPU_OK)
            break;
        if (!ctx->jobs_head) {
            fprintf(stderr, "s600: hb_bpu_core_process (async) failed rc=%d "
                            "(no in-flight job to drain)\n", (int)rc);
            return -1;
        }
        if (drained >= S600_HW_QUEUE_DEPTH * 2u) {
            fprintf(stderr, "s600: hb_bpu_core_process (async) still failed "
                            "rc=%d after draining %u jobs\n", (int)rc, drained);
            return -1;
        }
        if (ctx_drain_one(ctx) != 1) {
            fprintf(stderr, "s600: hb_bpu_core_process (async) failed rc=%d; "
                            "draining oldest job failed\n", (int)rc);
            return -1;
        }
        drained++;
    }
    b->inflight = 1;
    job->magic = S600_JOB_MAGIC;
    job->task = b->task;
    job->session = s;
    job->binding_id = b->id;
    job->stream = st;
    job->seq = ++ctx->next_seq;
    job->image_legacy = s->image_legacy;
    job->slot_idx = s->slot_idx;
    job->next = NULL;
    if (s->image_legacy) {
        g_shared_image.legacy_inflight++;
    } else if (s->slot_idx < g_shared_image.nslots) {
        g_shared_image.slots[s->slot_idx].inflight++;
    }
    if (ctx->jobs_tail)
        ctx->jobs_tail->next = job;
    else
        ctx->jobs_head = job;
    ctx->jobs_tail = job;
    ctx->ninflight++;
    __atomic_add_fetch(&g_inflight_total, 1, __ATOMIC_RELAXED);
    st->pending++;
    st->last_seq = job->seq;
    return 0;
}

static s600_binding *get_ext_binding_async(s600_ctx *ctx, s600_session *s,
                                           const s600_kernel_t *k,
                                           const kinfo_t *ki,
                                           void *const *ext_bufs,
                                           const char *who)
{
    for (;;) {
        uint64_t busy_id = 0;
        for (size_t i = 0; i < s->nbindings; ) {
            s600_binding *b = &s->bindings[i];
            if (!binding_ptrs_match(s, b, ki, ext_bufs)) {
                ++i;
                continue;
            }
            if (binding_is_free(b)) {
                int stale = binding_iova_stale(s, b, ctx->core_index);
                if (stale < 0) {
                    fprintf(stderr, "%s: cached EXT binding buffer mapping is "
                                    "gone (freed BPU buffer not reallocated); "
                                    "call s600_purge_bindings() after freeing "
                                    "BPU buffers\n", who);
                    return NULL;
                }
                if (stale > 0) {
                    if (binding_retarget(ctx, s, b, k, ki, ext_bufs, who) == 0) {
                        b->last_used = ++ctx->clock;
                        ctx->stats.rebinds++;
                        return b;
                    }
                    session_drop_binding(ctx, s, i);
                    continue; /* swapped-in binding now lives at i */
                }
                b->last_used = ++ctx->clock;
                return b;
            }
            if (!busy_id)
                busy_id = b->id;
            ++i;
        }
        if (busy_id) {
            /* The same pointer set is still in flight.  No free duplicate
             * exists, so wait for that task and reuse its binding. */
            s600_binding *busy = find_binding_by_id(s, busy_id);
            while (busy && busy->inflight) {
                if (ctx_drain_one(ctx) != 1) {
                    fprintf(stderr, "%s: failed draining in-flight binding\n",
                            who);
                    return NULL;
                }
                busy = find_binding_by_id(s, busy_id);
            }
            if (busy && !busy->inflight) {
                size_t bi = (size_t)(busy - s->bindings);
                int stale = binding_iova_stale(s, busy, ctx->core_index);
                if (stale < 0) {
                    fprintf(stderr, "%s: cached EXT binding buffer mapping is "
                                    "gone (freed BPU buffer not reallocated); "
                                    "call s600_purge_bindings() after freeing "
                                    "BPU buffers\n", who);
                    return NULL;
                }
                if (stale > 0) {
                    if (binding_retarget(ctx, s, busy, k, ki, ext_bufs,
                                         who) == 0) {
                        busy->last_used = ++ctx->clock;
                        ctx->stats.rebinds++;
                        return busy;
                    }
                    session_drop_binding(ctx, s, bi);
                    continue;
                }
                busy->last_used = ++ctx->clock;
                return busy;
            }
            continue;
        }
        s600_binding *b = session_acquire_binding(ctx, s, k, ki, ext_bufs,
                                                  who);
        if (b)
            return b;
        return NULL;
    }
}

/* Validate the copy-path arguments shared by sync/async entry points.
 * `output` may be NULL only when the kernel has no OUT buffer. */
static int validate_copy_args(const s600_kernel_t *k, const kinfo_t *ki,
                              const void *const *inputs, size_t ninputs,
                              const void *output, size_t output_size,
                              const char *who)
{
    (void)k;
    if (ninputs < ki->nin) {
        fprintf(stderr, "%s: not enough inputs: need %zu, got %zu\n",
                who, ki->nin, ninputs);
        return -1;
    }
    if (ki->nin && !inputs) {
        fprintf(stderr, "%s: inputs is NULL with %zu input buffers\n",
                who, ki->nin);
        return -1;
    }
    if (ki->out_idx >= 0) {
        if (!output) {
            fprintf(stderr, "%s: output is NULL but kernel has an OUT buffer "
                            "(idx %d, %llu bytes)\n",
                    who, ki->out_idx, (unsigned long long)ki->out_size);
            return -1;
        }
        if (output_size < (size_t)ki->out_size) {
            fprintf(stderr, "%s: output_size %zu smaller than OUT buffer size "
                            "%llu (idx %d)\n",
                    who, output_size, (unsigned long long)ki->out_size,
                    ki->out_idx);
            return -1;
        }
    }
    return 0;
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
    rlim_t want = (rlim_t)S600_MAX_TASKS * 4u * S600_MAX_CORES + 1024u;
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

s600_ctx *s600_open_on_core(uint32_t core_index)
{
    if (core_index >= S600_MAX_CORES) {
        fprintf(stderr, "s600_open_on_core: core %u out of range (max %d)\n",
                core_index, S600_MAX_CORES);
        return NULL;
    }
    uint32_t available = hb_bpu_core_num();
    if (core_index >= available) {
        fprintf(stderr, "s600_open_on_core: core %u not available (%u cores)\n",
                core_index, available);
        return NULL;
    }
    s600_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        fprintf(stderr, "s600_open_on_core: out of memory\n");
        return NULL;
    }
    runtime_raise_nofile();
    pthread_mutex_init(&ctx->sync_mu, NULL);
    pthread_cond_init(&ctx->sync_cv, NULL);
    ctx->owner_thread = pthread_self();
    ctx->owner_valid = 1;
    ctx->magic = S600_CTX_MAGIC;
    ctx->core_index = core_index;
    ctx->default_stream.magic = S600_STREAM_MAGIC;
    ctx->default_stream.ctx = ctx;
    return ctx;
}

s600_ctx *s600_open(void)
{
    return s600_open_on_core(0);
}

uint32_t s600_ctx_core(const s600_ctx *ctx)
{
    if (!ctx || ctx->magic != S600_CTX_MAGIC)
        return UINT32_MAX;
    return ctx->core_index;
}

int s600_open_multi(uint32_t ncores, s600_ctx **out)
{
    if (!out) {
        fprintf(stderr, "s600_open_multi: out is NULL\n");
        return -1;
    }
    uint32_t available = hb_bpu_core_num();
    if (available > S600_MAX_CORES)
        available = S600_MAX_CORES;
    if (ncores == 0)
        ncores = available;
    if (ncores < 1 || ncores > available || ncores > S600_MAX_CORES) {
        fprintf(stderr, "s600_open_multi: invalid ncores %u (available %u, "
                        "max %d)\n", ncores, available, S600_MAX_CORES);
        return -1;
    }
    uint32_t opened = 0;
    for (; opened < ncores; ++opened) {
        out[opened] = s600_open_on_core(opened);
        if (!out[opened]) {
            for (uint32_t j = 0; j < opened; ++j) {
                s600_close(out[j]);
                out[j] = NULL;
            }
            return -1;
        }
    }
    return (int)opened;
}

int s600_purge_bindings(s600_ctx *ctx)
{
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_purge_bindings: invalid context (NULL or closed)\n");
        return -1;
    }
    /* Complete all queued work first: in-flight jobs reference binding tasks,
     * blobs and caller BPU buffers, so they must be retired before any cached
     * binding is freed. */
    int rc = ctx_drain_all(ctx);
    if (ctx_flush_copies(ctx, "s600_purge_bindings") != 0)
        rc = -1;
    if (rc != 0)
        fprintf(stderr, "s600_purge_bindings: draining in-flight work failed; "
                        "caches are still purged\n");
    ctx_invalidate_graphs(ctx);
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s || s->mode != SESSION_EXT)
            continue;
        ctx->sessions[i] = NULL;
        if (ctx->nsessions)
            ctx->nsessions--;
        session_free(ctx, s);
    }
    return rc;
}

int s600_kernel_invalidate(s600_ctx *ctx, const s600_kernel_t *k)
{
    if (!ctx_valid(ctx) || !k) {
        fprintf(stderr, "s600_kernel_invalidate: invalid context or kernel\n");
        return -1;
    }
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s || !same_kernel_fields(s, k))
            continue;
        if (session_has_inflight(s)) {
            fprintf(stderr, "s600_kernel_invalidate: kernel still has "
                            "in-flight/pinned work; sync/destroy graphs first\n");
            return -1;
        }
    }
    int evicted = 0;
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        s600_session *s = ctx->sessions[i];
        if (!s || !same_kernel_fields(s, k))
            continue;
        session_evict_specific(ctx, s);
        evicted++;
    }
    return evicted;
}

void s600_reset(s600_ctx *ctx)
{
    if (!ctx_valid(ctx))
        return;
    /* Complete all queued async work before freeing sessions/tasks. */
    (void)ctx_drain_all(ctx);
    (void)ctx_flush_copies(ctx, "s600_reset");
    ctx_invalidate_graphs(ctx);
    for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
        if (ctx->sessions[i]) {
            session_free(ctx, ctx->sessions[i]);
            ctx->sessions[i] = NULL;
        }
    }
    ctx->nsessions = 0;
    memset(ctx->kinfo_cache, 0, sizeof(ctx->kinfo_cache));
    /* Force the next legacy/base-0 run to re-copy the active image, in case
     * the caller changed kernel image bytes in place and called reset().
     * Arena slots stay resident; session misses re-hash and refresh them. */
    pthread_mutex_lock(&g_image_lock);
    g_shared_image.active_src = NULL;
    g_shared_image.active_len = 0;
    g_shared_image.legacy_active = 0;
    g_shared_image.legacy_bytes = 0;
    pthread_mutex_unlock(&g_image_lock);
}

void s600_close(s600_ctx *ctx)
{
    if (!ctx)
        return;
    if (ctx->magic == S600_CTX_MAGIC) {
        (void)ctx_drain_all(ctx);
        (void)ctx_flush_copies(ctx, "s600_close");
        ctx_invalidate_graphs(ctx);
        pthread_mutex_lock(&ctx->sync_mu);
        if (ctx->copy_thread_started) {
            ctx->copy_stop = 1;
            pthread_cond_broadcast(&ctx->sync_cv);
        }
        pthread_mutex_unlock(&ctx->sync_mu);
        if (ctx->copy_thread_started) {
            pthread_join(ctx->copy_thread, NULL);
            ctx->copy_thread_started = 0;
        }
        s600_stream *st = ctx->streams;
        ctx->streams = NULL;
        while (st) {
            s600_stream *next = st->next;
            st->magic = 0;
            st->ctx = NULL;
            free(st);
            st = next;
        }
        ctx->default_stream.magic = 0;
        ctx->default_stream.ctx = NULL;
        for (size_t i = 0; i < S600_MAX_SESSIONS; ++i) {
            if (ctx->sessions[i]) {
                session_free(ctx, ctx->sessions[i]);
                ctx->sessions[i] = NULL;
            }
        }
        ctx->nsessions = 0;
        while (ctx->job_free) {
            s600_job *j = ctx->job_free;
            ctx->job_free = j->next;
            free(j);
        }
        if (ctx->core_ok) {
            hb_bpu_core_close(ctx->core);
            ctx->core_ok = 0;
        }
        /* Shared image is process-wide and intentionally kept until process
         * exit; clearing the active marker only forces a legacy recopy next
         * run (arena slots remain valid). */
        pthread_mutex_lock(&g_image_lock);
        g_shared_image.active_src = NULL;
        g_shared_image.active_len = 0;
        g_shared_image.legacy_active = 0;
        g_shared_image.legacy_bytes = 0;
        pthread_mutex_unlock(&g_image_lock);
        pthread_mutex_destroy(&ctx->sync_mu);
        pthread_cond_destroy(&ctx->sync_cv);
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
    if (ctx->capture_graph) {
        fprintf(stderr, "%s: copy-path runs cannot be captured into a graph; "
                        "use s600_run_ext() or stop capture first\n", who);
        return -1;
    }
    if (scan_kernel_cached(ctx, k, &ki, who) != 0)
        return -1;
    if (validate_copy_args(k, &ki, inputs, ninputs, output, output_size,
                           who) != 0)
        return -1;
    if (ctx_prepare_sync(ctx, who) != 0)
        return -1;
    if (ensure_core(ctx, who) != 0)
        return -1;
    s600_session *s = get_session_copy(ctx, k, &ki, who);
    if (!s)
        return -1;
    if (s->nbindings < 1) {
        fprintf(stderr, "%s: internal error: copy session has no binding\n", who);
        return -1;
    }
    if (upload_copy_inputs(s, &s->bindings[0], inputs, ninputs, who) != 0)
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
    if (scan_kernel_cached(ctx, k, &ki, who) != 0)
        return -1;
    if (validate_ext_args(k, &ki, bufs, nbufs, who) != 0)
        return -1;
    if (ctx_prepare_sync(ctx, who) != 0)
        return -1;
    if (ensure_core(ctx, who) != 0)
        return -1;
    s600_session *s = session_find(ctx, SESSION_EXT, k, &ki, 0);
    if (s) {
        if (arena_validate_session(ctx, s, k, who) != 0)
            return -1;
    } else {
        ctx->stats.misses++;
        image_place_t place;
        if (arena_ensure_kernel(ctx, k, &place.off, &place.legacy,
                                &place.slot_idx, who) != 0)
            return -1;
        s = session_create(ctx, k, &ki, SESSION_EXT, 0, &place, bufs, who);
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
    if (ctx->capture_graph) {
        uint64_t cm = use_masks ? clean_mask : UINT64_MAX;
        uint64_t im = use_masks ? invalidate_mask_bits : UINT64_MAX;
        if (graph_capture_record(ctx, k, bufs, nbufs, cm, im) != 0)
            return -1;
    }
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

/* ------------------------------------------------------------------ */
/* public async/stream API                                             */
/* ------------------------------------------------------------------ */

s600_stream *s600_stream_create(s600_ctx *ctx)
{
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_stream_create: invalid context (NULL or closed)\n");
        return NULL;
    }
    s600_stream *st = calloc(1, sizeof(*st));
    if (!st) {
        fprintf(stderr, "s600_stream_create: out of memory\n");
        return NULL;
    }
    st->magic = S600_STREAM_MAGIC;
    st->ctx = ctx;
    st->next = ctx->streams;
    ctx->streams = st;
    return st;
}

int s600_stream_destroy(s600_stream *st)
{
    if (!stream_valid(st)) {
        fprintf(stderr, "s600_stream_destroy: invalid stream\n");
        return -1;
    }
    s600_ctx *ctx = st->ctx;
    if (st == &ctx->default_stream) {
        fprintf(stderr, "s600_stream_destroy: cannot destroy the implicit default stream\n");
        return -1;
    }
    int rc = 0;
    if (st->last_seq > ctx->drained_seq)
        rc = ctx_drain_until_seq(ctx, st->last_seq);
    if (ctx_flush_copies(ctx, "s600_stream_destroy") != 0)
        rc = -1;
    s600_stream **pp = &ctx->streams;
    while (*pp && *pp != st)
        pp = &(*pp)->next;
    if (*pp == st)
        *pp = st->next;
    st->magic = 0;
    st->ctx = NULL;
    st->next = NULL;
    free(st);
    return rc;
}

int s600_stream_sync(s600_stream *st)
{
    if (!stream_valid(st)) {
        fprintf(stderr, "s600_stream_sync: invalid stream\n");
        return -1;
    }
    s600_ctx *ctx = st->ctx;
    int rc = 0;
    if (st->last_seq > ctx->drained_seq)
        rc = ctx_drain_until_seq(ctx, st->last_seq);
    if (ctx_flush_copies(ctx, "s600_stream_sync") != 0)
        rc = -1;
    return rc;
}

int s600_ctx_sync(s600_ctx *ctx)
{
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_ctx_sync: invalid context (NULL or closed)\n");
        return -1;
    }
    return ctx_prepare_sync(ctx, "s600_ctx_sync");
}

int s600_run_ext_async(s600_stream *st, const s600_kernel_t *k,
                       void *const *bufs, size_t nbufs,
                       uint64_t clean_mask, uint64_t invalidate_mask)
{
    const char *who = "s600_run_ext_async";
    kinfo_t ki;

    if (!stream_valid(st)) {
        fprintf(stderr, "%s: invalid stream\n", who);
        return -1;
    }
    s600_ctx *ctx = st->ctx;
    if (scan_kernel_cached(ctx, k, &ki, who) != 0)
        return -1;
    if (validate_ext_args(k, &ki, bufs, nbufs, who) != 0)
        return -1;
    if (async_check_owner(ctx, who) != 0)
        return -1;
    if (ensure_core(ctx, who) != 0)
        return -1;
    if (ctx_flush_copies(ctx, who) != 0)
        return -1;
    while (ctx->ninflight >= S600_INFLIGHT_LIMIT) {
        if (ctx_drain_one(ctx) != 1) {
            fprintf(stderr, "%s: queue full and no in-flight job to drain\n",
                    who);
            return -1;
        }
    }

    s600_session *s = session_find(ctx, SESSION_EXT, k, &ki, 0);
    if (s) {
        if (arena_validate_session(ctx, s, k, who) != 0)
            return -1;
    } else {
        ctx->stats.misses++;
        image_place_t place;
        if (arena_ensure_kernel(ctx, k, &place.off, &place.legacy,
                                &place.slot_idx, who) != 0)
            return -1;
        s = session_create(ctx, k, &ki, SESSION_EXT, 0, &place, bufs, who);
        if (!s)
            return -1;
    }
    s600_binding *b = get_ext_binding_async(ctx, s, k, &ki, bufs, who);
    if (!b)
        return -1;

    s600_job *job = job_alloc(ctx);
    if (!job) {
        fprintf(stderr, "%s: out of memory allocating async job\n", who);
        return -1;
    }
    if (clean_mask)
        clean_ext_mask(s, b, clean_mask);

    job->is_copy = 0;
    job->invalidate_mask = invalidate_mask;
    if (ctx_enqueue_job(ctx, st, job, s, b) != 0) {
        job_release(ctx, job);
        return -1;
    }
    if (ctx->capture_graph &&
        graph_capture_record(ctx, k, bufs, nbufs, clean_mask,
                             invalidate_mask) != 0)
        return -1;
    return 0;
}

int s600_run_async(s600_stream *st, const s600_kernel_t *k,
                   void *const *inputs, size_t ninputs,
                   void *out, size_t out_size)
{
    const char *who = "s600_run_async";
    kinfo_t ki;

    if (!stream_valid(st)) {
        fprintf(stderr, "%s: invalid stream\n", who);
        return -1;
    }
    s600_ctx *ctx = st->ctx;
    if (ctx->capture_graph) {
        fprintf(stderr, "%s: copy-path async cannot be captured into a graph; "
                        "use s600_run_ext_async() or stop capture first\n", who);
        return -1;
    }
    if (scan_kernel_cached(ctx, k, &ki, who) != 0)
        return -1;
    if (validate_copy_args(k, &ki, (const void *const *)inputs, ninputs, out,
                           out_size, who) != 0)
        return -1;
    if (async_check_owner(ctx, who) != 0)
        return -1;
    if (ensure_core(ctx, who) != 0)
        return -1;
    if (ctx_flush_copies(ctx, who) != 0)
        return -1;
    while (ctx->ninflight >= S600_INFLIGHT_LIMIT) {
        if (ctx_drain_one(ctx) != 1) {
            fprintf(stderr, "%s: queue full and no in-flight job to drain\n",
                    who);
            return -1;
        }
    }

    s600_session *chosen = NULL;
    for (;;) {
        /* 1) reuse a free ring slot for this kernel */
        for (int slot = 0; slot < S600_COPY_RING_SLOTS; ++slot) {
            s600_session *cs = session_lookup(ctx, SESSION_COPY, k, &ki, slot);
            if (cs && cs->nbindings > 0 && binding_is_free(&cs->bindings[0])) {
                if (arena_validate_session(ctx, cs, k, who) != 0)
                    return -1;
                chosen = cs;
                chosen->last_used = ++ctx->clock;
                ctx->stats.hits++;
                break;
            }
        }
        if (chosen)
            break;
        /* 2) allocate a new ring slot if one does not exist yet */
        int missing = -1;
        for (int slot = 0; slot < S600_COPY_RING_SLOTS; ++slot) {
            if (!session_lookup(ctx, SESSION_COPY, k, &ki, slot)) {
                missing = slot;
                break;
            }
        }
        if (missing >= 0) {
            ctx->stats.misses++;
            image_place_t place;
            if (arena_ensure_kernel(ctx, k, &place.off, &place.legacy,
                                    &place.slot_idx, who) != 0)
                return -1;
            chosen = session_create(ctx, k, &ki, SESSION_COPY, missing, &place,
                                    NULL, who);
            if (!chosen)
                return -1;
            break;
        }
        /* 3) all ring slots are in flight: wait for the oldest job */
        if (ctx_drain_one(ctx) != 1) {
            fprintf(stderr, "%s: copy ring full and no in-flight job to drain\n",
                    who);
            return -1;
        }
    }

    if (chosen->nbindings < 1 || !binding_is_free(&chosen->bindings[0])) {
        fprintf(stderr, "%s: internal error: selected copy slot is not free\n",
                who);
        return -1;
    }
    s600_binding *b = &chosen->bindings[0];
    if (upload_copy_inputs(chosen, b, (const void *const *)inputs, ninputs,
                           who) != 0)
        return -1;

    s600_job *job = job_alloc(ctx);
    if (!job) {
        fprintf(stderr, "%s: out of memory allocating async job\n", who);
        return -1;
    }
    job->is_copy = 1;
    job->copy_out = out;
    job->copy_out_size = out_size;
    job->copy_out_buf_sz = (ki.out_idx >= 0) ? ki.out_size : 0;
    if (ctx_enqueue_job(ctx, st, job, chosen, b) != 0) {
        job_release(ctx, job);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Device copy engine public API                                       */
/* ------------------------------------------------------------------ */
static int copy_job_enqueue(s600_ctx *ctx, s600_stream *st,
                            const s600_copy_seg *segs, size_t nsegs,
                            const char *who)
{
    if (!nsegs)
        return 0;
    if (!segs) {
        fprintf(stderr, "%s: segs is NULL with nsegs=%zu\n", who, nsegs);
        return -1;
    }
    if (nsegs > (SIZE_MAX - sizeof(s600_copy_job)) /
                    sizeof(s600_copy_seg)) {
        fprintf(stderr, "%s: nsegs overflow\n", who);
        return -1;
    }
    /* Inline CPU fast path: when the ctx is completely quiescent (no BPU job
     * pending, no copy job pending, this stream caught up), execute the copy
     * in the caller before returning and advance copy_issued/copy_done
     * together.  Completion/ordering is identical to a completed async job,
     * but avoids the ~13-15us worker wakeup/sync round trip for small KV
     * writes.  If any BPU/copy work is pending we fall through to the ordered
     * worker job (which waits for wait_seq and runs in FIFO order). */
    int cpu_fast = copy_cpu_fast_mode();
    if (cpu_fast) {
        int can_inline;
        pthread_mutex_lock(&ctx->sync_mu);
        can_inline = ctx->jobs_head == NULL && ctx->copy_head == NULL &&
                     ctx->copy_done == ctx->copy_issued &&
                     ctx->ninflight == 0 &&
                     (!st || st->last_seq <= ctx->drained_seq);
        pthread_mutex_unlock(&ctx->sync_mu);
        if (can_inline) {
            int ir = copy_exec_segs_direct(segs, nsegs, cpu_fast);
            pthread_mutex_lock(&ctx->sync_mu);
            ctx->copy_issued++;
            ctx->copy_done = ctx->copy_issued;
            if (ir != 0) {
                ctx->copy_errors++;
                ctx->copy_last_fail_seq = ctx->copy_done;
                fprintf(stderr, "%s: inline copy job %llu failed\n", who,
                        (unsigned long long)ctx->copy_done);
            }
            pthread_cond_broadcast(&ctx->sync_cv);
            pthread_mutex_unlock(&ctx->sync_mu);
            return 0;
        }
    }
    size_t bytes = sizeof(s600_copy_job) + nsegs * sizeof(s600_copy_seg);
    s600_copy_job *job = malloc(bytes);
    if (!job) {
        fprintf(stderr, "%s: out of memory allocating copy job\n", who);
        return -1;
    }
    memset(job, 0, sizeof(*job));
    job->nsegs = nsegs;
    memcpy(job->segs, segs, nsegs * sizeof(*segs));
    pthread_mutex_lock(&ctx->sync_mu);
    if (ctx_copy_start_locked(ctx, who) != 0) {
        pthread_mutex_unlock(&ctx->sync_mu);
        free(job);
        return -1;
    }
    job->seq = ++ctx->copy_issued;
    job->wait_seq = st ? st->last_seq : 0;
    if (ctx->copy_tail)
        ctx->copy_tail->next = job;
    else
        ctx->copy_head = job;
    ctx->copy_tail = job;
    pthread_cond_broadcast(&ctx->sync_cv);
    pthread_mutex_unlock(&ctx->sync_mu);
    return 0;
}

int s600_copy_async(s600_stream *st, void *dst, const void *src, size_t nbytes)
{
    const char *who = "s600_copy_async";
    if (!stream_valid(st)) {
        fprintf(stderr, "%s: invalid stream\n", who);
        return -1;
    }
    if (!dst || !src || nbytes == 0) {
        fprintf(stderr, "%s: invalid copy args dst=%p src=%p nbytes=%zu\n",
                who, dst, src, nbytes);
        return -1;
    }
    s600_ctx *ctx = st->ctx;
    s600_copy_seg seg = { dst, src, nbytes };
    return copy_job_enqueue(ctx, st, &seg, 1, who);
}

int s600_copy_segs_async(s600_stream *st, const s600_copy_seg_t *segs,
                         size_t nsegs)
{
    const char *who = "s600_copy_segs_async";
    if (!stream_valid(st)) {
        fprintf(stderr, "%s: invalid stream\n", who);
        return -1;
    }
    if (nsegs == 0)
        return 0;
    if (!segs) {
        fprintf(stderr, "%s: segs is NULL with nsegs=%zu\n", who, nsegs);
        return -1;
    }
    if (nsegs > SIZE_MAX / sizeof(s600_copy_seg_t)) {
        fprintf(stderr, "%s: nsegs overflow\n", who);
        return -1;
    }
    for (size_t i = 0; i < nsegs; ++i) {
        if (segs[i].bytes && (!segs[i].dst || !segs[i].src)) {
            fprintf(stderr, "%s: segment %zu has NULL dst/src (bytes=%zu)\n",
                    who, i, segs[i].bytes);
            return -1;
        }
    }
    return copy_job_enqueue(st->ctx, st, segs, nsegs, who);
}

int s600_gather_rows_async(s600_stream *st, void *dst, const void *table,
                           const uint64_t *row_indices, size_t nrows,
                           size_t row_bytes)
{
    const char *who = "s600_gather_rows_async";
    if (!stream_valid(st)) {
        fprintf(stderr, "%s: invalid stream\n", who);
        return -1;
    }
    if (!dst || !table || !row_indices || nrows == 0 || row_bytes == 0) {
        fprintf(stderr, "%s: invalid gather args dst=%p table=%p idx=%p "
                        "nrows=%zu row_bytes=%zu\n",
                who, dst, table, (const void *)row_indices, nrows, row_bytes);
        return -1;
    }
    if (nrows > SIZE_MAX / sizeof(s600_copy_seg) ||
        nrows > SIZE_MAX / row_bytes) {
        fprintf(stderr, "%s: nrows/row_bytes overflow\n", who);
        return -1;
    }
    s600_copy_seg *segs = calloc(nrows, sizeof(*segs));
    if (!segs) {
        fprintf(stderr, "%s: out of memory\n", who);
        return -1;
    }
    for (size_t i = 0; i < nrows; ++i) {
        uint64_t off = row_indices[i] * (uint64_t)row_bytes;
        segs[i].dst = (uint8_t *)dst + i * row_bytes;
        segs[i].src = (const uint8_t *)table + (size_t)off;
        segs[i].bytes = row_bytes;
    }
    int rc = copy_job_enqueue(st->ctx, st, segs, nrows, who);
    free(segs);
    return rc;
}

int s600_copy(s600_ctx *ctx, void *dst, const void *src, size_t nbytes)
{
    const char *who = "s600_copy";
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "%s: invalid context (NULL or closed)\n", who);
        return -1;
    }
    if (!dst || !src || nbytes == 0) {
        fprintf(stderr, "%s: invalid copy args dst=%p src=%p nbytes=%zu\n",
                who, dst, src, nbytes);
        return -1;
    }
    if (ctx_prepare_sync(ctx, who) != 0)
        return -1;
    s600_copy_seg seg = { dst, src, nbytes };
    if (copy_seg_exec(&seg, copy_cpu_fast_mode()) != 0) {
        fprintf(stderr, "%s: copy failed (dst=%p src=%p bytes=%zu)\n",
                who, dst, src, nbytes);
        return -1;
    }
    return 0;
}

int s600_gather_rows(s600_ctx *ctx, void *dst, const void *table,
                     const uint64_t *row_indices, size_t nrows,
                     size_t row_bytes)
{
    const char *who = "s600_gather_rows";
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "%s: invalid context (NULL or closed)\n", who);
        return -1;
    }
    if (!dst || !table || !row_indices || nrows == 0 || row_bytes == 0) {
        fprintf(stderr, "%s: invalid gather args\n", who);
        return -1;
    }
    if (nrows > SIZE_MAX / row_bytes) {
        fprintf(stderr, "%s: nrows/row_bytes overflow\n", who);
        return -1;
    }
    if (ctx_prepare_sync(ctx, who) != 0)
        return -1;
    int cpu_fast = copy_cpu_fast_mode();
    for (size_t i = 0; i < nrows; ++i) {
        uint64_t off = row_indices[i] * (uint64_t)row_bytes;
        s600_copy_seg seg = {
            (uint8_t *)dst + i * row_bytes,
            (const uint8_t *)table + (size_t)off,
            row_bytes,
        };
        if (copy_seg_exec(&seg, cpu_fast) != 0) {
            fprintf(stderr, "%s: gather row %zu failed\n", who, i);
            return -1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Events                                                              */
/* ------------------------------------------------------------------ */
#define S600_EVENT_MAGIC 0x53364556u /* "S6EV" */

struct s600_event {
    uint32_t magic;
    s600_ctx *ctx;
    s600_stream *stream;
    uint64_t bpu_seq;  /* producer stream last_seq at record */
    uint64_t copy_seq; /* ctx copy_issued at record */
    int recorded;
};

static void ctx_note_owner(s600_ctx *ctx)
{
    if (ctx_valid(ctx)) {
        ctx->owner_thread = pthread_self();
        ctx->owner_valid = 1;
    }
}

static int event_cond_wait(s600_ctx *ctx, int timeout_ms)
{
    if (timeout_ms < 0)
        return pthread_cond_wait(&ctx->sync_cv, &ctx->sync_mu);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000L;
    }
    int rc = pthread_cond_timedwait(&ctx->sync_cv, &ctx->sync_mu, &ts);
    return rc == ETIMEDOUT ? 1 : 0;
}

s600_event *s600_event_create(s600_ctx *ctx)
{
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_event_create: invalid context (NULL or closed)\n");
        return NULL;
    }
    s600_event *ev = calloc(1, sizeof(*ev));
    if (!ev) {
        fprintf(stderr, "s600_event_create: out of memory\n");
        return NULL;
    }
    ev->magic = S600_EVENT_MAGIC;
    ev->ctx = ctx;
    ctx_note_owner(ctx);
    return ev;
}

int s600_event_record(s600_event *ev, s600_stream *st)
{
    if (!ev || ev->magic != S600_EVENT_MAGIC) {
        fprintf(stderr, "s600_event_record: invalid event\n");
        return -1;
    }
    if (!stream_valid(st) || st->ctx != ev->ctx) {
        fprintf(stderr, "s600_event_record: invalid stream or ctx mismatch\n");
        return -1;
    }
    s600_ctx *ctx = ev->ctx;
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_event_record: context closed\n");
        return -1;
    }
    ctx_note_owner(ctx);
    pthread_mutex_lock(&ctx->sync_mu);
    ev->stream = st;
    ev->bpu_seq = st->last_seq;
    ev->copy_seq = ctx->copy_issued;
    ev->recorded = 1;
    pthread_cond_broadcast(&ctx->sync_cv);
    pthread_mutex_unlock(&ctx->sync_mu);
    return 0;
}

int s600_event_query(const s600_event *ev)
{
    if (!ev || ev->magic != S600_EVENT_MAGIC || !ev->recorded)
        return -1;
    s600_ctx *ctx = ev->ctx;
    if (!ctx_valid(ctx))
        return -1;
    uint64_t ds = __atomic_load_n(&ctx->drained_seq, __ATOMIC_ACQUIRE);
    if (ds < ev->bpu_seq)
        return 0;
    pthread_mutex_lock(&ctx->sync_mu);
    int done = ctx->copy_done >= ev->copy_seq;
    pthread_mutex_unlock(&ctx->sync_mu);
    return done ? 1 : 0;
}

int s600_event_sync(s600_event *ev, int timeout_ms)
{
    if (!ev || ev->magic != S600_EVENT_MAGIC || !ev->recorded) {
        fprintf(stderr, "s600_event_sync: invalid or unrecorded event\n");
        return -1;
    }
    s600_ctx *ctx = ev->ctx;
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_event_sync: context closed\n");
        return -1;
    }
    uint64_t bs = ev->bpu_seq, cs = ev->copy_seq;
    /* Same owner thread as the producer ctx: drive its queue here (safe,
     * single-threaded ctx contract).  Other threads wait on the completion
     * condition variable while the producer thread drains its ctx. */
    if (ctx->owner_valid && pthread_equal(ctx->owner_thread, pthread_self())) {
        int rc = 0;
        if (bs > __atomic_load_n(&ctx->drained_seq, __ATOMIC_ACQUIRE) &&
            ctx_drain_until_seq(ctx, bs) != 0)
            rc = -1;
        if (ctx_wait_copies_upto(ctx, cs, "s600_event_sync") != 0)
            rc = -1;
        return rc;
    }
    pthread_mutex_lock(&ctx->sync_mu);
    int rc = 0;
    while (__atomic_load_n(&ctx->drained_seq, __ATOMIC_ACQUIRE) < bs ||
           ctx->copy_done < cs) {
        int w = event_cond_wait(ctx, timeout_ms);
        if (w != 0) {
            rc = -1;
            break;
        }
    }
    if (rc == 0 && ctx->copy_last_fail_seq &&
        ctx->copy_last_fail_seq <= cs)
        rc = -1;
    pthread_mutex_unlock(&ctx->sync_mu);
    return rc;
}

int s600_stream_wait_event(s600_stream *st, s600_event *ev)
{
    if (!stream_valid(st)) {
        fprintf(stderr, "s600_stream_wait_event: invalid stream\n");
        return -1;
    }
    if (!ev || ev->magic != S600_EVENT_MAGIC || !ev->recorded) {
        fprintf(stderr, "s600_stream_wait_event: invalid or unrecorded event\n");
        return -1;
    }
    if (ev->ctx != st->ctx) {
        /* Cross-core: libbpu has no public device event primitive; wait for
         * the producer point on the host so subsequent consumer submissions
         * are ordered after it. */
        return s600_event_sync(ev, -1);
    }
    /* Same ctx: the global FIFO orders every future submission after all
     * producer tasks recorded so far; pending copy jobs are flushed before
     * the next BPU submission and copy jobs are FIFO-ordered. */
    return 0;
}

void s600_event_destroy(s600_event *ev)
{
    if (!ev)
        return;
    if (ev->magic == S600_EVENT_MAGIC)
        ev->magic = 0;
    free(ev);
}

/* ------------------------------------------------------------------ */
/* Prebuilt device command graph                                       */
/* ------------------------------------------------------------------ */
#define S600_GRAPH_MAGIC 0x53364752u /* "S6GR" */

static void graph_unpin_nodes(s600_graph *g)
{
    if (!g)
        return;
    for (size_t i = 0; i < g->nnodes; ++i) {
        s600_graph_node *n = &g->nodes[i];
        if (!n->pinned)
            continue;
        if (g->ctx && n->session) {
            s600_binding *b = find_binding_by_id(n->session, n->binding_id);
            if (b && b->pins)
                b->pins--;
        }
        n->session = NULL;
        n->binding_id = 0;
        n->pinned = 0;
    }
}

static void ctx_invalidate_graphs(s600_ctx *ctx)
{
    ctx->capture_graph = NULL;
    s600_graph *g = ctx->graphs;
    ctx->graphs = NULL;
    while (g) {
        s600_graph *next = g->next;
        graph_unpin_nodes(g);
        g->ctx = NULL;
        g->next = NULL;
        g->finalized = 0;
        g->pending = 0;
        g->last_error = -1;
        g = next;
    }
}

static void graph_job_done(s600_graph *g)
{
    if (g && g->pending)
        g->pending--;
}

s600_graph *s600_graph_create(s600_ctx *ctx)
{
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_graph_create: invalid context (NULL or closed)\n");
        return NULL;
    }
    s600_graph *g = calloc(1, sizeof(*g));
    if (!g) {
        fprintf(stderr, "s600_graph_create: out of memory\n");
        return NULL;
    }
    g->magic = S600_GRAPH_MAGIC;
    g->ctx = ctx;
    g->next = ctx->graphs;
    ctx->graphs = g;
    ctx_note_owner(ctx);
    return g;
}

static int graph_add_node_impl(s600_graph *g, const s600_kernel_t *k,
                               void *const *bufs, size_t nbufs,
                               uint64_t clean_mask, uint64_t invalidate_mask,
                               uint64_t retarget_mask, const char *who)
{
    if (!g || g->magic != S600_GRAPH_MAGIC || !g->ctx) {
        fprintf(stderr, "%s: invalid or invalidated graph\n", who);
        return -1;
    }
    if (!ctx_valid(g->ctx)) {
        fprintf(stderr, "%s: context closed\n", who);
        return -1;
    }
    if (g->finalized) {
        fprintf(stderr, "%s: graph already finalized\n", who);
        return -1;
    }
    if (!k) {
        fprintf(stderr, "%s: kernel is NULL\n", who);
        return -1;
    }
    if (nbufs && !bufs) {
        fprintf(stderr, "%s: bufs is NULL with nbufs=%zu\n", who, nbufs);
        return -1;
    }
    if (nbufs > SIZE_MAX / sizeof(void *)) {
        fprintf(stderr, "%s: nbufs overflow\n", who);
        return -1;
    }
    if (g->nnodes == g->cap) {
        size_t ncap = g->cap ? g->cap * 2u : 16u;
        s600_graph_node *nn = realloc(g->nodes, ncap * sizeof(*nn));
        if (!nn) {
            fprintf(stderr, "%s: out of memory growing node table\n", who);
            return -1;
        }
        g->nodes = nn;
        g->cap = ncap;
    }
    void **copy = NULL;
    if (nbufs) {
        copy = malloc(nbufs * sizeof(*copy));
        if (!copy) {
            fprintf(stderr, "%s: out of memory copying buffers\n", who);
            return -1;
        }
        memcpy(copy, bufs, nbufs * sizeof(*copy));
    }
    s600_graph_node *n = &g->nodes[g->nnodes++];
    memset(n, 0, sizeof(*n));
    n->kernel = k;
    n->bufs = copy;
    n->nbufs = nbufs;
    n->clean_mask = clean_mask;
    n->invalidate_mask = invalidate_mask;
    n->retarget_mask = retarget_mask;
    return 0;
}

int s600_graph_add_node(s600_graph *g, const s600_kernel_t *k,
                        void *const *bufs, size_t nbufs,
                        uint64_t clean_mask, uint64_t invalidate_mask)
{
    return graph_add_node_impl(g, k, bufs, nbufs, clean_mask,
                               invalidate_mask, 0, "s600_graph_add_node");
}

int s600_graph_add_node_ex(s600_graph *g, const s600_kernel_t *k,
                           void *const *bufs, size_t nbufs,
                           uint64_t clean_mask, uint64_t invalidate_mask,
                           uint64_t retarget_mask)
{
    return graph_add_node_impl(g, k, bufs, nbufs, clean_mask,
                               invalidate_mask, retarget_mask,
                               "s600_graph_add_node_ex");
}

int s600_graph_add_copy_node(s600_graph *g, void *dst, const void *src,
                             size_t nbytes)
{
    const char *who = "s600_graph_add_copy_node";
    if (!g || g->magic != S600_GRAPH_MAGIC || !g->ctx) {
        fprintf(stderr, "%s: invalid or invalidated graph\n", who);
        return -1;
    }
    if (!ctx_valid(g->ctx)) {
        fprintf(stderr, "%s: context closed\n", who);
        return -1;
    }
    if (g->finalized) {
        fprintf(stderr, "%s: graph already finalized\n", who);
        return -1;
    }
    if (!dst || !src || nbytes == 0) {
        fprintf(stderr, "%s: invalid copy args dst=%p src=%p nbytes=%zu\n",
                who, dst, src, nbytes);
        return -1;
    }
    if (g->nnodes == g->cap) {
        size_t ncap = g->cap ? g->cap * 2u : 16u;
        s600_graph_node *nn = realloc(g->nodes, ncap * sizeof(*nn));
        if (!nn) {
            fprintf(stderr, "%s: out of memory growing node table\n", who);
            return -1;
        }
        g->nodes = nn;
        g->cap = ncap;
    }
    s600_graph_node *n = &g->nodes[g->nnodes++];
    memset(n, 0, sizeof(*n));
    n->is_copy = 1;
    n->copy_dst = dst;
    n->copy_src = src;
    n->copy_bytes = nbytes;
    g->has_copy = 1;
    return 0;
}

int s600_graph_set_node_arg(s600_graph *g, size_t node_idx,
                            uint32_t arg_idx, void *new_ptr)
{
    const char *who = "s600_graph_set_node_arg";
    if (!g || g->magic != S600_GRAPH_MAGIC || !g->ctx) {
        fprintf(stderr, "%s: invalid or invalidated graph\n", who);
        return -1;
    }
    if (node_idx >= g->nnodes) {
        fprintf(stderr, "%s: node %zu out of range (%zu nodes)\n",
                who, node_idx, g->nnodes);
        return -1;
    }
    s600_graph_node *n = &g->nodes[node_idx];
    if (n->is_copy) {
        if (arg_idx > 1) {
            fprintf(stderr, "%s: copy node %zu arg %u out of range (0=dst, "
                            "1=src)\n", who, node_idx, arg_idx);
            return -1;
        }
        if (!new_ptr) {
            fprintf(stderr, "%s: new_ptr is NULL\n", who);
            return -1;
        }
        if (arg_idx == 0)
            n->copy_dst = new_ptr;
        else
            n->copy_src = new_ptr;
        return 0;
    }
    if (arg_idx >= n->nbufs || !n->bufs) {
        fprintf(stderr, "%s: arg %u out of range (node %zu has %zu bufs)\n",
                who, arg_idx, node_idx, n->nbufs);
        return -1;
    }
    if (arg_idx >= 64 || !(n->retarget_mask & (1ULL << arg_idx))) {
        fprintf(stderr, "%s: node %zu arg %u was not declared retargetable "
                        "(set retarget_mask in add_node_ex)\n",
                who, node_idx, arg_idx);
        return -1;
    }
    if (!new_ptr) {
        fprintf(stderr, "%s: new_ptr is NULL\n", who);
        return -1;
    }
    if (n->bufs[arg_idx] == new_ptr)
        return 0; /* unchanged pointer: no repatch needed */
    n->bufs[arg_idx] = new_ptr;
    if (g->finalized) {
        n->dirty = 1;
        n->dirty_mask |= 1ULL << arg_idx;
    }
    return 0;
}

int s600_graph_set_node_scalar(s600_graph *g, size_t node_idx,
                               uint32_t blob_off, uint32_t width,
                               uint64_t value)
{
    const char *who = "s600_graph_set_node_scalar";
    if (!g || g->magic != S600_GRAPH_MAGIC || !g->ctx) {
        fprintf(stderr, "%s: invalid or invalidated graph\n", who);
        return -1;
    }
    if (node_idx >= g->nnodes) {
        fprintf(stderr, "%s: node %zu out of range\n", who, node_idx);
        return -1;
    }
    s600_graph_node *n = &g->nodes[node_idx];
    if (!n->kernel) {
        fprintf(stderr, "%s: node %zu has NULL kernel\n", who, node_idx);
        return -1;
    }
    if (width != 1 && width != 2 && width != 4 && width != 8) {
        fprintf(stderr, "%s: unsupported scalar width %u (use 1/2/4/8)\n",
                who, width);
        return -1;
    }
    if ((uint64_t)blob_off + width > n->kernel->blob_len) {
        fprintf(stderr, "%s: scalar patch [%u,+%u) exceeds blob_len %zu\n",
                who, blob_off, width, n->kernel->blob_len);
        return -1;
    }
    for (size_t i = 0; i < n->nscalars; ++i) {
        if (n->scalars[i].off == blob_off && n->scalars[i].width == width) {
            n->scalars[i].value = value;
            n->scalar_dirty = 1;
            return 0;
        }
    }
    if (n->nscalars == n->scalar_cap) {
        size_t ncap = n->scalar_cap ? n->scalar_cap * 2u : 4u;
        s600_graph_scalar *ns = realloc(n->scalars, ncap * sizeof(*ns));
        if (!ns) {
            fprintf(stderr, "%s: out of memory\n", who);
            return -1;
        }
        n->scalars = ns;
        n->scalar_cap = ncap;
    }
    s600_graph_scalar *sp = &n->scalars[n->nscalars++];
    sp->off = blob_off;
    sp->width = width;
    sp->value = value;
    n->scalar_dirty = 1;
    return 0;
}

int s600_graph_finalize(s600_graph *g)
{
    const char *who = "s600_graph_finalize";
    if (!g || g->magic != S600_GRAPH_MAGIC || !g->ctx) {
        fprintf(stderr, "%s: invalid or invalidated graph\n", who);
        return -1;
    }
    s600_ctx *ctx = g->ctx;
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "%s: context closed\n", who);
        return -1;
    }
    if (g->finalized)
        return 0;
    if (g->nnodes == 0) {
        fprintf(stderr, "%s: graph has no nodes\n", who);
        return -1;
    }
    if (ensure_core(ctx, who) != 0)
        return -1;
    ctx_note_owner(ctx);
    /* Do not prebuild while copy jobs are pending: copy ordering is enforced
     * at launch, and finalize may drain busy bindings. */
    if (ctx_flush_copies(ctx, who) != 0)
        return -1;

    for (size_t i = 0; i < g->nnodes; ++i) {
        s600_graph_node *n = &g->nodes[i];
        if (n->is_copy)
            continue;
        const s600_kernel_t *k = n->kernel;
        if (!k) {
            fprintf(stderr, "%s: node %zu has NULL kernel\n", who, i);
            goto fail;
        }
        if (k->reloc == NULL) {
            fprintf(stderr, "%s: node %zu kernel '%s' has reloc == NULL "
                            "(legacy base-0 kernels are not supported in graphs)\n",
                    who, i, k->name ? k->name : "?");
            goto fail;
        }
        kinfo_t ki;
        if (scan_kernel_cached(ctx, k, &ki, who) != 0)
            goto fail;
        if (validate_ext_args(k, &ki, n->bufs, n->nbufs, who) != 0)
            goto fail;
        s600_session *s = session_find(ctx, SESSION_EXT, k, &ki, 0);
        if (s) {
            if (arena_validate_session(ctx, s, k, who) != 0)
                goto fail;
        } else {
            ctx->stats.misses++;
            image_place_t place;
            if (arena_ensure_kernel(ctx, k, &place.off, &place.legacy,
                                    &place.slot_idx, who) != 0)
                goto fail;
            if (place.legacy) {
                fprintf(stderr, "%s: node %zu kernel '%s' fell back to legacy "
                                "base-0 image; graphs require arena slots\n",
                        who, i, k->name ? k->name : "?");
                goto fail;
            }
            s = session_create(ctx, k, &ki, SESSION_EXT, 0, &place, n->bufs,
                               who);
            if (!s)
                goto fail;
        }
        s600_binding *b = NULL;
        if (n->retarget_mask) {
            /* Retargetable nodes must not share a binding with any other
             * node, otherwise set_node_arg would mutate another node's blob. */
            b = session_acquire_binding(ctx, s, k, &ki, n->bufs, who);
            if (!b) {
                fprintf(stderr, "%s: node %zu binding acquisition failed\n",
                        who, i);
                goto fail;
            }
        } else {
            for (size_t j = 0; j < s->nbindings; ++j) {
                s600_binding *cand = &s->bindings[j];
                if (cand->inflight)
                    continue;
                if (binding_ptrs_match(s, cand, &ki, n->bufs)) {
                    b = cand;
                    break;
                }
            }
            if (b) {
                int stale = binding_iova_stale(s, b, ctx->core_index);
                if (stale < 0) {
                    fprintf(stderr, "%s: node %zu cached binding mapping is gone; "
                                    "call s600_purge_bindings() after freeing BPU "
                                    "buffers\n", who, i);
                    goto fail;
                }
                if (stale > 0) {
                    if (binding_retarget(ctx, s, b, k, &ki, n->bufs, who) != 0) {
                        fprintf(stderr, "%s: node %zu binding retarget failed\n",
                                who, i);
                        goto fail;
                    }
                    ctx->stats.rebinds++;
                }
            } else {
                b = get_ext_binding_async(ctx, s, k, &ki, n->bufs, who);
                if (!b) {
                    fprintf(stderr, "%s: node %zu binding acquisition failed\n",
                            who, i);
                    goto fail;
                }
            }
        }
        n->session = s;
        n->binding_id = b->id;
        n->ki = ki;
        n->pinned = 1;
        b->pins++;
        b->last_used = ++ctx->clock;
    }
    g->finalized = 1;
    g->pending = 0;
    g->last_error = 0;
    return 0;

fail:
    graph_unpin_nodes(g);
    return -1;
}

static void graph_node_write_scalars(const s600_graph_node *n, s600_binding *b)
{
    for (size_t j = 0; j < n->nscalars; ++j) {
        const s600_graph_scalar *sp = &n->scalars[j];
        uint8_t tmp[8];
        memset(tmp, 0, sizeof(tmp));
        memcpy(tmp, &sp->value, sizeof(tmp));
        memcpy(b->blob_copy + sp->off, tmp, sp->width);
    }
}

static int graph_node_pt_config(const s600_graph_node *n, s600_binding *b,
                                const char *who, size_t node_idx)
{
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b->blob_copy,
                           n->kernel->blob_len, BPU_MEM_CLEAN);
    hb_bpu_err_t pc = hb_bpu_task_pt_config(
        b->task, b->blob_copy, (uint32_t)n->kernel->blob_len);
    if (pc != BPU_OK) {
        fprintf(stderr, "%s: node %zu pt_config failed rc=%d\n",
                who, node_idx, (int)pc);
        return -1;
    }
    return 0;
}

int s600_graph_launch_ex(s600_graph *g, s600_stream *st, uint32_t flags)
{
    const char *who = "s600_graph_launch";
    if (!g || g->magic != S600_GRAPH_MAGIC || !g->ctx) {
        fprintf(stderr, "%s: invalid or invalidated graph\n", who);
        return -1;
    }
    s600_ctx *ctx = g->ctx;
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "%s: context closed\n", who);
        return -1;
    }
    if (!g->finalized) {
        fprintf(stderr, "%s: graph not finalized\n", who);
        return -1;
    }
    if (!st)
        st = &ctx->default_stream;
    if (!stream_valid(st) || st->ctx != ctx) {
        fprintf(stderr, "%s: invalid stream or stream/ctx mismatch\n", who);
        return -1;
    }
    ctx_note_owner(ctx);
    if (ensure_core(ctx, who) != 0) {
        g->last_error = -1;
        return -1;
    }
    if (ctx_flush_copies(ctx, who) != 0) {
        g->last_error = -1;
        return -1;
    }
    int local_copy_pending = 0;
    for (size_t i = 0; i < g->nnodes; ++i) {
        s600_graph_node *n = &g->nodes[i];
        if (n->is_copy) {
            s600_copy_seg seg = { n->copy_dst, n->copy_src, n->copy_bytes };
            if (copy_job_enqueue(ctx, st, &seg, 1, who) != 0) {
                fprintf(stderr, "%s: copy node %zu enqueue failed\n", who, i);
                g->last_error = -1;
                return -1;
            }
            local_copy_pending = 1;
            continue;
        }
        if (local_copy_pending) {
            if (ctx_flush_copies(ctx, who) != 0) {
                fprintf(stderr, "%s: copy boundary before node %zu failed\n",
                        who, i);
                g->last_error = -1;
                return -1;
            }
            local_copy_pending = 0;
        }
        s600_session *s = n->session;
        if (!n->pinned || !s) {
            fprintf(stderr, "%s: node %zu is not pinned\n", who, i);
            g->last_error = -1;
            return -1;
        }
        s600_binding *b = find_binding_by_id(s, n->binding_id);
        if (!b) {
            fprintf(stderr, "%s: node %zu binding id %llu vanished\n", who, i,
                    (unsigned long long)n->binding_id);
            g->last_error = -1;
            return -1;
        }
        /* A graph may reuse the same binding for consecutive nodes: wait
         * until the previous submission of that task has completed. */
        while (b->inflight) {
            if (ctx_drain_one(ctx) != 1) {
                fprintf(stderr, "%s: node %zu failed draining reused binding\n",
                        who, i);
                g->last_error = -1;
                return -1;
            }
            b = find_binding_by_id(s, n->binding_id);
            if (!b) {
                fprintf(stderr, "%s: node %zu binding vanished during drain\n",
                        who, i);
                g->last_error = -1;
                return -1;
            }
        }
        if (n->dirty || n->scalar_dirty) {
            int need_pt = 0;
            int scalar_written = 0;
            if (n->dirty) {
                if (n->dirty_mask && b->blob_copy && b->task_ok &&
                    binding_patch_changed_args(s, b, n->kernel, n->bufs,
                                               n->dirty_mask, who) == 0) {
                    need_pt = 1; /* incremental: one pt_config below */
                } else {
                    if (binding_retarget(ctx, s, b, n->kernel, &n->ki,
                                         n->bufs, who) != 0) {
                        fprintf(stderr, "%s: node %zu buffer retarget failed\n",
                                who, i);
                        g->last_error = -1;
                        return -1;
                    }
                }
            }
            if (n->scalar_dirty) {
                graph_node_write_scalars(n, b);
                scalar_written = 1;
                need_pt = 1;
            }
            if (need_pt && graph_node_pt_config(n, b, who, i) != 0) {
                /* Incremental pt_config failed: rebuild full blob/task from
                 * the kernel template and re-apply scalar patches if needed. */
                if (binding_retarget(ctx, s, b, n->kernel, &n->ki, n->bufs,
                                     who) != 0) {
                    fprintf(stderr, "%s: node %zu retarget fallback failed\n",
                            who, i);
                    g->last_error = -1;
                    return -1;
                }
                if (scalar_written) {
                    graph_node_write_scalars(n, b);
                    if (graph_node_pt_config(n, b, who, i) != 0) {
                        g->last_error = -1;
                        return -1;
                    }
                }
            }
            n->dirty = 0;
            n->dirty_mask = 0;
            n->scalar_dirty = 0;
            ctx->stats.rebinds++;
        }
        if (!(flags & S600_GRAPH_LAUNCH_TRUST_IOVA)) {
            int stale = binding_iova_stale(s, b, ctx->core_index);
            if (stale < 0) {
                fprintf(stderr, "%s: node %zu cached binding mapping is gone; "
                                "call s600_purge_bindings() after freeing BPU "
                                "buffers\n", who, i);
                g->last_error = -1;
                return -1;
            }
            if (stale > 0) {
                if (binding_retarget(ctx, s, b, n->kernel, &n->ki, n->bufs,
                                     who) != 0) {
                    fprintf(stderr, "%s: node %zu binding retarget failed\n",
                            who, i);
                    g->last_error = -1;
                    return -1;
                }
                if (n->nscalars) {
                    graph_node_write_scalars(n, b);
                    if (graph_node_pt_config(n, b, who, i) != 0) {
                        g->last_error = -1;
                        return -1;
                    }
                }
                ctx->stats.rebinds++;
            }
        }
        while (ctx->ninflight >= S600_INFLIGHT_LIMIT) {
            if (ctx_drain_one(ctx) != 1) {
                fprintf(stderr, "%s: node %zu queue full and drain failed\n",
                        who, i);
                g->last_error = -1;
                return -1;
            }
        }
        if (n->clean_mask)
            clean_ext_mask(s, b, n->clean_mask);
        s600_job *job = job_alloc(ctx);
        if (!job) {
            fprintf(stderr, "%s: out of memory allocating graph job\n", who);
            g->last_error = -1;
            return -1;
        }
        job->is_copy = 0;
        job->invalidate_mask = n->invalidate_mask;
        job->graph = g;
        if (ctx_enqueue_job(ctx, st, job, s, b) != 0) {
            job_release(ctx, job);
            g->last_error = -1;
            return -1;
        }
        g->pending++;
    }
    return 0;
}

int s600_graph_launch(s600_graph *g, s600_stream *st)
{
    return s600_graph_launch_ex(g, st, 0);
}

/* Internal capture hook: append a successful EXT submission to the active
 * graph.  Buffer pointers are copied by s600_graph_add_node(). */
static int graph_capture_record(s600_ctx *ctx, const s600_kernel_t *k,
                                void *const *bufs, size_t nbufs,
                                uint64_t clean_mask, uint64_t invalidate_mask)
{
    s600_graph *g = ctx ? ctx->capture_graph : NULL;
    if (!g)
        return 0;
    int rc = graph_add_node_impl(g, k, bufs, nbufs, clean_mask,
                                 invalidate_mask, UINT64_MAX,
                                 "s600_graph_capture");
    if (rc != 0)
        fprintf(stderr, "s600_graph_capture: failed to record captured node\n");
    return rc;
}

int s600_graph_capture_begin(s600_ctx *ctx, s600_graph *g)
{
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_graph_capture_begin: invalid context\n");
        return -1;
    }
    if (!g || g->magic != S600_GRAPH_MAGIC || g->ctx != ctx) {
        fprintf(stderr, "s600_graph_capture_begin: invalid graph or ctx mismatch\n");
        return -1;
    }
    if (g->finalized) {
        fprintf(stderr, "s600_graph_capture_begin: graph already finalized\n");
        return -1;
    }
    if (ctx->capture_graph) {
        fprintf(stderr, "s600_graph_capture_begin: capture already active on ctx\n");
        return -1;
    }
    ctx_note_owner(ctx);
    ctx->capture_graph = g;
    return 0;
}

int s600_graph_capture_end(s600_ctx *ctx)
{
    if (!ctx_valid(ctx)) {
        fprintf(stderr, "s600_graph_capture_end: invalid context\n");
        return -1;
    }
    if (!ctx->capture_graph) {
        fprintf(stderr, "s600_graph_capture_end: no active capture\n");
        return -1;
    }
    ctx->capture_graph = NULL;
    return 0;
}

int s600_graph_sync(s600_graph *g)
{
    const char *who = "s600_graph_sync";
    if (!g || g->magic != S600_GRAPH_MAGIC) {
        fprintf(stderr, "%s: invalid graph\n", who);
        return -1;
    }
    if (!g->ctx || !ctx_valid(g->ctx)) {
        fprintf(stderr, "%s: graph invalidated (ctx reset/purge/close)\n", who);
        return -1;
    }
    int rc = 0;
    if (g->pending) {
        rc = ctx_drain_all(g->ctx);
        if (g->pending)
            rc = -1;
    }
    if (g->has_copy && ctx_flush_copies(g->ctx, who) != 0)
        rc = -1;
    if (g->last_error)
        rc = -1;
    return rc;
}

size_t s600_graph_node_count(const s600_graph *g)
{
    if (!g || g->magic != S600_GRAPH_MAGIC)
        return 0;
    return g->nnodes;
}

void s600_graph_destroy(s600_graph *g)
{
    if (!g)
        return;
    if (g->magic != S600_GRAPH_MAGIC) {
        free(g);
        return;
    }
    if (g->ctx && ctx_valid(g->ctx)) {
        if (g->pending)
            (void)ctx_drain_all(g->ctx);
        if (g->has_copy)
            (void)ctx_flush_copies(g->ctx, "s600_graph_destroy");
        if (g->ctx->capture_graph == g)
            g->ctx->capture_graph = NULL;
        graph_unpin_nodes(g);
        s600_graph **pp = &g->ctx->graphs;
        while (*pp && *pp != g)
            pp = &(*pp)->next;
        if (*pp == g)
            *pp = g->next;
    }
    for (size_t i = 0; i < g->nnodes; ++i) {
        free(g->nodes[i].bufs);
        g->nodes[i].bufs = NULL;
        free(g->nodes[i].scalars);
        g->nodes[i].scalars = NULL;
    }
    free(g->nodes);
    g->nodes = NULL;
    g->nnodes = 0;
    g->magic = 0;
    free(g);
}

/* ------------------------------------------------------------------ */
/* Multi-core / multi-request orchestration helpers                    */
/* ------------------------------------------------------------------ */
int s600_graph_launch_multi(s600_graph *const *graphs,
                            s600_stream *const *streams, size_t n,
                            uint32_t flags)
{
    if (n && !graphs) {
        fprintf(stderr, "s600_graph_launch_multi: graphs is NULL\\n");
        return -1;
    }
    int rc = 0;
    for (size_t i = 0; i < n; ++i) {
        s600_stream *st = streams ? streams[i] : NULL;
        if (s600_graph_launch_ex(graphs[i], st, flags) != 0) {
            fprintf(stderr, "s600_graph_launch_multi: graph %zu launch failed\\n",
                    i);
            rc = -1;
        }
    }
    return rc;
}

int s600_graph_sync_multi(s600_graph *const *graphs, size_t n)
{
    if (n && !graphs) {
        fprintf(stderr, "s600_graph_sync_multi: graphs is NULL\\n");
        return -1;
    }
    int rc = 0;
    for (size_t i = 0; i < n; ++i) {
        if (s600_graph_sync(graphs[i]) != 0) {
            fprintf(stderr, "s600_graph_sync_multi: graph %zu sync failed\\n", i);
            rc = -1;
        }
    }
    return rc;
}

int s600_event_record_multi(s600_event *const *events,
                            s600_stream *const *streams, size_t n)
{
    if (n && (!events || !streams)) {
        fprintf(stderr, "s600_event_record_multi: events/streams is NULL\\n");
        return -1;
    }
    int rc = 0;
    for (size_t i = 0; i < n; ++i) {
        if (s600_event_record(events[i], streams[i]) != 0) {
            fprintf(stderr, "s600_event_record_multi: event %zu record failed\\n",
                    i);
            rc = -1;
        }
    }
    return rc;
}

int s600_stream_wait_events(s600_stream *st, s600_event *const *events,
                            size_t n)
{
    if (!st || (n && !events)) {
        fprintf(stderr, "s600_stream_wait_events: invalid args\\n");
        return -1;
    }
    int rc = 0;
    for (size_t i = 0; i < n; ++i) {
        if (s600_stream_wait_event(st, events[i]) != 0) {
            fprintf(stderr, "s600_stream_wait_events: event %zu wait failed\\n",
                    i);
            rc = -1;
        }
    }
    return rc;
}

int s600_ctx_sync_multi(s600_ctx *const *ctxs, size_t n)
{
    if (n && !ctxs) {
        fprintf(stderr, "s600_ctx_sync_multi: ctxs is NULL\\n");
        return -1;
    }
    int rc = 0;
    for (size_t i = 0; i < n; ++i) {
        if (s600_ctx_sync(ctxs[i]) != 0) {
            fprintf(stderr, "s600_ctx_sync_multi: ctx %zu sync failed\\n", i);
            rc = -1;
        }
    }
    return rc;
}

/* ------------------------------------------------------------------ */
/* Static-offset arenas                                                */
/* ------------------------------------------------------------------ */
#define S600_ARENA_HANDLE_MAGIC 0x53364152u /* "S6AR" */

struct s600_arena {
    uint32_t magic;
    uint8_t *base;
    size_t size;
    size_t used;
    size_t peak_used;
    size_t nblocks;
    uint32_t flags;
    s600_mem_category_t cat;
    pthread_mutex_t mu;
};

s600_arena *s600_arena_create(size_t bytes, uint32_t flags,
                              s600_mem_category_t cat)
{
    if (bytes == 0) {
        fprintf(stderr, "s600_arena_create: bytes must be > 0\\n");
        return NULL;
    }
    s600_arena *a = calloc(1, sizeof(*a));
    if (!a) {
        fprintf(stderr, "s600_arena_create: out of host memory\\n");
        return NULL;
    }
    void *base = s600_mem_alloc(bytes, flags, cat);
    if (!base) {
        free(a);
        return NULL;
    }
    a->magic = S600_ARENA_HANDLE_MAGIC;
    a->base = (uint8_t *)base;
    a->size = bytes;
    a->flags = flags;
    a->cat = cat;
    pthread_mutex_init(&a->mu, NULL);
    return a;
}

int s600_arena_alloc(s600_arena *a, size_t bytes, size_t align,
                     void **out_ptr, size_t *out_offset)
{
    if (!a || a->magic != S600_ARENA_HANDLE_MAGIC) {
        fprintf(stderr, "s600_arena_alloc: invalid arena\\n");
        return -1;
    }
    if (bytes == 0) {
        fprintf(stderr, "s600_arena_alloc: bytes must be > 0\\n");
        return -1;
    }
    if (align == 0)
        align = 64;
    if (align & (align - 1)) {
        fprintf(stderr, "s600_arena_alloc: align %zu is not a power of two\\n",
                align);
        return -1;
    }
    pthread_mutex_lock(&a->mu);
    size_t off = (a->used + align - 1) & ~(align - 1);
    if (off < a->used || bytes > a->size - (off <= a->size ? off : a->size)) {
        pthread_mutex_unlock(&a->mu);
        fprintf(stderr, "s600_arena_alloc: OOM in arena: size=%zu used=%zu "
                        "request=%zu align=%zu\\n",
                a->size, a->used, bytes, align);
        return -1;
    }
    size_t end = off + bytes;
    if (end > a->size) {
        pthread_mutex_unlock(&a->mu);
        fprintf(stderr, "s600_arena_alloc: OOM in arena: size=%zu used=%zu "
                        "request=%zu align=%zu\\n",
                a->size, a->used, bytes, align);
        return -1;
    }
    a->used = end;
    a->nblocks++;
    if (a->used > a->peak_used)
        a->peak_used = a->used;
    if (out_ptr)
        *out_ptr = a->base + off;
    if (out_offset)
        *out_offset = off;
    pthread_mutex_unlock(&a->mu);
    return 0;
}

int s600_arena_alloc_kv_layer(s600_arena *a, size_t n_kv_heads,
                              size_t max_seq, size_t head_dim,
                              size_t elem_bytes, void **out_k,
                              void **out_v, size_t *out_layer_bytes)
{
    const char *who = "s600_arena_alloc_kv_layer";
    if (!a || a->magic != S600_ARENA_HANDLE_MAGIC) {
        fprintf(stderr, "%s: invalid arena\n", who);
        return -1;
    }
    if (!n_kv_heads || !max_seq || !head_dim || !elem_bytes) {
        fprintf(stderr, "%s: all dimensions/elem_bytes must be > 0\n", who);
        return -1;
    }
    if (n_kv_heads > SIZE_MAX / max_seq ||
        (n_kv_heads * max_seq) > SIZE_MAX / head_dim ||
        (n_kv_heads * max_seq * head_dim) > SIZE_MAX / elem_bytes) {
        fprintf(stderr, "%s: layer size overflow\n", who);
        return -1;
    }
    size_t block = n_kv_heads * max_seq * head_dim * elem_bytes;
    if (block > SIZE_MAX / 2) {
        fprintf(stderr, "%s: layer size overflow\n", who);
        return -1;
    }
    size_t layer_bytes = block * 2;
    void *k = NULL, *v = NULL;
    if (s600_arena_alloc(a, block, 64, &k, NULL) != 0)
        return -1;
    if (s600_arena_alloc(a, block, 64, &v, NULL) != 0)
        return -1;
    if (out_k) *out_k = k;
    if (out_v) *out_v = v;
    if (out_layer_bytes) *out_layer_bytes = layer_bytes;
    return 0;
}

int s600_arena_reset(s600_arena *a)
{
    if (!a || a->magic != S600_ARENA_HANDLE_MAGIC) {
        fprintf(stderr, "s600_arena_reset: invalid arena\\n");
        return -1;
    }
    pthread_mutex_lock(&a->mu);
    a->used = 0;
    a->nblocks = 0;
    pthread_mutex_unlock(&a->mu);
    return 0;
}

int s600_arena_stats(const s600_arena *a, size_t *size, size_t *used,
                     size_t *peak_used, size_t *nblocks)
{
    if (!a || a->magic != S600_ARENA_HANDLE_MAGIC) {
        fprintf(stderr, "s600_arena_stats: invalid arena\\n");
        return -1;
    }
    s600_arena *m = (s600_arena *)a;
    pthread_mutex_lock(&m->mu);
    if (size) *size = m->size;
    if (used) *used = m->used;
    if (peak_used) *peak_used = m->peak_used;
    if (nblocks) *nblocks = m->nblocks;
    pthread_mutex_unlock(&m->mu);
    return 0;
}

void s600_arena_destroy(s600_arena *a)
{
    if (!a)
        return;
    if (a->magic != S600_ARENA_HANDLE_MAGIC) {
        free(a);
        return;
    }
    a->magic = 0;
    pthread_mutex_destroy(&a->mu);
    if (a->base)
        s600_mem_free(a->base);
    free(a);
}

uint32_t s600_abi_version(void)
{
    return S600_OPS_ABI_VERSION;
}

const char *s600_version(void)
{
    return S600_OPS_VERSION;
}
