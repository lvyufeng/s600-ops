#ifndef S600OPS_H
#define S600OPS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compile-time cache tuning (override with -D...).  Each s600_ctx keeps an
 * LRU cache of S600_MAX_SESSIONS prepared sessions; each EXT session keeps up
 * to S600_MAX_BINDINGS task/blob bindings for different caller pointer sets
 * (sharing one image).  S600_MAX_BINDINGS=1 gives the pure "rebind one task
 * on every pointer change" behavior.
 *
 * S600_MAX_TASKS is a per-ctx cap on the total number of live BPU task
 * handles across all sessions.  When a new binding would exceed it, the
 * runtime first retargets the LRU binding of the requesting session, else it
 * evicts the global LRU binding (retargeting that task to the new kernel, or
 * freeing and rebuilding it if the blob/task cannot be reused).  The default
 * 900 leaves headroom below the measured per-process hb_bpu_task_alloc limit
 * (~1010). */
#ifndef S600_MAX_SESSIONS
#define S600_MAX_SESSIONS 256
#endif
#ifndef S600_MAX_BINDINGS
#define S600_MAX_BINDINGS 640
#endif
#ifndef S600_MAX_TASKS
#define S600_MAX_TASKS 900
#endif
/* Process-wide live task budget across all contexts.  hb_bpu_task_alloc has a
 * measured process limit of ~1010-1016 tasks; before the global budget is
 * reached a new pointer set allocates a fresh binding/task, afterwards it
 * retargets an existing free binding/task instead of letting hb_bpu_task_alloc
 * fail.  Keep S600_MAX_TASKS_GLOBAL below the hardware limit (default 1000);
 * it is independent of, and clamped down by, the per-ctx S600_MAX_TASKS. */
#ifndef S600_MAX_TASKS_GLOBAL
#define S600_MAX_TASKS_GLOBAL 1000
#endif
/* On a session cache hit, runtime validates the kernel content fingerprint
 * (image bytes, blob, patch/reloc/buf tables) so freeing/reallocating kernel
 * storage at the same address with different content cannot hit a stale
 * session.  Image bytes are hashed when image_len <= this limit (default
 * 256 KiB, covering compact per-weight kernels); for larger images only the
 * metadata/blob/tables are hashed and the image storage must stay stable (or
 * uniquely allocated per content) while cached. */
#ifndef S600_SESSION_HASH_MAX
#define S600_SESSION_HASH_MAX (256u * 1024u)
#endif
/* Process-wide shared BPU image arena.  The firmware latches the image
 * mapping base of the process, and image code is position-dependent, so each
 * kernel image is placed in a fixed slot inside this one allocation and its
 * relocation entries are applied for that slot offset.  All tasks therefore
 * point at the same image base and different kernels can be queued back-to-
 * back without draining/copying on every switch.  Kernels with reloc == NULL
 * use the legacy single-image path (drain, copy to base 0, invalidate arena
 * slots).  Default 64 MiB covers VPU (~19 MiB) + TAE mm/bmm/base (~30 MiB);
 * allocation falls back to 32/16/8/4 MiB if 64 MiB is unavailable. */
#ifndef S600_SHARED_IMAGE_SIZE
#define S600_SHARED_IMAGE_SIZE (64u * 1024u * 1024u)
#endif
/* Non-zero first arena slot offset (byte offset inside the shared image).
 * Keeping it non-zero means relocated kernels always run at S != 0, which
 * exercises their relocation tables even when the arena holds only one
 * kernel. */
#ifndef S600_ARENA_START
#define S600_ARENA_START 0x1000u
#endif
/* Slot alignment inside the arena (bytes). */
#ifndef S600_ARENA_ALIGN
#define S600_ARENA_ALIGN 0x1000u
#endif
/* Maximum number of async submissions kept in flight in one ctx.  Board
 * measurement on S600 (libbpu 2.2.15) shows the per-core TRIG_TASK hardware
 * queue holds 64 tasks: submitting the 65th with hb_bpu_core_process() returns
 * BPU_INVAL (-2).  Keep a safety margin (56) and let the runtime backpressure
 * by draining the oldest job.  S600_MAX_INFLIGHT may be lowered with -D...;
 * runtime.c clamps the effective limit at 56 even if it is overridden higher. */
#ifndef S600_MAX_CORES
#define S600_MAX_CORES 4
#endif
#ifndef S600_MAX_INFLIGHT
#define S600_MAX_INFLIGHT 56
#endif
/* Number of copy-path ring slots per kernel for s600_run_async().  Each slot
 * is an independent cached COPY session (device buffers + task), so up to
 * this many copy submissions for the same kernel can be in flight at once. */
#ifndef S600_COPY_RING_SLOTS
#define S600_COPY_RING_SLOTS 4
#endif

/* buffer roles (same as research repo derive_spec usage) */
enum {
    S600_USAGE_IN        = 1,  /* inputs: ordered by idx ascending */
    S600_USAGE_OUT       = 2,  /* output */
    S600_USAGE_WORKSPACE = 4,  /* optional workspace */
};

typedef struct {
    uint32_t idx;      /* buffer index */
    uint64_t size;     /* bytes */
    int      usage;    /* S600_USAGE_* */
} s600_buf_desc_t;

/* patch field kinds (same as research repo spec) */
enum {
    S600_PATCH_CORE    = 0,   /* write 0 */
    S600_PATCH_ADDR    = 1,   /* host virtual address of buffer */
    S600_PATCH_DEV     = 2,   /* device iova of buffer */
    S600_PATCH_HOST    = 3,   /* host iova of buffer */
    S600_PATCH_IMGDEV  = 4,   /* img_dev + delta */
    S600_PATCH_IMGHOST = 5,   /* img_host + delta */
    S600_PATCH_IMGADDR = 6,   /* img host virtual address + delta (blob fields holding image VA) */
};

typedef struct {
    uint8_t  kind;     /* S600_PATCH_* */
    uint32_t off;      /* byte offset inside blob */
    int32_t  buf;      /* buffer index (ignored for *_IMG*) */
    uint64_t delta;    /* image offset for *_IMG* */
} s600_patch_t;

/* Image relocation: when a kernel image is placed at byte offset S inside
   the shared image arena, each reloc entry names a 32-bit word (image byte
   offset .off) that encodes an image-relative address; the runtime adds S:
     kind 0: word = 0x1??????? | (addr >> 4)   (28-bit << 4)
     kind 1: word = 0x01?????? | (addr >> 8)   (24-bit << 8)
     kind 2: word = addr (raw image byte offset, u32)
   Keep the original high bits: new = (word & mask_hi) | ((addr + S) >> shift). */
typedef struct {
    uint32_t off;  /* byte offset inside image of the 32-bit word to rewrite */
    uint32_t kind; /* 0, 1 or 2 (see above) */
} s600_reloc_t;

/* A kernel template: blob + image + buffer table + patch table, plus the
   image relocation table used when the image is placed in the shared arena
   at a non-zero slot offset.  Kernels with reloc == NULL use the legacy
   base-0 single-image path (drain + copy on image switch). */
typedef struct {
    const char            *name;
    const uint8_t         *blob;
    size_t                 blob_len;
    const uint8_t         *image;
    size_t                 image_len;
    const s600_buf_desc_t *bufs;
    size_t                 nbufs;
    const s600_patch_t    *patches;
    size_t                 npatches;
    const s600_reloc_t    *reloc;
    size_t                 nreloc;
} s600_kernel_t;

typedef struct s600_ctx s600_ctx;
typedef struct s600_stream s600_stream;

/* Cache statistics (cumulative since s600_open(), not cleared by
 * s600_reset()).  `nsessions` is the current number of cache slots in use. */
typedef struct {
    uint64_t hits;           /* session lookups served from cache */
    uint64_t misses;         /* lookups that had to build a new session */
    uint64_t evictions;      /* sessions freed to make room (session LRU/budget) */
    uint64_t builds;         /* full session builds (buffers + 1st binding) */
    uint64_t binding_builds; /* binding (blob copy + task) builds, incl. 1st */
    uint64_t rebinds;        /* same-session binding retargets (re-patch + pt_config) */
    uint64_t task_evictions; /* tasks reclaimed by the S600_MAX_TASKS budget */
    uint64_t ntasks;         /* current live BPU task handles across all sessions */
    uint32_t nsessions;      /* current cached sessions */
} s600_cache_stats_t;

/* ------------------------------------------------------------------ */
/* Unified BPU memory manager (weights, KV, activations, internal pools) */
/* ------------------------------------------------------------------ */
/* All runtime-owned BPU allocations (shared image arena, session blob pools,
 * COPY data buffers) and user allocations made through s600_mem_alloc() are
 * tracked by one process-wide manager: in-use/pooled/mapped bytes, per-
 * category usage/peaks, cumulative alloc/free/reuse counts, OOM count and an
 * optional hard limit.  Blocks are returned to a reclaimable free pool by
 * default (s600_mem_free); s600_mem_purge_pool() returns pooled blocks to
 * libbpu.  TAE/own private pools that still call hb_bpu_mem_alloc/free
 * directly are outside this accounting until they migrate; all model weights,
 * KV cache, activations and tables allocated with s600_mem_alloc() are fully
 * covered.  `flags` accepts S600_MEM_FLAG_CACHEABLE / S600_MEM_FLAG_SHARED
 * (0 = non-cacheable), mapped to libbpu flags.  `cat` is a statistics/
 * accounting category only.  All functions are thread-safe. */
typedef enum {
    S600_MEM_CAT_ARENA = 0,     /* process shared image arena */
    S600_MEM_CAT_BLOB,          /* cached kernel blob copies/pools */
    S600_MEM_CAT_COPY,          /* COPY-path data buffers */
    S600_MEM_CAT_WEIGHT,        /* model weights */
    S600_MEM_CAT_ACTIVATION,    /* activations / logits / outputs */
    S600_MEM_CAT_KV,            /* KV cache */
    S600_MEM_CAT_SCRATCH,       /* workspaces */
    S600_MEM_CAT_COPY_ENGINE,   /* device copy engine buffers */
    S600_MEM_CAT_GRAPH,         /* graph-owned buffers */
    S600_MEM_CAT_USER,          /* other caller-owned device buffers */
    S600_MEM_CAT_COUNT
} s600_mem_category_t;

#define S600_MEM_FLAG_NON_CACHEABLE 0u
#define S600_MEM_FLAG_CACHEABLE     1u     /* libbpu BPU_CACHEABLE */
#define S600_MEM_FLAG_SHARED        0x200u /* libbpu BPU_SHARED (all cores) */

typedef struct {
    uint64_t in_use_bytes;    /* allocated to runtime/callers */
    uint64_t pooled_bytes;    /* freed but cached for reuse */
    uint64_t mapped_bytes;    /* in_use + pooled (libbpu mappings held) */
    uint64_t peak_in_use_bytes;
    uint64_t peak_mapped_bytes;
    uint64_t total_alloc_bytes; /* cumulative bytes handed out */
    uint64_t total_free_bytes;  /* cumulative bytes freed */
    uint64_t n_allocs, n_frees, n_reuses, n_pool_frees, n_oom;
    uint64_t limit_bytes;       /* 0 = unlimited; total mapped cap */
    uint64_t pool_limit_bytes;  /* 0 = pool disabled */
    struct {
        uint64_t in_use_bytes, pooled_bytes, peak_bytes, n_allocs;
    } cat[S600_MEM_CAT_COUNT];
} s600_mem_stats_t;

/* Allocate/free BPU-accessible memory through the unified manager.  `bytes`
 * must be > 0; returns NULL on failure (stderr has diagnostics, n_oom++).
 * s600_mem_free(ptr) returns the block to the runtime pool (still mapped);
 * s600_mem_purge_pool() releases pooled blocks to libbpu.  Calling
 * s600_mem_free on a pointer not returned by s600_mem_alloc (e.g. a raw
 * hb_bpu_mem_alloc pointer) returns -1 and is ignored. */
void *s600_mem_alloc(size_t bytes, uint32_t flags, s600_mem_category_t cat);
int   s600_mem_free(void *ptr);
int   s600_mem_set_limit(uint64_t bytes);
int   s600_mem_set_pool_limit(uint64_t bytes);
int   s600_mem_purge_pool(void);
int   s600_mem_stats(s600_mem_stats_t *stats);

/* ------------------------------------------------------------------ */
/* Device copy engine (DMA between BPU device addresses)               */
/* ------------------------------------------------------------------ */
/* Copies `nbytes` between two BPU-accessible device buffers without the host
 * reading or copying the data (hb_bpu_memcpy/system DMA).  The copy engine is
 * ordered with the stream's namespaces: an async copy submitted after tasks
 * on `st` waits for those tasks to complete before DMA; a BPU task submitted
 * after a pending copy on the same ctx waits for the copy to complete (so
 * `s600_stream_sync`/`s600_ctx_sync`/`s600_graph_sync` cover both).  The
 * worker thread runs concurrently with host code; copies complete in
 * submission order per ctx.  `s600_copy` is synchronous (drains prior ctx
 * work first, like the other sync APIs).  `s600_gather_rows_async` performs
 * `nrows` row copies of `row_bytes` from `table + row_indices[i]*row_bytes`
 * to `dst + i*row_bytes` (embedding lookup / KV gather); the host only
 * passes addresses and the index array, never the table data.  Returns 0 on
 * success; `dst`/`src`/`table` must be BPU device addresses and stay valid
 * until the stream/ctx is synchronized. */
typedef struct {
    void *dst;        /* BPU-accessible destination address */
    const void *src;  /* BPU-accessible source address */
    size_t bytes;     /* 0-byte segments are skipped */
} s600_copy_seg_t;
/* Multi-segment asynchronous scatter/gather DMA: all segments are queued as
 * ONE copy job (FIFO in submission order; ordered after the stream's prior BPU
 * tasks and before any later BPU submission on the same ctx, exactly like
 * s600_copy_async).  Each non-zero segment must have non-NULL dst/src and
 * valid BPU-accessible ranges; segments are copied in array order.  `segs` is
 * copied before return (caller may reuse the array), but the device memory
 * ranges must stay valid until sync.  nsegs == 0 is a no-op; invalid args or
 * allocation failure return -1.  A failed segment makes the job fail and its
 * completion status observable on the next stream/ctx/event sync.  Unlike
 * s600_gather_rows_async this API carries explicit (dst,src,bytes) triples, so
 * it supports KV-write blocks, scattered embedding rows, attention K/V
 * packing, etc.  Adjacent segments that are contiguous in both dst and src
 * order are coalesced.  By default host-mapped BPU memory uses a CPU fast
 * path (cacheable segments do src BPU_MEM_INVALIDATE + dst BPU_MEM_CLEAN;
 * set env S600_COPY_CPU_FAST=0 to force the DMA engine); a copy submitted
 * while the ctx is completely quiescent may complete inline before return
 * while preserving stream/BPU ordering and sync error semantics. */
int s600_copy_segs_async(s600_stream *st, const s600_copy_seg_t *segs,
                         size_t nsegs);
int s600_copy(s600_ctx *ctx, void *dst, const void *src, size_t nbytes);
int s600_copy_async(s600_stream *st, void *dst, const void *src, size_t nbytes);
int s600_gather_rows(s600_ctx *ctx, void *dst, const void *table,
                     const uint64_t *row_indices, size_t nrows,
                     size_t row_bytes);
int s600_gather_rows_async(s600_stream *st, void *dst, const void *table,
                           const uint64_t *row_indices, size_t nrows,
                           size_t row_bytes);

/* ------------------------------------------------------------------ */
/* Events (stream/graph dependencies)                                  */
/* ------------------------------------------------------------------ */
/* An event records a point in a producer stream/ctx (all BPU tasks and async
 * copies submitted before record()).  Same-ctx wait is ordered by the ctx's
 * global submission FIFO and never blocks; cross-core wait currently uses a
 * host-side correct completion wait because libbpu 2.2.15 exposes no device
 * event primitive (see docs/runtime.md).  event_sync waits until the recorded
 * point has completed (timeout_ms < 0 = infinite); event_query returns 1 if
 * done, 0 if pending, -1 if invalid.  The event keeps a pointer to its ctx:
 * destroy events before s600_close(ctx).  event_record may be called again to
 * re-arm the event. */
typedef struct s600_event s600_event;
s600_event *s600_event_create(s600_ctx *ctx);
int   s600_event_record(s600_event *ev, s600_stream *st);
int   s600_event_query(const s600_event *ev);
int   s600_event_sync(s600_event *ev, int timeout_ms);
int   s600_stream_wait_event(s600_stream *st, s600_event *ev);
void  s600_event_destroy(s600_event *ev);

/* ------------------------------------------------------------------ */
/* Prebuilt device command graph                                       */
/* ------------------------------------------------------------------ */
/* A graph belongs to one s600_ctx (one BPU core) and is a prebuilt sequence
 * of EXT tasks (kernel + buffer pointer set + clean/invalidate masks).
 * add_node() records a node; finalize() validates kernels, acquires and pins
 * the cached EXT bindings/tasks (and precomputes clean/cache bits), so a
 * later launch() only revalidates IOVAs, performs required CLEANs and
 * enqueues the prebuilt task handles in a tight loop (no session lookup,
 * blob patching, task alloc or argument re-scan per task).  launch() is
 * asynchronous and returns once all nodes are queued on `st` (NULL = the
 * ctx default stream); graph_sync() waits for the graph's launched tasks to
 * complete; errors are reported by launch() (precheck) or graph_sync().
 * Multiple nodes may reuse the same pointer set; launch serializes on the
 * reused binding exactly like repeated async submissions.  Graph bindings
 * stay pinned until graph_destroy(); s600_reset/s600_purge_bindings/s600_close
 * invalidate live graphs (they become unusable; destroy them first).  For
 * multi-core execution build one graph per ctx and order cross-core work with
 * events/stream_wait_event.  Kernels with reloc == NULL (legacy base-0) are
 * rejected by finalize; all VPU/TAE/own generated kernels use reloc tables. */
typedef struct s600_graph s600_graph;
s600_graph *s600_graph_create(s600_ctx *ctx);
int   s600_graph_add_node(s600_graph *g, const s600_kernel_t *k,
                          void *const *bufs, size_t nbufs,
                          uint64_t clean_mask, uint64_t invalidate_mask);
/* Extended add_node: `retarget_mask` bit j marks bufs[j] as per-launch
 * retargetable (UINT64_MAX = every buffer).  A node with a non-zero mask gets
 * its own pinned binding/task (no sharing with other nodes), so changing one
 * node's buffer does not mutate another's command blob.  Retargeting an arg is
 * done before a launch:
 *   s600_graph_set_node_arg(g, node, arg, new_ptr);
 * If the graph is already finalized the node is marked dirty and the next
 * launch re-patches the existing binding in place (binding_retarget: rebuild
 * blob + pt_config on the same task; no session rebuild).  If the previous
 * launch of that node is still in flight, the next launch first drains it;
 * callers that launch back-to-back without syncing get correct serialization
 * but should prefer double-buffering the retargeted slot to keep the queue
 * full.  A per-node scalar patch can be written into the task blob at
 * `blob_off` (width 1/2/4/8 bytes, little-endian) before pt_config:
 *   s600_graph_set_node_scalar(g, node, blob_off, width, value);
 * The kernel blob must reserve bytes at blob_off (scalar patch is generic and
 * does not know kernel semantics; zero/one values should be initialized by the
 * kernel template).  Scalar patches survive buffer retargets.  Returns 0. */
int   s600_graph_add_node_ex(s600_graph *g, const s600_kernel_t *k,
                             void *const *bufs, size_t nbufs,
                             uint64_t clean_mask, uint64_t invalidate_mask,
                             uint64_t retarget_mask);
int   s600_graph_set_node_arg(s600_graph *g, size_t node_idx,
                              uint32_t arg_idx, void *new_ptr);
int   s600_graph_set_node_scalar(s600_graph *g, size_t node_idx,
                                 uint32_t blob_off, uint32_t width,
                                 uint64_t value);
/* Add a device DMA copy node (hb_bpu_memcpy) to the graph.  Copy nodes keep
 * graph order relative to BPU nodes: a copy after a BPU node waits for that
 * task's completion; a BPU node after a copy waits for the copy to complete
 * (the launch drains at the boundary, so mixed copy/BPU graphs serialize at
 * the copy).  Consecutive copy nodes run asynchronously in FIFO order on the
 * ctx copy worker and are waited for by s600_graph_sync().  Buffer pointers
 * must stay valid until graph_sync(); the host never touches the copied
 * bytes.  Copy nodes currently have no per-launch retarget API (recreate the
 * graph or use s600_copy_async before launch). */
int   s600_graph_add_copy_node(s600_graph *g, void *dst, const void *src,
                               size_t nbytes);
int   s600_graph_finalize(s600_graph *g);
#define S600_GRAPH_LAUNCH_TRUST_IOVA 1u /* skip per-node IOVA revalidation */
int   s600_graph_launch_ex(s600_graph *g, s600_stream *st, uint32_t flags);
int   s600_graph_launch(s600_graph *g, s600_stream *st);
int   s600_graph_sync(s600_graph *g);
size_t s600_graph_node_count(const s600_graph *g);
void  s600_graph_destroy(s600_graph *g);

/* Capture scope: while active on `ctx`, every successful s600_run_ext()/
 * s600_run_ext_ex()/s600_run_ext_async() call is still executed normally and
 * is also appended as a node to `g` (in call order) with the same buffer
 * pointers and clean/invalidate masks (s600_run_ext maps to all-buffers
 * masks for buffer indices < 64).  After capture_end(), finalize and launch
 * `g` to replay only the recorded device kernel nodes in one submission.
 *
 * IMPORTANT: the scope executes host code of high-level wrappers during
 * capture, but replay runs ONLY the recorded EXT kernel nodes.  It is
 * therefore valid only for wrappers whose inter-kernel work is host-side
 * static/one-time or absent and whose buffer pointers stay stable (static
 * PlanHandle slots / weights / KV).  Wrappers that do data-dependent host
 * transforms between kernels (e.g. quantize/split/accumulate, temporary
 * buffers freed after the call) are NOT capture-safe and must expose explicit
 * device nodes instead.  Copy-path s600_run()/s600_run_async() cannot be
 * captured and return -1 while a capture is active.  Nested capture on one
 * ctx is rejected.  s600_reset/purge/close clear the active capture. */
int   s600_graph_capture_begin(s600_ctx *ctx, s600_graph *g);
int   s600_graph_capture_end(s600_ctx *ctx);

/* For copy nodes added with s600_graph_add_copy_node(), s600_graph_set_node_arg
 * also works: arg 0 = dst, arg 1 = src (non-NULL); it updates the node in place
 * (no task/blob repatch) and takes effect at the next launch.  Copy nodes
 * always allow both args; no retarget_mask is needed. */

/* ------------------------------------------------------------------ */
/* Multi-core / multi-request orchestration helpers                    */
/* ------------------------------------------------------------------ */
/* One graph is bound to one ctx/core; for multi-request or prefill
 * token-parallel execution build one graph per ctx and use these helpers:
 *  - s600_graph_launch_multi: launch each graphs[i] on streams[i] (NULL =>
 *    graphs[i]'s default stream), with graph_launch_ex flags; attempts all
 *    launches and returns -1 if any failed (already-launched graphs remain
 *    in flight and must be synced/destroyed normally).
 *  - s600_graph_sync_multi: sync each graph (waits its ctx jobs + copy
 *    nodes); returns -1 if any failed, after attempting all.
 *  - s600_event_record_multi: record events[i] on streams[i] (e.g. one
 *    completion event per core for a 4-core lm_head split).
 *  - s600_stream_wait_events: on one consumer stream wait for all events
 *    (e.g. fan-in of 4 partial results before a reduction graph).  Same-ctx
 *    events are FIFO-ordered and return immediately; cross-ctx events use
 *    host completion waits (see event semantics).
 *  - s600_ctx_sync_multi: drain/sync several contexts (all BPU + copy work).
 * For per-request chains each ctx/stream is independent: one graph per ctx,
 * launched with s600_graph_launch_multi and sampled after sync. */
int   s600_graph_launch_multi(s600_graph *const *graphs,
                              s600_stream *const *streams, size_t n,
                              uint32_t flags);
int   s600_graph_sync_multi(s600_graph *const *graphs, size_t n);
int   s600_event_record_multi(s600_event *const *events,
                              s600_stream *const *streams, size_t n);
int   s600_stream_wait_events(s600_stream *st, s600_event *const *events,
                              size_t n);
int   s600_ctx_sync_multi(s600_ctx *const *ctxs, size_t n);

/* ------------------------------------------------------------------ */
/* Static-offset arena (weights / KV / tables / activations)            */
/* ------------------------------------------------------------------ */
/* A bump allocator over ONE large BPU block allocated through
 * s600_mem_alloc(bytes, flags, cat).  Use one arena per category (or per
 * large KV chunk): allocate once at startup, carve aligned static offsets
 * (s600_arena_alloc) for weights/KV layers/tables/activations, and reuse the
 * returned pointers across tokens/steps without per-token BPU allocations or
 * mapping churn.  Typical large-model layout: a weights arena (~600 MB), KV
 * arenas split per layer/chunk (because a single libbpu mapping has a ~1.7 GiB
 * limit; keep each allocation well below it), a tables arena and an activation
 * workspace arena.  All offsets are relative to the arena base; interior
 * pointers work with s600_run_ext(), copy, gather and graph (verified on board).
 * `align` must be a power of two (0 => 64); allocation is all-or-nothing.
 * alloc/reset/stats are mutex-protected; destroy must only be called when no
 * in-flight task/copy still uses the arena (sync/purge first) — it returns the
 * backing block to the s600_mem manager.  reset() rewinds the bump pointer
 * (existing sub-pointers remain mapped and will be overwritten by subsequent
 * allocations; peak_used is kept for diagnostics). */
typedef struct s600_arena s600_arena;
s600_arena *s600_arena_create(size_t bytes, uint32_t flags,
                              s600_mem_category_t cat);
int   s600_arena_alloc(s600_arena *a, size_t bytes, size_t align,
                       void **out_ptr, size_t *out_offset);
int   s600_arena_reset(s600_arena *a);
int   s600_arena_stats(const s600_arena *a, size_t *size, size_t *used,
                       size_t *peak_used, size_t *nblocks);
void  s600_arena_destroy(s600_arena *a);
/* Allocate one layer's K and V inside an s600_arena with a compact 8-head
 * friendly layout:
 *   K[h][p][d] at k_dev + ((h * max_seq) + p) * head_dim (elements of
 *   elem_bytes); V has the same layout immediately after K (64B aligned).
 * Both K and V must have the same shape here; allocate once per layer (or use
 * separate arenas / chunks for layer groups when the total size approaches
 * the ~1.7 GiB single-mapping limit).  Returns 0 and, if non-NULL,
 * *out_k/*out_v/*out_layer_bytes = 2 * n_kv_heads * max_seq * head_dim *
 * elem_bytes.  Zero sizes or multiplication overflow return -1.  If V
 * allocation fails after K was carved, K remains bump-allocated in the arena
 * (use arena_reset or size the arena up front). */
int   s600_arena_alloc_kv_layer(s600_arena *a, size_t n_kv_heads,
                                size_t max_seq, size_t head_dim,
                                size_t elem_bytes, void **out_k,
                                void **out_v, size_t *out_layer_bytes);

/* Create/destroy a runtime context.  The BPU core and a bounded LRU cache of
 * prepared sessions (task/blob/buffers, keyed by mode + kernel identity) are
 * kept in the context; core_open is expensive (seconds on the board).
 * All contexts in a process share one BPU image arena (S600_SHARED_IMAGE_SIZE,
 * allocated on first run and kept until process exit).  Kernels with a reloc
 * table are copied into a fixed arena slot (default offset >= 0x1000) with
 * their relocations applied and then stay resident, so different kernels can
 * be queued back-to-back without draining; kernels with reloc == NULL use
 * the legacy base-0 single-image path.  s600_close() releases the sessions
 * and the core (the arena stays for address stability). */
s600_ctx *s600_open(void);
/* Open a context bound to one specific BPU core (0 .. S600_MAX_CORES-1).
 * Each core has its own SMMU/IOVA domain, so blob patches use that core's
 * device/host IOVA; sessions, task budget and streams are per context.
 * Returns NULL on failure.  The caller owns the returned handle and must
 * release it with s600_close(). */
s600_ctx *s600_open_on_core(uint32_t core_index);
/* Open one core-bound context per core: out[0..ret-1] on success, returning
 * the number opened (1..S600_MAX_CORES), or -1 on failure.  ncores == 0 means
 * "all available BPU cores" (capped at S600_MAX_CORES).  out must have room
 * for at least ncores (or S600_MAX_CORES when ncores == 0) pointers.  Each
 * returned context is independent and must be closed with s600_close(); use
 * separate threads or streams per context to run all cores in parallel.
 * Example:
 *   s600_ctx *c[S600_MAX_CORES];
 *   int n = s600_open_multi(0, c);
 *   for (int i = 0; i < n; i++) { ... use c[i] ... s600_close(c[i]); }
 */
int       s600_open_multi(uint32_t ncores, s600_ctx **out);
/* Logical core index bound to ctx (0 for s600_open()), or UINT32_MAX if the
 * context is invalid/NULL. */
uint32_t  s600_ctx_core(const s600_ctx *ctx);
void      s600_close(s600_ctx *ctx);

/* Library version / ABI (for SDK packaging and runtime compatibility checks).
 * S600_OPS_VERSION is the SDK version string; s600_abi_version() returns
 * (major << 16) | minor and only changes when the exported C ABI breaks
 * compatibility. */
#define S600_OPS_VERSION "0.2.0"
#define S600_OPS_ABI_VERSION 0x000200u
uint32_t s600_abi_version(void);
const char *s600_version(void);

/* Drop all cached sessions in ctx (the open BPU core and the process-wide
 * image arena are kept; statistics are not cleared).  Arena slots stay
 * resident; the next session miss re-validates the image content fingerprint
 * and refreshes the slot in place if the bytes changed.  Call this after
 * mutating a kernel's blob/image/tables/reloc in place or to release session
 * BPU buffers/tasks early; the next run rebuilds the session. */
void      s600_reset(s600_ctx *ctx);

/* Drop all cached EXT (zero-copy) bindings/sessions in ctx after completing
 * all queued async work.  The open BPU core, the process-wide image arena and
 * COPY-path sessions are kept; statistics are not cleared.  EXT sessions are
 * removed, so the next s600_run_ext()/s600_run_ext_async() rebuilds its task
 * with fresh DEV/HOST IOVAs (the arena image slot is reused).
 *
 * Call this after freeing BPU buffers that were previously passed to the EXT
 * API (before the next run, and only while no task using them is still in
 * flight in another thread/context), or whenever you want to bound cached
 * caller-pointer references.  The runtime also validates cached EXT bindings
 * automatically on every hit (see s600_run_ext()), so a free + realloc that
 * returns the same CPU VA with a different IOVA is detected and retargeted
 * without an explicit purge; an explicit purge is still recommended before
 * hb_bpu_mem_free() because it also releases task/blob resources promptly.
 *
 * Returns 0 on success (including when there was nothing to purge), or -1 if
 * ctx is invalid or draining an in-flight task failed (all queued jobs are
 * still retired and the EXT caches are purged in that case as well). */
int       s600_purge_bindings(s600_ctx *ctx);
/* Evict cached sessions in `ctx` whose kernel pointer identity (image/blob/
 * patches/reloc pointers and lengths) matches `k`.  Returns the number of
 * sessions evicted (>=0), or -1 if `ctx`/`k` is invalid or any matching
 * session still has in-flight or graph-pinned work (sync/destroy graphs
 * first).  Session hits automatically validate a content fingerprint for
 * images up to S600_SESSION_HASH_MAX (covers compact per-weight kernels); for
 * larger images whose storage is freed/overwritten and reused at the same
 * addresses with different content, call this for each ctx that may have it
 * cached before reusing the storage.  Does not touch graphs (destroy them
 * first) or other ctxs. */
int       s600_kernel_invalidate(s600_ctx *ctx, const s600_kernel_t *k);

/* Read cache hit/miss/eviction/rebind counters.  Returns 0 on success. */
int       s600_get_cache_stats(s600_ctx *ctx, s600_cache_stats_t *stats);

/* Run a kernel once (copy API, unchanged semantics).
   inputs[i] -> i-th usage=IN buffer (ordered by idx ascending).
     ninputs must be >= the number of IN buffers; an entry may be NULL to
     request an all-zero input buffer.
   output    -> caller buffer for the first usage=OUT buffer (lowest idx);
     its full size is copied.  output_size must be >= that buffer's size.
   time_us   -> optional, time spent in hb_bpu_core_process in microseconds.
   The task and (copy-mode) BPU data buffers are cached per (mode, kernel
   identity) and reused when the kernel description is unchanged (same
   blob/image/bufs/patches pointers and lengths); kernel bytes must stay
   immutable while cached (use s600_reset() after in-place edits).  The
   process-wide shared image is refreshed from k->image whenever the active
   kernel changes.
   Returns 0 on success, non-zero on failure (reason printed to stderr). */
int s600_run(s600_ctx *ctx, const s600_kernel_t *k,
             const void *const *inputs, size_t ninputs,
             void *output, size_t output_size,
             double *time_us);

/* Zero-copy run with caller-provided BPU buffers.
   `bufs` is indexed by buffer idx: bufs[k->bufs[i].idx] must be a valid
   BPU-accessible pointer (e.g. from hb_bpu_mem_alloc or a registered/mapped
   region) for every buffer descriptor; nbufs must be >= max(idx)+1.  The
   runtime does NOT allocate, copy or free these data buffers: it fills
   ADDR/DEV/HOST patches with these pointers / their IOVAs, copies k->image
   into the process-wide shared image if needed, flushes every present buffer
   CLEAN, submits, and INVALIDATEs every S600_USAGE_OUT buffer.  The caller
   reads the outputs from bufs[out_idx] after return.
   Sessions are cached per (mode, kernel identity).  Each EXT session keeps up
   to S600_MAX_BINDINGS task/blob bindings selected by the exact caller
   pointer set; a new pointer set builds a binding without touching the image,
   and when all bindings are in use the LRU binding is re-patched and
   re-configured with hb_bpu_task_pt_config() (with task-only rebuild
   fallback).  On every pointer-set hit the patched DEV/HOST IOVAs are
   compared with the current BPU mappings; if the caller freed a BPU block and
   reallocated the same CPU VA at a different IOVA, the binding is retargeted
   automatically (counted as a rebind) instead of using the stale address.
   Callers should still call s600_purge_bindings(ctx) before
   hb_bpu_mem_free() when releasing BPU buffers (or keep them in a stable
   pool); buffers must not be freed while a task using them is in flight.
   Returns 0 on success. */
int s600_run_ext(s600_ctx *ctx, const s600_kernel_t *k,
                 void *const *bufs, size_t nbufs, double *time_us);

/* Extended zero-copy run with explicit cache maintenance control.
   clean_mask bit j == 1      -> CLEAN buffer idx j before submit.
   invalidate_mask bit j == 1 -> INVALIDATE buffer idx j after submit.
   Bits for indices >= nbufs, absent buffers, or >= 64 are ignored (masks are
   64-bit; buffers with idx >= 64 cannot be controlled by the masks).  Same
   buffer/session/rebinding semantics as s600_run_ext().  The caller must
   guarantee the memory is valid for the requested operations: e.g. weights
   prepared/cleaned once in BPU memory may be skipped by clean_mask=0, and an
   output buffer that will be read on the CPU must be invalidated either by
   setting its invalidate_mask bit or manually by the caller.
   Returns 0 on success. */
int s600_run_ext_ex(s600_ctx *ctx, const s600_kernel_t *k,
                    void *const *bufs, size_t nbufs,
                    uint64_t clean_mask, uint64_t invalidate_mask,
                    double *time_us);

/* Run `iters` times (iters >= 1) on the same task (same buffers, inputs are
   uploaded once) and report the average hb_bpu_core_process time in
   microseconds.  Output is copied after the last iteration.  Reuses the
   cached copy-mode session for this kernel.
   Returns 0 on success, non-zero on failure. */
int s600_bench(s600_ctx *ctx, const s600_kernel_t *k,
               const void *const *inputs, size_t ninputs,
               void *output, size_t output_size,
               int iters, double *avg_us);

/* ------------------------------------------------------------------ */
/* Async submission streams (TRIG_TASK + ordered queue)                */
/* ------------------------------------------------------------------ */
/* A stream is an ordered submission queue attached to a ctx.  All streams
 * of one ctx share the ctx's cached sessions/bindings and its single BPU
 * core; submissions across streams are therefore executed in global
 * submission order (the hardware runs kernel0's queue FIFO).  A stream may
 * be used from one thread at a time; the runtime is not thread-safe.
 *
 * The existing synchronous s600_run*()/s600_bench() APIs are unchanged.
 * They first wait for all async submissions in the ctx to finish, so mixing
 * sync and async on one ctx is safe and ordered.
 *
 * Submission semantics:
 *   - s600_run_ext_async()/s600_run_async() validate their arguments, perform
 *     the CLEAN/copy-in work needed for this call, and enqueue the task.  They
 *     return 0 once the task is queued; no output is ready yet.
 *   - Tasks with the same kernel image are queued back-to-back.  When the
 *     kernel image changes, all earlier in-flight tasks of the ctx are waited
 *     for, the shared image is refreshed, then the new task is submitted.
 *     (The firmware latches the image mapping, so only one kernel image
 *     content can be in flight at a time.)
 *   - Ordering: tasks of a stream run in submission order.  The queue is
 *     FIFO on the single BPU core, so a task B submitted after A in the same
 *     stream observes A's writes.  Cross-stream order is submission order
 *     too, but callers should only rely on ordering within a stream.
 *   - Caller buffer lifetime: after s600_run_ext_async() returns, the caller
 *     must NOT overwrite/reuse any buffer read or written by that task until
 *     s600_stream_sync(st) (or s600_ctx_sync(ctx), s600_stream_destroy(st),
 *     s600_reset(ctx), s600_close(ctx)) has completed.  For the copy API,
 *     input bytes are copied into the runtime's ring buffers before return;
 *     `out` must stay valid until the same sync point.  Output invalidation
 *     masks for ext (and copy-out for the copy API) are applied when the task
 *     completes (during sync/drain), not at enqueue time.
 *   - Same-binding reuse: a task handle is never submitted twice while it is
 *     in flight.  If the same pointer set is submitted again before the old
 *     task completes, the runtime either uses another free binding with the
 *     same pointer set or waits for that task before reusing it.
 *   - All async submissions of a ctx must be accounted for before
 *     s600_reset()/s600_close(); both drain the queue internally.  Different
 *     core-bound ctxs (s600_open_multi/s600_open_on_core) may have tasks in
 *     flight at the same time; they share the process-wide image arena but
 *     have independent core handles, FIFOs and session caches.  A single ctx
 *     is still not thread-safe: use one ctx per thread/core.
 */
s600_stream *s600_stream_create(s600_ctx *ctx);
/* Wait for all submissions of st and release st.  Does not release the ctx
 * or its cached sessions; safe with in-flight work (it drains it). */
int         s600_stream_destroy(s600_stream *st);
/* Wait until all submissions queued on st so far have completed (and their
 * output masks/copy-outs have been applied).  Because the core queue is one
 * global FIFO, this may also wait for earlier submissions from other streams
 * of the same ctx.  Returns 0 on success, non-zero if a task wait failed. */
int         s600_stream_sync(s600_stream *st);
/* Wait until all async submissions of ctx (all streams) have completed. */
int         s600_ctx_sync(s600_ctx *ctx);

/* Async ext submission.  Same validation/buffer rules as s600_run_ext_ex(),
 * except that CLEAN (clean_mask) happens at enqueue and INVALIDATE
 * (invalidate_mask) happens when the task completes during sync/drain.
 * Buffers must remain untouched by the caller until sync (see above). */
int s600_run_ext_async(s600_stream *st, const s600_kernel_t *k,
                       void *const *bufs, size_t nbufs,
                       uint64_t clean_mask, uint64_t invalidate_mask);
/* Async copy-path submission.  Inputs are validated and copied into an
 * internal ring slot's device buffers before return; the first OUT buffer is
 * copied into `out` when the task completes (during sync/drain), so `out`
 * must stay valid until sync.  Up to S600_COPY_RING_SLOTS (default 4)
 * submissions per kernel can be in flight; when all ring slots are busy this
 * call waits for the oldest in-flight task and reuses its slot. */
int s600_run_async(s600_stream *st, const s600_kernel_t *k,
                   void *const *inputs, size_t ninputs,
                   void *out, size_t out_size);

#ifdef __cplusplus
}
#endif
#endif /* S600OPS_H */
