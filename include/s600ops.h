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
