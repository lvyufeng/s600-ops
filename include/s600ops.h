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
/* Process-wide shared BPU image allocation.  All sessions/tasks must point at
 * one image address (the firmware effectively latches the first task's image
 * mapping), so the active kernel's image is copied in before each run.  The
 * largest kernel image in this tree is ~4 MiB; keep headroom. */
#ifndef S600_SHARED_IMAGE_SIZE
#define S600_SHARED_IMAGE_SIZE (8u * 1024u * 1024u)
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

/* A kernel template: blob + image + buffer table + patch table.
   Only bytes -- no hbdk/hbm dependency.  The library never reads files and
   never takes ownership of these pointers; it copies the blob internally. */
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
} s600_kernel_t;

typedef struct s600_ctx s600_ctx;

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
 * All contexts in a process share one BPU image allocation
 * (S600_SHARED_IMAGE_SIZE, allocated on first run and kept until process
 * exit); the active kernel's image bytes are copied into it before each run.
 * s600_close() releases the sessions and the core (the shared image stays for
 * address stability). */
s600_ctx *s600_open(void);
void      s600_close(s600_ctx *ctx);

/* Drop all cached sessions in ctx (the open BPU core and the process-wide
 * shared image are kept; statistics are not cleared).  Also forces the next
 * run to re-copy the kernel image.  Call this after mutating a kernel's
 * blob/image/tables in place or to release session BPU buffers/tasks early;
 * the next run rebuilds the session. */
void      s600_reset(s600_ctx *ctx);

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
   fallback).  Returns 0 on success. */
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

#ifdef __cplusplus
}
#endif
#endif /* S600OPS_H */
