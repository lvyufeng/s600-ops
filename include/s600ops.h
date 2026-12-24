#ifndef S600OPS_H
#define S600OPS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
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

/* Create/destroy a runtime context.  The BPU core and the last prepared
   task are cached in the context (core_open is expensive: seconds on the
   board); s600_close() releases both. */
s600_ctx *s600_open(void);
void      s600_close(s600_ctx *ctx);

/* Drop the cached task/image/buffers in ctx (the open BPU core is kept).
   Call this after mutating a kernel's blob/image/tables in place or to
   release BPU memory early; the next run rebuilds the task. */
void      s600_reset(s600_ctx *ctx);

/* Run a kernel once.
   inputs[i] -> i-th usage=IN buffer (ordered by idx ascending).
     ninputs must be >= the number of IN buffers; an entry may be NULL to
     request an all-zero input buffer.
   output    -> caller buffer for the first usage=OUT buffer (lowest idx);
     its full size is copied.  output_size must be >= that buffer's size.
   time_us   -> optional, time spent in hb_bpu_core_process in microseconds.
   The task, image and BPU data buffers are cached in ctx and reused on the
   next call when the kernel description is unchanged (same blob/image/bufs/
   patches pointers and lengths); kernel bytes must stay immutable while
   cached (use s600_reset() after in-place edits).
   Returns 0 on success, non-zero on failure (reason printed to stderr). */
int s600_run(s600_ctx *ctx, const s600_kernel_t *k,
             const void *const *inputs, size_t ninputs,
             void *output, size_t output_size,
             double *time_us);

/* Zero-copy run with caller-provided BPU buffers.
   `bufs` is indexed by buffer idx: bufs[k->bufs[i].idx] must be a valid
   BPU-accessible pointer (e.g. from hb_bpu_mem_alloc or a registered/mapped
   region) for every buffer descriptor; nbufs must be >= max(idx)+1.  The
   runtime does NOT allocate, copy or free these data buffers: it only
   allocates the image (from k->image) and the task, fills ADDR/DEV/HOST
   patches with these pointers / their IOVAs, flushes the buffers CLEAN,
   submits, and INVALIDATEs the first OUT buffer.  The caller reads the
   output from bufs[out_idx] after return.
   The task/image are cached; changing the provided buffer pointers rebuilds
   the task (the open core is kept).  Returns 0 on success. */
int s600_run_ext(s600_ctx *ctx, const s600_kernel_t *k,
                 void *const *bufs, size_t nbufs, double *time_us);

/* Run `iters` times (iters >= 1) on the same task (same buffers, inputs are
   uploaded once) and report the average hb_bpu_core_process time in
   microseconds.  Output is copied after the last iteration.  Reuses the
   task/buffers cached in ctx (and leaves them cached).
   Returns 0 on success, non-zero on failure. */
int s600_bench(s600_ctx *ctx, const s600_kernel_t *k,
               const void *const *inputs, size_t ninputs,
               void *output, size_t output_size,
               int iters, double *avg_us);

#ifdef __cplusplus
}
#endif
#endif /* S600OPS_H */
