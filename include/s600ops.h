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
};

typedef struct {
    uint8_t  kind;     /* S600_PATCH_* */
    uint32_t off;      /* byte offset inside blob */
    int32_t  buf;      /* buffer index (ignored for *_IMG*) */
    uint64_t delta;    /* image offset for *_IMG* */
} s600_patch_t;

/* A kernel template: blob + image + buffer table + patch table.
   Only bytes -- no hbdk/hbm dependency. */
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

s600_ctx *s600_open(void);
void      s600_close(s600_ctx *ctx);

/* Run a kernel once.
   inputs[i] -> i-th usage=IN buffer (ordered by idx ascending).
   output    -> caller buffer for the usage=OUT buffer (size output_size).
   time_us   -> optional, run time in microseconds.  0 on success. */
int s600_run(s600_ctx *ctx, const s600_kernel_t *k,
             const void *const *inputs, size_t ninputs,
             void *output, size_t output_size,
             double *time_us);

/* Run `iters` times, report average time in microseconds. 0 on success. */
int s600_bench(s600_ctx *ctx, const s600_kernel_t *k,
               const void *const *inputs, size_t ninputs,
               void *output, size_t output_size,
               int iters, double *avg_us);

#ifdef __cplusplus
}
#endif
#endif /* S600OPS_H */
