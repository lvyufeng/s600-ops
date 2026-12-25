/*
 * S600 VPU static kernels (aarch64-native, no hbdk/hbm runtime).
 *
 * Every exported kernel is a `const s600_kernel_t` ready to be passed to
 * s600_run()/s600_bench().  Images and blobs are built from our own
 * reverse-engineered tables (kernels/vpu/gen_vpu_self.py + vpu_tables.py);
 * no hbdk/capture data is embedded in the library.
 *
 * The macro `S600_VPU_IMAGE_LEN` is the writable image size required by the
 * parameterised builders below (our compact layout, see docs/vpu.md).
 *
 * Kernel families (default shape of the exported static kernels):
 *   f32 binary (672B) : s600_kernel_vpu_{add,max,min,mul,sub}     1x1024 f32, 3x4096B
 *   f32 unary  (560B) : s600_kernel_vpu_{exp,sin,cos,sqrt,rec,
 *                                        exp2,sinpi,cospi}        1x1024 f32, 2x4096B
 *   f32 unary  (528B) : s600_kernel_vpu_{id,relu,min0,zero,neg}   1x1024 f32, 2x4096B
 *   f32 binary+unary  : s600_kernel_vpu_div  (a / b)              1x1024 f32, 3x4096B
 *   f16x2 binary (672): s600_kernel_vpu_f16_{add,max,min,mul,sub} 2048 f16,  3x4096B
 *   f16x2 unary  (560): s600_kernel_vpu_f16_{exp,sin,cos,sqrt,rec,
 *                                              exp2,sinpi,cospi}  64 f16,    2x256B
 *
 * Shape buckets (see s600_vpu_bucket_n()/s600_vpu_buffer_size()):
 *   binary/736      : n f32 elements, small {8,16,32,64,128,256,512,1024},
 *                     Qwen3 large {2048,3072,4096,6144,8192,12288,16384,
 *                                  24576,32768,49152} (binary: all 5 ops;
 *                     736: div only)
 *   unary560/528    : n f32 elements, small {8..1024}; large {2048..49152}
 *                     for exp/sin/cos/sqrt/rec (560) and neg (528)
 *   f16 binary      : n f16 elements, small {16,32,64,128,256,512,1024,2048}
 *                     (same 3-buffer shape classes as f32 binary: N f32 slots
 *                      = 2N f16 elements); large {3072,8192,16384,32768,49152}
 *   f16 unary       : n f16 elements, small {8,16,32,64,128,256,512,1024};
 *                     large {2048,16384,49152} for exp/sin/cos/sqrt/rec
 *   f16 silu        : n f16 elements, {16,32,64,128,256,512,1024,2048,3072,
 *                     4096,6144,8192,12288,16384,24576,32768,49152}
 *   elementwise ops : n f32 elements, small {8,16,32,64,128,256,512,1024};
 *                     large {2048..49152} for rsqrt pow swish only
 *                     (log sigmoid rsqrt abs tanh pow mod swish/silu
 *                      leaky_relu elu gelu softplus erf sinh cosh sign
 *                      reciprocal ceil floor round tan; see below)
 * A request for n elements uses the smallest bucket >= n; elements
 * [0, n) are valid, the rest of the bucket is padding.  Buffers must be
 * at least s600_vpu_buffer_size(kind, n) bytes each (small shapes round up
 * to 256B).  Large buckets are fixed-op packed programs, so ops[4] must be
 * uniform (same op in all 4 slots) for n above the old small-bucket limit;
 * mixed slots still work in the old small buckets.  N > 49152 (or a sparse
 * combination not captured) returns -1/0.
 */

#ifndef S600VPU_H
#define S600VPU_H

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Writable image size (bytes) needed by the parameterised builders.
 * Legacy families use the compact layout (text@0x1000, cmd@0x3000,
 * template@0x3100, rodata@0x4000, total 0xC000); elementwise program ops
 * use a packed layout up to 0x28000 bytes.  S600_VPU_IMAGE_LEN covers both. */
#define S600_VPU_IMAGE_LEN 0x28000u

/* ---- exported static kernels (default shape) ------------------------ */
#include "s600vpu_kernels.inc"

/* ---- parameterised builders (default shape) -------------------------
 *
 * The 4 entries of ops[] correspond to VPU slots 2,4,6,8 (chunk index
 * mod 4).  NULL keeps the base op of that slot.  `img` must point to
 * S600_VPU_IMAGE_LEN writable bytes that outlive `out`.  On success `out`
 * is filled with a kernel whose `image` points at `img`.
 *
 *   binary       : "add" "max" "min" "mul" "sub"
 *   unary560     : "exp" "sin" "cos" "sqrt" "rec" "exp2" "sinpi" "cospi"
 *   unary528     : "id" "relu" "min0" "zero" "neg"
 *   736          : bins[] from {"add","max","min","mul","sub"},
 *                  unys[] from {"rec","sqrt","exp2","sinpi","cospi"}
 *                  (result = a (bin) u(b); div is bins=mul, unys=rec)
 *   f16_binary   : "add" "max" "min" "mul" "sub"
 *   f16_unary    : "exp" "sin" "cos" "exp2" "sinpi" "cospi" "sqrt" "rec"
 *                  ("silu"/"swish" always use the fused f16.silu program)
 *   f16.silu     : "silu" (also callable via s600_vpu_f16_silu_make[_n])
 *
 * The default shape is 1024 f32 elements (2048 for f16.binary) except
 * f16.unary560 which defaults to 64 f16 elements and f16.silu which
 * defaults to 1024 f16 elements.
 */
int s600_vpu_binary_make(const char *const ops[4],
                         s600_kernel_t *out, uint8_t *img);
int s600_vpu_unary560_make(const char *const ops[4],
                           s600_kernel_t *out, uint8_t *img);
int s600_vpu_unary528_make(const char *const ops[4],
                           s600_kernel_t *out, uint8_t *img);
int s600_vpu_736_make(const char *const bins[4], const char *const unys[4],
                      s600_kernel_t *out, uint8_t *img);
int s600_vpu_f16_binary_make(const char *const ops[4],
                             s600_kernel_t *out, uint8_t *img);
int s600_vpu_f16_unary_make(const char *const ops[4],
                            s600_kernel_t *out, uint8_t *img);

/* ---- shape-aware builders -------------------------------------------
 *
 * n is the element count in the kind's own unit:
 *   binary / unary560 / unary528 / 736 : f32 elements
 *   f16.binary / f16.unary560          : f16 elements
 * The smallest shape bucket >= n is selected; see s600_vpu_bucket_n().
 */
int s600_vpu_binary_make_n(const char *const ops[4], int n,
                           s600_kernel_t *out, uint8_t *img);
int s600_vpu_unary560_make_n(const char *const ops[4], int n,
                             s600_kernel_t *out, uint8_t *img);
int s600_vpu_unary528_make_n(const char *const ops[4], int n,
                             s600_kernel_t *out, uint8_t *img);
int s600_vpu_736_make_n(const char *const bins[4], const char *const unys[4],
                        int n, s600_kernel_t *out, uint8_t *img);
int s600_vpu_f16_binary_make_n(const char *const ops[4], int n,
                               s600_kernel_t *out, uint8_t *img);
int s600_vpu_f16_unary_make_n(const char *const ops[4], int n,
                              s600_kernel_t *out, uint8_t *img);

/* Generic form.  kind is one of:
 * "binary" | "unary560" | "unary528" | "736" | "f16.binary" | "f16.unary560"
 * or an elementwise op name (log, sigmoid, rsqrt, ...; ops/unys ignored).
 * Returns 0 on success, -1 on unknown kind/op or bad arguments. */
int s600_vpu_kernel_make(const char *kind,
                         const char *const ops[4],
                         const char *const unys[4],
                         s600_kernel_t *out, uint8_t *img);
int s600_vpu_kernel_make_n(const char *kind, int n,
                           const char *const ops[4],
                           const char *const unys[4],
                           s600_kernel_t *out, uint8_t *img);

/* Shape-bucket helpers.
 * s600_vpu_bucket_n(kind, n) returns the selected bucket's element count
 * (in the kind's own unit) or -1 if unsupported.
 * s600_vpu_buffer_size(kind, n) returns the per-buffer byte size of the
 * selected bucket (>= 256), or 0 if unsupported. */
int s600_vpu_bucket_n(const char *kind, int n);
size_t s600_vpu_buffer_size(const char *kind, int n);

/* ---- elementwise op kernels (f32, packed programs) -------------------
 *
 * Ops: log sigmoid rsqrt abs tanh pow mod swish/silu leaky_relu elu gelu
 *      softplus erf sinh cosh sign reciprocal ceil floor round tan
 *
 * Each op is a prebuilt VPU program with shape buckets
 * {8,16,32,64,128,256,512,1024} f32 elements (smallest bucket >= n).
 * Buffer usage follows the existing convention: unary ops use
 * [input, output] (2 x s600_vpu_buffer_size(op,n) bytes); pow and mod are
 * binary and use [lhs, rhs, output] (3 buffers).  `img` must point to
 * S600_VPU_IMAGE_LEN writable bytes that outlive `out`.
 *
 * All builders return 0 on success, -1 on unknown op / bad arguments.
 */
int s600_vpu_op_make_n(const char *op, int n,
                       s600_kernel_t *out, uint8_t *img);
int s600_vpu_op_make(const char *op, s600_kernel_t *out, uint8_t *img);

#define S600_VPU_OP_DECL(op) \
    int s600_vpu_##op##_make_n(int n, s600_kernel_t *out, uint8_t *img); \
    int s600_vpu_##op##_make(s600_kernel_t *out, uint8_t *img);
S600_VPU_OP_DECL(log)
S600_VPU_OP_DECL(sigmoid)
S600_VPU_OP_DECL(rsqrt)
S600_VPU_OP_DECL(abs)
S600_VPU_OP_DECL(tanh)
S600_VPU_OP_DECL(pow)
S600_VPU_OP_DECL(mod)
S600_VPU_OP_DECL(swish)
S600_VPU_OP_DECL(silu)
S600_VPU_OP_DECL(leaky_relu)
S600_VPU_OP_DECL(elu)
S600_VPU_OP_DECL(gelu)
S600_VPU_OP_DECL(softplus)
S600_VPU_OP_DECL(erf)
S600_VPU_OP_DECL(sinh)
S600_VPU_OP_DECL(cosh)
S600_VPU_OP_DECL(sign)
S600_VPU_OP_DECL(reciprocal)
S600_VPU_OP_DECL(ceil)
S600_VPU_OP_DECL(floor)
S600_VPU_OP_DECL(round)
S600_VPU_OP_DECL(tan)
#undef S600_VPU_OP_DECL

/* leaky_relu with a runtime negative slope (default 0.01). */
int s600_vpu_leaky_relu_make_n_slope(float slope, int n,
                                     s600_kernel_t *out, uint8_t *img);

/* ---- f16 silu (fused VPU program) ------------------------------------
 *
 * Qwen3's MLP activation: silu(x) = x / (1 + exp(-x)), f16 in / f16 out.
 * `n` is the number of f16 elements; supported buckets are listed in
 * docs/vpu.md (covers 3072, 16384 and 49152).  It is reachable through
 * s600_vpu_f16_silu_make_n(), s600_vpu_op_make_n("f16.silu", ...) and
 * s600_vpu_kernel_make_n("f16.unary560", ..., ops={"silu",...}) as well as
 * the "f16.silu" / "f16.swish" program op names.
 */
int s600_vpu_f16_silu_make_n(int n, s600_kernel_t *out, uint8_t *img);
int s600_vpu_f16_silu_make(s600_kernel_t *out, uint8_t *img);

/* ---- high-level reduce / softmax / bmm (f32 row-major) ----------------
 *
 * These helpers compose VPU kernels (captured `red.{sum,mean,max}.<r>x<c>`
 * programs + existing f32 binary/unary560/736 programs); no floating-point
 * arithmetic is done on the CPU.  `ctx` must be open; the caller's device
 * lock/serialization applies.  All return 0 on success, -1 for an
 * unsupported shape/kind/argument, -2 for a runtime/device failure.
 *
 * s600_vpu_reduce_f32():
 *   x is (rows, cols) row-major f32, y receives rows f32 (or (rows,1)).
 *   kind is "sum", "mean", "max" (or "min" if a red.min program is present).
 *   Covered (rows x cols) in this build:
 *     sum/mean/max: cols 64,128,1024 x rows {1,8,16,128,256}
 *     sum only:     256x16, 2048x16, 2048x64, 2048x128, 17x128,
 *                   16x17, 128x17, 272x128, 512x128, 2048x17,
 *                   4096x128, 32768x16
 *     mean/max only: 256x16, 16x17
 *
 * s600_vpu_row_softmax_f32():
 *   x/y are (rows, cols) row-major f32 with 1 <= cols <= 2048; rows may be
 *   any positive number.  For cols <= 64, rows are processed in blocks of up
 *   to 256: for row capacities R in {1,8,16,128,256} the single fused VPU
 *   program `sm.<R>x64` is used (1 dispatch per block); otherwise the
 *   5-dispatch composition (red.max / sub / exp / red.sum / div) is used.
 *   For cols 65..2048, no new kernels are used; the existing captured
 *   programs are composed in large tiles and same-kernel tiles are batched
 *   with an async stream to amortise the per-dispatch overhead:
 *     - cols 65..512: columns split into K=ceil(cols/128) chunks of 128;
 *       row tile R in {16,128,256}; red.{max,sum}.<R>x128 and
 *       binary.sub/unary560.exp/binary.mul at n=R*128 (2048/16384/32768).
 *     - cols 513..2048: G=1 or 2 groups of 1024 columns; row tile R in
 *       {16,128,256}; red.{max,sum}.<R>x1024; elementwise sub/exp use the
 *       largest f32 bucket (49152 = 48 rows x 1024) in row chunks; normalize
 *       uses binary.mul 131072 (128 rows) or 16384 (16 rows).  Group max/sum
 *       are combined on the host.
 *   row tiles 16, 128, 256 are chosen by remaining rows; rows > 256 loop.
 *   cols > 2048 returns -1.  Inputs -inf and padding are mapped to finite
 *   -1e30f; a row whose inputs are all -inf yields NaN in that row for both
 *   safe=0 and safe=1 (matching existing sm.* / torch.softmax behavior).
 *   Internal scratch buffers are process-global, grown on demand and reused;
 *   the host uses bulk memcpy for staging and output so flag-0 device pointers
 *   work (device-resident long softmax is slower than host buffers but exact).
 *
 * s600_vpu_bmm_f32():
 *   a is (B,M,K), b is (B,K,N), c is (B,M,N), all f32 row-major contiguous.
 *   All batches are merged into one expanded row block: chunked f32 mul
 *   (buckets up to 131072) + one red.sum.  When the reduce row capacity
 *   equals B*M*N (all four Qwen3 shapes) the fast path stages expanded
 *   operands in cacheable BPU device memory and chains mul -> reduce with
 *   s600_run_ext_ex (no per-chunk host upload/copyout); other shapes use the
 *   host-staged merged path or fall back to the legacy per-batch path.
 *   Qwen3 dispatch counts: prefill 5 (4 mul + 1 reduce), decode QK^T 2
 *   (1 mul + 1 reduce), decode PV 3 (2 mul + 1 reduce).
 *   Covers the Qwen3 shapes
 *     (16,16,128)x(16,128,16), (16,16,16)x(16,16,128),
 *     (16,1,128)x(16,128,17),  (16,1,17)x(16,17,128)
 *   and other shapes whose M*N fits a captured reduce_sum row bucket
 *   (K <= 1024; exact cols 16/17/64/128/1024 are used when available,
 *   otherwise K is padded to 64/128/1024).
 */
int s600_vpu_reduce_f32(s600_ctx *ctx, const char *kind, int rows, int cols,
                        const float *x, float *y);
int s600_vpu_row_softmax_f32(s600_ctx *ctx, int rows, int cols,
                             const float *x, float *y, int safe);
int s600_vpu_bmm_f32(s600_ctx *ctx, int B, int M, int K, int N,
                     const float *a, const float *b, float *c);

#ifdef __cplusplus
}
#endif
#endif /* S600VPU_H */
