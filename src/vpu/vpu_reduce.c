/* High-level row reduce / row softmax / batched matmul composed from VPU
 * kernels.  No CPU arithmetic fallback: every floating-point computation is
 * performed by VPU programs; the host only stages/pads/expands buffers and
 * broadcasts per-row scalars between kernel calls.
 *
 * Reduce programs are captured from hbdk4 f32 hbir.reduce_{sum,max,mean}
 * (axis=1, keepDim) and packed into vpu_progs.py with names
 *   red.sum.<rows>x<cols>   (bucket rows*cols)
 *   red.mean.<rows>x<cols>
 *   red.max.<rows>x<cols>
 * Each program is a single VPU kernel: input rows*cols f32 (buf0), output
 * rows f32 (buf1, rounded up to 256B by hbdk).
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__has_include)
# if __has_include(<hb_bpu_mem.h>)
#  include <hb_bpu_mem.h>
#  define S600_RED_HAVE_BPU_MEM 1
# endif
#endif

/* Largest captured f32 binary mul bucket used to chunk merged bmm. */
#define BMM_MUL_CHUNK 131072u

/* Image scratch cache.  The runtime keys its process-shared image copy and
 * its session cache on the kernel image pointer/length, so every distinct
 * program (and op+bucket combination) must keep its own immutable image
 * buffer; never reuse one buffer for different kernels.  The cache only
 * grows and entries are never freed, so image pointers stay stable for the
 * lifetime of the process. */
typedef struct {
    char key[64];
    uint8_t *img;
    s600_kernel_t k;
    int have_k;
} red_slot;
static red_slot g_slots[512];

static red_slot *slot_get(const char *key)
{
    int i;
    uint8_t *p;
    for (i = 0; i < (int)(sizeof(g_slots) / sizeof(g_slots[0])); ++i) {
        if (g_slots[i].img && strcmp(g_slots[i].key, key) == 0)
            return &g_slots[i];
        if (!g_slots[i].img) {
            p = (uint8_t *)malloc(S600_VPU_IMAGE_LEN);
            if (!p)
                return NULL;
            memset(p, 0, S600_VPU_IMAGE_LEN);
            snprintf(g_slots[i].key, sizeof(g_slots[i].key), "%s", key);
            g_slots[i].img = p;
            g_slots[i].have_k = 0;
            return &g_slots[i];
        }
    }
    return NULL;
}

/* Cached kernel builders.  The builder decompresses the program's image
 * stream every call, so cache the resulting s600_kernel_t per (kind, n) and
 * reuse the immutable image buffer; this also keeps the session/image
 * identity stable for the runtime. */
static int slot_binary(const char *key, const char *const ops[4], int n,
                       s600_kernel_t *out)
{
    red_slot *s = slot_get(key);
    if (!s)
        return -1;
    if (!s->have_k) {
        if (s600_vpu_binary_make_n(ops, n, &s->k, s->img) != 0)
            return -1;
        s->have_k = 1;
    }
    *out = s->k;
    return 0;
}

static int slot_unary560(const char *key, const char *const ops[4], int n,
                        s600_kernel_t *out)
{
    red_slot *s = slot_get(key);
    if (!s)
        return -1;
    if (!s->have_k) {
        if (s600_vpu_unary560_make_n(ops, n, &s->k, s->img) != 0)
            return -1;
        s->have_k = 1;
    }
    *out = s->k;
    return 0;
}

static int slot_736(const char *key, const char *const bins[4],
                    const char *const unys[4], int n, s600_kernel_t *out)
{
    red_slot *s = slot_get(key);
    if (!s)
        return -1;
    if (!s->have_k) {
        if (s600_vpu_736_make_n(bins, unys, n, &s->k, s->img) != 0)
            return -1;
        s->have_k = 1;
    }
    *out = s->k;
    return 0;
}

static int slot_op(const char *key, const char *name, int n,
                   s600_kernel_t *out)
{
    red_slot *s = slot_get(key);
    if (!s)
        return -1;
    if (!s->have_k) {
        if (s600_vpu_op_make_n(name, n, &s->k, s->img) != 0)
            return -1;
        s->have_k = 1;
    }
    *out = s->k;
    return 0;
}

static int slot_binary_n(const char *fmt, const char *const ops[4], int n,
                         s600_kernel_t *out)
{
    char key[64];
    snprintf(key, sizeof(key), fmt, n);
    return slot_binary(key, ops, n, out);
}

static int slot_unary560_n(const char *fmt, const char *const ops[4], int n,
                           s600_kernel_t *out)
{
    char key[64];
    snprintf(key, sizeof(key), fmt, n);
    return slot_unary560(key, ops, n, out);
}

static int slot_736_n(const char *fmt, const char *const bins[4],
                      const char *const unys[4], int n, s600_kernel_t *out)
{
    char key[64];
    snprintf(key, sizeof(key), fmt, n);
    return slot_736(key, bins, unys, n, out);
}

static int kinfo_get(const s600_kernel_t *k, int *in_idx, int *out_idx,
                     size_t *in_sz, size_t *out_sz)
{
    size_t i;
    int ii = -1, oi = -1;
    for (i = 0; i < k->nbufs; ++i) {
        if (k->bufs[i].usage == S600_USAGE_IN && ii < 0)
            ii = (int)i;
        if (k->bufs[i].usage == S600_USAGE_OUT && oi < 0)
            oi = (int)i;
    }
    if (ii < 0 || oi < 0)
        return -1;
    if (in_idx) *in_idx = ii;
    if (out_idx) *out_idx = oi;
    if (in_sz) *in_sz = (size_t)k->bufs[ii].size;
    if (out_sz) *out_sz = (size_t)k->bufs[oi].size;
    return 0;
}

/* Run a self-contained 2-buffer program op (reduce) with staged input.
 * `in` must be at least in_sz bytes.  The caller's output buffer must be at
 * least out_sz bytes. */
static int run_prog1(s600_ctx *ctx, const char *name, int n,
                     const void *in, void *out, size_t *out_sz_io)
{
    s600_kernel_t k;
    int rc;
    const void *ins[1];
    if (s600_vpu_bucket_n(name, n) < 0)
        return -1;
    rc = slot_op(name, name, n, &k);
    if (rc != 0)
        return -1;
    if (out_sz_io)
        *out_sz_io = 0;
    {
        int ii, oi;
        size_t in_sz, out_sz;
        if (kinfo_get(&k, &ii, &oi, &in_sz, &out_sz) != 0)
            return -1;
        (void)in_sz;
        if (out_sz_io)
            *out_sz_io = out_sz;
        ins[0] = in;
        rc = s600_run(ctx, &k, ins, 1, out, out_sz, NULL);
    }
    return rc == 0 ? 0 : -2;
}

static const char *reduce_prog_name(char *buf, size_t n, const char *kind,
                                    int rows, int cols)
{
    snprintf(buf, n, "red.%s.%dx%d", kind, rows, cols);
    return buf;
}

/* ---- reusable host scratch (grown on demand; library is per-process
 * single-threaded like the rest of the VPU helpers) ------------------- */
static float *g_red_in, *g_red_out;
static size_t g_red_in_cap, g_red_out_cap;

static int grow_buf(float **p, size_t *cap, size_t bytes)
{
    void *q;
    if (bytes <= *cap)
        return 0;
    q = realloc(*p, bytes);
    if (!q)
        return -1;
    *p = (float *)q;
    *cap = bytes;
    return 0;
}

/* ---- public reduce API ------------------------------------------------ */

int s600_vpu_reduce_f32(s600_ctx *ctx, const char *kind, int rows, int cols,
                        const float *x, float *y)
{
    char name[64];
    s600_kernel_t k;
    int rc, ii, oi;
    size_t in_sz, out_sz;
    void *in_buf, *out_buf;
    const void *ins[1];
    size_t need;

    if (!ctx || !kind || !x || !y || rows <= 0 || cols <= 0)
        return -1;
    if (strcmp(kind, "sum") && strcmp(kind, "mean") && strcmp(kind, "max") &&
        strcmp(kind, "min"))
        return -1;
    reduce_prog_name(name, sizeof(name), kind, rows, cols);
    need = (size_t)rows * (size_t)cols;
    if (need > 0x7fffffff / 4)
        return -1;
    if (s600_vpu_bucket_n(name, (int)need) < 0)
        return -1;
    rc = slot_op(name, name, (int)need, &k);
    if (rc != 0)
        return -1;
    if (kinfo_get(&k, &ii, &oi, &in_sz, &out_sz) != 0)
        return -1;
    if (in_sz < need * sizeof(float))
        return -1;
    if (grow_buf(&g_red_in, &g_red_in_cap, in_sz) != 0 ||
        grow_buf(&g_red_out, &g_red_out_cap, out_sz) != 0)
        return -2;
    in_buf = g_red_in;
    out_buf = g_red_out;
    {
        /* hbdk pads some non-power-of-two column counts in the input
         * memspace (e.g. cols=17 -> stride 32); derive the row stride from
         * the captured input buffer size. */
        size_t stride = (in_sz / sizeof(float)) / (size_t)rows;
        int r;
        if (stride < (size_t)cols || stride * (size_t)rows > in_sz / sizeof(float))
            return -1;
        if (stride == (size_t)cols && in_sz == need * sizeof(float)) {
            memcpy(in_buf, x, need * sizeof(float));
        } else {
            memset(in_buf, 0, in_sz);
            for (r = 0; r < rows; ++r)
                memcpy((float *)in_buf + (size_t)r * stride,
                       x + (size_t)r * (size_t)cols,
                       (size_t)cols * sizeof(float));
        }
    }
    ins[0] = in_buf;
    /* If the kernel's rounded output buffer fits in the caller's rows-wide
     * result, write it directly, otherwise stage in scratch and copy rows. */
    {
        void *outp = (out_sz <= (size_t)rows * sizeof(float)) ? (void *)y
                                                              : out_buf;
        rc = s600_run(ctx, &k, ins, 1, outp, out_sz, NULL);
        if (rc == 0 && outp != (void *)y)
            memcpy(y, out_buf, (size_t)rows * sizeof(float));
    }
    return rc == 0 ? 0 : -2;
}

/* ---- public row softmax API ------------------------------------------- */

static int row_cap_for(int n)
{
    if (n <= 1) return 1;
    if (n <= 8) return 8;
    if (n <= 16) return 16;
    if (n <= 128) return 128;
    return 256;
}

/* Stage one block of `blk` rows x `cols` (padded to 64 columns) into `dst`
 * (R*64 floats).  Finite padding of -1e30 is used instead of -inf so the VPU
 * exp produces exact 0 without relying on special-value handling; -inf entries
 * are mapped to -1e30 too.  Rows whose inputs are all -inf are staged as zeros
 * and flagged in allinf[] (their output row is overwritten with NaN after the
 * VPU chain, matching torch.softmax / aten._safe_softmax).  Padded rows
 * (r >= blk) are filled with 0. */
static void stage_softmax_in(float *dst, int R, int blk, int cols,
                             const float *src, int *allinf)
{
    int r, c;
    for (r = 0; r < R; ++r) {
        float *d = dst + (size_t)r * 64;
        if (r < blk) {
            const float *s = src + (size_t)r * (size_t)cols;
            int all = 1;
            for (c = 0; c < cols; ++c)
                if (s[c] != -INFINITY) { all = 0; break; }
            allinf[r] = all;
            if (all) {
                for (c = 0; c < 64; ++c)
                    d[c] = (c < cols) ? 0.0f : -1e30f;
            } else {
                for (c = 0; c < cols; ++c)
                    d[c] = (s[c] == -INFINITY) ? -1e30f : s[c];
                for (; c < 64; ++c)
                    d[c] = -1e30f;
            }
        } else {
            allinf[r] = 0;
            for (c = 0; c < 64; ++c)
                d[c] = 0.0f;
        }
    }
}

static void bcast_rows(float *dst, int R, int nrow, const float *row)
{
    int r;
    for (r = 0; r < R; ++r) {
        const float v = r < nrow ? row[r] : 0.0f;
        int c;
        for (c = 0; c < 64; ++c)
            dst[(size_t)r * 64 + c] = v;
    }
}

static float *g_sm_in, *g_sm_out;
static size_t g_sm_in_cap, g_sm_out_cap;
/* Compact host copies of the current block's x/y so device-memory tensors are
 * moved with bulk memcpy instead of element-wise scalar accesses. */
static float *g_sm_x, *g_sm_y;
static size_t g_sm_x_cap, g_sm_y_cap;

/* Fused softmax program `sm.<R>x64` (hbdk graph: reduce_max -> sub -> exp ->
 * reduce_sum -> div, one VPU program).  Returns 0 if handled, -1 if this R
 * has no fused program (fallback to the 5-dispatch chain), -2 on run error. */
static int try_fused_softmax(s600_ctx *ctx, int blk, int R, int cols,
                             const float *src, int *allinf)
{
    char name[32];
    int n = R * 64;
    int ii, oi, rc, r, c;
    size_t in_sz, out_sz;
    s600_kernel_t k;
    const void *ins[1];

    snprintf(name, sizeof(name), "sm.%dx64", R);
    if (s600_vpu_bucket_n(name, n) != n)
        return -1;
    if (slot_op(name, name, n, &k) != 0)
        return -1;
    if (kinfo_get(&k, &ii, &oi, &in_sz, &out_sz) != 0)
        return -1;
    if (in_sz < (size_t)n * sizeof(float) ||
        out_sz < (size_t)n * sizeof(float))
        return -1;
    if (grow_buf(&g_sm_in, &g_sm_in_cap, in_sz) != 0 ||
        grow_buf(&g_sm_out, &g_sm_out_cap, out_sz) != 0)
        return -2;
    if (in_sz > (size_t)n * sizeof(float))
        memset((uint8_t *)g_sm_in + (size_t)n * sizeof(float), 0,
               in_sz - (size_t)n * sizeof(float));
    stage_softmax_in(g_sm_in, R, blk, cols, src, allinf);
    ins[0] = g_sm_in;
    rc = s600_run(ctx, &k, ins, 1, g_sm_out, out_sz, NULL);
    if (rc != 0)
        return -2;
    for (r = 0; r < blk; ++r) {
        float *d = g_sm_y + (size_t)r * (size_t)cols;
        const float *s = g_sm_out + (size_t)r * 64;
        if (allinf[r]) {
            for (c = 0; c < cols; ++c)
                d[c] = NAN;
        } else {
            for (c = 0; c < cols; ++c)
                d[c] = s[c];
        }
    }
    return 0;
}

/* ---- long-column row softmax (cols 65..2048) -------------------------
 *
 * Built exclusively from the existing captured programs (no new kernels):
 *   cols 65..512  : split columns into K=ceil(cols/128) chunks of 128 cols;
 *                   row capacity R in {16,128,256}; each chunk is an
 *                   R x 128 tile handled by red.{max,sum}.<R>x128 +
 *                   binary.sub/unary560.exp/binary.mul at n=R*128.  Same-image
 *                   chunks are batched on an async stream so the per-task
 *                   dispatch overhead is amortised.
 *   cols 513..1024: one G=1 group of 1024 columns, R x 1024 red program;
 *                   elementwise sub/exp use the largest f32 bucket (49152 =
 *                   48 rows x 1024) in 5 or 6 row chunks, batched async;
 *                   normalization uses binary.mul buckets 131072 (128 rows)
 *                   or 16384 (16 rows).
 *   cols 1025..2048: G=2 groups of 1024 columns, combined max/sum across the
 *                   two groups, same chunked/async elementwise pipeline.
 *
 * All arithmetic stays on the VPU; the host only pads/stages inputs, fills
 * per-row broadcast scalars and combines group/chunk maxima and sums.  The
 * scratch buffers are process-global, grown on demand and reused.  Padding
 * and input -inf map to -1e30f (exp -> 0); rows whose real inputs are all
 * -inf are flagged and their output rows become NaN (safe=0/1, matching
 * torch.softmax).  cols>2048 is rejected by the public entry as before.
 */
#define SM_LONG_MAX_CHUNKS 12
#define SM_LONG_ELEM_MAX 49152 /* largest captured f32 binary/unary560 bucket */

static float *g_sm_l_x, *g_sm_l_bc, *g_sm_l_e, *g_sm_l_ex;
static size_t g_sm_l_x_cap, g_sm_l_bc_cap, g_sm_l_e_cap, g_sm_l_ex_cap;

static int sm_red_kernel(const char *kind, int R, int C,
                         s600_kernel_t *k, size_t *out_sz)
{
    char name[40];
    int n = R * C;
    int ii, oi;
    size_t in_sz;
    snprintf(name, sizeof(name), "red.%s.%dx%d", kind, R, C);
    if (s600_vpu_bucket_n(name, n) != n)
        return -1;
    if (slot_op(name, name, n, k) != 0)
        return -1;
    if (kinfo_get(k, &ii, &oi, &in_sz, out_sz) != 0)
        return -1;
    if (in_sz < (size_t)n * sizeof(float) ||
        *out_sz < (size_t)R * sizeof(float))
        return -1;
    return 0;
}

/* Run `count` independent tasks of one kernel image.  For count > 1 (and a
 * valid stream) they are queued back-to-back with s600_run_async, which keeps
 * the same kernel image resident and amortises the per-dispatch overhead;
 * count == 1 runs synchronously.  Inputs are copied by the runtime at enqueue
 * time; outputs are complete after this returns. */
static int sm_run_phase(s600_ctx *ctx, s600_stream *st, int nin,
                        const s600_kernel_t *k,
                        const void *const *in0, const void *const *in1,
                        void *const *outs, size_t out_sz, int count)
{
    int i;
    if (count <= 0)
        return -1;
    if (count > 1 && st) {
        for (i = 0; i < count; ++i) {
            void *ins[2];
            ins[0] = (void *)(uintptr_t)in0[i];
            if (nin > 1)
                ins[1] = (void *)(uintptr_t)in1[i];
            if (s600_run_async(st, k, ins, (size_t)nin, outs[i], out_sz) != 0)
                return -2;
        }
        return s600_stream_sync(st) == 0 ? 0 : -2;
    }
    for (i = 0; i < count; ++i) {
        const void *ins[2];
        ins[0] = in0[i];
        if (nin > 1)
            ins[1] = in1[i];
        if (s600_run(ctx, k, ins, (size_t)nin, outs[i], out_sz, NULL) != 0)
            return -2;
    }
    return 0;
}

static void sm_fill_nan_row(float *d, int cols)
{
    int c;
    for (c = 0; c < cols; ++c)
        d[c] = NAN;
}

/* Replace -inf with -1e30f in one row and return 1 if any finite value was
 * present (0 means the whole row was -inf).  NEON on aarch64 keeps the
 * staging pass cheap; scalar fallback elsewhere. */
#if defined(__aarch64__)
#include <arm_neon.h>
static int sm_map_inf_row(float *d, int n)
{
    const float32x4_t inf = vdupq_n_f32(-INFINITY);
    const float32x4_t repl = vdupq_n_f32(-1e30f);
    uint32x4_t any = vdupq_n_u32(0);
    int i = 0, finite = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(d + i);
        float32x4_t v1 = vld1q_f32(d + i + 4);
        uint32x4_t m0 = vceqq_f32(v0, inf);
        uint32x4_t m1 = vceqq_f32(v1, inf);
        vst1q_f32(d + i, vbslq_f32(m0, repl, v0));
        vst1q_f32(d + i + 4, vbslq_f32(m1, repl, v1));
        any = vorrq_u32(any, vorrq_u32(vmvnq_u32(m0), vmvnq_u32(m1)));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(d + i);
        uint32x4_t m = vceqq_f32(v, inf);
        vst1q_f32(d + i, vbslq_f32(m, repl, v));
        any = vorrq_u32(any, vmvnq_u32(m));
    }
    {
        uint32_t tmp[4];
        vst1q_u32(tmp, any);
        finite = (tmp[0] | tmp[1] | tmp[2] | tmp[3]) != 0;
    }
    for (; i < n; ++i) {
        float v = d[i];
        int inf = (v == -INFINITY);
        d[i] = inf ? -1e30f : v;
        finite |= !inf;
    }
    return finite;
}
#else
static int sm_map_inf_row(float *d, int n)
{
    int c, finite = 0;
    for (c = 0; c < n; ++c) {
        float v = d[c];
        int inf = (v == -INFINITY);
        d[c] = inf ? -1e30f : v;
        finite |= !inf;
    }
    return finite;
}
#endif

/* cols 65..512: K chunks of 128 columns, row tile R.  blk <= R real rows. */
static int sm_long_128(s600_ctx *ctx, s600_stream *st, int blk, int R,
                       int cols, const float *src, float *dst)
{
    const char *sub_ops[4] = { "sub", "sub", "sub", "sub" };
    const char *exp_ops[4] = { "exp", "exp", "exp", "exp" };
    const char *mul_ops[4] = { "mul", "mul", "mul", "mul" };
    const int K = (cols + 127) / 128;
    const int n = R * 128;
    const size_t total = (size_t)K * (size_t)n;
    const size_t bytes = total * sizeof(float);
    const int direct_out = (K == 1 && cols == 128 && blk == R);
    s600_kernel_t krmax, ksum, ksub, kexp, kmul;
    size_t rmax_out, rsum_out;
    size_t bs_bin, bs_exp, stride;
    float maxv[4 * 256], sumv[4 * 256];
    const void *in0[4], *in1[4];
    void *outp[4];
    float *xb, *bc, *eb, *exb;
    int allinf[256];
    int r, c, k, rc;

    if (K < 1 || K > 4)
        return -1;
    if (sm_red_kernel("max", R, 128, &krmax, &rmax_out) != 0 ||
        sm_red_kernel("sum", R, 128, &ksum, &rsum_out) != 0)
        return -1;
    if (slot_binary_n("binary.sub.%d", sub_ops, n, &ksub) != 0 ||
        slot_unary560_n("unary560.exp.%d", exp_ops, n, &kexp) != 0 ||
        slot_binary_n("binary.mul.%d", mul_ops, n, &kmul) != 0)
        return -1;
    bs_bin = s600_vpu_buffer_size("binary", n);
    bs_exp = s600_vpu_buffer_size("unary560", n);
    if (bs_bin < (size_t)n * sizeof(float) ||
        bs_exp < (size_t)n * sizeof(float))
        return -1;
    stride = rmax_out / sizeof(float);
    if (stride > 256 || rsum_out / sizeof(float) > 256)
        return -1;
    if (grow_buf(&g_sm_l_x, &g_sm_l_x_cap, bytes) != 0 ||
        grow_buf(&g_sm_l_bc, &g_sm_l_bc_cap, bytes) != 0 ||
        grow_buf(&g_sm_l_e, &g_sm_l_e_cap, bytes) != 0 ||
        grow_buf(&g_sm_l_ex, &g_sm_l_ex_cap, bytes) != 0)
        return -2;
    xb = g_sm_l_x;
    bc = g_sm_l_bc;
    eb = g_sm_l_e;
    exb = g_sm_l_ex;

    /* Stage [K][R][128] from src with bulk copies (also safe for flag-0
     * device pointers); map -inf/padding to -1e30f; flag all -inf rows. */
    if (K == 1 && cols == 128) {
        memcpy(xb, src, (size_t)blk * 128u * sizeof(float));
        for (r = 0; r < blk; ++r) {
            float *d = xb + (size_t)r * 128u;
            allinf[r] = !sm_map_inf_row(d, 128);
        }
        for (r = blk; r < R; ++r)
            memset(xb + (size_t)r * 128u, 0, 128u * sizeof(float));
    } else {
        for (r = 0; r < blk; ++r) {
            const float *s = src + (size_t)r * (size_t)cols;
            int finite = 0;
            for (k = 0; k < K; ++k) {
                float *d = xb + (size_t)k * (size_t)n + (size_t)r * 128u;
                int col0 = k * 128;
                int cnt = cols - col0;
                if (cnt < 0)
                    cnt = 0;
                if (cnt > 128)
                    cnt = 128;
                if (cnt > 0) {
                    memcpy(d, s + col0, (size_t)cnt * sizeof(float));
                    finite |= sm_map_inf_row(d, cnt);
                }
                for (c = cnt; c < 128; ++c)
                    d[c] = -1e30f;
            }
            allinf[r] = !finite;
        }
        for (r = blk; r < R; ++r)
            for (k = 0; k < K; ++k)
                memset(xb + (size_t)k * (size_t)n + (size_t)r * 128u, 0,
                       128u * sizeof(float));
    }

    /* 1) per-chunk row max */
    for (k = 0; k < K; ++k) {
        in0[k] = xb + (size_t)k * (size_t)n;
        outp[k] = maxv + (size_t)k * stride;
    }
    rc = sm_run_phase(ctx, st, 1, &krmax, in0, NULL, outp, rmax_out, K);
    if (rc != 0)
        return rc;

    /* combine chunk maxima, broadcast 128x per row */
    for (r = 0; r < R; ++r) {
        float mx = 0.0f;
        if (r < blk) {
            mx = maxv[r];
            for (k = 1; k < K; ++k) {
                float v = maxv[(size_t)k * stride + r];
                if (v > mx)
                    mx = v;
            }
        }
        for (k = 0; k < K; ++k) {
            float *d = bc + (size_t)k * (size_t)n + (size_t)r * 128u;
            for (c = 0; c < 128; ++c)
                d[c] = mx;
        }
    }

    /* 2) sub */
    for (k = 0; k < K; ++k) {
        size_t off = (size_t)k * (size_t)n;
        in0[k] = xb + off;
        in1[k] = bc + off;
        outp[k] = eb + off;
    }
    rc = sm_run_phase(ctx, st, 2, &ksub, in0, in1, outp, bs_bin, K);
    if (rc != 0)
        return rc;

    /* 3) exp */
    for (k = 0; k < K; ++k) {
        in0[k] = eb + (size_t)k * (size_t)n;
        outp[k] = exb + (size_t)k * (size_t)n;
    }
    rc = sm_run_phase(ctx, st, 1, &kexp, in0, NULL, outp, bs_exp, K);
    if (rc != 0)
        return rc;

    /* 4) per-chunk row sum */
    for (k = 0; k < K; ++k) {
        in0[k] = exb + (size_t)k * (size_t)n;
        outp[k] = sumv + (size_t)k * stride;
    }
    rc = sm_run_phase(ctx, st, 1, &ksum, in0, NULL, outp, rsum_out, K);
    if (rc != 0)
        return rc;

    /* combine sums, broadcast 1/sum */
    for (r = 0; r < R; ++r) {
        float inv = 0.0f;
        if (r < blk) {
            float sum = 0.0f;
            for (k = 0; k < K; ++k)
                sum += sumv[(size_t)k * stride + r];
            inv = 1.0f / sum;
        }
        for (k = 0; k < K; ++k) {
            float *d = bc + (size_t)k * (size_t)n + (size_t)r * 128u;
            for (c = 0; c < 128; ++c)
                d[c] = inv;
        }
    }

    /* 5) normalize.  For the exact 128-col tile the output can go straight
     * into dst; otherwise reuse xb as output and compact below. */
    for (k = 0; k < K; ++k) {
        size_t off = (size_t)k * (size_t)n;
        in0[k] = exb + off;
        in1[k] = bc + off;
        outp[k] = direct_out ? (void *)(dst + (size_t)k * (size_t)n) : (void *)(xb + off);
    }
    rc = sm_run_phase(ctx, st, 2, &kmul, in0, in1, outp, bs_bin, K);
    if (rc != 0)
        return rc;

    if (direct_out) {
        for (r = 0; r < blk; ++r) {
            if (allinf[r])
                sm_fill_nan_row(dst + (size_t)r * 128u, 128);
        }
        return 0;
    }
    /* compact [K][R][128] output -> row-major dst; all -inf rows become NaN */
    for (r = 0; r < blk; ++r) {
        float *d = dst + (size_t)r * (size_t)cols;
        if (allinf[r]) {
            sm_fill_nan_row(d, cols);
        } else {
            for (k = 0; k < K; ++k) {
                int col0 = k * 128;
                int cnt = cols - col0;
                if (cnt <= 0)
                    break;
                if (cnt > 128)
                    cnt = 128;
                memcpy(d + col0,
                       xb + (size_t)k * (size_t)n + (size_t)r * 128u,
                       (size_t)cnt * sizeof(float));
            }
        }
    }
    return 0;
}

/* cols 513..2048: G=ceil(cols/1024) groups of 1024 columns, row tile R. */
static int sm_long_1024(s600_ctx *ctx, s600_stream *st, int blk, int R,
                        int cols, const float *src, float *dst)
{
    const char *sub_ops[4] = { "sub", "sub", "sub", "sub" };
    const char *exp_ops[4] = { "exp", "exp", "exp", "exp" };
    const char *mul_ops[4] = { "mul", "mul", "mul", "mul" };
    const int G = cols > 1024 ? 2 : 1;
    const int mul_rows = R >= 128 ? 128 : R;
    const int chunk_rows = R <= 48 ? R : 48;
    const int nchunks = (R + 47) / 48;
    const int rows_padded = nchunks * chunk_rows;
    const int n_chunk = chunk_rows * 1024;
    const int n_mul = mul_rows * 1024;
    const int nmul_chunks = R / mul_rows;
    const int direct_out = (G == 1 && cols == 1024 && blk == R);
    const size_t group_elems = (size_t)rows_padded * 1024u;
    const size_t total = (size_t)G * group_elems;
    const size_t bytes = total * sizeof(float);
    s600_kernel_t krmax, ksum, ksub, kexp, kmul;
    size_t rmax_out, rsum_out, bs_sub, bs_exp, bs_mul;
    size_t stride;
    float maxv[2 * 256], sumv[2 * 256];
    const void *in0[SM_LONG_MAX_CHUNKS], *in1[SM_LONG_MAX_CHUNKS];
    void *outp[SM_LONG_MAX_CHUNKS];
    float *xb, *bc, *eb, *exb;
    int allinf[256];
    int r, c, g, ch, count, rc;

    if (G < 1 || G > 2 || n_chunk > SM_LONG_ELEM_MAX || nchunks < 1)
        return -1;
    if (sm_red_kernel("max", R, 1024, &krmax, &rmax_out) != 0 ||
        sm_red_kernel("sum", R, 1024, &ksum, &rsum_out) != 0)
        return -1;
    if (slot_binary_n("binary.sub.%d", sub_ops, n_chunk, &ksub) != 0 ||
        slot_unary560_n("unary560.exp.%d", exp_ops, n_chunk, &kexp) != 0 ||
        slot_binary_n("binary.mul.%d", mul_ops, n_mul, &kmul) != 0)
        return -1;
    bs_sub = s600_vpu_buffer_size("binary", n_chunk);
    bs_exp = s600_vpu_buffer_size("unary560", n_chunk);
    bs_mul = s600_vpu_buffer_size("binary", n_mul);
    if (bs_sub < (size_t)n_chunk * sizeof(float) ||
        bs_exp < (size_t)n_chunk * sizeof(float) ||
        bs_mul < (size_t)n_mul * sizeof(float))
        return -1;
    stride = rmax_out / sizeof(float);
    if (stride > 256 || rsum_out / sizeof(float) > 256)
        return -1;
    if (grow_buf(&g_sm_l_x, &g_sm_l_x_cap, bytes) != 0 ||
        grow_buf(&g_sm_l_bc, &g_sm_l_bc_cap, bytes) != 0 ||
        grow_buf(&g_sm_l_e, &g_sm_l_e_cap, bytes) != 0 ||
        grow_buf(&g_sm_l_ex, &g_sm_l_ex_cap, bytes) != 0)
        return -2;
    xb = g_sm_l_x;
    bc = g_sm_l_bc;
    eb = g_sm_l_e;
    exb = g_sm_l_ex;

    /* Stage [G][rows_padded][1024] from src with bulk copies; map
     * -inf/padding -> -1e30f; flag all -inf rows. */
    if (G == 1 && cols == 1024) {
        memcpy(xb, src, (size_t)blk * 1024u * sizeof(float));
        for (r = 0; r < blk; ++r) {
            float *d = xb + (size_t)r * 1024u;
            allinf[r] = !sm_map_inf_row(d, 1024);
        }
        for (r = blk; r < rows_padded; ++r)
            memset(xb + (size_t)r * 1024u, 0, 1024u * sizeof(float));
    } else {
        for (r = 0; r < blk; ++r) {
            const float *s = src + (size_t)r * (size_t)cols;
            int finite = 0;
            for (g = 0; g < G; ++g) {
                float *d = xb + (size_t)g * group_elems + (size_t)r * 1024u;
                int gc = (g == 0) ? (G == 1 ? cols : 1024) : (cols - 1024);
                const float *sg = s + (size_t)g * 1024u;
                if (gc > 0) {
                    memcpy(d, sg, (size_t)gc * sizeof(float));
                    finite |= sm_map_inf_row(d, gc);
                }
                for (c = gc; c < 1024; ++c)
                    d[c] = -1e30f;
            }
            allinf[r] = !finite;
        }
        for (r = blk; r < rows_padded; ++r)
            for (g = 0; g < G; ++g)
                memset(xb + (size_t)g * group_elems + (size_t)r * 1024u, 0,
                       1024u * sizeof(float));
    }

    /* 1) per-group row max (only the first R rows are read by red.*) */
    for (g = 0; g < G; ++g) {
        in0[g] = xb + (size_t)g * group_elems;
        outp[g] = maxv + (size_t)g * stride;
    }
    rc = sm_run_phase(ctx, st, 1, &krmax, in0, NULL, outp, rmax_out, G);
    if (rc != 0)
        return rc;
    /* combine group maxima, broadcast rows 0..R-1 */
    for (r = 0; r < R; ++r) {
        float mx = 0.0f;
        if (r < blk) {
            mx = maxv[r];
            for (g = 1; g < G; ++g) {
                float v = maxv[(size_t)g * stride + r];
                if (v > mx)
                    mx = v;
            }
        }
        for (g = 0; g < G; ++g) {
            float *d = bc + (size_t)g * group_elems + (size_t)r * 1024u;
            for (c = 0; c < 1024; ++c)
                d[c] = mx;
        }
    }

    /* 2) sub in row chunks (same kernel bucket for all chunks) */
    count = 0;
    for (g = 0; g < G; ++g) {
        for (ch = 0; ch < nchunks; ++ch) {
            size_t off = (size_t)g * group_elems +
                         (size_t)ch * (size_t)chunk_rows * 1024u;
            in0[count] = xb + off;
            in1[count] = bc + off;
            outp[count] = eb + off;
            ++count;
        }
    }
    rc = sm_run_phase(ctx, st, 2, &ksub, in0, in1, outp, bs_sub, count);
    if (rc != 0)
        return rc;
    /* 3) exp in the same row chunks */
    count = 0;
    for (g = 0; g < G; ++g) {
        for (ch = 0; ch < nchunks; ++ch) {
            size_t off = (size_t)g * group_elems +
                         (size_t)ch * (size_t)chunk_rows * 1024u;
            in0[count] = eb + off;
            outp[count] = exb + off;
            ++count;
        }
    }
    rc = sm_run_phase(ctx, st, 1, &kexp, in0, NULL, outp, bs_exp, count);
    if (rc != 0)
        return rc;
    /* 4) per-group row sum over the first R rows */
    for (g = 0; g < G; ++g) {
        in0[g] = exb + (size_t)g * group_elems;
        outp[g] = sumv + (size_t)g * stride;
    }
    rc = sm_run_phase(ctx, st, 1, &ksum, in0, NULL, outp, rsum_out, G);
    if (rc != 0)
        return rc;
    /* combine group sums, broadcast 1/sum for rows 0..R-1 */
    for (r = blk; r < R; ++r)
        for (g = 0; g < G; ++g)
            memset(bc + (size_t)g * group_elems + (size_t)r * 1024u, 0,
                   1024u * sizeof(float));
    for (r = 0; r < blk; ++r) {
        float sum = 0.0f;
        float inv;
        for (g = 0; g < G; ++g)
            sum += sumv[(size_t)g * stride + r];
        inv = 1.0f / sum;
        for (g = 0; g < G; ++g) {
            float *d = bc + (size_t)g * group_elems + (size_t)r * 1024u;
            for (c = 0; c < 1024; ++c)
                d[c] = inv;
        }
    }

    /* 5) normalize with binary.mul 131072 / 16384.  For the exact 1024-col
     * tile the output goes straight to dst; otherwise reuse xb as output. */
    count = 0;
    for (g = 0; g < G; ++g) {
        for (ch = 0; ch < nmul_chunks; ++ch) {
            size_t off = (size_t)g * group_elems +
                         (size_t)ch * (size_t)mul_rows * 1024u;
            in0[count] = exb + off;
            in1[count] = bc + off;
            outp[count] = direct_out ? (void *)(dst + off) : (void *)(xb + off);
            ++count;
        }
    }
    rc = sm_run_phase(ctx, st, 2, &kmul, in0, in1, outp, bs_mul, count);
    if (rc != 0)
        return rc;
    if (direct_out) {
        for (r = 0; r < blk; ++r)
            if (allinf[r])
                sm_fill_nan_row(dst + (size_t)r * 1024u, 1024);
        return 0;
    }
    /* compact group-major output -> row-major dst; all -inf rows -> NaN */
    for (r = 0; r < blk; ++r) {
        float *d = dst + (size_t)r * (size_t)cols;
        if (allinf[r]) {
            sm_fill_nan_row(d, cols);
        } else if (G == 1) {
            memcpy(d, xb + (size_t)r * 1024u,
                   (size_t)cols * sizeof(float));
        } else {
            int gc1 = cols - 1024;
            memcpy(d, xb + (size_t)r * 1024u, 1024u * sizeof(float));
            memcpy(d + 1024,
                   xb + group_elems + (size_t)r * 1024u,
                   (size_t)gc1 * sizeof(float));
        }
    }
    return 0;
}

static int row_softmax_long_f32(s600_ctx *ctx, s600_stream *st, int rows,
                                int cols, const float *x, float *y)
{
    int off = 0;
    while (off < rows) {
        int rem = rows - off;
        int R = rem <= 16 ? 16 : (rem <= 128 ? 128 : 256);
        int blk = rem > R ? R : rem;
        const float *src = x + (size_t)off * (size_t)cols;
        float *dst = y + (size_t)off * (size_t)cols;
        int rc;
        /* For R=16 the 128-col chunks are only 2048 elements, where the
         * per-task overhead dominates; the 1024-col tile (padded) is faster
         * for cols > 128 even below 512. */
        if (cols <= 512 && !(R == 16 && cols > 128))
            rc = sm_long_128(ctx, st, blk, R, cols, src, dst);
        else
            rc = sm_long_1024(ctx, st, blk, R, cols, src, dst);
        if (rc != 0)
            return rc;
        off += blk;
    }
    return 0;
}

int s600_vpu_row_softmax_f32(s600_ctx *ctx, int rows, int cols,
                             const float *x, float *y, int safe)
{
    const char *sub_ops[4] = { "sub", "sub", "sub", "sub" };
    const char *exp_ops[4] = { "exp", "exp", "exp", "exp" };
    const char *div_bins[4] = { "mul", "mul", "mul", "mul" };
    const char *div_unys[4] = { "rec", "rec", "rec", "rec" };
    int off;

    if (!ctx || !x || !y || rows <= 0 || cols <= 0 || cols > 2048)
        return -1;

    if (cols > 64) {
        s600_stream *st = s600_stream_create(ctx);
        int rc = row_softmax_long_f32(ctx, st, rows, cols, x, y);
        if (st && s600_stream_destroy(st) != 0 && rc == 0)
            rc = -2;
        return rc;
    }

    for (off = 0; off < rows; off += 256) {
        int blk = rows - off > 256 ? 256 : rows - off;
        int R = row_cap_for(blk);
        int n = R * 64;
        size_t elems = (size_t)n;
        char name[64];
        float *xin, *bcast, *e, *prod, *rowv, *outv, *maxv;
        int allinf[256];
        s600_kernel_t k;
        const void *ins[2];
        size_t bs_bin, bs_un, bs_div, r_out_sz;
        void *r_out;
        int rc, r, c;

        {
            size_t blk_bytes = (size_t)blk * (size_t)cols * sizeof(float);
            if (grow_buf(&g_sm_x, &g_sm_x_cap, blk_bytes) != 0 ||
                grow_buf(&g_sm_y, &g_sm_y_cap, blk_bytes) != 0)
                return -2;
            memcpy(g_sm_x, x + (size_t)off * (size_t)cols, blk_bytes);
        }
        {
            int frc = try_fused_softmax(ctx, blk, R, cols, g_sm_x, allinf);
            if (frc == 0) {
                memcpy(y + (size_t)off * (size_t)cols, g_sm_y,
                       (size_t)blk * (size_t)cols * sizeof(float));
                continue;
            }
            if (frc == -2)
                return -2;
        }
        bs_bin = s600_vpu_buffer_size("binary", n);
        bs_un = s600_vpu_buffer_size("unary560", n);
        bs_div = s600_vpu_buffer_size("736", n);
        if (!bs_bin || !bs_un || !bs_div)
            return -1;
        xin = (float *)calloc(1, bs_bin);
        bcast = (float *)calloc(1, bs_bin);
        e = (float *)calloc(1, bs_bin);
        prod = (float *)calloc(1, bs_div);
        rowv = (float *)calloc(256, sizeof(float));
        maxv = (float *)calloc(256, sizeof(float));
        outv = (float *)calloc(1, bs_div);
        r_out = calloc(1, 4096);
        if (!xin || !bcast || !e || !prod || !rowv || !maxv || !outv || !r_out) {
            rc = -2;
            goto done;
        }
        /* 1) row max */
        stage_softmax_in(xin, R, blk, cols, g_sm_x, allinf);
        reduce_prog_name(name, sizeof(name), "max", R, 64);
        rc = run_prog1(ctx, name, n, xin, r_out, &r_out_sz);
        if (rc != 0) goto done;
        memcpy(maxv, r_out, (size_t)R * sizeof(float));
        (void)safe;
        /* 2) broadcast max, sub */
        bcast_rows(bcast, R, blk, maxv);
        rc = slot_binary_n("binary.sub.%d", sub_ops, n, &k);
        if (rc != 0) { rc = -1; goto done; }
        ins[0] = xin; ins[1] = bcast;
        rc = s600_run(ctx, &k, ins, 2, e, bs_bin, NULL);
        if (rc != 0) { rc = -2; goto done; }
        /* 3) exp */
        rc = slot_unary560_n("unary560.exp.%d", exp_ops, n, &k);
        if (rc != 0) { rc = -1; goto done; }
        ins[0] = e;
        rc = s600_run(ctx, &k, ins, 1, prod, bs_un, NULL);
        if (rc != 0) { rc = -2; goto done; }
        /* 4) row sum */
        reduce_prog_name(name, sizeof(name), "sum", R, 64);
        rc = run_prog1(ctx, name, n, prod, r_out, &r_out_sz);
        if (rc != 0) goto done;
        memcpy(rowv, r_out, (size_t)R * sizeof(float));
        /* 5) broadcast sum, div */
        bcast_rows(bcast, R, blk, rowv);
        rc = slot_736_n("736.div.%d", div_bins, div_unys, n, &k);
        if (rc != 0) { rc = -1; goto done; }
        ins[0] = prod; ins[1] = bcast;
        rc = s600_run(ctx, &k, ins, 2, outv, bs_div, NULL);
        if (rc != 0) { rc = -2; goto done; }
        /* copy valid rows/cols; patched all -inf rows become NaN when safe */
        for (r = 0; r < blk; ++r) {
            float *d = g_sm_y + (size_t)r * (size_t)cols;
            const float *s = outv + (size_t)r * 64;
            if (allinf[r]) {
                for (c = 0; c < cols; ++c)
                    d[c] = NAN;
            } else {
                for (c = 0; c < cols; ++c)
                    d[c] = s[c];
            }
        }
        memcpy(y + (size_t)off * (size_t)cols, g_sm_y,
               (size_t)blk * (size_t)cols * sizeof(float));
        rc = 0;
done:
        free(xin); free(bcast); free(e); free(prod);
        free(rowv); free(maxv); free(outv); free(r_out);
        if (rc != 0)
            return rc;
        (void)elems;
    }
    return 0;
}

/* ---- public bmm API --------------------------------------------------- */

typedef struct {
    int rows;
    int kcols;      /* logical reduction width */
    int phys;       /* physical row stride in the captured input memspace */
} red_shape_t;

/* Candidate reduce_sum shapes available in vpu_progs.py (must be kept in
 * sync with the captured `red.sum.*` programs).  hbdk pads cols=17 to a
 * 32-float physical stride in the input memspace (buf0 = rows*32*4). */
static const red_shape_t RED_SUM_SHAPES[] = {
    { 256, 16, 16 }, { 2048, 16, 16 }, { 32768, 16, 16 },
    { 16, 17, 32 }, { 128, 17, 32 }, { 2048, 17, 32 },
    { 1, 64, 64 }, { 8, 64, 64 }, { 16, 64, 64 }, { 128, 64, 64 },
    { 256, 64, 64 }, { 2048, 64, 64 },
    { 17, 128, 128 }, { 1, 128, 128 }, { 8, 128, 128 }, { 16, 128, 128 },
    { 128, 128, 128 }, { 256, 128, 128 }, { 272, 128, 128 },
    { 512, 128, 128 }, { 2048, 128, 128 }, { 4096, 128, 128 },
    { 1, 1024, 1024 }, { 8, 1024, 1024 }, { 16, 1024, 1024 },
    { 128, 1024, 1024 }, { 256, 1024, 1024 },
};
#define NRED_SHAPES ((int)(sizeof(RED_SUM_SHAPES) / sizeof(RED_SUM_SHAPES[0])))

static int pick_sum_shape(int rows, int k, int *out_R, int *out_Kc,
                          int *out_phys)
{
    int best_score = 0, bestR = 0, bestK = 0, bestP = 0, i;
    int candidates[4];
    int nc = 0;
    if (k <= 0 || k > 1024)
        return -1;
    candidates[nc++] = k;
    if (k <= 64) { candidates[nc++] = 64; }
    else if (k <= 128) { candidates[nc++] = 128; }
    else { candidates[nc++] = 1024; }
    for (i = 0; i < nc; ++i) {
        int kc = candidates[i];
        int j;
        for (j = 0; j < NRED_SHAPES; ++j) {
            const red_shape_t *s = &RED_SUM_SHAPES[j];
            if (s->kcols != kc || s->rows < rows)
                continue;
            {
                int score = s->rows * s->phys;
                /* prefer smaller expansion, then exact k */
                if (best_score == 0 || score < best_score ||
                    (score == best_score && kc < bestK)) {
                    best_score = score;
                    bestR = s->rows;
                    bestK = kc;
                    bestP = s->phys;
                }
            }
        }
    }
    if (best_score == 0)
        return -1;
    if (out_R) *out_R = bestR;
    if (out_Kc) *out_Kc = bestK;
    if (out_phys) *out_phys = bestP;
    return 0;
}

#ifdef S600_RED_HAVE_BPU_MEM
/* Zero-copy merged bmm on BPU device memory.
 *
 * For shapes where the reduce row capacity exactly matches B*M*N (all four
 * Qwen3 bmm shapes with the captured red.sum programs), stage the expanded
 * A/B operands directly in cacheable BPU memory, let the chunked mul kernels
 * write their products straight into a device buffer, and feed that buffer
 * to the final reduce kernel.  Only the final M*N*B result is read back on
 * the host; s600_run's per-chunk upload/copyout is avoided entirely.
 *
 * Returns 0 on success, -1 if device staging cannot be used (caller falls
 * back to the copy path), -2 on run/allocation failure. */
typedef struct {
    void *ptr;
    size_t cap;
} red_devbuf;
static red_devbuf g_bmm_dev[4];

/* Retired device blocks: never freed while the process lives.  g_bmm_dev is
 * process-global, so an EXT binding cached in this ctx (or another ctx on a
 * multi-core open) may still reference an old allocation.  Keeping retired
 * blocks mapped means their CPU VA and BPU IOVA stay valid even if an old
 * binding is used again, which rules out stale-binding corruption without
 * depending on any runtime IOVA revalidation fallback.  Growth happens only
 * when a larger bmm shape is seen, so the retained total is bounded by the
 * number of distinct growth steps (typically 0-2 per buffer, a few MB). */
typedef struct red_retired {
    void *ptr;
    struct red_retired *next;
} red_retired;
static red_retired *g_bmm_retired;

static int dev_grow(s600_ctx *ctx, red_devbuf *d, size_t bytes)
{
    size_t cap;
    bpu_addr_t a;
    if (bytes <= d->cap)
        return 0;
    cap = (bytes + 4095u) & ~(size_t)4095u;
    if (cap < 65536u)
        cap = 65536u;
    a = hb_bpu_mem_alloc((uint64_t)cap, BPU_CACHEABLE);
    if (!a)
        return -1;
    if (d->ptr) {
        red_retired *r;
        /* Complete in-flight work and drop this ctx's EXT sessions before
         * switching to the new allocation (no task may still reference the
         * old block; a failed drain aborts before anything changes).  Then
         * retire the old block instead of freeing it so EXT bindings cached
         * in any ctx cannot become stale. */
        if (s600_purge_bindings(ctx) != 0) {
            hb_bpu_mem_free(a);
            return -1;
        }
        r = (red_retired *)malloc(sizeof(*r));
        if (!r) {
            hb_bpu_mem_free(a);
            return -1;
        }
        r->ptr = d->ptr;
        r->next = g_bmm_retired;
        g_bmm_retired = r;
    }
    d->ptr = (void *)(uintptr_t)a;
    d->cap = cap;
    return 0;
}

static int bmm_merged_ext(s600_ctx *ctx, int B, int M, int K, int N,
                          const float *a, const float *b, float *c,
                          int R, int Kc, int Kp, size_t total_rows,
                          size_t total_elems)
{
    const char *mul_ops[4] = { "mul", "mul", "mul", "mul" };
    char rname[64];
    s600_kernel_t kred, kfull, klast;
    int have_full = 0, have_last = 0;
    size_t bs_full = 0, bs_last = 0;
    size_t used_bytes, out_bytes, prod_bytes;
    size_t full, rem, off_elems, rem_elems;
    float *ah = NULL, *bh = NULL, *bt = NULL;
    void *a_dev, *b_dev, *p_dev, *o_dev;
    int rc, bi, i, j, k, ii, oi;
    size_t in_sz, out_sz;

    reduce_prog_name(rname, sizeof(rname), "sum", R, Kc);
    if (s600_vpu_bucket_n(rname, R * Kc) < 0)
        return -1;
    rc = slot_op(rname, rname, R * Kc, &kred);
    if (rc != 0)
        return -1;
    if (kinfo_get(&kred, &ii, &oi, &in_sz, &out_sz) != 0)
        return -1;
    if (in_sz < (size_t)R * (size_t)Kp * sizeof(float) ||
        out_sz < total_rows * sizeof(float))
        return -1;
    out_bytes = out_sz;

    full = total_elems / BMM_MUL_CHUNK;
    rem = total_elems % BMM_MUL_CHUNK;
    used_bytes = full * BMM_MUL_CHUNK * sizeof(float);
    if (rem) {
        size_t bs = s600_vpu_buffer_size("binary", (int)rem);
        if (!bs)
            return -1;
        used_bytes += bs;
    }
    if (!used_bytes)
        return -1;
    prod_bytes = used_bytes;
    if ((size_t)R * (size_t)Kp * sizeof(float) > prod_bytes)
        prod_bytes = (size_t)R * (size_t)Kp * sizeof(float);

    if (dev_grow(ctx, &g_bmm_dev[0], used_bytes) != 0 ||
        dev_grow(ctx, &g_bmm_dev[1], used_bytes) != 0 ||
        dev_grow(ctx, &g_bmm_dev[2], prod_bytes) != 0 ||
        dev_grow(ctx, &g_bmm_dev[3], out_bytes) != 0)
        return -1;
    a_dev = g_bmm_dev[0].ptr;
    b_dev = g_bmm_dev[1].ptr;
    p_dev = g_bmm_dev[2].ptr;
    o_dev = g_bmm_dev[3].ptr;

    {
        size_t a_n = (size_t)B * (size_t)M * (size_t)K;
        size_t b_n = (size_t)B * (size_t)K * (size_t)N;
        ah = (float *)malloc(a_n * sizeof(float));
        bh = (float *)malloc(b_n * sizeof(float));
        bt = (float *)malloc(b_n * sizeof(float));
        if (!ah || !bh || !bt) {
            rc = -2;
            goto done;
        }
        memcpy(ah, a, a_n * sizeof(float));
        memcpy(bh, b, b_n * sizeof(float));
    }
    for (bi = 0; bi < B; ++bi) {
        const float *bb = bh + (size_t)bi * (size_t)K * (size_t)N;
        float *dst = bt + (size_t)bi * (size_t)N * (size_t)K;
        for (k = 0; k < K; ++k)
            for (j = 0; j < N; ++j)
                dst[(size_t)j * (size_t)K + k] =
                    bb[(size_t)k * (size_t)N + j];
    }
    for (bi = 0; bi < B; ++bi) {
        const float *ab = ah + (size_t)bi * (size_t)M * (size_t)K;
        const float *btb = bt + (size_t)bi * (size_t)N * (size_t)K;
        for (i = 0; i < M; ++i) {
            for (j = 0; j < N; ++j) {
                size_t row = (size_t)bi * (size_t)M * (size_t)N +
                             (size_t)i * (size_t)N + (size_t)j;
                size_t off = row * (size_t)Kp;
                float *da = (float *)a_dev + off;
                float *db = (float *)b_dev + off;
                if (Kp != K) {
                    memset(da, 0, (size_t)Kp * sizeof(float));
                    memset(db, 0, (size_t)Kp * sizeof(float));
                }
                memcpy(da, ab + (size_t)i * (size_t)K,
                       (size_t)K * sizeof(float));
                memcpy(db, btb + (size_t)j * (size_t)K,
                       (size_t)K * sizeof(float));
            }
        }
    }
    if (used_bytes > total_elems * sizeof(float)) {
        memset((uint8_t *)a_dev + total_elems * sizeof(float), 0,
               used_bytes - total_elems * sizeof(float));
        memset((uint8_t *)b_dev + total_elems * sizeof(float), 0,
               used_bytes - total_elems * sizeof(float));
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_dev, (uint64_t)used_bytes,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b_dev, (uint64_t)used_bytes,
                           BPU_MEM_CLEAN);

    off_elems = 0;
    rem_elems = total_elems;
    while (rem_elems > 0) {
        size_t n = rem_elems > BMM_MUL_CHUNK ? BMM_MUL_CHUNK : rem_elems;
        const s600_kernel_t *kp;
        void *bufs[3];
        size_t bs;
        if (n == BMM_MUL_CHUNK) {
            if (!have_full) {
                rc = slot_binary_n("binary.mul.%d", mul_ops, (int)n, &kfull);
                if (rc != 0) { rc = -1; goto done; }
                bs_full = s600_vpu_buffer_size("binary", (int)n);
                have_full = 1;
            }
            kp = &kfull;
            bs = bs_full;
        } else {
            if (!have_last) {
                rc = slot_binary_n("binary.mul.%d", mul_ops, (int)n, &klast);
                if (rc != 0) { rc = -1; goto done; }
                bs_last = s600_vpu_buffer_size("binary", (int)n);
                have_last = 1;
            }
            kp = &klast;
            bs = bs_last;
        }
        if (!bs || off_elems * sizeof(float) + bs > used_bytes) {
            rc = -1;
            goto done;
        }
        bufs[0] = (uint8_t *)a_dev + off_elems * sizeof(float);
        bufs[1] = (uint8_t *)b_dev + off_elems * sizeof(float);
        bufs[2] = (uint8_t *)p_dev + off_elems * sizeof(float);
        rc = s600_run_ext_ex(ctx, kp, bufs, 3, 0ull, 0ull, NULL);
        if (rc != 0) {
            rc = -2;
            goto done;
        }
        off_elems += n;
        rem_elems -= n;
    }
    {
        void *bufs[2];
        bufs[0] = p_dev;
        bufs[1] = o_dev;
        rc = s600_run_ext_ex(ctx, &kred, bufs, 2, 0ull, (1ull << 1), NULL);
        if (rc != 0) {
            rc = -2;
            goto done;
        }
    }
    memcpy(c, o_dev, total_rows * sizeof(float));
    rc = 0;
done:
    free(ah);
    free(bh);
    free(bt);
    return rc;
}
#endif /* S600_RED_HAVE_BPU_MEM */

/* Merged bmm: expand all B batches into rows of (Kp-wide) products and do a
 * single red.sum.<R>x<Kc> after chunked binary mul.  Returns 0 on success,
 * -1 if this shape is not suitable for the merged path (caller falls back to
 * per-batch), -2 on device/allocation failure. */
static int bmm_merged(s600_ctx *ctx, int B, int M, int K, int N,
                      const float *a, const float *b, float *c)
{
    const char *mul_ops[4] = { "mul", "mul", "mul", "mul" };
    int R = 0, Kc = 0, Kp = 0;
    size_t total_rows, total_elems, prod_cap, bt_n;
    char rname[64];
    s600_kernel_t kred, kfull, klast;
    int have_full = 0, have_last = 0;
    size_t bs_full = 0, bs_last = 0;
    float *aexp = NULL, *bexp = NULL, *prod = NULL, *rout = NULL, *bt = NULL;
    float *ah = NULL, *bh = NULL;
    size_t r_out_sz = 0, out_sz = 0;
    int rc, bi, i, j, k;
    int logical;

    if (!B || !M || !K || !N)
        return -1;
    if (B > 0x7fffffff / M || M > 0x7fffffff / N)
        return -1;
    total_rows = (size_t)B * (size_t)M * (size_t)N;
    if (total_rows > 0x3fffffff / 4)
        return -1;
    if (pick_sum_shape((int)total_rows, K, &R, &Kc, &Kp) != 0)
        return -1;
    if (R <= 0 || Kp <= 0 || (size_t)R > 0x3fffffff / (size_t)Kp)
        return -1;
    prod_cap = (size_t)R * (size_t)Kp;
    total_elems = total_rows * (size_t)Kp;
    if (total_elems > 0x3fffffff / 4 || prod_cap > 0x3fffffff / 4)
        return -1;
    /* Keep host staging bounded (Qwen3 max is 524288 floats = 2MB/array). */
    if (prod_cap > 16u * 1024u * 1024u)
        return -1;

#ifdef S600_RED_HAVE_BPU_MEM
    if ((size_t)R == total_rows) {
        int erc = bmm_merged_ext(ctx, B, M, K, N, a, b, c, R, Kc, Kp,
                                 total_rows, total_elems);
        if (erc == 0)
            return 0;
        if (erc == -2)
            return -2;
        /* erc == -1: fall back to the host-staged copy path below. */
    }
#endif

    reduce_prog_name(rname, sizeof(rname), "sum", R, Kc);
    logical = R * Kc;
    if (s600_vpu_bucket_n(rname, logical) < 0)
        return -1;
    rc = slot_op(rname, rname, logical, &kred);
    if (rc != 0)
        return -1;
    {
        int ii, oi;
        size_t in_sz;
        if (kinfo_get(&kred, &ii, &oi, &in_sz, &out_sz) != 0)
            return -1;
        if (in_sz < (size_t)R * (size_t)Kp * sizeof(float))
            return -1;
        r_out_sz = out_sz;
    }
    if (total_rows > r_out_sz / sizeof(float))
        return -1;

    bt_n = (size_t)B * (size_t)N * (size_t)K;
    if (bt_n > 0x3fffffff / 4)
        return -1;
    aexp = (float *)calloc(prod_cap + BMM_MUL_CHUNK, sizeof(float));
    bexp = (float *)calloc(prod_cap + BMM_MUL_CHUNK, sizeof(float));
    prod = (float *)calloc(prod_cap + BMM_MUL_CHUNK, sizeof(float));
    rout = (float *)calloc(1, r_out_sz);
    bt = (float *)malloc(bt_n * sizeof(float));
    /* The caller's a/b/c usually live in non-cacheable BPU device memory
     * (torch_fl flag-0 allocations), where element-wise scalar accesses cost
     * ~160 ns each.  Pull both operands into cacheable host buffers with one
     * sequential memcpy each (~1.5 GB/s) before any host-side staging. */
    {
        size_t a_n = (size_t)B * (size_t)M * (size_t)K;
        size_t b_n = bt_n;
        ah = (float *)malloc(a_n * sizeof(float));
        bh = (float *)malloc(b_n * sizeof(float));
        if (!aexp || !bexp || !prod || !rout || !bt || !ah || !bh) {
            rc = -2;
            goto done;
        }
        memcpy(ah, a, a_n * sizeof(float));
        memcpy(bh, b, b_n * sizeof(float));
    }
    /* transpose each B[b] (K x N) to bt[b] (N x K) so every expanded row is
     * two contiguous memcpy's. */
    for (bi = 0; bi < B; ++bi) {
        const float *bb = bh + (size_t)bi * (size_t)K * (size_t)N;
        float *dst = bt + (size_t)bi * (size_t)N * (size_t)K;
        for (k = 0; k < K; ++k)
            for (j = 0; j < N; ++j)
                dst[(size_t)j * (size_t)K + k] =
                    bb[(size_t)k * (size_t)N + j];
    }
    for (bi = 0; bi < B; ++bi) {
        const float *ab = ah + (size_t)bi * (size_t)M * (size_t)K;
        const float *btb = bt + (size_t)bi * (size_t)N * (size_t)K;
        for (i = 0; i < M; ++i) {
            for (j = 0; j < N; ++j) {
                size_t row = ((size_t)bi * (size_t)M * (size_t)N +
                              (size_t)i * (size_t)N + (size_t)j);
                size_t off = row * (size_t)Kp;
                memcpy(aexp + off, ab + (size_t)i * (size_t)K,
                       (size_t)K * sizeof(float));
                memcpy(bexp + off, btb + (size_t)j * (size_t)K,
                       (size_t)K * sizeof(float));
            }
        }
    }
    {
        size_t off = 0, rem = total_elems, bs;
        while (rem > 0) {
            size_t n = rem > BMM_MUL_CHUNK ? BMM_MUL_CHUNK : rem;
            const void *ins[2];
            const s600_kernel_t *kp;
            if (n == BMM_MUL_CHUNK) {
                if (!have_full) {
                    rc = slot_binary_n("binary.mul.%d", mul_ops, (int)n, &kfull);
                    if (rc != 0) { rc = -1; goto done; }
                    bs_full = s600_vpu_buffer_size("binary", (int)n);
                    have_full = 1;
                }
                kp = &kfull;
                bs = bs_full;
            } else {
                if (!have_last) {
                    rc = slot_binary_n("binary.mul.%d", mul_ops, (int)n, &klast);
                    if (rc != 0) { rc = -1; goto done; }
                    bs_last = s600_vpu_buffer_size("binary", (int)n);
                    have_last = 1;
                }
                kp = &klast;
                bs = bs_last;
            }
            if (!bs || off + bs / sizeof(float) > prod_cap + BMM_MUL_CHUNK) {
                rc = -1; goto done;
            }
            ins[0] = aexp + off;
            ins[1] = bexp + off;
            rc = s600_run(ctx, kp, ins, 2, prod + off, bs, NULL);
            if (rc != 0) { rc = -2; goto done; }
            off += n;
            rem -= n;
        }
    }
    {
        const void *ins[1];
        ins[0] = prod;
        rc = s600_run(ctx, &kred, ins, 1, rout, r_out_sz, NULL);
        if (rc != 0) { rc = -2; goto done; }
    }
    memcpy(c, rout, total_rows * sizeof(float));
    rc = 0;
done:
    free(aexp); free(bexp); free(prod); free(rout); free(bt);
    free(ah); free(bh);
    return rc;
}

int s600_vpu_bmm_f32(s600_ctx *ctx, int B, int M, int K, int N,
                     const float *a, const float *b, float *c)
{
    const char *mul_ops[4] = { "mul", "mul", "mul", "mul" };
    int R = 0, Kc = 0, Kp = 0, batch;
    size_t mn, n_exp, bs_mul, r_out_sz;
    size_t exp_elems, reduce_in_sz;
    float *aexp, *bexp, *prod, *rout;
    s600_kernel_t kmul, kred;
    char rname[64];
    int rc;

    if (!ctx || !a || !b || !c || B <= 0 || M <= 0 || K <= 0 || N <= 0)
        return -1;
    if (M > 0x7fffffff / N)
        return -1;
    rc = bmm_merged(ctx, B, M, K, N, a, b, c);
    if (rc == 0)
        return 0;
    if (rc == -2)
        return -2;
    mn = (size_t)M * (size_t)N;
    if (mn > 0x7fffffff)
        return -1;
    if (pick_sum_shape((int)mn, K, &R, &Kc, &Kp) != 0)
        return -1;
    n_exp = (size_t)R * (size_t)Kp;
    if (n_exp > 0x7fffffff / 4)
        return -1;
    bs_mul = s600_vpu_buffer_size("binary", (int)n_exp);
    if (!bs_mul)
        return -1;
    reduce_prog_name(rname, sizeof(rname), "sum", R, Kc);
    {
        /* Program bucket keys are the logical rows*cols element count from
         * the capture filename; for padded strides (cols=17 -> 32) the
         * physical input buffer/mul length is larger (n_exp). */
        int logical = R * Kc;
        if (s600_vpu_bucket_n(rname, logical) < 0)
            return -1;
        rc = slot_op(rname, rname, logical, &kred);
        if (rc != 0)
            return -1;
        rc = slot_binary_n("binary.mul.%d", mul_ops, (int)n_exp, &kmul);
        if (rc != 0)
            return -1;
    }
    {
        int ii, oi;
        size_t in_sz, out_sz;
        if (kinfo_get(&kred, &ii, &oi, &in_sz, &out_sz) != 0)
            return -1;
        reduce_in_sz = in_sz;
        r_out_sz = out_sz;
    }
    exp_elems = n_exp;
    if (exp_elems > reduce_in_sz / sizeof(float))
        exp_elems = reduce_in_sz / sizeof(float);
    if (mn > exp_elems) {
        /* should not happen: reduce shape rows >= mn and Kc >= k */
    }
    aexp = (float *)calloc(1, bs_mul);
    bexp = (float *)calloc(1, bs_mul);
    prod = (float *)calloc(1, bs_mul);
    rout = (float *)calloc(1, r_out_sz);
    if (!aexp || !bexp || !prod || !rout) {
        free(aexp); free(bexp); free(prod); free(rout);
        return -2;
    }
    for (batch = 0; batch < B; ++batch) {
        const float *ab = a + (size_t)batch * (size_t)M * (size_t)K;
        const float *bb = b + (size_t)batch * (size_t)K * (size_t)N;
        float *cb = c + (size_t)batch * (size_t)M * (size_t)N;
        size_t r;
        const void *ins[2];
        memset(aexp, 0, bs_mul);
        memset(bexp, 0, bs_mul);
        for (r = 0; r < mn; ++r) {
            int i = (int)(r / (size_t)N);
            int j = (int)(r % (size_t)N);
            int k;
            float *da = aexp + r * (size_t)Kp;
            float *db = bexp + r * (size_t)Kp;
            for (k = 0; k < K; ++k) {
                da[k] = ab[(size_t)i * (size_t)K + k];
                db[k] = bb[(size_t)k * (size_t)N + j];
            }
        }
        /* mul */
        ins[0] = aexp; ins[1] = bexp;
        rc = s600_run(ctx, &kmul, ins, 2, prod, bs_mul, NULL);
        if (rc != 0) { rc = -2; goto done; }
        /* reduce_sum */
        ins[0] = prod;
        rc = s600_run(ctx, &kred, ins, 1, rout, r_out_sz, NULL);
        if (rc != 0) { rc = -2; goto done; }
        memcpy(cb, rout, mn * sizeof(float));
    }
    rc = 0;
done:
    free(aexp); free(bexp); free(prod); free(rout);
    return rc;
}
