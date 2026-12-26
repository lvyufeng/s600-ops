/* Batched fp32 matmul on the TAE matrix unit (3-term int8 hi/lo).
 *
 *   C[b] = A[b] @ B[b]   (row-major f32, b in [0,B))
 *
 * Supported Qwen3 attention shapes (B = 16 heads):
 *   prefill QK^T: (16,16,128) x (16,128,16) -> (16,16,16)
 *   prefill PV  : (16,16,16)  x (16,16,128) -> (16,16,128)
 *   decode  QK^T: (16,1,128)  x (16,128,17) -> (16,1,17)
 *   decode  PV  : (16,1,17)   x (16,17,128) -> (16,1,128)
 *
 * TAE natively wants K/N multiples of 64, so the four kernels are compiled
 * with padded K/N (see kernels/tae/ir_bmm): QK^T N pads to 64, PV K pads to
 * 64.  The padded rows/columns are zeroed on every call and only the real
 * N columns are combined/copied out.
 *
 * The hbdk 3-D hbir.matmul graph (batch dim first) compiles into ONE
 * ACU-only program and ONE hb_bpu_core_process() launch.  To avoid three
 * launches for the hi/lo terms, the generated programs use batch = 48:
 * for each head b, slots 3b+0/1/2 compute Ahi@Bhi, Ahi@Blo, Alo@Bhi in one
 * shot.  The host then combines
 *   C = sA[m]*sB[n] * (65536*o1 + 256*(o2 + o3))
 * with per-row sA and per-column sB (s = max|x| / 32512).
 *
 * A, B and C may be flag-0 BPU device tensors (torch_fl / flagos): this file
 * never scalar-accesses caller memory; it bulk-copies A/B to host scratch,
 * quantizes/packs on the host, copies the int8 batch operands into fixed
 * per-process BPU scratch (fixed pointers -> runtime ext sessions/bindings
 * are reused with no rebind), runs one ext kernel, copies the f32 output
 * back to host memory and writes C with one bulk copy.
 */
#include "s600tae.h"
#include "tae_bmm_internal.h"
#include "tae_bmm24_internal.h"
#include "tae_bmm_i8_internal.h"
#include "tae_mm_f16_internal.h"

#include <hb_bpu_mem.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BMM_HEADS 16
#define BMM_SLOTS 48 /* BMM_HEADS * 3 hi/lo terms */
#define BMM_SMAX 32512.0f

#define BMM_MAX_SA (BMM_HEADS * 16)
#define BMM_MAX_SB (BMM_HEADS * 128)
#define BMM_MAX_A_IN (BMM_HEADS * 16 * 128) /* f32 elements */
#define BMM_MAX_B_IN (BMM_HEADS * 128 * 17) /* f32 elements */
#define BMM_MAX_C_OUT (BMM_HEADS * 16 * 128)
#define BMM_MAX_AQ (BMM_SLOTS * 16 * 128) /* int8 bytes */
#define BMM_MAX_BQ (BMM_SLOTS * 128 * 64) /* int8 bytes */
#define BMM_MAX_CQ (BMM_SLOTS * 16 * 128) /* f32 elements */

typedef struct {
    int M, K, N;   /* logical shape */
    int Kp, Np;    /* padded TAE kernel shape */
} bmm_logical_t;

static const bmm_logical_t bmm_logical_shapes[] = {
    { 16, 128, 16, 128, 64 },  /* prefill QK^T */
    { 16, 16, 128, 64, 128 },  /* prefill PV */
    { 1, 128, 17, 128, 64 },   /* decode QK^T */
    { 1, 17, 128, 64, 128 },   /* decode PV */
};

/* Per-process host scratch (API is not thread-safe, same as the mm API).
 * Inputs are copied straight into per-head stack buffers by the quant tasks;
 * outputs are copied from BPU scratch and combined straight into g_c_out. */
static float g_c_out[BMM_MAX_C_OUT];
static float g_sa[BMM_MAX_SA];
static float g_sb[BMM_MAX_SB];

/* One persistent zero-padded host+BPU buffer set per logical shape.  Each
 * shape has fixed K/N/Kp/Np, so the padding bytes are written to zero only
 * once (BSS is zero + one initial full copy to BPU); steady-state calls
 * overwrite only the valid region and never touch the padding. */
#define BMM_NUM_SHAPES 4
struct bmm_shape_bufs {
    int inited;
    void *aq_dev, *bq_dev, *cq_dev;
    size_t aq_bytes, bq_bytes, out_bytes;
    int bq_row_contig; /* N == Np: valid B rows are contiguous per slot */
};
static struct bmm_shape_bufs g_sb_bufs[BMM_NUM_SHAPES];
static int8_t g_aq[BMM_NUM_SHAPES][BMM_MAX_AQ];
static int8_t g_bq[BMM_NUM_SHAPES][BMM_MAX_BQ];

static inline int8_t bmm_q_i8(float x)
{
    if (x != x)
        return 0;
    if (x >= 127.0f)
        return 127;
    if (x <= -128.0f)
        return -128;
    return (int8_t)(x >= 0.0f ? (int)(x + 0.5f) : (int)(x - 0.5f));
}

static const bmm_logical_t *bmm_find_logical(int M, int K, int N)
{
    for (size_t i = 0;
         i < sizeof(bmm_logical_shapes) / sizeof(bmm_logical_shapes[0]); ++i) {
        const bmm_logical_t *s = &bmm_logical_shapes[i];
        if (s->M == M && s->K == K && s->N == N)
            return s;
    }
    return NULL;
}

static const s600_tae_bmm_shape_t *bmm_find_kernel(int M, int Kp, int Np)
{
    for (int i = 0; i < s600__tae_bmm_nshapes; ++i) {
        const s600_tae_bmm_shape_t *s = &s600__tae_bmm_shapes[i];
        if (s->B == BMM_SLOTS && s->M == M && s->K == Kp && s->N == Np)
            return s;
    }
    return NULL;
}

static int bmm_ensure_device(int idx, const bmm_logical_t *ls, int M)
{
    struct bmm_shape_bufs *sb = &g_sb_bufs[idx];
    if (sb->inited)
        return 0;
    size_t aq_bytes = (size_t)BMM_SLOTS * (size_t)M * (size_t)ls->Kp;
    size_t bq_bytes = (size_t)BMM_SLOTS * (size_t)ls->Kp * (size_t)ls->Np;
    size_t out_bytes =
        (size_t)BMM_SLOTS * (size_t)M * (size_t)ls->Np * sizeof(float);
    bpu_addr_t a = hb_bpu_mem_alloc((uint64_t)aq_bytes, BPU_CACHEABLE);
    bpu_addr_t b = hb_bpu_mem_alloc((uint64_t)bq_bytes, BPU_CACHEABLE);
    bpu_addr_t c = hb_bpu_mem_alloc((uint64_t)out_bytes, BPU_CACHEABLE);
    if (!a || !b || !c) {
        if (a)
            hb_bpu_mem_free(a);
        if (b)
            hb_bpu_mem_free(b);
        if (c)
            hb_bpu_mem_free(c);
        return -1;
    }
    sb->aq_dev = (void *)(uintptr_t)a;
    sb->bq_dev = (void *)(uintptr_t)b;
    sb->cq_dev = (void *)(uintptr_t)c;
    sb->aq_bytes = aq_bytes;
    sb->bq_bytes = bq_bytes;
    sb->out_bytes = out_bytes;
    /* g_aq/g_bq are static BSS zero; seed BPU padding with zeros once. */
    memcpy(sb->aq_dev, g_aq[idx], aq_bytes);
    memcpy(sb->bq_dev, g_bq[idx], bq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sb->aq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sb->bq_dev, bq_bytes,
                           BPU_MEM_CLEAN);
    sb->inited = 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Quantization: one task per head                                    */
/* ------------------------------------------------------------------ */

struct bmm_quant_ctx {
    const float *a; /* caller (B, M, K); may be flag-0 device memory */
    const float *b; /* caller (B, K, N); may be flag-0 device memory */
    int M, K, N, Kp, Np;
    int8_t *aq; /* (48, M, Kp): [3h+0]=Ahi, [3h+1]=Ahi, [3h+2]=Alo */
    int8_t *bq; /* (48, Kp, Np): [3h+0]=Bhi, [3h+1]=Blo, [3h+2]=Bhi */
    float *sa;  /* (B, M) */
    float *sb;  /* (B, N) */
};

static void bmm_quant_head(void *vctx, int h)
{
    struct bmm_quant_ctx *c = (struct bmm_quant_ctx *)vctx;
    const int M = c->M, K = c->K, N = c->N, Kp = c->Kp, Np = c->Np;

    /* Copy this head's A and B once from caller memory (bulk memcpy, safe
     * for flag-0 device tensors) into thread-local stack buffers. */
    float a_buf[BMM_MAX_A_IN / BMM_HEADS];
    float b_buf[BMM_MAX_B_IN / BMM_HEADS];
    memcpy(a_buf, c->a + (size_t)h * M * K, (size_t)M * K * sizeof(float));
    memcpy(b_buf, c->b + (size_t)h * K * N, (size_t)K * N * sizeof(float));

    /* A: per-row scale, padded columns zeroed. */
    for (int m = 0; m < M; ++m) {
        const float *row = a_buf + (size_t)m * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float x = row[k];
            float ax = x < 0.0f ? -x : x;
            if (ax > amax)
                amax = ax;
        }
        float s = amax > 0.0f ? amax / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        float inv256 = inv * 256.0f;
        c->sa[h * M + m] = s;
        int8_t *hi0 = c->aq + (((size_t)(3 * h + 0) * M + m) * Kp);
        int8_t *hi1 = c->aq + (((size_t)(3 * h + 1) * M + m) * Kp);
        int8_t *lo = c->aq + (((size_t)(3 * h + 2) * M + m) * Kp);
        for (int k = 0; k < K; ++k) {
            float x = row[k];
            int8_t qh = bmm_q_i8(x * inv);
            float r = x * inv256 - (float)qh * 256.0f;
            int8_t ql = bmm_q_i8(r);
            hi0[k] = qh;
            hi1[k] = qh;
            lo[k] = ql;
        }
    }

    /* B: per-column scale; compute scales first (strided over K), then
     * quantize row by row so writes to Bq are contiguous. */
    float sinv[BMM_MAX_SB / BMM_HEADS];
    float sinv256[BMM_MAX_SB / BMM_HEADS];
    for (int n = 0; n < N; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float x = b_buf[(size_t)k * N + n];
            float ax = x < 0.0f ? -x : x;
            if (ax > amax)
                amax = ax;
        }
        float s = amax > 0.0f ? amax / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        c->sb[h * N + n] = s;
        sinv[n] = inv;
        sinv256[n] = inv * 256.0f;
    }
    /* Padding (columns N..Np-1, rows K..Kp-1) is pre-zeroed once in the
     * persistent per-shape buffers and never written afterwards. */
    for (int k = 0; k < K; ++k) {
        int8_t *row0 = c->bq + (((size_t)(3 * h + 0) * Kp + k) * Np);
        int8_t *row1 = c->bq + (((size_t)(3 * h + 1) * Kp + k) * Np);
        int8_t *row2 = c->bq + (((size_t)(3 * h + 2) * Kp + k) * Np);
        const float *brow = b_buf + (size_t)k * N;
        for (int n = 0; n < N; ++n) {
            float x = brow[n];
            int8_t qh = bmm_q_i8(x * sinv[n]);
            float r = x * sinv256[n] - (float)qh * 256.0f;
            int8_t ql = bmm_q_i8(r);
            row0[n] = qh;
            row1[n] = ql;
            row2[n] = qh;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Combine: one task per head, copying the 3 BPU output rows itself   */
/* ------------------------------------------------------------------ */

struct bmm_combine_ctx {
    const float *cq_dev; /* BPU output (48, M, Np), cacheable */
    const float *sa;
    const float *sb;
    float *c; /* host (B, M, N) */
    int M, N, Np;
};

static void bmm_combine_head(void *vctx, int h)
{
    struct bmm_combine_ctx *c = (struct bmm_combine_ctx *)vctx;
    const int M = c->M, N = c->N, Np = c->Np;
    float o0[128], o1[128], o2[128];
    for (int m = 0; m < M; ++m) {
        /* Each row is Np floats; memcpy from BPU memory (do not scalar-read
         * device memory even if this happens to be cacheable). */
        memcpy(o0, c->cq_dev + (((size_t)(3 * h + 0) * M + m) * Np),
               (size_t)N * sizeof(float));
        memcpy(o1, c->cq_dev + (((size_t)(3 * h + 1) * M + m) * Np),
               (size_t)N * sizeof(float));
        memcpy(o2, c->cq_dev + (((size_t)(3 * h + 2) * M + m) * Np),
               (size_t)N * sizeof(float));
        float *dst = c->c + ((size_t)h * M + m) * N;
        float sa = c->sa[h * M + m];
        for (int n = 0; n < N; ++n) {
            float acc = 65536.0f * o0[n] + 256.0f * (o1[n] + o2[n]);
            dst[n] = acc * (sa * c->sb[h * N + n]);
        }
    }
}


/* ------------------------------------------------------------------ */
/* Long-context decode path (no new kernels)                          */
/*                                                                    */
/* The four captured bmm kernels are fixed 48-slot int8 batched       */
/* matmuls; their padded K/N are real hardware dimensions:            */
/*   prefill QK^T kernel bmm48_m16_k128_n64  : M=16, K=128, N=64      */
/*   prefill PV   kernel bmm48_m16_k64_n128  : M=16, K=64,  N=128     */
/* We can fill all 64 key columns / 64 key rows, not just the 16      */
/* prefill columns/rows used by the prefill-shape entry point.  With  */
/* 48 slots = 16 Q heads x 3 hi/lo terms and M=16 rows (only row 0    */
/* used for a decode query), ONE launch computes 64 keys for all 16   */
/* heads.  QK^T chunks the key axis into 64-key blocks; PV chunks the */
/* key axis into 64-key blocks and sums the partial outputs on the    */
/* host.  Full 3-term hi/lo accuracy is preserved.                    */
/* ------------------------------------------------------------------ */

/* ---- 24-slot GQA prefill kernels (B = 24 slots, A/C = 48) ---- */
static uint8_t g_b24_qk_slot[48]; /* logical 3*h+t -> new A/C slot */
static int g_b24_state;           /* 0 unknown, 1 ready, -1 unavailable */
static const s600_kernel_t *g_b24_qk_kern;
static const s600_kernel_t *g_b24_pv_kern;

static int bmm24_ensure(void)
{
    if (g_b24_state)
        return g_b24_state > 0 ? 0 : -1;
    s600__tae_bmm24_init_static();
    g_b24_qk_kern = NULL;
    g_b24_pv_kern = NULL;
    for (int i = 0; i < s600__tae_bmm24_nshapes; ++i) {
        const s600_tae_bmm24_shape_t *sh = &s600__tae_bmm24_shapes[i];
        if (sh->M == 16 && sh->K == 128 && sh->N == 64 && sh->B == 24)
            g_b24_qk_kern = sh->kernel;
        else if (sh->M == 16 && sh->K == 64 && sh->N == 128 && sh->B == 24)
            g_b24_pv_kern = sh->kernel;
    }
    if (!g_b24_qk_kern || !g_b24_pv_kern) {
        g_b24_state = -1;
        return -1;
    }
    for (int n = 0; n < 48; ++n) {
        int h = s600__tae_bmm24_qk_map[n][0];
        int t = s600__tae_bmm24_qk_map[n][1];
        if (h < 0 || h >= 16 || t < 0 || t >= 3)
            return -1;
        g_b24_qk_slot[3 * h + t] = (uint8_t)n;
    }
    g_b24_state = 1;
    return 0;
}

#define BMM_LONG_MAX_AQ ((size_t)BMM_SLOTS * 16 * 128)          /* 98304 B */
#define BMM_LONG_MAX_BQ ((size_t)BMM_SLOTS * 128 * 64)          /* 393216 B */
#define BMM_LONG_MAX_CQ ((size_t)BMM_SLOTS * 16 * 128)          /* floats */

static int8_t g_laq[BMM_LONG_MAX_AQ];
static int8_t g_lbq[BMM_LONG_MAX_BQ];
static float g_long_sa[BMM_HEADS * 2];
static float g_long_sb[BMM_HEADS * 128];
static float g_long_pv_acc[BMM_HEADS * 128];
static void *g_laq_dev;
static void *g_lbq_dev;
static void *g_lcq_dev;
static int g_long_tried;
static int g_long_failed;

int s600_tae_bmm_qk_i8_2term_bmm24_dev(s600_ctx *ctx, int M, int Lpad,
                                 const int8_t *a_dev, const int8_t *b_dev,
                                 float *c_dev, int nchunks)
{
    if (!ctx || M < 1 || M > 16 || Lpad < 1 || !a_dev || !b_dev || !c_dev ||
        nchunks < 1 || nchunks * 64 < Lpad)
        return -1;
    if (bmm24_ensure() != 0)
        return -2;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_dev,
                           (uint64_t)(48 * 16 * 128), BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush(
        (bpu_addr_t)(uintptr_t)b_dev,
        (uint64_t)((size_t)nchunks * 24 * 128 * 64), BPU_MEM_INVALIDATE);
    for (int c = 0; c < nchunks; ++c) {
        void *bufs[3];
        bufs[0] = (void *)(uintptr_t)(b_dev + (size_t)c * 24 * 128 * 64);
        bufs[1] = (void *)(uintptr_t)a_dev;
        bufs[2] = (void *)((uint8_t *)c_dev + (size_t)c * 48 * 16 * 64);
        if (s600_run_ext_ex(ctx, g_b24_qk_kern, bufs, 3, 0ull,
                            (1ull << 2), NULL) != 0)
            return -2;
    }
    hb_bpu_mem_cache_flush(
        (bpu_addr_t)(uintptr_t)c_dev,
        (uint64_t)((size_t)nchunks * 48 * 16 * 64 * 4), BPU_MEM_CLEAN);
    return 0;
}

int s600_tae_bmm_pv_i8_2term_bmm24_dev(s600_ctx *ctx, int M, int L,
                                 const int8_t *a_dev, const int8_t *b_dev,
                                 float *c_dev, int nchunks)
{
    if (!ctx || M < 1 || M > 16 || L < 1 || !a_dev || !b_dev || !c_dev ||
        nchunks < 1 || nchunks * 64 < L)
        return -1;
    if (bmm24_ensure() != 0)
        return -2;
    hb_bpu_mem_cache_flush(
        (bpu_addr_t)(uintptr_t)a_dev,
        (uint64_t)((size_t)nchunks * 48 * 16 * 64), BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush(
        (bpu_addr_t)(uintptr_t)b_dev,
        (uint64_t)((size_t)nchunks * 24 * 64 * 128), BPU_MEM_INVALIDATE);
    for (int c = 0; c < nchunks; ++c) {
        void *bufs[3];
        bufs[0] = (void *)(uintptr_t)(b_dev + (size_t)c * 24 * 64 * 128);
        bufs[1] = (void *)(uintptr_t)(a_dev + (size_t)c * 48 * 16 * 64);
        bufs[2] = (void *)((uint8_t *)c_dev + (size_t)c * 48 * 16 * 128);
        if (s600_run_ext_ex(ctx, g_b24_pv_kern, bufs, 3, 0ull,
                            (1ull << 2), NULL) != 0)
            return -2;
    }
    hb_bpu_mem_cache_flush(
        (bpu_addr_t)(uintptr_t)c_dev,
        (uint64_t)((size_t)nchunks * 48 * 16 * 128 * 4), BPU_MEM_CLEAN);
    return 0;
}

static const s600_tae_bmm_i8_shape_t *i8_shape(int terms, int kind)
{
    s600__tae_bmm_i8_init_static();
    for (int i = 0; i < s600__tae_bmm_i8_nshapes; ++i)
        if (s600__tae_bmm_i8_shapes[i].terms == terms &&
            s600__tae_bmm_i8_shapes[i].kind == kind)
            return &s600__tae_bmm_i8_shapes[i];
    return NULL;
}

static int i8_run_blocks(s600_ctx *ctx, int terms, int kind, int M, int nblk,
                         const int8_t *a_dev, const int8_t *b_dev,
                         float *c_dev)
{
    const s600_tae_bmm_i8_shape_t *sh = i8_shape(terms, kind);
    if (!sh || !ctx || M != sh->M || nblk < 1 || !a_dev || !b_dev || !c_dev)
        return -1;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a_dev,
                           (uint64_t)sh->A_bytes, BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush(
        (bpu_addr_t)(uintptr_t)b_dev,
        (uint64_t)((size_t)nblk * sh->B_block_stride), BPU_MEM_INVALIDATE);
    for (int blk = 0; blk < nblk; ++blk) {
        void *bufs[3];
        bufs[0] = (void *)(uintptr_t)(b_dev + (size_t)blk * sh->B_block_stride);
        bufs[1] = (void *)(uintptr_t)(a_dev + (size_t)blk * sh->A_block_stride);
        bufs[2] = (void *)((uint8_t *)c_dev + (size_t)blk * sh->C_block_stride);
        if (s600_run_ext_ex(ctx, sh->kernel, bufs, 3, 0ull,
                            (1ull << 2), NULL) != 0)
            return -2;
    }
    hb_bpu_mem_cache_flush(
        (bpu_addr_t)(uintptr_t)c_dev,
        (uint64_t)((size_t)nblk * sh->C_block_stride), BPU_MEM_CLEAN);
    return 0;
}

/* New acu-shape device-int8 kernels (per 64-key block; see
 * kernels/tae/emit/ATTENTION_I8_2TERM.md):
 * QK: a_dev [2][16][M][128] (hi/lo, head order p), b_dev
 *     [nblk][2][8][128][64], c_dev [nblk][3][16][M][64].
 * PV: a_dev [nblk][48][M][64] (3h+t hi/hi/lo), b_dev
 *     [nblk][2][8][64][128], c_dev [nblk][48][M][128].
 * QK only needs nblk = ceil(L/64) blocks for the real keys; columns
 * >= nblk*64 must be zeroed by the caller / masked by softmax. */
int s600_tae_bmm_qk_i8_2term_dev(s600_ctx *ctx, int M, int nblk,
                                 const int8_t *a_dev, const int8_t *b_dev,
                                 float *c_dev)
{
    return i8_run_blocks(ctx, 2, 0, M, nblk, a_dev, b_dev, c_dev);
}

int s600_tae_bmm_pv_i8_2term_dev(s600_ctx *ctx, int M, int nblk,
                                 const int8_t *a_dev, const int8_t *b_dev,
                                 float *c_dev)
{
    return i8_run_blocks(ctx, 2, 1, M, nblk, a_dev, b_dev, c_dev);
}

int s600_tae_bmm_qk_i8_1term_dev(s600_ctx *ctx, int M, int nblk,
                                 const int8_t *a_dev, const int8_t *b_dev,
                                 float *c_dev)
{
    return i8_run_blocks(ctx, 1, 0, M, nblk, a_dev, b_dev, c_dev);
}

int s600_tae_bmm_pv_i8_1term_dev(s600_ctx *ctx, int M, int nblk,
                                 const int8_t *a_dev, const int8_t *b_dev,
                                 float *c_dev)
{
    return i8_run_blocks(ctx, 1, 1, M, nblk, a_dev, b_dev, c_dev);
}

static int bmm_ensure_long(void)
{
    if (g_long_tried)
        return g_long_failed ? -1 : 0;
    g_long_tried = 1;
    bpu_addr_t a = hb_bpu_mem_alloc(BMM_LONG_MAX_AQ, BPU_CACHEABLE);
    bpu_addr_t b = hb_bpu_mem_alloc(BMM_LONG_MAX_BQ, BPU_CACHEABLE);
    bpu_addr_t c = hb_bpu_mem_alloc(
        (uint64_t)BMM_LONG_MAX_CQ * sizeof(float), BPU_CACHEABLE);
    if (!a || !b || !c) {
        if (a)
            hb_bpu_mem_free(a);
        if (b)
            hb_bpu_mem_free(b);
        if (c)
            hb_bpu_mem_free(c);
        g_long_failed = 1;
        return -1;
    }
    g_laq_dev = (void *)(uintptr_t)a;
    g_lbq_dev = (void *)(uintptr_t)b;
    g_lcq_dev = (void *)(uintptr_t)c;
    /* Row 0 of each A slot is rewritten per call; rows 1..15 stay zero. */
    memset(g_laq, 0, sizeof(g_laq));
    memcpy(g_laq_dev, g_laq, sizeof(g_laq));
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev,
                           (uint64_t)BMM_LONG_MAX_AQ, BPU_MEM_CLEAN);
    return 0;
}

struct long_qk_ctx {
    const float *a; /* (16, 1, 128) */
    const float *b; /* (16, 128, L) */
    int L, st, cnt;
    int8_t *aq; /* (48, 16, 128) */
    int8_t *bq; /* (48, 128, 64) */
    float *sa;  /* 16 */
    float *sb;  /* 16 * 64 */
};

static void long_qk_head(void *vctx, int h)
{
    struct long_qk_ctx *c = (struct long_qk_ctx *)vctx;
    const int L = c->L, st = c->st, cnt = c->cnt;
    /* Stage A through a local buffer: flag-0 device memory has very slow
     * scalar loads, while a bulk memcpy is fast. */
    float qbuf[128];
    memcpy(qbuf, c->a + (size_t)h * 128, sizeof(qbuf));
    float amax = 0.0f;
    for (int k = 0; k < 128; ++k) {
        float x = qbuf[k], ax = x < 0.0f ? -x : x;
        if (ax > amax)
            amax = ax;
    }
    float s = amax > 0.0f ? amax / BMM_SMAX : 1.0f;
    float inv = 1.0f / (256.0f * s);
    float inv256 = inv * 256.0f;
    c->sa[h] = s;
    int8_t *a0 = c->aq + ((size_t)(3 * h + 0) * 16) * 128;
    int8_t *a1 = c->aq + ((size_t)(3 * h + 1) * 16) * 128;
    int8_t *a2 = c->aq + ((size_t)(3 * h + 2) * 16) * 128;
    for (int k = 0; k < 128; ++k) {
        float x = qbuf[k];
        int8_t qh = bmm_q_i8(x * inv);
        float r = x * inv256 - (float)qh * 256.0f;
        int8_t ql = bmm_q_i8(r);
        a0[k] = qh;
        a1[k] = qh;
        a2[k] = ql;
    }
    float b_buf[128 * 64];
    const float *bh = c->b + (size_t)h * 128 * (size_t)L;
    for (int k = 0; k < 128; ++k) {
        const float *row = bh + (size_t)k * (size_t)L + (size_t)st;
        float *dst = b_buf + (size_t)k * 64;
        if (cnt > 0)
            memcpy(dst, row, (size_t)cnt * sizeof(float));
        if (cnt < 64)
            memset(dst + cnt, 0, (size_t)(64 - cnt) * sizeof(float));
    }
    float sinv[64], sinv256[64];
    for (int n = 0; n < 64; ++n) {
        float am = 0.0f;
        if (n < cnt) {
            for (int k = 0; k < 128; ++k) {
                float x = b_buf[(size_t)k * 64 + n];
                float ax = x < 0.0f ? -x : x;
                if (ax > am)
                    am = ax;
            }
        }
        float bs = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        c->sb[h * 64 + n] = bs;
        sinv[n] = bi;
        sinv256[n] = bi * 256.0f;
    }
    for (int k = 0; k < 128; ++k) {
        int8_t *r0 = c->bq + (((size_t)(3 * h + 0) * 128 + k) * 64);
        int8_t *r1 = c->bq + (((size_t)(3 * h + 1) * 128 + k) * 64);
        int8_t *r2 = c->bq + (((size_t)(3 * h + 2) * 128 + k) * 64);
        const float *brow = b_buf + (size_t)k * 64;
        for (int n = 0; n < 64; ++n) {
            float x = brow[n];
            if (x == 0.0f) {
                r0[n] = 0;
                r1[n] = 0;
                r2[n] = 0;
            } else {
                int8_t qh = bmm_q_i8(x * sinv[n]);
                float r = x * sinv256[n] - (float)qh * 256.0f;
                int8_t ql = bmm_q_i8(r);
                r0[n] = qh;
                r1[n] = ql;
                r2[n] = qh;
            }
        }
    }
}

static int bmm_long_qk(s600_ctx *ctx, int L, const float *a, const float *b,
                       float *c)
{
    s600__tae_bmm_init_static();
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    struct long_qk_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.L = L;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    void *bufs[3];
    bufs[0] = g_lbq_dev;
    bufs[1] = g_laq_dev;
    bufs[2] = g_lcq_dev;
    size_t aq_bytes = (size_t)BMM_SLOTS * 16 * 128;
    size_t bq_bytes = (size_t)BMM_SLOTS * 128 * 64;
    for (int st = 0; st < L; st += 64) {
        int cnt = L - st;
        if (cnt > 64)
            cnt = 64;
        qc.st = st;
        qc.cnt = cnt;
        s600__tae_parallel_for(&qc, BMM_HEADS, long_qk_head);
        memcpy(g_laq_dev, g_laq, aq_bytes);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                               BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
        for (int h = 0; h < BMM_HEADS; ++h) {
            float o0[64], o1[64], o2[64];
            int8_t *dummy = NULL;
            (void)dummy;
            const float *cq = (const float *)g_lcq_dev;
            size_t base0 = (size_t)(3 * h + 0) * 16 * 64;
            size_t base1 = (size_t)(3 * h + 1) * 16 * 64;
            size_t base2 = (size_t)(3 * h + 2) * 16 * 64;
            memcpy(o0, cq + base0, (size_t)cnt * sizeof(float));
            memcpy(o1, cq + base1, (size_t)cnt * sizeof(float));
            memcpy(o2, cq + base2, (size_t)cnt * sizeof(float));
            float *dst = c + (size_t)h * (size_t)L + (size_t)st;
            float sa = g_long_sa[h];
            for (int n = 0; n < cnt; ++n) {
                float acc = 65536.0f * o0[n] +
                            256.0f * (o1[n] + o2[n]);
                dst[n] = acc * (sa * g_long_sb[h * 64 + n]);
            }
        }
    }
    return 0;
}

struct long_pv_ctx {
    const float *a; /* (16, 1, L) P */
    const float *b; /* (16, L, 128) V */
    int L, st, cnt;
    int8_t *aq; /* (48, 16, 64) */
    int8_t *bq; /* (48, 64, 128) */
    float *sa;  /* 16 */
    float *sb;  /* 16 * 128 */
};

static void long_pv_head(void *vctx, int h)
{
    struct long_pv_ctx *c = (struct long_pv_ctx *)vctx;
    const int L = c->L, st = c->st, cnt = c->cnt;
    const float *prow = c->a + (size_t)h * (size_t)L + (size_t)st;
    float pbuf[64];
    memcpy(pbuf, prow, (size_t)cnt * sizeof(float));
    float am = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        float x = pbuf[k], ax = x < 0.0f ? -x : x;
        if (ax > am)
            am = ax;
    }
    float s = am > 0.0f ? am / BMM_SMAX : 1.0f;
    float inv = 1.0f / (256.0f * s);
    float inv256 = inv * 256.0f;
    c->sa[h] = s;
    int8_t *a0 = c->aq + ((size_t)(3 * h + 0) * 16) * 64;
    int8_t *a1 = c->aq + ((size_t)(3 * h + 1) * 16) * 64;
    int8_t *a2 = c->aq + ((size_t)(3 * h + 2) * 16) * 64;
    for (int k = 0; k < 64; ++k) {
        float x = k < cnt ? pbuf[k] : 0.0f;
        int8_t qh = bmm_q_i8(x * inv);
        float r = x * inv256 - (float)qh * 256.0f;
        int8_t ql = bmm_q_i8(r);
        a0[k] = qh;
        a1[k] = qh;
        a2[k] = ql;
    }
    const float *bh = c->b + (size_t)h * (size_t)L * 128;
    float b_buf[64 * 128];
    for (int k = 0; k < 64; ++k) {
        float *dst = b_buf + (size_t)k * 128;
        if (k < cnt)
            memcpy(dst, bh + (size_t)(st + k) * 128,
                   128 * sizeof(float));
        else
            memset(dst, 0, 128 * sizeof(float));
    }
    float sinv[128], sinv256[128];
    for (int d = 0; d < 128; ++d) {
        float bm = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float x = b_buf[(size_t)k * 128 + d];
            float ax = x < 0.0f ? -x : x;
            if (ax > bm)
                bm = ax;
        }
        float bs = bm > 0.0f ? bm / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        c->sb[h * 128 + d] = bs;
        sinv[d] = bi;
        sinv256[d] = bi * 256.0f;
    }
    for (int k = 0; k < 64; ++k) {
        int8_t *r0 = c->bq + (((size_t)(3 * h + 0) * 64 + k) * 128);
        int8_t *r1 = c->bq + (((size_t)(3 * h + 1) * 64 + k) * 128);
        int8_t *r2 = c->bq + (((size_t)(3 * h + 2) * 64 + k) * 128);
        const float *brow = b_buf + (size_t)k * 128;
        if (k >= cnt) {
            memset(r0, 0, 128);
            memset(r1, 0, 128);
            memset(r2, 0, 128);
            continue;
        }
        for (int d = 0; d < 128; ++d) {
            float x = brow[d];
            int8_t qh = bmm_q_i8(x * sinv[d]);
            float r = x * sinv256[d] - (float)qh * 256.0f;
            int8_t ql = bmm_q_i8(r);
            r0[d] = qh;
            r1[d] = ql;
            r2[d] = qh;
        }
    }
}

static int bmm_long_pv(s600_ctx *ctx, int L, const float *a, const float *b,
                       float *c)
{
    s600__tae_bmm_init_static();
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    struct long_pv_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.L = L;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    void *bufs[3];
    bufs[0] = g_lbq_dev;
    bufs[1] = g_laq_dev;
    bufs[2] = g_lcq_dev;
    size_t aq_bytes = (size_t)BMM_SLOTS * 16 * 64;
    size_t bq_bytes = (size_t)BMM_SLOTS * 64 * 128;
    memset(g_long_pv_acc, 0, sizeof(g_long_pv_acc));
    for (int st = 0; st < L; st += 64) {
        int cnt = L - st;
        if (cnt > 64)
            cnt = 64;
        qc.st = st;
        qc.cnt = cnt;
        s600__tae_parallel_for(&qc, BMM_HEADS, long_pv_head);
        memcpy(g_laq_dev, g_laq, aq_bytes);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                               BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
        const float *cq = (const float *)g_lcq_dev;
        for (int h = 0; h < BMM_HEADS; ++h) {
            float o0[128], o1[128], o2[128];
            size_t base0 = (size_t)(3 * h + 0) * 16 * 128;
            size_t base1 = (size_t)(3 * h + 1) * 16 * 128;
            size_t base2 = (size_t)(3 * h + 2) * 16 * 128;
            memcpy(o0, cq + base0, 128 * sizeof(float));
            memcpy(o1, cq + base1, 128 * sizeof(float));
            memcpy(o2, cq + base2, 128 * sizeof(float));
            float *acc = g_long_pv_acc + (size_t)h * 128;
            float sa = g_long_sa[h];
            for (int d = 0; d < 128; ++d) {
                float part = (65536.0f * o0[d] +
                              256.0f * (o1[d] + o2[d])) *
                             (sa * g_long_sb[h * 128 + d]);
                acc[d] += part;
            }
        }
    }
    memcpy(c, g_long_pv_acc, sizeof(g_long_pv_acc));
    return 0;
}


/* GQA fast path: Qwen3 expands 8 KV heads to 16 Q heads as adjacent
 * identical pairs (heads 2g and 2g+1 share K/V, like HF repeat_kv).
 * When a cheap full memcmp confirms the pairs are identical, row 0 and
 * row 1 of one slot carry the two Q heads of group g, freeing half the
 * 48 slots for a second 64-key chunk: 128 keys per launch. */
/* Parallel pair check: on flag-0 device memory a full paired scan is memory
 * bound; 8 independent pair comparisons scale much better than one thread
 * (L=128: ~1.0ms serial -> ~0.3ms; L=2048: ~16ms -> ~2.3ms).  For unpaired
 * data each memcmp still fails on the first differing byte. */
struct bmm_pair_ctx {
    const float *b;
    size_t block_elems;
    int diff[8];
};

static void bmm_pair_task(void *vctx, int g)
{
    struct bmm_pair_ctx *c = (struct bmm_pair_ctx *)vctx;
    size_t bytes = c->block_elems * sizeof(float);
    c->diff[g] = memcmp(c->b + (size_t)(2 * g) * c->block_elems,
                        c->b + (size_t)(2 * g + 1) * c->block_elems,
                        bytes) != 0;
}

static int bmm_pairs_equal(const float *b, size_t block_elems)
{
    struct bmm_pair_ctx pc;
    pc.b = b;
    pc.block_elems = block_elems;
    for (int g = 0; g < 8; ++g)
        pc.diff[g] = 0;
    s600__tae_parallel_for(&pc, 8, bmm_pair_task);
    for (int g = 0; g < 8; ++g)
        if (pc.diff[g])
            return 0;
    return 1;
}

struct gqa_qk_ctx {
    const float *b; /* (16, 128, L) */
    int L, st, cnt0, cnt1;
    int8_t *bq;
    float *sb; /* 2 chunks * 8 groups * 64 */
};

static void gqa_qk_b(void *vctx, int idx)
{
    struct gqa_qk_ctx *c = (struct gqa_qk_ctx *)vctx;
    int ci = idx / 8, g = idx % 8;
    int cnt = ci == 0 ? c->cnt0 : c->cnt1;
    if (cnt <= 0)
        return;
    int L = c->L, st = c->st + ci * 64;
    const float *bh = c->b + (size_t)(2 * g) * 128 * (size_t)L;
    float b_buf[128 * 64];
    for (int k = 0; k < 128; ++k) {
        const float *row = bh + (size_t)k * (size_t)L + (size_t)st;
        float *dst = b_buf + (size_t)k * 64;
        memcpy(dst, row, (size_t)cnt * sizeof(float));
        if (cnt < 64)
            memset(dst + cnt, 0, (size_t)(64 - cnt) * sizeof(float));
    }
    float sinv[64], sinv256[64];
    float *sb = c->sb + (size_t)idx * 64;
    for (int n = 0; n < 64; ++n) {
        float am = 0.0f;
        if (n < cnt) {
            for (int k = 0; k < 128; ++k) {
                float x = b_buf[(size_t)k * 64 + n];
                float ax = x < 0.0f ? -x : x;
                if (ax > am)
                    am = ax;
            }
        }
        float bs = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        sb[n] = bs;
        sinv[n] = bi;
        sinv256[n] = bi * 256.0f;
    }
    int base_slot = ci * 24 + g * 3;
    for (int k = 0; k < 128; ++k) {
        int8_t *r0 = c->bq + (((size_t)(base_slot + 0) * 128 + k) * 64);
        int8_t *r1 = c->bq + (((size_t)(base_slot + 1) * 128 + k) * 64);
        int8_t *r2 = c->bq + (((size_t)(base_slot + 2) * 128 + k) * 64);
        const float *brow = b_buf + (size_t)k * 64;
        for (int n = 0; n < 64; ++n) {
            float x = brow[n];
            if (x == 0.0f) {
                r0[n] = 0;
                r1[n] = 0;
                r2[n] = 0;
            } else {
                int8_t qh = bmm_q_i8(x * sinv[n]);
                float r = x * sinv256[n] - (float)qh * 256.0f;
                int8_t ql = bmm_q_i8(r);
                r0[n] = qh;
                r1[n] = ql;
                r2[n] = qh;
            }
        }
    }
}

/* Quantize all 16 Q heads into A rows 0/1 of the GQA slot layout.  A is
 * staged with one bulk memcpy per head and quantized once; the previous
 * version re-read every qrow element from (possibly non-cacheable flag-0)
 * device memory up to 7 times in the calling thread. */
static void gqa_qk_prepare_a(const float *a)
{
    for (int h = 0; h < BMM_HEADS; ++h) {
        float qbuf[128];
        int8_t qh[128], ql[128];
        memcpy(qbuf, a + (size_t)h * 128, sizeof(qbuf));
        float amax = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float x = qbuf[k], ax = x < 0.0f ? -x : x;
            if (ax > amax)
                amax = ax;
        }
        float s = amax > 0.0f ? amax / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        float inv256 = inv * 256.0f;
        g_long_sa[h] = s;
        for (int k = 0; k < 128; ++k) {
            float x = qbuf[k];
            int8_t hq = bmm_q_i8(x * inv);
            qh[k] = hq;
            ql[k] = bmm_q_i8(x * inv256 - (float)hq * 256.0f);
        }
        int g = h / 2, r = h % 2;
        for (int ci = 0; ci < 2; ++ci) {
            int base = ci * 24 + g * 3;
            for (int t = 0; t < 3; ++t) {
                int8_t *dst =
                    g_laq + (((size_t)(base + t) * 16 + r) * 128);
                memcpy(dst, t == 2 ? ql : qh, 128);
            }
        }
    }
}

static int bmm_long_qk_gqa(s600_ctx *ctx, int L, const float *a,
                           const float *b, float *c)
{
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    size_t aq_bytes = (size_t)BMM_SLOTS * 16 * 128;
    size_t bq_bytes = (size_t)BMM_SLOTS * 128 * 64;
    /* A rows 0/1: group g's two Q heads; slots ci*24 + g*3 + t. */
    gqa_qk_prepare_a(a);
    memcpy(g_laq_dev, g_laq, aq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    struct gqa_qk_ctx qc;
    qc.b = b;
    qc.L = L;
    qc.bq = g_lbq;
    qc.sb = g_long_sb;
    void *bufs[3];
    bufs[0] = g_lbq_dev;
    bufs[1] = g_laq_dev;
    bufs[2] = g_lcq_dev;
    const float *cq = (const float *)g_lcq_dev;
    for (int st = 0; st < L; st += 128) {
        qc.st = st;
        qc.cnt0 = L - st > 64 ? 64 : L - st;
        qc.cnt1 = L - st - 64 > 0 ? (L - st - 64 > 64 ? 64 : L - st - 64) : 0;
        s600__tae_parallel_for(&qc, 16, gqa_qk_b);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
        for (int ci = 0; ci < 2; ++ci) {
            int cnt = ci == 0 ? qc.cnt0 : qc.cnt1;
            if (cnt <= 0)
                continue;
            for (int g = 0; g < 8; ++g) {
                int base_slot = ci * 24 + g * 3;
                for (int r = 0; r < 2; ++r) {
                    int h = 2 * g + r;
                    float o0[64], o1[64], o2[64];
                    size_t roff = (size_t)r * 64;
                    memcpy(o0, cq + ((size_t)(base_slot + 0) * 16 * 64) + roff,
                           (size_t)cnt * sizeof(float));
                    memcpy(o1, cq + ((size_t)(base_slot + 1) * 16 * 64) + roff,
                           (size_t)cnt * sizeof(float));
                    memcpy(o2, cq + ((size_t)(base_slot + 2) * 16 * 64) + roff,
                           (size_t)cnt * sizeof(float));
                    float *dst = c + (size_t)h * (size_t)L + st + ci * 64;
                    float sa = g_long_sa[h];
                    const float *sb = g_long_sb + (size_t)(ci * 8 + g) * 64;
                    for (int n = 0; n < cnt; ++n) {
                        float acc = 65536.0f * o0[n] +
                                    256.0f * (o1[n] + o2[n]);
                        dst[n] = acc * (sa * sb[n]);
                    }
                }
            }
        }
    }
    return 0;
}

struct gqa_pv_ctx {
    const float *a; /* (16, 1, L) */
    const float *b; /* (16, L, 128) */
    int L, st, cnt0, cnt1;
    int8_t *aq, *bq;
    float *sa; /* 2 * 16 */
    float *sb; /* 2 * 8 * 128 */
};

static void gqa_pv_task(void *vctx, int idx)
{
    struct gqa_pv_ctx *c = (struct gqa_pv_ctx *)vctx;
    int ci = idx / 8, g = idx % 8;
    int cnt = ci == 0 ? c->cnt0 : c->cnt1;
    if (cnt <= 0)
        return;
    int L = c->L, st = c->st + ci * 64;
    int base_slot = ci * 24 + g * 3;
    for (int r = 0; r < 2; ++r) {
        int h = 2 * g + r;
        const float *prow = c->a + (size_t)h * (size_t)L + (size_t)st;
        float pbuf[64];
        int8_t qh[64], ql[64];
        memcpy(pbuf, prow, (size_t)cnt * sizeof(float));
        float am = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float x = pbuf[k], ax = x < 0.0f ? -x : x;
            if (ax > am)
                am = ax;
        }
        float s = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        float inv256 = inv * 256.0f;
        c->sa[ci * 16 + h] = s;
        for (int k = 0; k < cnt; ++k) {
            float x = pbuf[k];
            int8_t hq = bmm_q_i8(x * inv);
            qh[k] = hq;
            ql[k] = bmm_q_i8(x * inv256 - (float)hq * 256.0f);
        }
        if (cnt < 64) {
            memset(qh + cnt, 0, (size_t)(64 - cnt));
            memset(ql + cnt, 0, (size_t)(64 - cnt));
        }
        for (int t = 0; t < 3; ++t) {
            int slot = base_slot + t;
            int8_t *dst = c->aq + (((size_t)slot * 16 + r) * 64);
            memcpy(dst, t == 2 ? ql : qh, 64);
        }
    }
    const float *bh = c->b + (size_t)(2 * g) * (size_t)L * 128;
    float b_buf[64 * 128];
    for (int k = 0; k < 64; ++k) {
        float *dst = b_buf + (size_t)k * 128;
        if (k < cnt)
            memcpy(dst, bh + (size_t)(st + k) * 128, 128 * sizeof(float));
        else
            memset(dst, 0, 128 * sizeof(float));
    }
    float sinv[128], sinv256[128];
    float *sb = c->sb + (size_t)idx * 128;
    for (int d = 0; d < 128; ++d) {
        float bm = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float x = b_buf[(size_t)k * 128 + d];
            float ax = x < 0.0f ? -x : x;
            if (ax > bm)
                bm = ax;
        }
        float bs = bm > 0.0f ? bm / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        sb[d] = bs;
        sinv[d] = bi;
        sinv256[d] = bi * 256.0f;
    }
    for (int k = 0; k < 64; ++k) {
        int8_t *r0 = c->bq + (((size_t)(base_slot + 0) * 64 + k) * 128);
        int8_t *r1 = c->bq + (((size_t)(base_slot + 1) * 64 + k) * 128);
        int8_t *r2 = c->bq + (((size_t)(base_slot + 2) * 64 + k) * 128);
        if (k >= cnt) {
            memset(r0, 0, 128);
            memset(r1, 0, 128);
            memset(r2, 0, 128);
            continue;
        }
        const float *brow = b_buf + (size_t)k * 128;
        for (int d = 0; d < 128; ++d) {
            float x = brow[d];
            int8_t qh = bmm_q_i8(x * sinv[d]);
            float r = x * sinv256[d] - (float)qh * 256.0f;
            int8_t ql = bmm_q_i8(r);
            r0[d] = qh;
            r1[d] = ql;
            r2[d] = qh;
        }
    }
}

static int bmm_long_pv_gqa(s600_ctx *ctx, int L, const float *a,
                           const float *b, float *c)
{
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    size_t aq_bytes = (size_t)BMM_SLOTS * 16 * 64;
    size_t bq_bytes = (size_t)BMM_SLOTS * 64 * 128;
    struct gqa_pv_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.L = L;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    memset(g_long_pv_acc, 0, sizeof(g_long_pv_acc));
    void *bufs[3];
    bufs[0] = g_lbq_dev;
    bufs[1] = g_laq_dev;
    bufs[2] = g_lcq_dev;
    const float *cq = (const float *)g_lcq_dev;
    for (int st = 0; st < L; st += 128) {
        qc.st = st;
        qc.cnt0 = L - st > 64 ? 64 : L - st;
        qc.cnt1 = L - st - 64 > 0 ? (L - st - 64 > 64 ? 64 : L - st - 64) : 0;
        s600__tae_parallel_for(&qc, 16, gqa_pv_task);
        memcpy(g_laq_dev, g_laq, aq_bytes);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                               BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
        for (int ci = 0; ci < 2; ++ci) {
            int cnt = ci == 0 ? qc.cnt0 : qc.cnt1;
            if (cnt <= 0)
                continue;
            for (int g = 0; g < 8; ++g) {
                int base_slot = ci * 24 + g * 3;
                const float *sb = g_long_sb + (size_t)(ci * 8 + g) * 128;
                for (int r = 0; r < 2; ++r) {
                    int h = 2 * g + r;
                    float o0[128], o1[128], o2[128];
                    size_t roff = (size_t)r * 128;
                    memcpy(o0, cq + ((size_t)(base_slot + 0) * 16 * 128) + roff,
                           128 * sizeof(float));
                    memcpy(o1, cq + ((size_t)(base_slot + 1) * 16 * 128) + roff,
                           128 * sizeof(float));
                    memcpy(o2, cq + ((size_t)(base_slot + 2) * 16 * 128) + roff,
                           128 * sizeof(float));
                    float *acc = g_long_pv_acc + (size_t)h * 128;
                    float sa = g_long_sa[ci * 16 + h];
                    for (int d = 0; d < 128; ++d) {
                        float part = (65536.0f * o0[d] +
                                      256.0f * (o1[d] + o2[d])) *
                                     (sa * sb[d]);
                        acc[d] += part;
                    }
                }
            }
        }
    }
    memcpy(c, g_long_pv_acc, sizeof(g_long_pv_acc));
    return 0;
}

/* ------------------------------------------------------------------ */
/* f16 + head-major decode attention (QK^T and PV)                    */
/*                                                                     */
/* K/V caches produced by torchfl are f16 head-major:
 *   base + head * head_stride + key * 128 + dim
 * where head_stride may include the max_seq padding (no contiguous()
 * copy is needed).  QK reads K one 128-element key row at a time and
 * transposes while quantizing; PV reads V rows contiguously.  The Q
 * activation is also accepted as f16, and PV writes f16 directly.     */

static inline float bmm_h2f(uint16_t h)
{
    _Float16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
}

static inline uint16_t bmm_f2h(float f)
{
    _Float16 v = (_Float16)f;
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

struct f16_qk_ctx {
    const uint16_t *k;       /* head0/key0 base */
    size_t head_stride;      /* elements between KV heads (128 in token-major) */
    size_t token_stride;     /* elements between tokens (128 head-major, nkv*128 token-major) */
    int L, st, cnt0, cnt1, nkv;
    int8_t *bq;
    float *sb;               /* (2*8*64) GQA or (16*64) generic */
};

/* One task per (chunk, group): GQA layout, 128 keys/launch. */
static void f16_qk_b_gqa(void *vctx, int idx)
{
    struct f16_qk_ctx *c = (struct f16_qk_ctx *)vctx;
    int ci = idx / 8, g = idx % 8;
    int cnt = ci == 0 ? c->cnt0 : c->cnt1;
    if (cnt <= 0)
        return;
    int keybase = c->st + ci * 64;
    const uint16_t *kh = c->k + (size_t)g * c->head_stride;
    int base_slot = ci * 24 + g * 3;
    int8_t *r0 = c->bq + (size_t)(base_slot + 0) * 128 * 64;
    int8_t *r1 = c->bq + (size_t)(base_slot + 1) * 128 * 64;
    int8_t *r2 = c->bq + (size_t)(base_slot + 2) * 128 * 64;
    float *sb = c->sb + (size_t)idx * 64;
    for (int n = 0; n < 64; ++n) {
        if (n >= cnt) {
            for (int k = 0; k < 128; ++k) {
                r0[(size_t)k * 64 + n] = 0;
                r1[(size_t)k * 64 + n] = 0;
                r2[(size_t)k * 64 + n] = 0;
            }
            sb[n] = 1.0f;
            continue;
        }
        uint16_t hb[128];
        memcpy(hb, kh + (size_t)(keybase + n) * c->token_stride, sizeof(hb));
        float v[128];
        float am = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float x = bmm_h2f(hb[k]);
            v[k] = x;
            float ax = x < 0.0f ? -x : x;
            if (ax > am)
                am = ax;
        }
        float bs = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        float bi256 = bi * 256.0f;
        sb[n] = bs;
        for (int k = 0; k < 128; ++k) {
            float x = v[k];
            int8_t qh = bmm_q_i8(x * bi);
            int8_t ql = bmm_q_i8(x * bi256 - (float)qh * 256.0f);
            r0[(size_t)k * 64 + n] = qh;
            r1[(size_t)k * 64 + n] = ql;
            r2[(size_t)k * 64 + n] = qh;
        }
    }
}

/* One task per head: generic 16-head layout, 64 keys/launch. */
static void f16_qk_b_gen(void *vctx, int h)
{
    struct f16_qk_ctx *c = (struct f16_qk_ctx *)vctx;
    int cnt = c->cnt0;
    const uint16_t *kh = c->k + (size_t)h * c->head_stride;
    int base_slot = 3 * h;
    int8_t *r0 = c->bq + (size_t)(base_slot + 0) * 128 * 64;
    int8_t *r1 = c->bq + (size_t)(base_slot + 1) * 128 * 64;
    int8_t *r2 = c->bq + (size_t)(base_slot + 2) * 128 * 64;
    float *sb = c->sb + (size_t)h * 64;
    for (int n = 0; n < 64; ++n) {
        if (n >= cnt) {
            for (int k = 0; k < 128; ++k) {
                r0[(size_t)k * 64 + n] = 0;
                r1[(size_t)k * 64 + n] = 0;
                r2[(size_t)k * 64 + n] = 0;
            }
            sb[n] = 1.0f;
            continue;
        }
        uint16_t hb[128];
        memcpy(hb, kh + (size_t)(c->st + n) * c->token_stride, sizeof(hb));
        float v[128];
        float am = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float x = bmm_h2f(hb[k]);
            v[k] = x;
            float ax = x < 0.0f ? -x : x;
            if (ax > am)
                am = ax;
        }
        float bs = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        float bi256 = bi * 256.0f;
        sb[n] = bs;
        for (int k = 0; k < 128; ++k) {
            float x = v[k];
            int8_t qh = bmm_q_i8(x * bi);
            int8_t ql = bmm_q_i8(x * bi256 - (float)qh * 256.0f);
            r0[(size_t)k * 64 + n] = qh;
            r1[(size_t)k * 64 + n] = ql;
            r2[(size_t)k * 64 + n] = qh;
        }
    }
}

static void f16_qk_prepare_a(const uint16_t *q, int gqa, float scale,
                             int two_chunks)
{
    for (int h = 0; h < BMM_HEADS; ++h) {
        uint16_t hb[128];
        int8_t qh[128], ql[128];
        memcpy(hb, q + (size_t)h * 128, sizeof(hb));
        float v[128];
        float amax = 0.0f;
        for (int k = 0; k < 128; ++k) {
            /* Fold scale into A before amax/int8 quantization, matching the
             * f32 path (qf = q.float() * scale) so both paths quantize the
             * same f32 values. */
            float x = bmm_h2f(hb[k]) * scale;
            v[k] = x;
            float ax = x < 0.0f ? -x : x;
            if (ax > amax)
                amax = ax;
        }
        float s = amax > 0.0f ? amax / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        float inv256 = inv * 256.0f;
        g_long_sa[h] = s;
        for (int k = 0; k < 128; ++k) {
            float x = v[k];
            int8_t hq = bmm_q_i8(x * inv);
            qh[k] = hq;
            ql[k] = bmm_q_i8(x * inv256 - (float)hq * 256.0f);
        }
        if (gqa) {
            int g = h / 2, r = h % 2;
            for (int ci = 0; ci < (two_chunks ? 2 : 1); ++ci) {
                int base = ci * 24 + g * 3;
                for (int t = 0; t < 3; ++t) {
                    int8_t *dst =
                        g_laq + (((size_t)(base + t) * 16 + r) * 128);
                    memcpy(dst, t == 2 ? ql : qh, 128);
                }
            }
        } else {
            for (int t = 0; t < 3; ++t) {
                int8_t *dst = g_laq + ((size_t)(3 * h + t) * 16) * 128;
                memcpy(dst, t == 2 ? ql : qh, 128);
            }
        }
    }
}

/* Combine one launched QK chunk from g_lcq_dev into scores[16, L]. */
static void f16_qk_combine_chunk(int L, int st, int cnt0, int cnt1, int gqa,
                                 float *scores, int out_stride)
{
    const float *cq = (const float *)g_lcq_dev;
    if (gqa) {
        for (int ci = 0; ci < 2; ++ci) {
            int cnt = ci == 0 ? cnt0 : cnt1;
            if (cnt <= 0)
                continue;
            int keybase = st + ci * 64;
            for (int g = 0; g < 8; ++g) {
                int base_slot = ci * 24 + g * 3;
                const float *sb = g_long_sb + (size_t)(ci * 8 + g) * 64;
                for (int r = 0; r < 2; ++r) {
                    int h = 2 * g + r;
                    float o0[64], o1[64], o2[64], tmp[64];
                    size_t roff = (size_t)r * 64;
                    memcpy(o0,
                           cq + ((size_t)(base_slot + 0) * 16 * 64) + roff,
                           (size_t)cnt * sizeof(float));
                    memcpy(o1,
                           cq + ((size_t)(base_slot + 1) * 16 * 64) + roff,
                           (size_t)cnt * sizeof(float));
                    memcpy(o2,
                           cq + ((size_t)(base_slot + 2) * 16 * 64) + roff,
                           (size_t)cnt * sizeof(float));
                    float sa = g_long_sa[h];
                    for (int n = 0; n < cnt; ++n) {
                        float acc = 65536.0f * o0[n] +
                                    256.0f * (o1[n] + o2[n]);
                        tmp[n] = acc * (sa * sb[n]);
                    }
                    memcpy(scores + (size_t)h * (size_t)out_stride + keybase,
                           tmp, (size_t)cnt * sizeof(float));
                }
            }
        }
    } else {
        for (int h = 0; h < 16; ++h) {
            int base_slot = 3 * h;
            float o0[64], o1[64], o2[64], tmp[64];
            memcpy(o0, cq + (size_t)(base_slot + 0) * 16 * 64,
                   (size_t)cnt0 * sizeof(float));
            memcpy(o1, cq + (size_t)(base_slot + 1) * 16 * 64,
                   (size_t)cnt0 * sizeof(float));
            memcpy(o2, cq + (size_t)(base_slot + 2) * 16 * 64,
                   (size_t)cnt0 * sizeof(float));
            const float *sb = g_long_sb + (size_t)h * 64;
            float sa = g_long_sa[h];
            for (int n = 0; n < cnt0; ++n) {
                float acc =
                    65536.0f * o0[n] + 256.0f * (o1[n] + o2[n]);
                tmp[n] = acc * (sa * sb[n]);
            }
            memcpy(scores + (size_t)h * (size_t)out_stride + st, tmp,
                   (size_t)cnt0 * sizeof(float));
        }
    }
}

/* Prepare A and one B chunk and launch QK (single-launch shapes only). */
static int f16_qk_start(s600_ctx *ctx, s600_stream *stream, int L,
                        const uint16_t *q_f16, const uint16_t *k_f16,
                        int n_kv_heads, size_t k_head_stride, float scale,
                        int token_major)
{
    if (!ctx || L < 1 || !q_f16 || !k_f16 ||
        (n_kv_heads != 8 && n_kv_heads != 16) ||
        (token_major ? k_head_stride != 128
                     : k_head_stride < (size_t)L * 128))
        return -1;
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    int gqa = n_kv_heads == 8;
    int single = gqa && L <= 64;
    size_t ns = single ? 24u : (size_t)BMM_SLOTS;
    f16_qk_prepare_a(q_f16, gqa, scale, L > 64);
    size_t aq_bytes = ns * 16 * 128;
    memcpy(g_laq_dev, g_laq, aq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    size_t bq_bytes = ns * 128 * 64;
    struct f16_qk_ctx qc;
    qc.k = k_f16;
    qc.head_stride = k_head_stride;
    qc.token_stride = token_major ? (size_t)n_kv_heads * 128 : 128;
    qc.L = L;
    qc.bq = g_lbq;
    qc.sb = g_long_sb;
    qc.nkv = n_kv_heads;
    void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
    int step = gqa ? 128 : 64;
    if (L > step)
        return -1;
    qc.st = 0;
    qc.cnt0 = L > 64 ? 64 : L;
    qc.cnt1 = gqa && L > 64 ? (L - 64 > 64 ? 64 : L - 64) : 0;
    if (gqa)
        s600__tae_parallel_for(&qc, single ? 8 : 16, f16_qk_b_gqa);
    else
        s600__tae_parallel_for(&qc, 16, f16_qk_b_gen);
    memcpy(g_lbq_dev, g_lbq, bq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                           BPU_MEM_CLEAN);
    if (stream) {
        if (s600_run_ext_async(stream, ks->kernel, bufs, 3, 0ull,
                               (1ull << 2)) != 0)
            return -2;
    } else {
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
    }
    return 0;
}

static int s600_tae_bmm_f16_qk_impl(s600_ctx *ctx, int L,
                                    const uint16_t *q_f16,
                                    const uint16_t *k_f16, int n_kv_heads,
                                    size_t k_head_stride, float scale,
                                    float *scores, int token_major,
                                    int out_stride)
{
    if (out_stride < L)
        out_stride = L;
    if (!ctx || L < 1 || !q_f16 || !k_f16 || !scores ||
        (n_kv_heads != 8 && n_kv_heads != 16) ||
        (token_major ? k_head_stride != 128
                     : k_head_stride < (size_t)L * 128))
        return -1;
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    int gqa = n_kv_heads == 8;
    int single = gqa && L <= 64;
    size_t ns = single ? 24u : (size_t)BMM_SLOTS;
    f16_qk_prepare_a(q_f16, gqa, scale, L > 64);
    size_t aq_bytes = ns * 16 * 128;
    memcpy(g_laq_dev, g_laq, aq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    size_t bq_bytes = ns * 128 * 64;
    struct f16_qk_ctx qc;
    qc.k = k_f16;
    qc.head_stride = k_head_stride;
    qc.token_stride = token_major ? (size_t)n_kv_heads * 128 : 128;
    qc.L = L;
    qc.bq = g_lbq;
    qc.sb = g_long_sb;
    qc.nkv = n_kv_heads;
    void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
    int step = gqa ? 128 : 64;
    for (int st = 0; st < L; st += step) {
        qc.st = st;
        qc.cnt0 = L - st > 64 ? 64 : L - st;
        qc.cnt1 = gqa && (L - st - 64 > 0)
                      ? (L - st - 64 > 64 ? 64 : L - st - 64)
                      : 0;
        if (gqa)
            s600__tae_parallel_for(&qc, single ? 8 : 16, f16_qk_b_gqa);
        else
            s600__tae_parallel_for(&qc, 16, f16_qk_b_gen);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
        f16_qk_combine_chunk(L, st, qc.cnt0, qc.cnt1, gqa, scores,
                             out_stride);
    }
    return 0;
}

struct f16_pv_ctx {
    const float *p;          /* [16, L] probs */
    const uint16_t *v;       /* head0/key0 base */
    size_t head_stride;
    size_t token_stride;
    int L, st, cnt0, cnt1, nkv;
    int p_stride; /* probs row stride (>= L, e.g. Lpad) */
    int8_t *aq, *bq;
    float *sa, *sb;
};

static void f16_pv_task_gqa(void *vctx, int idx)
{
    struct f16_pv_ctx *c = (struct f16_pv_ctx *)vctx;
    int ci = idx / 8, g = idx % 8;
    int cnt = ci == 0 ? c->cnt0 : c->cnt1;
    if (cnt <= 0)
        return;
    int L = c->L, st = c->st + ci * 64;
    int base_slot = ci * 24 + g * 3;
    for (int r = 0; r < 2; ++r) {
        int h = 2 * g + r;
        const float *prow =
            c->p + (size_t)h * (size_t)(c->p_stride ? c->p_stride : L) +
            (size_t)st;
        float pbuf[64];
        int8_t qh[64], ql[64];
        memcpy(pbuf, prow, (size_t)cnt * sizeof(float));
        float am = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float x = pbuf[k], ax = x < 0.0f ? -x : x;
            if (ax > am)
                am = ax;
        }
        float s = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        float inv256 = inv * 256.0f;
        c->sa[ci * 16 + h] = s;
        for (int k = 0; k < cnt; ++k) {
            float x = pbuf[k];
            int8_t hq = bmm_q_i8(x * inv);
            qh[k] = hq;
            ql[k] = bmm_q_i8(x * inv256 - (float)hq * 256.0f);
        }
        if (cnt < 64) {
            memset(qh + cnt, 0, (size_t)(64 - cnt));
            memset(ql + cnt, 0, (size_t)(64 - cnt));
        }
        for (int t = 0; t < 3; ++t) {
            int slot = base_slot + t;
            int8_t *dst = c->aq + (((size_t)slot * 16 + r) * 64);
            memcpy(dst, t == 2 ? ql : qh, 64);
        }
    }
    const uint16_t *vh = c->v + (size_t)g * c->head_stride;
    float b_buf[64 * 128];
    for (int k = 0; k < 64; ++k) {
        float *dst = b_buf + (size_t)k * 128;
        if (k < cnt) {
            uint16_t hb[128];
            memcpy(hb, vh + (size_t)(st + k) * c->token_stride, sizeof(hb));
            for (int d = 0; d < 128; ++d)
                dst[d] = bmm_h2f(hb[d]);
        } else {
            memset(dst, 0, 128 * sizeof(float));
        }
    }
    float sinv[128], sinv256[128];
    float *sb = c->sb + (size_t)idx * 128;
    for (int d = 0; d < 128; ++d) {
        float bm = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float x = b_buf[(size_t)k * 128 + d];
            float ax = x < 0.0f ? -x : x;
            if (ax > bm)
                bm = ax;
        }
        float bs = bm > 0.0f ? bm / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        sb[d] = bs;
        sinv[d] = bi;
        sinv256[d] = bi * 256.0f;
    }
    for (int k = 0; k < 64; ++k) {
        int8_t *r0 = c->bq + (((size_t)(base_slot + 0) * 64 + k) * 128);
        int8_t *r1 = c->bq + (((size_t)(base_slot + 1) * 64 + k) * 128);
        int8_t *r2 = c->bq + (((size_t)(base_slot + 2) * 64 + k) * 128);
        if (k >= cnt) {
            memset(r0, 0, 128);
            memset(r1, 0, 128);
            memset(r2, 0, 128);
            continue;
        }
        const float *brow = b_buf + (size_t)k * 128;
        for (int d = 0; d < 128; ++d) {
            float x = brow[d];
            int8_t qh = bmm_q_i8(x * sinv[d]);
            float r = x * sinv256[d] - (float)qh * 256.0f;
            int8_t ql = bmm_q_i8(r);
            r0[d] = qh;
            r1[d] = ql;
            r2[d] = qh;
        }
    }
}

static void f16_pv_task_gen(void *vctx, int h)
{
    struct f16_pv_ctx *c = (struct f16_pv_ctx *)vctx;
    int cnt = c->cnt0;
    int L = c->L, st = c->st;
    int base_slot = 3 * h;
    const float *prow =
        c->p + (size_t)h * (size_t)(c->p_stride ? c->p_stride : L) +
        (size_t)st;
    float pbuf[64];
    int8_t qh[64], ql[64];
    memcpy(pbuf, prow, (size_t)cnt * sizeof(float));
    float am = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        float x = pbuf[k], ax = x < 0.0f ? -x : x;
        if (ax > am)
            am = ax;
    }
    float s = am > 0.0f ? am / BMM_SMAX : 1.0f;
    float inv = 1.0f / (256.0f * s);
    float inv256 = inv * 256.0f;
    c->sa[h] = s;
    for (int k = 0; k < cnt; ++k) {
        float x = pbuf[k];
        int8_t hq = bmm_q_i8(x * inv);
        qh[k] = hq;
        ql[k] = bmm_q_i8(x * inv256 - (float)hq * 256.0f);
    }
    if (cnt < 64) {
        memset(qh + cnt, 0, (size_t)(64 - cnt));
        memset(ql + cnt, 0, (size_t)(64 - cnt));
    }
    for (int t = 0; t < 3; ++t) {
        int8_t *dst = c->aq + (((size_t)(base_slot + t) * 16) * 64);
        memcpy(dst, t == 2 ? ql : qh, 64);
    }
    const uint16_t *vh = c->v + (size_t)h * c->head_stride;
    float b_buf[64 * 128];
    for (int k = 0; k < 64; ++k) {
        float *dst = b_buf + (size_t)k * 128;
        if (k < cnt) {
            uint16_t hb[128];
            memcpy(hb, vh + (size_t)(st + k) * c->token_stride, sizeof(hb));
            for (int d = 0; d < 128; ++d)
                dst[d] = bmm_h2f(hb[d]);
        } else {
            memset(dst, 0, 128 * sizeof(float));
        }
    }
    float sinv[128], sinv256[128];
    float *sb = c->sb + (size_t)h * 128;
    for (int d = 0; d < 128; ++d) {
        float bm = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float x = b_buf[(size_t)k * 128 + d];
            float ax = x < 0.0f ? -x : x;
            if (ax > bm)
                bm = ax;
        }
        float bs = bm > 0.0f ? bm / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        sb[d] = bs;
        sinv[d] = bi;
        sinv256[d] = bi * 256.0f;
    }
    for (int k = 0; k < 64; ++k) {
        int8_t *r0 = c->bq + (((size_t)(base_slot + 0) * 64 + k) * 128);
        int8_t *r1 = c->bq + (((size_t)(base_slot + 1) * 64 + k) * 128);
        int8_t *r2 = c->bq + (((size_t)(base_slot + 2) * 64 + k) * 128);
        if (k >= cnt) {
            memset(r0, 0, 128);
            memset(r1, 0, 128);
            memset(r2, 0, 128);
            continue;
        }
        const float *brow = b_buf + (size_t)k * 128;
        for (int d = 0; d < 128; ++d) {
            float x = brow[d];
            int8_t hqh = bmm_q_i8(x * sinv[d]);
            float r = x * sinv256[d] - (float)hqh * 256.0f;
            int8_t ql = bmm_q_i8(r);
            r0[d] = hqh;
            r1[d] = ql;
            r2[d] = hqh;
        }
    }
}

/* Accumulate one launched PV chunk from g_lcq_dev into acc[16,128]. */
static void f16_pv_combine_chunk(float *acc, int gqa, int cnt0, int cnt1)
{
    const float *cq = (const float *)g_lcq_dev;
    if (gqa) {
        for (int ci = 0; ci < 2; ++ci) {
            int cnt = ci == 0 ? cnt0 : cnt1;
            if (cnt <= 0)
                continue;
            for (int g = 0; g < 8; ++g) {
                int base_slot = ci * 24 + g * 3;
                const float *sb = g_long_sb + (size_t)(ci * 8 + g) * 128;
                for (int r = 0; r < 2; ++r) {
                    int h = 2 * g + r;
                    float o0[128], o1[128], o2[128];
                    size_t roff = (size_t)r * 128;
                    memcpy(o0,
                           cq + ((size_t)(base_slot + 0) * 16 * 128) + roff,
                           128 * sizeof(float));
                    memcpy(o1,
                           cq + ((size_t)(base_slot + 1) * 16 * 128) + roff,
                           128 * sizeof(float));
                    memcpy(o2,
                           cq + ((size_t)(base_slot + 2) * 16 * 128) + roff,
                           128 * sizeof(float));
                    float *dst = acc + (size_t)h * 128;
                    float sa = g_long_sa[ci * 16 + h];
                    for (int d = 0; d < 128; ++d) {
                        float part =
                            (65536.0f * o0[d] + 256.0f * (o1[d] + o2[d])) *
                            (sa * sb[d]);
                        dst[d] += part;
                    }
                }
            }
        }
    } else {
        for (int h = 0; h < 16; ++h) {
            int base_slot = 3 * h;
            float o0[128], o1[128], o2[128];
            memcpy(o0, cq + (size_t)(base_slot + 0) * 16 * 128,
                   128 * sizeof(float));
            memcpy(o1, cq + (size_t)(base_slot + 1) * 16 * 128,
                   128 * sizeof(float));
            memcpy(o2, cq + (size_t)(base_slot + 2) * 16 * 128,
                   128 * sizeof(float));
            const float *sb = g_long_sb + (size_t)h * 128;
            float *dst = acc + (size_t)h * 128;
            float sa = g_long_sa[h];
            for (int d = 0; d < 128; ++d) {
                float part =
                    (65536.0f * o0[d] + 256.0f * (o1[d] + o2[d])) *
                    (sa * sb[d]);
                dst[d] += part;
            }
        }
    }
}

/* Prepare P and one V chunk and launch PV (single-launch shapes only). */
static int f16_pv_start(s600_ctx *ctx, s600_stream *stream, int L,
                        const float *probs, const uint16_t *v_f16,
                        int n_kv_heads, size_t v_head_stride,
                        int token_major)
{
    if (!ctx || L < 1 || !probs || !v_f16 ||
        (n_kv_heads != 8 && n_kv_heads != 16) ||
        (token_major ? v_head_stride != 128
                     : v_head_stride < (size_t)L * 128))
        return -1;
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    int gqa = n_kv_heads == 8;
    int step = gqa ? 128 : 64;
    if (L > step)
        return -1;
    struct f16_pv_ctx qc;
    qc.p = probs;
    qc.v = v_f16;
    qc.head_stride = v_head_stride;
    qc.token_stride = token_major ? (size_t)n_kv_heads * 128 : 128;
    qc.L = L;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    qc.nkv = n_kv_heads;
    void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
    int single = gqa && L <= 64;
    size_t ns = single ? 24u : (size_t)BMM_SLOTS;
    size_t aq_bytes = ns * 16 * 64;
    size_t bq_bytes = ns * 64 * 128;
    qc.st = 0;
    qc.cnt0 = L > 64 ? 64 : L;
    qc.cnt1 = gqa && L > 64 ? (L - 64 > 64 ? 64 : L - 64) : 0;
    if (gqa)
        s600__tae_parallel_for(&qc, single ? 8 : 16, f16_pv_task_gqa);
    else
        s600__tae_parallel_for(&qc, 16, f16_pv_task_gen);
    memcpy(g_laq_dev, g_laq, aq_bytes);
    memcpy(g_lbq_dev, g_lbq, bq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                           BPU_MEM_CLEAN);
    if (stream) {
        if (s600_run_ext_async(stream, ks->kernel, bufs, 3, 0ull,
                               (1ull << 2)) != 0)
            return -2;
    } else {
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
    }
    return 0;
}

static int s600_tae_bmm_f16_pv_impl(s600_ctx *ctx, int L,
                                    const float *probs, const uint16_t *v_f16,
                                    int n_kv_heads, size_t v_head_stride,
                                    uint16_t *out_f16, float *out_f32,
                                    int token_major, int p_stride)
{
    if (p_stride < L)
        p_stride = L;
    if (!ctx || L < 1 || !probs || !v_f16 || (!out_f16 && !out_f32) ||
        (n_kv_heads != 8 && n_kv_heads != 16) ||
        (token_major ? v_head_stride != 128
                     : v_head_stride < (size_t)L * 128))
        return -1;
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
    if (!ks)
        return -1;
    if (bmm_ensure_long() != 0)
        return -2;
    int gqa = n_kv_heads == 8;
    int step = gqa ? 128 : 64;
    struct f16_pv_ctx qc;
    qc.p = probs;
    qc.v = v_f16;
    qc.head_stride = v_head_stride;
    qc.token_stride = token_major ? (size_t)n_kv_heads * 128 : 128;
    qc.L = L;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    qc.nkv = n_kv_heads;
    qc.p_stride = p_stride;
    float acc[BMM_HEADS * 128];
    memset(acc, 0, sizeof(acc));
    void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
    int single = gqa && L <= 64;
    size_t ns = single ? 24u : (size_t)BMM_SLOTS;
    size_t aq_bytes = ns * 16 * 64;
    size_t bq_bytes = ns * 64 * 128;
    for (int st = 0; st < L; st += step) {
        qc.st = st;
        qc.cnt0 = L - st > 64 ? 64 : L - st;
        qc.cnt1 = gqa && (L - st - 64 > 0)
                      ? (L - st - 64 > 64 ? 64 : L - st - 64)
                      : 0;
        if (gqa)
            s600__tae_parallel_for(&qc, single ? 8 : 16, f16_pv_task_gqa);
        else
            s600__tae_parallel_for(&qc, 16, f16_pv_task_gen);
        memcpy(g_laq_dev, g_laq, aq_bytes);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                               BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2),
                            NULL) != 0)
            return -2;
        f16_pv_combine_chunk(acc, gqa, qc.cnt0, qc.cnt1);
    }
    if (out_f16) {
        uint16_t outbuf[BMM_HEADS * 128];
        for (int i = 0; i < BMM_HEADS * 128; ++i)
            outbuf[i] = bmm_f2h(acc[i]);
        memcpy(out_f16, outbuf, sizeof(outbuf));
    }
    if (out_f32)
        memcpy(out_f32, acc, sizeof(acc));
    return 0;
}

int s600_tae_bmm_f16_qk(s600_ctx *ctx, int L, const uint16_t *q_f16,
                        const uint16_t *k_f16, int n_kv_heads,
                        size_t k_head_stride, float scale, float *scores_f32)
{
    s600__tae_bmm_init_static();
    return s600_tae_bmm_f16_qk_impl(ctx, L, q_f16, k_f16, n_kv_heads,
                                    k_head_stride, scale, scores_f32, 0, L);
}

int s600_tae_bmm_f16_qk_tm(s600_ctx *ctx, int L, const uint16_t *q_f16,
                           const uint16_t *k_tm, int n_kv_heads, float scale,
                           float *scores_f32)
{
    s600__tae_bmm_init_static();
    return s600_tae_bmm_f16_qk_impl(ctx, L, q_f16, k_tm, n_kv_heads, 128,
                                    scale, scores_f32, 1, L);
}

int s600_tae_bmm_f16_pv(s600_ctx *ctx, int L, const float *probs_f32,
                        const uint16_t *v_f16, int n_kv_heads,
                        size_t v_head_stride, uint16_t *out_f16)
{
    s600__tae_bmm_init_static();
    return s600_tae_bmm_f16_pv_impl(ctx, L, probs_f32, v_f16, n_kv_heads,
                                    v_head_stride, out_f16, NULL, 0, L);
}

int s600_tae_bmm_f16_pv_tm(s600_ctx *ctx, int L, const float *probs_f32,
                           const uint16_t *v_tm, int n_kv_heads,
                           uint16_t *out_f16)
{
    s600__tae_bmm_init_static();
    return s600_tae_bmm_f16_pv_impl(ctx, L, probs_f32, v_tm, n_kv_heads, 128,
                                    out_f16, NULL, 1, L);
}

int s600_tae_bmm_f16_pv_f32(s600_ctx *ctx, int L, const float *probs_f32,
                            const uint16_t *v_f16, int n_kv_heads,
                            size_t v_head_stride, float *out_f32)
{
    s600__tae_bmm_init_static();
    return s600_tae_bmm_f16_pv_impl(ctx, L, probs_f32, v_f16, n_kv_heads,
                                    v_head_stride, NULL, out_f32, 0, L);
}

int s600_tae_bmm_f16_pv_f32_tm(s600_ctx *ctx, int L, const float *probs_f32,
                               const uint16_t *v_tm, int n_kv_heads,
                               float *out_f32)
{
    s600__tae_bmm_init_static();
    return s600_tae_bmm_f16_pv_impl(ctx, L, probs_f32, v_tm, n_kv_heads, 128,
                                    NULL, out_f32, 1, L);
}

/* ---- decode device-buffer variants (contract with isa2 masked softmax):
 * QK: q_dev [16,128] f16, k_tm_dev [L,nkv,128] f16 (BPU device);
 *     scores_dev [16,Lpad] f32 (head-major row stride Lpad); CLEANs scores.
 * PV: probs_dev [16,Lpad] f32 (e.g. heads_run output, row stride Lpad);
 *     v_tm_dev [L,nkv,128] f16; out_dev [16,128] f32/f16; CLEANs out.
 * All inputs are cache-invalidated before the host quantizer reads them. */
int s600_tae_bmm_f16_qk_tm_dev(s600_ctx *ctx, int L, int Lpad,
                               const uint16_t *q_f16_dev,
                               const uint16_t *k_tm_dev, int n_kv_heads,
                               float scale, float *scores_dev)
{
    if (!ctx || L < 1 || Lpad < L || !q_f16_dev || !k_tm_dev || !scores_dev)
        return -1;
    if (n_kv_heads != 8 && n_kv_heads != 16)
        return -1;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)q_f16_dev,
                           (uint64_t)(16 * 128 * 2), BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)k_tm_dev,
                           (uint64_t)((size_t)L * n_kv_heads * 128 * 2),
                           BPU_MEM_INVALIDATE);
    s600__tae_bmm_init_static();
    int rc = s600_tae_bmm_f16_qk_impl(ctx, L, q_f16_dev, k_tm_dev, n_kv_heads,
                                      128, scale, scores_dev, 1, Lpad);
    if (rc == 0)
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scores_dev,
                               (uint64_t)(16 * (size_t)Lpad * 4),
                               BPU_MEM_CLEAN);
    return rc;
}

int s600_tae_bmm_f16_pv_tm_dev(s600_ctx *ctx, int L, int Lpad,
                               const float *probs_dev,
                               const uint16_t *v_tm_dev, int n_kv_heads,
                               uint16_t *out_f16_dev)
{
    if (!ctx || L < 1 || Lpad < L || !probs_dev || !v_tm_dev || !out_f16_dev ||
        (n_kv_heads != 8 && n_kv_heads != 16))
        return -1;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)probs_dev,
                           (uint64_t)(16 * (size_t)Lpad * 4),
                           BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)v_tm_dev,
                           (uint64_t)((size_t)L * n_kv_heads * 128 * 2),
                           BPU_MEM_INVALIDATE);
    s600__tae_bmm_init_static();
    int rc = s600_tae_bmm_f16_pv_impl(ctx, L, probs_dev, v_tm_dev, n_kv_heads,
                                      128, out_f16_dev, NULL, 1, Lpad);
    if (rc == 0)
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)out_f16_dev,
                               (uint64_t)(16 * 128 * 2), BPU_MEM_CLEAN);
    return rc;
}

int s600_tae_bmm_f16_pv_f32_tm_dev(s600_ctx *ctx, int L, int Lpad,
                                   const float *probs_dev,
                                   const uint16_t *v_tm_dev, int n_kv_heads,
                                   float *out_f32_dev)
{
    if (!ctx || L < 1 || Lpad < L || !probs_dev || !v_tm_dev || !out_f32_dev ||
        (n_kv_heads != 8 && n_kv_heads != 16))
        return -1;
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)probs_dev,
                           (uint64_t)(16 * (size_t)Lpad * 4),
                           BPU_MEM_INVALIDATE);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)v_tm_dev,
                           (uint64_t)((size_t)L * n_kv_heads * 128 * 2),
                           BPU_MEM_INVALIDATE);
    s600__tae_bmm_init_static();
    int rc = s600_tae_bmm_f16_pv_impl(ctx, L, probs_dev, v_tm_dev, n_kv_heads,
                                      128, NULL, out_f32_dev, 1, Lpad);
    if (rc == 0)
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)out_f32_dev,
                               (uint64_t)(16 * 128 * 4), BPU_MEM_CLEAN);
    return rc;
}

/* ------------------------------------------------------------------ */
/* f16/head-major async plan (submit / finish)                        */
/*                                                                    */
/* Single-launch shapes (generic L<=64, GQA L<=128) enqueue on the     */
/* caller's stream in submit and only sync+combine in finish; longer   */
/* multi-chunk shapes record the arguments in submit and execute       */
/* synchronously in finish.  All f16 plans share the same scratch, so  */
/* at most one plan operation may be pending globally.                 */
/* ------------------------------------------------------------------ */

struct s600_tae_bmm_f16_plan {
    s600_ctx *ctx;
    s600_stream *stream; /* NULL -> synchronous submit */
    int state;           /* 0 idle, 1 single-launch pending, 2 deferred */
    int kind;            /* 1 = QK, 2 = PV */
    int L, nkv, gqa, cnt0, cnt1;
    size_t stride;
    float scale;
    const uint16_t *q_f16;
    const uint16_t *kv_f16;
    const float *probs_f32;
};

static struct s600_tae_bmm_f16_plan *g_f16_plan_pending;

int s600_tae_bmm_f16_plan_create(s600_ctx *ctx, s600_stream *stream,
                                 s600_tae_bmm_f16_plan_t **plan)
{
    if (!ctx || !plan)
        return -1;
    struct s600_tae_bmm_f16_plan *p =
        (struct s600_tae_bmm_f16_plan *)calloc(1, sizeof(*p));
    if (!p)
        return -2;
    p->ctx = ctx;
    p->stream = stream;
    *plan = p;
    return 0;
}

void s600_tae_bmm_f16_plan_destroy(s600_tae_bmm_f16_plan_t *plan)
{
    if (!plan)
        return;
    if (g_f16_plan_pending == plan) {
        if (plan->state == 1 && plan->stream)
            s600_stream_sync(plan->stream);
        g_f16_plan_pending = NULL;
    }
    free(plan);
}

int s600_tae_bmm_f16_qk_submit(s600_tae_bmm_f16_plan_t *plan, int L,
                               const uint16_t *q_f16,
                               const uint16_t *k_f16, int n_kv_heads,
                               size_t k_head_stride, float scale)
{
    if (!plan || !plan->ctx || plan->state || g_f16_plan_pending ||
        L < 1 || !q_f16 || !k_f16 ||
        (n_kv_heads != 8 && n_kv_heads != 16) ||
        k_head_stride < (size_t)L * 128)
        return -1;
    s600__tae_bmm_init_static();
    if (!bmm_find_kernel(16, 128, 64))
        return -1;
    plan->L = L;
    plan->nkv = n_kv_heads;
    plan->gqa = n_kv_heads == 8;
    plan->stride = k_head_stride;
    plan->scale = scale;
    plan->q_f16 = q_f16;
    plan->kv_f16 = k_f16;
    plan->kind = 1;
    int step = plan->gqa ? 128 : 64;
    if (L <= step) {
        plan->cnt0 = L > 64 ? 64 : L;
        plan->cnt1 = plan->gqa && L > 64
                         ? (L - 64 > 64 ? 64 : L - 64)
                         : 0;
        int rc = f16_qk_start(plan->ctx, plan->stream, L, q_f16, k_f16,
                              n_kv_heads, k_head_stride, scale, 0);
        if (rc != 0) {
            plan->kind = 0;
            return rc;
        }
        plan->state = 1;
    } else {
        plan->state = 2;
    }
    g_f16_plan_pending = plan;
    return 0;
}

int s600_tae_bmm_f16_qk_finish(s600_tae_bmm_f16_plan_t *plan,
                               float *scores_f32)
{
    if (!plan || !scores_f32 || plan->kind != 1 || !plan->state)
        return -1;
    int rc = 0;
    if (plan->state == 1) {
        if (plan->stream && s600_stream_sync(plan->stream) != 0) {
            rc = -2;
        } else {
            f16_qk_combine_chunk(plan->L, 0, plan->cnt0, plan->cnt1,
                                 plan->gqa, scores_f32, plan->L);
        }
    } else {
        rc = s600_tae_bmm_f16_qk_impl(plan->ctx, plan->L, plan->q_f16,
                                      plan->kv_f16, plan->nkv, plan->stride,
                                      plan->scale, scores_f32, 0, plan->L);
    }
    if (g_f16_plan_pending == plan)
        g_f16_plan_pending = NULL;
    plan->state = 0;
    plan->kind = 0;
    return rc;
}

int s600_tae_bmm_f16_pv_submit(s600_tae_bmm_f16_plan_t *plan, int L,
                               const float *probs_f32,
                               const uint16_t *v_f16, int n_kv_heads,
                               size_t v_head_stride)
{
    if (!plan || !plan->ctx || plan->state || g_f16_plan_pending ||
        L < 1 || !probs_f32 || !v_f16 ||
        (n_kv_heads != 8 && n_kv_heads != 16) ||
        v_head_stride < (size_t)L * 128)
        return -1;
    s600__tae_bmm_init_static();
    if (!bmm_find_kernel(16, 64, 128))
        return -1;
    plan->L = L;
    plan->nkv = n_kv_heads;
    plan->gqa = n_kv_heads == 8;
    plan->stride = v_head_stride;
    plan->probs_f32 = probs_f32;
    plan->kv_f16 = v_f16;
    plan->kind = 2;
    int step = plan->gqa ? 128 : 64;
    if (L <= step) {
        plan->cnt0 = L > 64 ? 64 : L;
        plan->cnt1 = plan->gqa && L > 64
                         ? (L - 64 > 64 ? 64 : L - 64)
                         : 0;
        int rc = f16_pv_start(plan->ctx, plan->stream, L, probs_f32, v_f16,
                              n_kv_heads, v_head_stride, 0);
        if (rc != 0) {
            plan->kind = 0;
            return rc;
        }
        plan->state = 1;
    } else {
        plan->state = 2;
    }
    g_f16_plan_pending = plan;
    return 0;
}

int s600_tae_bmm_f16_pv_finish(s600_tae_bmm_f16_plan_t *plan,
                               uint16_t *out_f16)
{
    if (!plan || !out_f16 || plan->kind != 2 || !plan->state)
        return -1;
    int rc = 0;
    if (plan->state == 1) {
        if (plan->stream && s600_stream_sync(plan->stream) != 0) {
            rc = -2;
        } else {
            float acc[BMM_HEADS * 128];
            memset(acc, 0, sizeof(acc));
            f16_pv_combine_chunk(acc, plan->gqa, plan->cnt0, plan->cnt1);
            uint16_t outbuf[BMM_HEADS * 128];
            for (int i = 0; i < BMM_HEADS * 128; ++i)
                outbuf[i] = bmm_f2h(acc[i]);
            memcpy(out_f16, outbuf, sizeof(outbuf));
        }
    } else {
        rc = s600_tae_bmm_f16_pv_impl(plan->ctx, plan->L, plan->probs_f32,
                                      plan->kv_f16, plan->nkv, plan->stride,
                                      out_f16, NULL, 0, plan->L);
    }
    if (g_f16_plan_pending == plan)
        g_f16_plan_pending = NULL;
    plan->state = 0;
    plan->kind = 0;
    return rc;
}

/* ------------------------------------------------------------------ */
/* Prefill / arbitrary-M BMM on the existing prefill kernels           */
/*                                                                     */
/* QK: M rows x 128 dims x N keys, kernel (16,128,64), 16-row x 64-key */
/* blocks.  PV: M rows x K keys x 128 dims, kernel (16,64,128), 16-row */
/* x 64-key blocks.  A is quantized per row and per 64-key block (PV), */
/* B per output column, both with 3-term hi/lo; PV accumulates the     */
/* rescaled partial outputs in host f32.  M=1 keeps the decode path.   */
/* ------------------------------------------------------------------ */

struct prefill_qk_a_ctx {
    const void *a; /* f32 (16,M,128) or token-major (M,16,128) f32/f16 */
    int M, m0, rmax;
    int a_tm, a_f16; /* token-major layout / f16 source */
    float q_scale;   /* multiplied into Q before quantization */
    int b24;         /* write A in bmm24 qk_map slot order */
    float *sa;      /* 16 * 16 row scales for this block */
    int8_t *aq;     /* 48 x 16 x 128 */
};

static void prefill_qk_a_task(void *vctx, int h)
{
    struct prefill_qk_a_ctx *c = (struct prefill_qk_a_ctx *)vctx;
    const int M = c->M;
    for (int r = 0; r < 16; ++r) {
        int s0 = c->b24 ? (int)g_b24_qk_slot[3 * h + 0] : 3 * h + 0;
        int s1 = c->b24 ? (int)g_b24_qk_slot[3 * h + 1] : 3 * h + 1;
        int s2 = c->b24 ? (int)g_b24_qk_slot[3 * h + 2] : 3 * h + 2;
        int8_t *d0 = c->aq + (((size_t)s0 * 16 + r) * 128);
        int8_t *d1 = c->aq + (((size_t)s1 * 16 + r) * 128);
        int8_t *d2 = c->aq + (((size_t)s2 * 16 + r) * 128);
        if (r >= c->rmax) {
            memset(d0, 0, 128);
            memset(d1, 0, 128);
            memset(d2, 0, 128);
            c->sa[h * 16 + r] = 1.0f;
            continue;
        }
        float qbuf[128];
        int8_t qh[128], ql[128];
        const int rrow = c->m0 + r;
        if (!c->a_tm && !c->a_f16 && c->q_scale == 1.0f) {
            memcpy(qbuf,
                   (const float *)c->a +
                       ((size_t)h * (size_t)M + (size_t)rrow) * 128,
                   sizeof(qbuf));
        } else {
            for (int k = 0; k < 128; ++k) {
                size_t idx = c->a_tm
                                 ? (((size_t)rrow * 16 + (size_t)h) * 128 +
                                    (size_t)k)
                                 : (((size_t)h * (size_t)M + (size_t)rrow) *
                                        128 +
                                    (size_t)k);
                float x = c->a_f16 ? bmm_h2f(((const uint16_t *)c->a)[idx])
                                   : ((const float *)c->a)[idx];
                if (c->q_scale != 1.0f)
                    x *= c->q_scale;
                qbuf[k] = x;
            }
        }
        float amax = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float x = qbuf[k], ax = x < 0.0f ? -x : x;
            if (ax > amax)
                amax = ax;
        }
        float s = amax > 0.0f ? amax / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        float inv256 = inv * 256.0f;
        c->sa[h * 16 + r] = s;
        for (int k = 0; k < 128; ++k) {
            float x = qbuf[k];
            int8_t hq = bmm_q_i8(x * inv);
            qh[k] = hq;
            ql[k] = bmm_q_i8(x * inv256 - (float)hq * 256.0f);
        }
        memcpy(d0, qh, 128);
        memcpy(d1, qh, 128);
        memcpy(d2, ql, 128);
    }
}

struct prefill_qk_b_ctx {
    const void *b; /* f32 (nkv,128,N) or token-major (N,nkv,128) f32/f16 */
    int N, n0, cnt;
    int kv_rep;     /* 1: 16 distinct heads; 2: 8 compact KV heads */
    int b24;        /* 24-slot GQA B: 8 tasks, slots 3*g+t, sb per g */
    int b_tm, b_f16, nkv;
    float *sb;      /* 16 * 64 column scales */
    int8_t *bq;     /* 48 x 128 x 64 */
};

static void prefill_qk_b_task(void *vctx, int h)
{
    struct prefill_qk_b_ctx *c = (struct prefill_qk_b_ctx *)vctx;
    const int N = c->N, n0 = c->n0, cnt = c->cnt;
    if (c->b24 && h >= 8)
        return;
    const int g = c->b24 ? h : h / c->kv_rep;
    const float *bh =
        (const float *)c->b + (size_t)g * 128 * (size_t)N;
    float b_buf[128 * 64];
    if (!c->b_tm && !c->b_f16) {
        for (int k = 0; k < 128; ++k) {
            const float *row = bh + (size_t)k * (size_t)N + (size_t)n0;
            float *dst = b_buf + (size_t)k * 64;
            if (cnt > 0) {
                memcpy(dst, row, (size_t)cnt * sizeof(float));
                if (cnt < 64)
                    memset(dst + cnt, 0,
                           (size_t)(64 - cnt) * sizeof(float));
            } else {
                memset(dst, 0, 64 * sizeof(float));
            }
        }
    } else {
        memset(b_buf, 0, sizeof(b_buf));
        for (int k = 0; k < 128; ++k) {
            for (int n = 0; n < cnt; ++n) {
                size_t idx =
                    (((size_t)(n0 + n) * (size_t)c->nkv + (size_t)g) *
                         128 +
                     (size_t)k);
                float x = c->b_f16
                              ? bmm_h2f(((const uint16_t *)c->b)[idx])
                              : ((const float *)c->b)[idx];
                b_buf[(size_t)k * 64 + n] = x;
            }
        }
    }
    float sinv[64], sinv256[64];
    const int bslot = c->b24 ? g : h;
    float *sb = c->sb + (size_t)bslot * 64;
    for (int n = 0; n < 64; ++n) {
        float am = 0.0f;
        if (n < cnt) {
            for (int k = 0; k < 128; ++k) {
                float x = b_buf[(size_t)k * 64 + n];
                float ax = x < 0.0f ? -x : x;
                if (ax > am)
                    am = ax;
            }
        }
        float bs = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        sb[n] = bs;
        sinv[n] = bi;
        sinv256[n] = bi * 256.0f;
    }
    for (int k = 0; k < 128; ++k) {
        int8_t *r0 = c->bq + (((size_t)(3 * h + 0) * 128 + k) * 64);
        int8_t *r1 = c->bq + (((size_t)(3 * h + 1) * 128 + k) * 64);
        int8_t *r2 = c->bq + (((size_t)(3 * h + 2) * 128 + k) * 64);
        const float *brow = b_buf + (size_t)k * 64;
        for (int n = 0; n < 64; ++n) {
            float x = brow[n];
            if (x == 0.0f) {
                r0[n] = 0;
                r1[n] = 0;
                r2[n] = 0;
            } else {
                int8_t qh = bmm_q_i8(x * sinv[n]);
                float rr = x * sinv256[n] - (float)qh * 256.0f;
                int8_t ql = bmm_q_i8(rr);
                r0[n] = qh;
                r1[n] = ql;
                r2[n] = qh;
            }
        }
    }
}

static void prefill_qk_combine(const float *cq, const float *sb, int M,
                               int N, int m0, int rmax, int n0, int cnt,
                               const float *sa, float *c, int out_tm,
                               int out_stride, int b24, int kv_rep)
{
    for (int h = 0; h < 16; ++h) {
        int c0 = b24 ? (int)g_b24_qk_slot[3 * h + 0] : 3 * h + 0;
        int c1 = b24 ? (int)g_b24_qk_slot[3 * h + 1] : 3 * h + 1;
        int c2 = b24 ? (int)g_b24_qk_slot[3 * h + 2] : 3 * h + 2;
        for (int r = 0; r < rmax; ++r) {
            float o0[64], o1[64], o2[64], tmp[64];
            memcpy(o0, cq + ((size_t)c0 * 16 + r) * 64,
                   (size_t)cnt * sizeof(float));
            memcpy(o1, cq + ((size_t)c1 * 16 + r) * 64,
                   (size_t)cnt * sizeof(float));
            memcpy(o2, cq + ((size_t)c2 * 16 + r) * 64,
                   (size_t)cnt * sizeof(float));
            float s = sa[h * 16 + r];
            const float *sbh =
                sb + (size_t)(b24 ? (h / kv_rep) : h) * 64;
            for (int n = 0; n < cnt; ++n) {
                float acc =
                    65536.0f * o0[n] + 256.0f * (o1[n] + o2[n]);
                tmp[n] = acc * (s * sbh[n]);
            }
            if (out_tm)
                memcpy(c + ((size_t)(m0 + r) * 16 + (size_t)h) *
                               (size_t)out_stride +
                           (size_t)n0,
                       tmp, (size_t)cnt * sizeof(float));
            else
                memcpy(c + ((size_t)h * (size_t)M + (size_t)(m0 + r)) *
                            (size_t)out_stride +
                           (size_t)n0,
                       tmp, (size_t)cnt * sizeof(float));
        }
    }
}

/* Device-input stage helpers: when A/B are device pointers (BPU memory),
 * copy them into the quantizer's host shadow buffer first.  When a_tm/f16
 * or token-major layout is used the shadow is converted to the canonical
 * head-major f32 layout for the existing quantizer; the quantizer itself
 * does all amax/int8 math on host.  The device buffers are cache-invalidated
 * before reading.  With the canonical layout (a_tm=0,a_f16=0) the pointer
 * is treated as a host address and nothing is copied. */
/* Device-input helper.  With a_tm/a_f16 set the source is a BPU device
 * pointer (cache-invalidated then read); the function returns a host
 * shadow in the quantizer's canonical f16/f32 layout? No: the quantizer
 * already understands head-major f16/f32 and token-major f16/f32 through
 * the ctx flags (a_tm/a_f16), so we only INVALIDATE the device source and
 * hand the device pointer straight to the quantizer (which runs on host
 * and reads it).  A host pointer is also accepted (no invalidate).  The
 * cacheable-device contract is the CALLER's: after the device writes Q/K/V
 * the caller must either use non-cacheable BPU memory or CLEAN it; this
 * function only invalidates a range that is safe for mapped BPU memory.
 * For now the device pointer is used directly and the ctx flags select the
 * layout; no shadow conversion is needed. */
static const void *prefill_in_host(int slot, const void *src, int a_tm,
                                   int a_f16, int heads, int rows, int cols,
                                   int nkv, float q_scale, int *is_dev,
                                   int *is_tm, int *is_f16)
{
    (void)slot; (void)heads; (void)rows; (void)cols; (void)nkv;
    (void)q_scale;
    if (is_dev) *is_dev = 0;
    if (is_tm) *is_tm = a_tm;
    if (is_f16) *is_f16 = a_f16;
    return src;
}

static int bmm_prefill_qk(s600_ctx *ctx, int M, int N, const void *a,
                          int a_tm, int a_f16, float q_scale, const void *b,
                          int b_tm, int b_f16, int nkv, int kv_rep, float *c,
                          int out_tm, int out_stride)
{
    if (out_stride < N)
        out_stride = N;
    if (!ctx || M < 2 || N < 1 || !a || !b || !c)
        return -1;
    int a_dev = 0, b_dev = 0, a_tm2 = a_tm, a_f162 = a_f16;
    int b_tm2 = b_tm, b_f162 = b_f16;
    /* QK: Q is heads=16 rows=M cols=128; K is rows=N cols=128 heads=nkv. */
    if (a_tm || a_f16 || b_tm || b_f16) {
        const void *ah = prefill_in_host(0, a, a_tm, a_f16, 16, M, 128, 0,
                                         q_scale, &a_dev, &a_tm2, &a_f162);
        const void *bh = prefill_in_host(1, b, b_tm, b_f16, nkv, N, 128, 0,
                                         1.0f, &b_dev, &b_tm2, &b_f162);
        if (!ah || !bh)
            return -2;
        a = ah;
        b = bh;
        a_tm = a_tm2;
        a_f16 = a_f162;
        b_tm = b_tm2;
        b_f16 = b_f162;
        /* source buffers are device memory: make them CPU-visible */
        if (a_tm || a_f16) {
            size_t ab = (size_t)16 * (size_t)M * 128 *
                        (a_f16 ? sizeof(uint16_t) : sizeof(float));
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, ab,
                                   BPU_MEM_INVALIDATE);
        }
        if (b_tm || b_f16) {
            size_t bb = (size_t)nkv * (size_t)N * 128 *
                        (b_f16 ? sizeof(uint16_t) : sizeof(float));
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, bb,
                                   BPU_MEM_INVALIDATE);
        }
    }
    const s600_kernel_t *kern = NULL;
    int use_b24 = 0;
    if (kv_rep == 2 && nkv == 8 && bmm24_ensure() == 0) {
        use_b24 = 1;
        kern = g_b24_qk_kern;
    } else {
        const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
        if (!ks)
            return -1;
        kern = ks->kernel;
    }
    if (bmm_ensure_long() != 0)
        return -2;
    size_t aq_bytes = (size_t)BMM_SLOTS * 16 * 128;
    size_t bq_bytes = use_b24 ? (size_t)24 * 128 * 64
                              : (size_t)BMM_SLOTS * 128 * 64;
    void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
    float sa[16 * 16];
    if (M <= 16) {
        /* Single Q block: quantize/upload A once and reuse it for every
         * key chunk (A is independent of the key axis). */
        struct prefill_qk_a_ctx ac;
        ac.a = a;
        ac.a_tm = a_tm;
        ac.a_f16 = a_f16;
        ac.q_scale = q_scale;
        ac.b24 = use_b24;
        ac.M = M;
        ac.m0 = 0;
        ac.rmax = M;
        ac.sa = sa;
        ac.aq = g_laq;
        s600__tae_parallel_for(&ac, 16, prefill_qk_a_task);
        memcpy(g_laq_dev, g_laq, aq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                               BPU_MEM_CLEAN);
        for (int n0 = 0; n0 < N; n0 += 64) {
            int cnt = N - n0 > 64 ? 64 : N - n0;
            struct prefill_qk_b_ctx bc;
            bc.b = b;
            bc.b_tm = b_tm;
            bc.b_f16 = b_f16;
            bc.nkv = nkv;
            bc.N = N;
            bc.kv_rep = kv_rep;
            bc.b24 = use_b24;
            bc.n0 = n0;
            bc.cnt = cnt;
            bc.sb = g_long_sb;
            bc.bq = g_lbq;
            s600__tae_parallel_for(&bc, use_b24 ? 8 : 16, prefill_qk_b_task);
            memcpy(g_lbq_dev, g_lbq, bq_bytes);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev,
                                   bq_bytes, BPU_MEM_CLEAN);
            if (s600_run_ext_ex(ctx, kern, bufs, 3, 0ull,
                                (1ull << 2), NULL) != 0)
                return -2;
            prefill_qk_combine((const float *)g_lcq_dev, g_long_sb, M, N,
                               0, M, n0, cnt, sa, c, out_tm, out_stride,
                               use_b24, kv_rep);
        }
        return 0;
    }
    for (int n0 = 0; n0 < N; n0 += 64) {
        int cnt = N - n0 > 64 ? 64 : N - n0;
        struct prefill_qk_b_ctx bc;
        bc.b = b;
        bc.b_tm = b_tm;
        bc.b_f16 = b_f16;
        bc.nkv = nkv;
        bc.N = N;
        bc.kv_rep = kv_rep;
        bc.b24 = use_b24;
        bc.n0 = n0;
        bc.cnt = cnt;
        bc.sb = g_long_sb;
        bc.bq = g_lbq;
        s600__tae_parallel_for(&bc, use_b24 ? 8 : 16, prefill_qk_b_task);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        for (int m0 = 0; m0 < M; m0 += 16) {
            int rmax = M - m0 > 16 ? 16 : M - m0;
            struct prefill_qk_a_ctx ac;
            ac.a = a;
            ac.a_tm = a_tm;
            ac.a_f16 = a_f16;
            ac.q_scale = q_scale;
            ac.b24 = use_b24;
            ac.M = M;
            ac.m0 = m0;
            ac.rmax = rmax;
            ac.sa = sa;
            ac.aq = g_laq;
            s600__tae_parallel_for(&ac, 16, prefill_qk_a_task);
            memcpy(g_laq_dev, g_laq, aq_bytes);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev,
                                   aq_bytes, BPU_MEM_CLEAN);
            if (s600_run_ext_ex(ctx, kern, bufs, 3, 0ull,
                                (1ull << 2), NULL) != 0)
                return -2;
            prefill_qk_combine((const float *)g_lcq_dev, g_long_sb, M, N,
                               m0, rmax, n0, cnt, sa, c, out_tm, out_stride,
                               use_b24, kv_rep);
        }
    }
    return 0;
}

struct prefill_pv_a_ctx {
    const float *a; /* (16,M,K) head-major or (M,16,K) token-major */
    int M, K, m0, rmax, k0, cnt;
    int a_tm;       /* probs token-major [M,16,K] */
    int a_dev;      /* probs is a BPU device buffer */
    int p_stride;   /* row stride of probs (>= K, e.g. Lpad) */
    float *sa;      /* 16 * 16 row scales for this block */
    int8_t *aq;     /* 48 x 16 x 64 */
};

static void prefill_pv_a_task(void *vctx, int h)
{
    struct prefill_pv_a_ctx *c = (struct prefill_pv_a_ctx *)vctx;
    const int M = c->M, K = c->K;
    for (int r = 0; r < 16; ++r) {
        int8_t *d0 = c->aq + (((size_t)(3 * h + 0) * 16 + r) * 64);
        int8_t *d1 = c->aq + (((size_t)(3 * h + 1) * 16 + r) * 64);
        int8_t *d2 = c->aq + (((size_t)(3 * h + 2) * 16 + r) * 64);
        if (r >= c->rmax) {
            memset(d0, 0, 64);
            memset(d1, 0, 64);
            memset(d2, 0, 64);
            c->sa[h * 16 + r] = 1.0f;
            continue;
        }
        const int stride = c->p_stride ? c->p_stride : c->K;
        const float *prow =
            c->a_tm
                ? c->a + ((size_t)(c->m0 + r) * 16 + (size_t)h) *
                              (size_t)stride +
                      (size_t)c->k0
                : c->a + ((size_t)h * (size_t)M + (size_t)(c->m0 + r)) *
                              (size_t)stride +
                      (size_t)c->k0;
        float pbuf[64];
        int8_t qh[64], ql[64];
        if (c->a_dev) {
            for (int k = 0; k < c->cnt; ++k)
                pbuf[k] = prow[k];
        } else {
            memcpy(pbuf, prow, (size_t)c->cnt * sizeof(float));
        }
        float am = 0.0f;
        for (int k = 0; k < c->cnt; ++k) {
            float x = pbuf[k], ax = x < 0.0f ? -x : x;
            if (ax > am)
                am = ax;
        }
        float s = am > 0.0f ? am / BMM_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        float inv256 = inv * 256.0f;
        c->sa[h * 16 + r] = s;
        for (int k = 0; k < c->cnt; ++k) {
            float x = pbuf[k];
            int8_t hq = bmm_q_i8(x * inv);
            qh[k] = hq;
            ql[k] = bmm_q_i8(x * inv256 - (float)hq * 256.0f);
        }
        if (c->cnt < 64) {
            memset(qh + c->cnt, 0, (size_t)(64 - c->cnt));
            memset(ql + c->cnt, 0, (size_t)(64 - c->cnt));
        }
        memcpy(d0, qh, 64);
        memcpy(d1, qh, 64);
        memcpy(d2, ql, 64);
    }
}

struct prefill_pv_b_ctx {
    const void *b; /* f32 (8,K,128) or token-major (K,8,128) f32/f16 */
    int K, k0, cnt;
    int kv_rep;     /* 1: 16 distinct heads; 2: 8 compact KV heads */
    int b24;        /* 24-slot GQA B: 8 tasks, slots 3*g+t, sb per g */
    int b_tm, b_f16, nkv;
    float *sb;      /* 16 * 128 column scales */
    int8_t *bq;     /* 48 x 64 x 128 */
};

static void prefill_pv_b_task(void *vctx, int h)
{
    struct prefill_pv_b_ctx *c = (struct prefill_pv_b_ctx *)vctx;
    if (c->b24 && h >= 8)
        return;
    const int g = c->b24 ? h : h / c->kv_rep;
    const float *bh =
        (const float *)c->b + (size_t)g * (size_t)c->K * 128;
    float b_buf[64 * 128];
    if (!c->b_tm && !c->b_f16) {
        for (int k = 0; k < 64; ++k) {
            float *dst = b_buf + (size_t)k * 128;
            if (k < c->cnt)
                memcpy(dst, bh + ((size_t)c->k0 + (size_t)k) * 128,
                       128 * sizeof(float));
            else
                memset(dst, 0, 128 * sizeof(float));
        }
    } else {
        memset(b_buf, 0, sizeof(b_buf));
        for (int k = 0; k < c->cnt; ++k) {
            const size_t t = (size_t)c->k0 + (size_t)k;
            float *dst = b_buf + (size_t)k * 128;
            for (int d = 0; d < 128; ++d) {
                size_t idx =
                    ((t * (size_t)c->nkv + (size_t)g) * 128 + (size_t)d);
                dst[d] = c->b_f16
                             ? bmm_h2f(((const uint16_t *)c->b)[idx])
                             : ((const float *)c->b)[idx];
            }
        }
    }
    float sinv[128], sinv256[128];
    const int bslot = c->b24 ? g : h;
    float *sb = c->sb + (size_t)bslot * 128;
    for (int d = 0; d < 128; ++d) {
        float bm = 0.0f;
        for (int k = 0; k < c->cnt; ++k) {
            float x = b_buf[(size_t)k * 128 + d];
            float ax = x < 0.0f ? -x : x;
            if (ax > bm)
                bm = ax;
        }
        float bs = bm > 0.0f ? bm / BMM_SMAX : 1.0f;
        float bi = 1.0f / (256.0f * bs);
        sb[d] = bs;
        sinv[d] = bi;
        sinv256[d] = bi * 256.0f;
    }
    for (int k = 0; k < 64; ++k) {
        int8_t *r0 = c->bq + (((size_t)(3 * bslot + 0) * 64 + k) * 128);
        int8_t *r1 = c->bq + (((size_t)(3 * bslot + 1) * 64 + k) * 128);
        int8_t *r2 = c->bq + (((size_t)(3 * bslot + 2) * 64 + k) * 128);
        if (k >= c->cnt) {
            memset(r0, 0, 128);
            memset(r1, 0, 128);
            memset(r2, 0, 128);
            continue;
        }
        const float *brow = b_buf + (size_t)k * 128;
        for (int d = 0; d < 128; ++d) {
            float x = brow[d];
            int8_t qh = bmm_q_i8(x * sinv[d]);
            float rr = x * sinv256[d] - (float)qh * 256.0f;
            int8_t ql = bmm_q_i8(rr);
            r0[d] = qh;
            r1[d] = ql;
            r2[d] = qh;
        }
    }
}

static void prefill_pv_combine(const float *cq, const float *sb, int M,
                               int m0, int rmax, float *acc, const float *sa,
                               int b24, int kv_rep)
{
    for (int h = 0; h < 16; ++h) {
        const float *sbh =
            sb + (size_t)(b24 ? (h / kv_rep) : h) * 128;
        for (int r = 0; r < rmax; ++r) {
            float o0[128], o1[128], o2[128];
            memcpy(o0, cq + ((size_t)(3 * h + 0) * 16 + r) * 128,
                   128 * sizeof(float));
            memcpy(o1, cq + ((size_t)(3 * h + 1) * 16 + r) * 128,
                   128 * sizeof(float));
            memcpy(o2, cq + ((size_t)(3 * h + 2) * 16 + r) * 128,
                   128 * sizeof(float));
            float *dst =
                acc + ((size_t)h * (size_t)M + (size_t)(m0 + r)) * 128;
            float s = sa[h * 16 + r];
            for (int d = 0; d < 128; ++d) {
                float part =
                    (65536.0f * o0[d] + 256.0f * (o1[d] + o2[d])) *
                    (s * sbh[d]);
                dst[d] += part;
            }
        }
    }
}

static int bmm_prefill_pv(s600_ctx *ctx, int M, int K, const float *a,
                          int a_tm, int probs_dev, const void *b, int b_tm,
                          int b_f16, int nkv, int kv_rep, float *c,
                          uint16_t *c_f16, int out_tm, int p_stride)
{
    if (probs_dev && a_tm) {
        /* device probs: invalidate once before reading */
        size_t pb = (size_t)16 * (size_t)M * (size_t)(p_stride ? p_stride : K) *
                    sizeof(float);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a, (uint64_t)pb,
                               BPU_MEM_INVALIDATE);
    }
    if (!ctx || M < 2 || K < 1 || !a || !b || (!c && !c_f16))
        return -1;
    int b_dev = 0, a_tm2 = a_tm;
    int b_tm2 = b_tm, b_f162 = b_f16;
    /* PV: V is rows=K cols=128 heads=nkv token-major if b_tm.  probs A is
     * head-major f32 in this stage (no a_f16). */
    if (b_tm || b_f16) {
        const void *bh = prefill_in_host(1, b, b_tm, b_f16, nkv, K, 128, 0,
                                         1.0f, &b_dev, &b_tm2, &b_f162);
        if (!bh)
            return -2;
        b = bh;
        b_tm = b_tm2;
        b_f16 = b_f162;
        if (b_tm || b_f16) {
            size_t bb = (size_t)nkv * (size_t)K * 128 *
                        (b_f16 ? sizeof(uint16_t) : sizeof(float));
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)b, bb,
                                   BPU_MEM_INVALIDATE);
        }
    }
    (void)a_tm2;
    const s600_kernel_t *kern = NULL;
    int use_b24 = 0;
    if (kv_rep == 2 && nkv == 8 && bmm24_ensure() == 0) {
        use_b24 = 1;
        kern = g_b24_pv_kern;
    } else {
        const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
        if (!ks)
            return -1;
        kern = ks->kernel;
    }
    if (bmm_ensure_long() != 0)
        return -2;
    size_t accn = (size_t)BMM_HEADS * (size_t)M * 128;
    float *acc = (float *)malloc(accn * sizeof(float));
    if (!acc)
        return -2;
    memset(acc, 0, accn * sizeof(float));
    size_t aq_bytes = (size_t)BMM_SLOTS * 16 * 64;
    size_t bq_bytes = use_b24 ? (size_t)24 * 64 * 128
                              : (size_t)BMM_SLOTS * 64 * 128;
    void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
    float sa[16 * 16];
    for (int k0 = 0; k0 < K; k0 += 64) {
        int cnt = K - k0 > 64 ? 64 : K - k0;
        struct prefill_pv_b_ctx bc;
        bc.b = b;
        bc.b_tm = b_tm;
        bc.b_f16 = b_f16;
        bc.nkv = nkv;
        bc.K = K;
        bc.kv_rep = kv_rep;
        bc.b24 = use_b24;
        bc.k0 = k0;
        bc.cnt = cnt;
        bc.sb = g_long_sb;
        bc.bq = g_lbq;
        s600__tae_parallel_for(&bc, use_b24 ? 8 : 16, prefill_pv_b_task);
        memcpy(g_lbq_dev, g_lbq, bq_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                               BPU_MEM_CLEAN);
        for (int m0 = 0; m0 < M; m0 += 16) {
            int rmax = M - m0 > 16 ? 16 : M - m0;
            struct prefill_pv_a_ctx ac;
            ac.a = a;
            ac.a_tm = a_tm;
            ac.a_dev = probs_dev;
            ac.p_stride = p_stride;
            ac.M = M;
            ac.K = K;
            ac.m0 = m0;
            ac.rmax = rmax;
            ac.k0 = k0;
            ac.cnt = cnt;
            ac.sa = sa;
            ac.aq = g_laq;
            s600__tae_parallel_for(&ac, 16, prefill_pv_a_task);
            memcpy(g_laq_dev, g_laq, aq_bytes);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev,
                                   aq_bytes, BPU_MEM_CLEAN);
            if (s600_run_ext_ex(ctx, kern, bufs, 3, 0ull,
                                (1ull << 2), NULL) != 0) {
                free(acc);
                return -2;
            }
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lcq_dev,
                                   (size_t)BMM_SLOTS * 16 * 128 *
                                       sizeof(float),
                                   BPU_MEM_INVALIDATE);
            prefill_pv_combine((const float *)g_lcq_dev, g_long_sb, M, m0,
                               rmax, acc, sa, use_b24, kv_rep);
        }
    }
    if (out_tm) {
        for (int h = 0; h < 16; ++h) {
            for (int m = 0; m < M; ++m) {
                const float *src =
                    acc + ((size_t)h * (size_t)M + (size_t)m) * 128;
                if (c_f16) {
                    uint16_t *dst = c_f16 +
                                    ((size_t)m * 16 + (size_t)h) * 128;
                    for (int d = 0; d < 128; ++d)
                        dst[d] = bmm_f2h(src[d]);
                } else {
                    float *dst =
                        c + ((size_t)m * 16 + (size_t)h) * 128;
                    memcpy(dst, src, 128 * sizeof(float));
                }
            }
        }
    } else if (c_f16) {
        for (size_t i = 0; i < accn; ++i)
            c_f16[i] = bmm_f2h(acc[i]);
    } else {
        memcpy(c, acc, accn * sizeof(float));
    }
    free(acc);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Multi-context prefill BMM: split key chunks / query blocks across    */
/* 2..4 cores, each worker using its own device scratch.               */
/* ------------------------------------------------------------------ */

#define BMM_MC_A_BYTES ((size_t)BMM_SLOTS * 16 * 128)
#define BMM_MC_B_BYTES ((size_t)BMM_SLOTS * 128 * 64)
#define BMM_MC_C_BYTES ((size_t)BMM_SLOTS * 16 * 128 * sizeof(float))

struct bmm_mc_io {
    void *a_dev, *b_dev, *c_dev;
    int8_t *a_host, *b_host;
    float *sb;
};

static struct bmm_mc_io g_mc[S600_MAX_CORES];
static int g_mc_tried;
static int g_mc_failed;

static int bmm_ensure_multi(void)
{
    if (g_mc_tried)
        return g_mc_failed ? -1 : 0;
    g_mc_tried = 1;
    for (int c = 0; c < S600_MAX_CORES; ++c) {
        struct bmm_mc_io *m = &g_mc[c];
        bpu_addr_t a = hb_bpu_mem_alloc(BMM_MC_A_BYTES, BPU_CACHEABLE);
        bpu_addr_t b = hb_bpu_mem_alloc(BMM_MC_B_BYTES, BPU_CACHEABLE);
        bpu_addr_t o = hb_bpu_mem_alloc(BMM_MC_C_BYTES, BPU_CACHEABLE);
        m->a_host = (int8_t *)malloc(BMM_MC_A_BYTES);
        m->b_host = (int8_t *)malloc(BMM_MC_B_BYTES);
        m->sb = (float *)malloc((size_t)BMM_HEADS * 128 * sizeof(float));
        if (!a || !b || !o || !m->a_host || !m->b_host || !m->sb) {
            if (a)
                hb_bpu_mem_free(a);
            if (b)
                hb_bpu_mem_free(b);
            if (o)
                hb_bpu_mem_free(o);
            free(m->a_host);
            free(m->b_host);
            free(m->sb);
            m->a_host = NULL;
            m->b_host = NULL;
            m->sb = NULL;
            g_mc_failed = 1;
            return -1;
        }
        m->a_dev = (void *)(uintptr_t)a;
        m->b_dev = (void *)(uintptr_t)b;
        m->c_dev = (void *)(uintptr_t)o;
    }
    return 0;
}

struct mc_qk_quant_ctx {
    struct prefill_qk_a_ctx *a;
    int na;
    struct prefill_qk_b_ctx *b;
    int nb;
};

static void mc_qk_quant_task(void *vctx, int tid)
{
    struct mc_qk_quant_ctx *c = (struct mc_qk_quant_ctx *)vctx;
    int slot = tid / 16, h = tid % 16;
    if (slot < c->na)
        prefill_qk_a_task(&c->a[slot], h);
    if (slot < c->nb)
        prefill_qk_b_task(&c->b[slot], h);
}

static void mc_qk_quant(struct prefill_qk_a_ctx *a, int na,
                        struct prefill_qk_b_ctx *b, int nb)
{
    int ns = na > nb ? na : nb;
    if (ns < 1)
        return;
    struct mc_qk_quant_ctx c;
    c.a = a;
    c.na = na;
    c.b = b;
    c.nb = nb;
    s600__tae_parallel_for(&c, ns * 16, mc_qk_quant_task);
}

struct mc_qk_comb_ctx {
    const float *cq;
    const float *sb;
    int M, N, m0, rmax, n0, cnt;
    int out_tm, out_stride;
    int b24, kv_rep;
    const float *sa;
    float *c;
};

static void mc_qk_comb_task(void *vctx, int tid)
{
    struct mc_qk_comb_ctx *c = &((struct mc_qk_comb_ctx *)vctx)[tid];
    prefill_qk_combine(c->cq, c->sb, c->M, c->N, c->m0, c->rmax, c->n0,
                       c->cnt, c->sa, c->c, c->out_tm, c->out_stride, c->b24,
                       c->kv_rep);
}

static int bmm_prefill_qk_multi(s600_ctx *const *ctxs, int ncores, int M,
                                int N, const void *a, int a_tm, int a_f16,
                                float q_scale, const void *b, int b_tm,
                                int b_f16, int nkv, float *c, int out_tm,
                                int kv_rep, int out_stride)
{
    if (out_stride < N)
        out_stride = N;
    if (bmm_ensure_multi() != 0)
        return -2;
    const s600_kernel_t *kern = NULL;
    int use_b24 = 0;
    if (kv_rep == 2 && nkv == 8 && bmm24_ensure() == 0) {
        use_b24 = 1;
        kern = g_b24_qk_kern;
    } else {
        const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
        if (!ks)
            return -1;
        kern = ks->kernel;
    }
    size_t b_copy = use_b24 ? (size_t)24 * 128 * 64 : BMM_MC_B_BYTES;
    s600_stream *streams[S600_MAX_CORES];
    for (int i = 0; i < ncores; ++i) {
        streams[i] = s600_stream_create(ctxs[i]);
        if (!streams[i]) {
            for (int k = 0; k < i; ++k)
                s600_stream_destroy(streams[k]);
            return -2;
        }
    }
    int nchunks = (N + 63) / 64;
    int mblocks = (M + 15) / 16;
    int group_key = (mblocks >= ncores);
    float sa_slots[S600_MAX_CORES][16 * 16];
    float shared_sa[16 * 16];
    int rc = 0;
    void *bufs[3];
    if (group_key) {
        for (int nc = 0; nc < nchunks && rc == 0; ++nc) {
            int n0 = nc * 64;
            int cnt = N - n0 > 64 ? 64 : N - n0;
            struct prefill_qk_b_ctx b0;
            b0.b = b;
            b0.b_tm = b_tm;
            b0.b_f16 = b_f16;
            b0.nkv = nkv;
            b0.N = N;
            b0.kv_rep = kv_rep;
            b0.b24 = use_b24;
            b0.n0 = n0;
            b0.cnt = cnt;
            b0.sb = g_mc[0].sb;
            b0.bq = g_mc[0].b_host;
            mc_qk_quant(NULL, 0, &b0, 1);
            memcpy(g_mc[0].b_dev, g_mc[0].b_host, b_copy);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_mc[0].b_dev,
                                   b_copy, BPU_MEM_CLEAN);
            for (int w = 0; w < mblocks && rc == 0; w += ncores) {
                int active = mblocks - w > ncores ? ncores : mblocks - w;
                struct prefill_qk_a_ctx a_arr[S600_MAX_CORES];
                for (int s = 0; s < active; ++s) {
                    int m0 = (w + s) * 16;
                    a_arr[s].a = a;
                    a_arr[s].a_tm = a_tm;
                    a_arr[s].a_f16 = a_f16;
                    a_arr[s].q_scale = q_scale;
                    a_arr[s].b24 = use_b24;
                    a_arr[s].M = M;
                    a_arr[s].m0 = m0;
                    a_arr[s].rmax = M - m0 > 16 ? 16 : M - m0;
                    a_arr[s].sa = sa_slots[s];
                    a_arr[s].aq = g_mc[s].a_host;
                }
                mc_qk_quant(a_arr, active, NULL, 0);
                for (int s = 0; s < active; ++s) {
                    memcpy(g_mc[s].a_dev, g_mc[s].a_host,
                           (size_t)BMM_SLOTS * 16 * 128);
                    hb_bpu_mem_cache_flush(
                        (bpu_addr_t)(uintptr_t)g_mc[s].a_dev,
                        (size_t)BMM_SLOTS * 16 * 128, BPU_MEM_CLEAN);
                    bufs[0] = g_mc[0].b_dev;
                    bufs[1] = g_mc[s].a_dev;
                    bufs[2] = g_mc[s].c_dev;
                    if (s600_run_ext_async(streams[s], kern, bufs,
                                           3, 0ull, (1ull << 2)) != 0) {
                        rc = -2;
                        break;
                    }
                }
                for (int s = 0; s < active; ++s)
                    if (s600_stream_sync(streams[s]) != 0)
                        rc = -2;
                if (rc == 0) {
                    struct mc_qk_comb_ctx cc[S600_MAX_CORES];
                    for (int s = 0; s < active; ++s) {
                        int m0 = (w + s) * 16;
                        cc[s].cq = (const float *)g_mc[s].c_dev;
                        cc[s].sb = g_mc[0].sb;
                        cc[s].M = M;
                        cc[s].N = N;
                        cc[s].m0 = m0;
                        cc[s].rmax = M - m0 > 16 ? 16 : M - m0;
                        cc[s].n0 = n0;
                        cc[s].cnt = cnt;
                        cc[s].b24 = use_b24;
                        cc[s].kv_rep = kv_rep;
                        cc[s].sa = sa_slots[s];
                        cc[s].c = c;
                        cc[s].out_tm = out_tm;
                        cc[s].out_stride = out_stride;
                    }
                    if (active == 1)
                        mc_qk_comb_task(cc, 0);
                    else
                        s600__tae_parallel_for(cc, active, mc_qk_comb_task);
                }
            }
        }
    } else {
        for (int mb = 0; mb < mblocks && rc == 0; ++mb) {
            int m0 = mb * 16;
            struct prefill_qk_a_ctx a0;
            a0.a = a;
            a0.a_tm = a_tm;
            a0.a_f16 = a_f16;
            a0.q_scale = q_scale;
            a0.b24 = use_b24;
            a0.M = M;
            a0.m0 = m0;
            a0.rmax = M - m0 > 16 ? 16 : M - m0;
            a0.sa = shared_sa;
            a0.aq = g_mc[0].a_host;
            mc_qk_quant(&a0, 1, NULL, 0);
            memcpy(g_mc[0].a_dev, g_mc[0].a_host,
                   (size_t)BMM_SLOTS * 16 * 128);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_mc[0].a_dev,
                                   (size_t)BMM_SLOTS * 16 * 128,
                                   BPU_MEM_CLEAN);
            for (int w = 0; w < nchunks && rc == 0; w += ncores) {
                int active = nchunks - w > ncores ? ncores : nchunks - w;
                struct prefill_qk_b_ctx b_arr[S600_MAX_CORES];
                for (int s = 0; s < active; ++s) {
                    int n0 = (w + s) * 64;
                    b_arr[s].b = b;
                    b_arr[s].b_tm = b_tm;
                    b_arr[s].b_f16 = b_f16;
                    b_arr[s].nkv = nkv;
                    b_arr[s].N = N;
                    b_arr[s].kv_rep = kv_rep;
                    b_arr[s].b24 = use_b24;
                    b_arr[s].n0 = n0;
                    b_arr[s].cnt = N - n0 > 64 ? 64 : N - n0;
                    b_arr[s].sb = g_mc[s].sb;
                    b_arr[s].bq = g_mc[s].b_host;
                }
                mc_qk_quant(NULL, 0, b_arr, active);
                for (int s = 0; s < active; ++s) {
                    memcpy(g_mc[s].b_dev, g_mc[s].b_host, b_copy);
                    hb_bpu_mem_cache_flush(
                        (bpu_addr_t)(uintptr_t)g_mc[s].b_dev, b_copy,
                        BPU_MEM_CLEAN);
                    bufs[0] = g_mc[s].b_dev;
                    bufs[1] = g_mc[0].a_dev;
                    bufs[2] = g_mc[s].c_dev;
                    if (s600_run_ext_async(streams[s], kern, bufs,
                                           3, 0ull, (1ull << 2)) != 0) {
                        rc = -2;
                        break;
                    }
                }
                for (int s = 0; s < active; ++s)
                    if (s600_stream_sync(streams[s]) != 0)
                        rc = -2;
                if (rc == 0) {
                    struct mc_qk_comb_ctx cc[S600_MAX_CORES];
                    for (int s = 0; s < active; ++s) {
                        int n0 = (w + s) * 64;
                        cc[s].cq = (const float *)g_mc[s].c_dev;
                        cc[s].sb = g_mc[s].sb;
                        cc[s].M = M;
                        cc[s].N = N;
                        cc[s].m0 = m0;
                        cc[s].rmax = M - m0 > 16 ? 16 : M - m0;
                        cc[s].n0 = n0;
                        cc[s].cnt = N - n0 > 64 ? 64 : N - n0;
                        cc[s].b24 = use_b24;
                        cc[s].kv_rep = kv_rep;
                        cc[s].sa = shared_sa;
                        cc[s].c = c;
                        cc[s].out_tm = out_tm;
                        cc[s].out_stride = out_stride;
                    }
                    if (active == 1)
                        mc_qk_comb_task(cc, 0);
                    else
                        s600__tae_parallel_for(cc, active, mc_qk_comb_task);
                }
            }
        }
    }
    for (int i = 0; i < ncores; ++i)
        s600_stream_destroy(streams[i]);
    return rc;
}

struct mc_pv_quant_ctx {
    struct prefill_pv_a_ctx *a;
    int na;
    struct prefill_pv_b_ctx *b;
    int nb;
};

static void mc_pv_quant_task(void *vctx, int tid)
{
    struct mc_pv_quant_ctx *c = (struct mc_pv_quant_ctx *)vctx;
    int slot = tid / 16, h = tid % 16;
    if (slot < c->na)
        prefill_pv_a_task(&c->a[slot], h);
    if (slot < c->nb)
        prefill_pv_b_task(&c->b[slot], h);
}

static void mc_pv_quant(struct prefill_pv_a_ctx *a, int na,
                        struct prefill_pv_b_ctx *b, int nb)
{
    int ns = na > nb ? na : nb;
    if (ns < 1)
        return;
    struct mc_pv_quant_ctx c;
    c.a = a;
    c.na = na;
    c.b = b;
    c.nb = nb;
    s600__tae_parallel_for(&c, ns * 16, mc_pv_quant_task);
}

struct mc_pv_comb_ctx {
    const float *cq;
    const float *sb;
    int M, m0, rmax;
    int b24, kv_rep;
    float *acc;
    const float *sa;
};

static void mc_pv_comb_task(void *vctx, int tid)
{
    struct mc_pv_comb_ctx *c = &((struct mc_pv_comb_ctx *)vctx)[tid];
    prefill_pv_combine(c->cq, c->sb, c->M, c->m0, c->rmax, c->acc, c->sa,
                       c->b24, c->kv_rep);
}

struct mc_reduce_ctx {
    float *dst;
    const float *src;
    size_t n;
    int ntasks;
};

static void mc_reduce_task(void *vctx, int tid)
{
    struct mc_reduce_ctx *c = (struct mc_reduce_ctx *)vctx;
    size_t start = c->n * (size_t)tid / (size_t)c->ntasks;
    size_t end = c->n * (size_t)(tid + 1) / (size_t)c->ntasks;
    for (size_t i = start; i < end; ++i)
        c->dst[i] += c->src[i];
}

static int bmm_prefill_pv_multi(s600_ctx *const *ctxs, int ncores, int M,
                                int K, const float *a, int a_tm, int a_dev,
                                const void *b, int b_tm, int b_f16, int nkv,
                                float *c, uint16_t *c_f16, int out_tm,
                                int kv_rep, int p_stride)
{
    if (bmm_ensure_multi() != 0)
        return -2;
    const s600_kernel_t *kern = NULL;
    int use_b24 = 0;
    if (kv_rep == 2 && nkv == 8 && bmm24_ensure() == 0) {
        use_b24 = 1;
        kern = g_b24_pv_kern;
    } else {
        const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
        if (!ks)
            return -1;
        kern = ks->kernel;
    }
    size_t b_copy = use_b24 ? (size_t)24 * 64 * 128 : BMM_MC_B_BYTES;
    size_t accn = (size_t)BMM_HEADS * (size_t)M * 128;
    float *accs = (float *)calloc((size_t)ncores * accn, sizeof(float));
    if (!accs)
        return -2;
    s600_stream *streams[S600_MAX_CORES];
    for (int i = 0; i < ncores; ++i) {
        streams[i] = s600_stream_create(ctxs[i]);
        if (!streams[i]) {
            for (int k = 0; k < i; ++k)
                s600_stream_destroy(streams[k]);
            free(accs);
            return -2;
        }
    }
    int kchunks = (K + 63) / 64;
    int mblocks = (M + 15) / 16;
    int group_key = (mblocks >= ncores);
    float sa_slots[S600_MAX_CORES][16 * 16];
    int rc = 0;
    void *bufs[3];
    if (group_key) {
        for (int kc = 0; kc < kchunks && rc == 0; ++kc) {
            int k0 = kc * 64;
            int cnt = K - k0 > 64 ? 64 : K - k0;
            struct prefill_pv_b_ctx b0;
            b0.b = b;
            b0.b_tm = b_tm;
            b0.b_f16 = b_f16;
            b0.nkv = nkv;
            b0.K = K;
            b0.kv_rep = kv_rep;
            b0.b24 = use_b24;
            b0.k0 = k0;
            b0.cnt = cnt;
            b0.sb = g_mc[0].sb;
            b0.bq = g_mc[0].b_host;
            mc_pv_quant(NULL, 0, &b0, 1);
            memcpy(g_mc[0].b_dev, g_mc[0].b_host, b_copy);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_mc[0].b_dev,
                                   b_copy, BPU_MEM_CLEAN);
            for (int w = 0; w < mblocks && rc == 0; w += ncores) {
                int active = mblocks - w > ncores ? ncores : mblocks - w;
                struct prefill_pv_a_ctx a_arr[S600_MAX_CORES];
                for (int s = 0; s < active; ++s) {
                    int m0 = (w + s) * 16;
                    a_arr[s].a = a;
                    a_arr[s].a_tm = a_tm;
                    a_arr[s].a_dev = a_dev;
                    a_arr[s].p_stride = p_stride;
                    a_arr[s].M = M;
                    a_arr[s].K = K;
                    a_arr[s].m0 = m0;
                    a_arr[s].rmax = M - m0 > 16 ? 16 : M - m0;
                    a_arr[s].k0 = k0;
                    a_arr[s].cnt = cnt;
                    a_arr[s].sa = sa_slots[s];
                    a_arr[s].aq = g_mc[s].a_host;
                }
                mc_pv_quant(a_arr, active, NULL, 0);
                for (int s = 0; s < active; ++s) {
                    memcpy(g_mc[s].a_dev, g_mc[s].a_host,
                           (size_t)BMM_SLOTS * 16 * 64);
                    hb_bpu_mem_cache_flush(
                        (bpu_addr_t)(uintptr_t)g_mc[s].a_dev,
                        (size_t)BMM_SLOTS * 16 * 64, BPU_MEM_CLEAN);
                    bufs[0] = g_mc[0].b_dev;
                    bufs[1] = g_mc[s].a_dev;
                    bufs[2] = g_mc[s].c_dev;
                    if (s600_run_ext_async(streams[s], kern, bufs,
                                           3, 0ull, (1ull << 2)) != 0) {
                        rc = -2;
                        break;
                    }
                }
                for (int s = 0; s < active; ++s)
                    if (s600_stream_sync(streams[s]) != 0)
                        rc = -2;
                if (rc == 0) {
                    struct mc_pv_comb_ctx cc[S600_MAX_CORES];
                    for (int s = 0; s < active; ++s) {
                        int m0 = (w + s) * 16;
                        cc[s].cq = (const float *)g_mc[s].c_dev;
                        cc[s].sb = g_mc[0].sb;
                        cc[s].M = M;
                        cc[s].m0 = m0;
                        cc[s].rmax = M - m0 > 16 ? 16 : M - m0;
                        cc[s].b24 = use_b24;
                        cc[s].kv_rep = kv_rep;
                        cc[s].acc = accs + (size_t)s * accn;
                        cc[s].sa = sa_slots[s];
                    }
                    if (active == 1)
                        mc_pv_comb_task(cc, 0);
                    else
                        s600__tae_parallel_for(cc, active, mc_pv_comb_task);
                }
            }
        }
    } else {
        for (int mb = 0; mb < mblocks && rc == 0; ++mb) {
            int m0 = mb * 16;
            for (int w = 0; w < kchunks && rc == 0; w += ncores) {
                int active = kchunks - w > ncores ? ncores : kchunks - w;
                struct prefill_pv_a_ctx a_arr[S600_MAX_CORES];
                struct prefill_pv_b_ctx b_arr[S600_MAX_CORES];
                for (int s = 0; s < active; ++s) {
                    int kc = w + s;
                    int k0 = kc * 64;
                    int cnt = K - k0 > 64 ? 64 : K - k0;
                    a_arr[s].a = a;
                    a_arr[s].a_tm = a_tm;
                    a_arr[s].a_dev = a_dev;
                    a_arr[s].p_stride = p_stride;
                    a_arr[s].M = M;
                    a_arr[s].K = K;
                    a_arr[s].m0 = m0;
                    a_arr[s].rmax = M - m0 > 16 ? 16 : M - m0;
                    a_arr[s].k0 = k0;
                    a_arr[s].cnt = cnt;
                    a_arr[s].sa = sa_slots[s];
                    a_arr[s].aq = g_mc[s].a_host;
                    b_arr[s].b = b;
                    b_arr[s].b_tm = b_tm;
                    b_arr[s].b_f16 = b_f16;
                    b_arr[s].nkv = nkv;
                    b_arr[s].K = K;
                    b_arr[s].kv_rep = kv_rep;
                    b_arr[s].b24 = use_b24;
                    b_arr[s].k0 = k0;
                    b_arr[s].cnt = cnt;
                    b_arr[s].sb = g_mc[s].sb;
                    b_arr[s].bq = g_mc[s].b_host;
                }
                mc_pv_quant(a_arr, active, b_arr, active);
                for (int s = 0; s < active; ++s) {
                    memcpy(g_mc[s].a_dev, g_mc[s].a_host,
                           (size_t)BMM_SLOTS * 16 * 64);
                    memcpy(g_mc[s].b_dev, g_mc[s].b_host, b_copy);
                    hb_bpu_mem_cache_flush(
                        (bpu_addr_t)(uintptr_t)g_mc[s].a_dev,
                        (size_t)BMM_SLOTS * 16 * 64, BPU_MEM_CLEAN);
                    hb_bpu_mem_cache_flush(
                        (bpu_addr_t)(uintptr_t)g_mc[s].b_dev, b_copy,
                        BPU_MEM_CLEAN);
                    bufs[0] = g_mc[s].b_dev;
                    bufs[1] = g_mc[s].a_dev;
                    bufs[2] = g_mc[s].c_dev;
                    if (s600_run_ext_async(streams[s], kern, bufs,
                                           3, 0ull, (1ull << 2)) != 0) {
                        rc = -2;
                        break;
                    }
                }
                for (int s = 0; s < active; ++s)
                    if (s600_stream_sync(streams[s]) != 0)
                        rc = -2;
                if (rc == 0) {
                    struct mc_pv_comb_ctx cc[S600_MAX_CORES];
                    for (int s = 0; s < active; ++s) {
                        cc[s].cq = (const float *)g_mc[s].c_dev;
                        cc[s].sb = g_mc[s].sb;
                        cc[s].M = M;
                        cc[s].m0 = m0;
                        cc[s].rmax = M - m0 > 16 ? 16 : M - m0;
                        cc[s].b24 = use_b24;
                        cc[s].kv_rep = kv_rep;
                        cc[s].acc = accs + (size_t)s * accn;
                        cc[s].sa = sa_slots[s];
                    }
                    if (active == 1)
                        mc_pv_comb_task(cc, 0);
                    else
                        s600__tae_parallel_for(cc, active, mc_pv_comb_task);
                }
            }
        }
    }
    if (rc == 0 && ncores > 1) {
        int nt = 8;
        if ((size_t)nt > accn)
            nt = (int)accn;
        for (int cc = 1; cc < ncores; ++cc) {
            struct mc_reduce_ctx r;
            r.dst = accs;
            r.src = accs + (size_t)cc * accn;
            r.n = accn;
            r.ntasks = nt;
            s600__tae_parallel_for(&r, nt, mc_reduce_task);
        }
    }
    if (rc == 0) {
        if (out_tm) {
            for (int h = 0; h < 16; ++h) {
                for (int m = 0; m < M; ++m) {
                    const float *src =
                        accs + ((size_t)h * (size_t)M + (size_t)m) * 128;
                    if (c_f16) {
                        uint16_t *dst = c_f16 +
                                        ((size_t)m * 16 + (size_t)h) * 128;
                        for (int d = 0; d < 128; ++d)
                            dst[d] = bmm_f2h(src[d]);
                    } else {
                        float *dst =
                            c + ((size_t)m * 16 + (size_t)h) * 128;
                        memcpy(dst, src, 128 * sizeof(float));
                    }
                }
            }
        } else if (c_f16) {
            for (size_t i = 0; i < accn; ++i)
                c_f16[i] = bmm_f2h(accs[i]);
        } else {
            memcpy(c, accs, accn * sizeof(float));
        }
    }
    for (int i = 0; i < ncores; ++i)
        s600_stream_destroy(streams[i]);
    free(accs);
    return rc;
}

int s600_tae_bmm_f32_multi(s600_ctx *const *ctxs, int ncores, int B, int M,
                           int K, int N, const float *a, const float *b,
                           float *c)
{
    if (!ctxs || ncores < 1 || ncores > S600_MAX_CORES || !a || !b || !c)
        return -2;
    for (int i = 0; i < ncores; ++i)
        if (!ctxs[i])
            return -2;
    if (B != BMM_HEADS)
        return -1;
    s600__tae_bmm_init_static();
    if (bmm_find_logical(M, K, N))
        return s600_tae_bmm_f32(ctxs[0], B, M, K, N, a, b, c);
    if (ncores > 1 && M >= 2) {
        if (K == 128 && N > 0) {
            if (bmm_ensure_long() != 0)
                return -2;
            return bmm_prefill_qk_multi(ctxs, ncores, M, N, a, 0, 0,
                                        1.0f, b, 0, 0, 16, c, 0, 1, 0);
        }
        if (N == 128 && K > 0) {
            int mb = (M + 15) / 16;
            if (mb > 1 && mb < ncores)
                return s600_tae_bmm_f32(ctxs[0], B, M, K, N, a, b, c);
            if (bmm_ensure_long() != 0)
                return -2;
            return bmm_prefill_pv_multi(ctxs, ncores, M, K, a, 0, 0, b, 0,
                                        0, 16, c, NULL, 0, 1, 0);
        }
    }
    return s600_tae_bmm_f32(ctxs[0], B, M, K, N, a, b, c);
}

/* GQA-aware prefill BMM (M >= 2): A and C keep the 16-Q-head layout of
 * s600_tae_bmm_f32(); B uses the compact KV layout with n_kv_heads heads
 * (8 = GQA, Q heads 2g/2g+1 share KV head g; 16 = distinct heads):
 *   QK (K == 128): b is (n_kv_heads, 128, N) = K^T compact,
 *                  c is (16, M, N);
 *   PV (N == 128): b is (n_kv_heads, K, 128) = V compact,
 *                  c is (16, M, 128).
 * No host expansion of KV is performed: each Q-head pair reads the same
 * compact KV head (b head h / (16/n_kv_heads)).  For M == 1 use the f16
 * decode paths (s600_tae_bmm_f16_qk/pv), which already accept n_kv_heads=8. */
int s600_tae_bmm_f32_gqa(s600_ctx *ctx, int n_kv_heads, int M, int K, int N,
                         const float *a, const float *b, float *c)
{
    if (!ctx || !a || !b || !c)
        return -2;
    if ((n_kv_heads != 8 && n_kv_heads != 16) || M < 2)
        return -1;
    int kv_rep = BMM_HEADS / n_kv_heads;
    s600__tae_bmm_init_static();
    if (n_kv_heads == 16 && bmm_find_logical(M, K, N))
        return s600_tae_bmm_f32(ctx, BMM_HEADS, M, K, N, a, b, c);
    if (K == 128 && N > 0) {
        if (bmm_ensure_long() != 0)
            return -2;
        return bmm_prefill_qk(ctx, M, N, a, 0, 0, 1.0f, b, 0, 0,
                              kv_rep == 2 ? 8 : 16, kv_rep, c, 0, 0);
    }
    if (N == 128 && K > 0) {
        if (bmm_ensure_long() != 0)
            return -2;
        return bmm_prefill_pv(ctx, M, K, a, 0, 0, b, 0, 0,
                              kv_rep == 2 ? 8 : 16, kv_rep, c, NULL, 0, 0);
    }
    return -1;
}

int s600_tae_bmm_f32_multi_gqa(s600_ctx *const *ctxs, int ncores,
                               int n_kv_heads, int M, int K, int N,
                               const float *a, const float *b, float *c)
{
    if (!ctxs || ncores < 1 || ncores > S600_MAX_CORES || !a || !b || !c)
        return -2;
    for (int i = 0; i < ncores; ++i)
        if (!ctxs[i])
            return -2;
    if ((n_kv_heads != 8 && n_kv_heads != 16) || M < 2)
        return -1;
    int kv_rep = BMM_HEADS / n_kv_heads;
    s600__tae_bmm_init_static();
    if (n_kv_heads == 16 && bmm_find_logical(M, K, N))
        return s600_tae_bmm_f32(ctxs[0], BMM_HEADS, M, K, N, a, b, c);
    if (ncores > 1) {
        if (K == 128 && N > 0) {
            if (bmm_ensure_long() != 0)
                return -2;
            return bmm_prefill_qk_multi(ctxs, ncores, M, N, a, 0, 0,
                                        1.0f, b, 0, 0, n_kv_heads, c, 0,
                                        kv_rep, 0);
        }
        if (N == 128 && K > 0) {
            int mb = (M + 15) / 16;
            if (mb > 1 && mb < ncores)
                return s600_tae_bmm_f32_gqa(ctxs[0], n_kv_heads, M, K, N,
                                            a, b, c);
            if (bmm_ensure_long() != 0)
                return -2;
            return bmm_prefill_pv_multi(ctxs, ncores, M, K, a, 0, 0, b, 0,
                                        0, n_kv_heads, c, NULL, 0, kv_rep,
                                        0);
        }
    }
    return s600_tae_bmm_f32_gqa(ctxs[0], n_kv_heads, M, K, N, a, b, c);
}

/* ---- Token-major prefill GQA (M >= 2, 8 compact KV heads) ----
 * Q is token-major [M,16,128] f16/f32; K/V are the token-major KV cache
 * [L,8,128] (f16 or f32).  QK quantizes Q (multiplied by q_scale) and K^T
 * directly from the token-major layout; PV consumes probs (head-major
 * [16,M,L] or token-major [M,16,L]) and V token-major, and can write the
 * output as [16,M,128] or token-major [M,16,128] f32/f16.  Layout conversion
 * is folded into the host quantization loops; no separate transpose/cast
 * pass is needed.  These are the first stage of the device-input path: the
 * source pointers are still host arrays read by the quantizer; full device
 * A/B pointers require a VPU/own quantization stage (quant agent) and are
 * being wired separately.  Returns 0 / -1 bad args / -2 runtime failure. */
int s600_tae_bmm_qk_gqa_tm(s600_ctx *ctx, int M, int L, const void *q_tm,
                           const void *k_tm, int q_f16, int kv_f16,
                           float q_scale, float *scores,
                           int scores_token_major)
{
    if (!ctx || M < 2 || L < 1 || !q_tm || !k_tm || !scores)
        return -1;
    s600__tae_bmm_init_static();
    if (bmm_ensure_long() != 0)
        return -2;
    return bmm_prefill_qk(ctx, M, L, q_tm, 1, q_f16 ? 1 : 0, q_scale,
                          k_tm, 1, kv_f16 ? 1 : 0, 8, 2, scores,
                          scores_token_major ? 1 : 0, 0);
}

int s600_tae_bmm_pv_gqa_tm(s600_ctx *ctx, int M, int L,
                           const float *probs, int probs_token_major,
                           const void *v_tm, int v_f16, float *out_f32,
                           uint16_t *out_f16, int out_token_major)
{
    if (!ctx || M < 2 || L < 1 || !probs || !v_tm || (!out_f32 && !out_f16))
        return -1;
    s600__tae_bmm_init_static();
    if (bmm_ensure_long() != 0)
        return -2;
    return bmm_prefill_pv(ctx, M, L, probs, probs_token_major ? 1 : 0, 0,
                          v_tm, 1, v_f16 ? 1 : 0, 8, 2, out_f32, out_f16,
                          out_token_major ? 1 : 0, 0);
}

int s600_tae_bmm_qk_gqa_tm_pad(s600_ctx *ctx, int M, int L, int Lpad,
                               const void *q_tm, const void *k_tm, int q_f16,
                               int kv_f16, float q_scale, float *scores,
                               int scores_token_major)
{
    if (!ctx || M < 2 || L < 1 || Lpad < L || !q_tm || !k_tm || !scores)
        return -1;
    s600__tae_bmm_init_static();
    if (bmm_ensure_long() != 0)
        return -2;
    int rc = bmm_prefill_qk(ctx, M, L, q_tm, 1, q_f16 ? 1 : 0, q_scale,
                            k_tm, 1, kv_f16 ? 1 : 0, 8, 2, scores,
                            scores_token_major ? 1 : 0, Lpad);
    if (rc == 0) {
        size_t sb = (size_t)16 * (size_t)M * (size_t)Lpad * sizeof(float);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scores, (uint64_t)sb,
                               BPU_MEM_CLEAN);
    }
    return rc;
}

int s600_tae_bmm_pv_gqa_tm_pad(s600_ctx *ctx, int M, int L, int Lpad,
                               const float *probs, int probs_token_major,
                               const void *v_tm, int v_f16, float *out_f32,
                               uint16_t *out_f16, int out_token_major)
{
    if (!ctx || M < 2 || L < 1 || Lpad < L || !probs || !v_tm ||
        (!out_f32 && !out_f16))
        return -1;
    s600__tae_bmm_init_static();
    if (bmm_ensure_long() != 0)
        return -2;
    int rc = bmm_prefill_pv(ctx, M, L, probs, probs_token_major ? 1 : 0, 1,
                            v_tm, 1, v_f16 ? 1 : 0, 8, 2, out_f32, out_f16,
                            out_token_major ? 1 : 0, Lpad);
    if (rc == 0) {
        size_t ob = (size_t)16 * (size_t)M * 128 *
                    (out_f16 ? sizeof(uint16_t) : sizeof(float));
        void *op = out_f16 ? (void *)out_f16 : (void *)out_f32;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)op, (uint64_t)ob,
                               BPU_MEM_CLEAN);
    }
    return rc;
}

int s600_tae_bmm_qk_gqa_tm_multi_pad(s600_ctx *const *ctxs, int ncores,
                                     int M, int L, int Lpad,
                                     const void *q_tm, const void *k_tm,
                                     int q_f16, int kv_f16, float q_scale,
                                     float *scores, int scores_token_major)
{
    if (!ctxs || ncores < 1 || ncores > S600_MAX_CORES || M < 2 || L < 1 ||
        Lpad < L || !q_tm || !k_tm || !scores)
        return -1;
    for (int i = 0; i < ncores; ++i)
        if (!ctxs[i])
            return -2;
    if (ncores == 1)
        return s600_tae_bmm_qk_gqa_tm_pad(ctxs[0], M, L, Lpad, q_tm, k_tm,
                                          q_f16, kv_f16, q_scale, scores,
                                          scores_token_major);
    s600__tae_bmm_init_static();
    if (bmm_ensure_long() != 0)
        return -2;
    int rc = bmm_prefill_qk_multi(ctxs, ncores, M, L, q_tm, 1,
                                  q_f16 ? 1 : 0, q_scale, k_tm, 1,
                                  kv_f16 ? 1 : 0, 8, scores,
                                  scores_token_major ? 1 : 0, 2, Lpad);
    if (rc == 0) {
        size_t sb = (size_t)16 * (size_t)M * (size_t)Lpad * sizeof(float);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)scores, (uint64_t)sb,
                               BPU_MEM_CLEAN);
    }
    return rc;
}

int s600_tae_bmm_qk_gqa_tm_multi(s600_ctx *const *ctxs, int ncores, int M,
                                 int L, const void *q_tm, const void *k_tm,
                                 int q_f16, int kv_f16, float q_scale,
                                 float *scores, int scores_token_major)
{
    if (!ctxs || ncores < 1 || ncores > S600_MAX_CORES || M < 2 || L < 1 ||
        !q_tm || !k_tm || !scores)
        return -1;
    if (ncores == 1)
        return s600_tae_bmm_qk_gqa_tm(ctxs[0], M, L, q_tm, k_tm, q_f16,
                                      kv_f16, q_scale, scores,
                                      scores_token_major);
    for (int i = 0; i < ncores; ++i)
        if (!ctxs[i])
            return -2;
    if (bmm_ensure_long() != 0)
        return -2;
    return bmm_prefill_qk_multi(ctxs, ncores, M, L, q_tm, 1,
                                q_f16 ? 1 : 0, q_scale, k_tm, 1,
                                kv_f16 ? 1 : 0, 8, scores,
                                scores_token_major ? 1 : 0, 2, 0);
}

int s600_tae_bmm_pv_gqa_tm_multi(s600_ctx *const *ctxs, int ncores, int M,
                                 int L, const float *probs,
                                 int probs_token_major, const void *v_tm,
                                 int v_f16, float *out_f32, uint16_t *out_f16,
                                 int out_token_major)
{
    if (!ctxs || ncores < 1 || ncores > S600_MAX_CORES || M < 2 || L < 1 ||
        !probs || !v_tm || (!out_f32 && !out_f16))
        return -1;
    if (ncores == 1)
        return s600_tae_bmm_pv_gqa_tm(ctxs[0], M, L, probs,
                                      probs_token_major, v_tm, v_f16,
                                      out_f32, out_f16, out_token_major);
    for (int i = 0; i < ncores; ++i)
        if (!ctxs[i])
            return -2;
    if (bmm_ensure_long() != 0)
        return -2;
    return bmm_prefill_pv_multi(ctxs, ncores, M, L, probs,
                                probs_token_major ? 1 : 0, 0, v_tm, 1,
                                v_f16 ? 1 : 0, 8, out_f32, out_f16,
                                out_token_major ? 1 : 0, 2, 0);
}

int s600_tae_bmm_pv_gqa_tm_multi_pad(
    s600_ctx *const *ctxs, int ncores, int M, int L, int Lpad,
    const float *probs, int probs_token_major, const void *v_tm, int v_f16,
    float *out_f32, uint16_t *out_f16, int out_token_major)
{
    if (!ctxs || ncores < 1 || ncores > S600_MAX_CORES || M < 2 || L < 1 ||
        Lpad < L || !probs || !v_tm || (!out_f32 && !out_f16))
        return -1;
    if (ncores == 1)
        return s600_tae_bmm_pv_gqa_tm_pad(ctxs[0], M, L, Lpad, probs,
                                          probs_token_major, v_tm, v_f16,
                                          out_f32, out_f16, out_token_major);
    for (int i = 0; i < ncores; ++i)
        if (!ctxs[i])
            return -2;
    if (bmm_ensure_long() != 0)
        return -2;
    int rc = bmm_prefill_pv_multi(ctxs, ncores, M, L, probs,
                                  probs_token_major ? 1 : 0, 1, v_tm, 1,
                                  v_f16 ? 1 : 0, 8, out_f32, out_f16,
                                  out_token_major ? 1 : 0, 2, Lpad);
    if (rc == 0) {
        size_t ob = (size_t)16 * (size_t)M * 128 *
                    (out_f16 ? sizeof(uint16_t) : sizeof(float));
        void *op = out_f16 ? (void *)out_f16 : (void *)out_f32;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)op, (uint64_t)ob,
                               BPU_MEM_CLEAN);
    }
    return rc;
}

/* Exact-shape (four Qwen3 shapes) synchronous helpers, shared by the
 * plain API and the prepared/async plan API. */
static int bmm_exact_prepare(int B, int M, int K, int N, const float *a,
                             const float *b)
{
    const bmm_logical_t *ls = bmm_find_logical(M, K, N);
    if (!ls)
        return -1;
    int idx = (int)(ls - bmm_logical_shapes);
    s600__tae_bmm_init_static();
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(M, ls->Kp, ls->Np);
    if (!ks)
        return -1;
    if (bmm_ensure_device(idx, ls, M) != 0)
        return -2;
    struct bmm_shape_bufs *sb = &g_sb_bufs[idx];
    sb->bq_row_contig = (N == ls->Np);
    size_t a_bytes = (size_t)B * (size_t)M * (size_t)K * sizeof(float);
    size_t b_bytes = (size_t)B * (size_t)K * (size_t)N * sizeof(float);
    size_t c_bytes = (size_t)B * (size_t)M * (size_t)N * sizeof(float);
    size_t aq_bytes = (size_t)BMM_SLOTS * (size_t)M * (size_t)ls->Kp;
    size_t bq_bytes = (size_t)BMM_SLOTS * (size_t)ls->Kp * (size_t)ls->Np;
    size_t out_bytes =
        (size_t)BMM_SLOTS * (size_t)M * (size_t)ls->Np * sizeof(float);
    if (a_bytes > BMM_MAX_A_IN * sizeof(float) ||
        b_bytes > BMM_MAX_B_IN * sizeof(float) ||
        c_bytes > sizeof(g_c_out) || aq_bytes > BMM_MAX_AQ ||
        bq_bytes > BMM_MAX_BQ || out_bytes > BMM_MAX_CQ * sizeof(float))
        return -2;
    struct bmm_quant_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.M = M;
    qc.K = K;
    qc.N = N;
    qc.Kp = ls->Kp;
    qc.Np = ls->Np;
    qc.aq = g_aq[idx];
    qc.bq = g_bq[idx];
    qc.sa = g_sa;
    qc.sb = g_sb;
    (void)M;
    s600__tae_parallel_for(&qc, BMM_HEADS, bmm_quant_head);
    memcpy(sb->aq_dev, g_aq[idx], aq_bytes);
    if (sb->bq_row_contig) {
        size_t slot_bytes = (size_t)K * (size_t)ls->Np;
        size_t slot_stride = (size_t)ls->Kp * (size_t)ls->Np;
        for (int s = 0; s < BMM_SLOTS; ++s)
            memcpy((int8_t *)sb->bq_dev + (size_t)s * slot_stride,
                   g_bq[idx] + (size_t)s * slot_stride, slot_bytes);
    } else {
        memcpy(sb->bq_dev, g_bq[idx], bq_bytes);
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sb->aq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sb->bq_dev, bq_bytes,
                           BPU_MEM_CLEAN);
    return idx;
}

static void bmm_exact_bufs(int idx, int M, void **bufs)
{
    struct bmm_shape_bufs *sb = &g_sb_bufs[idx];
    (void)M;
    bufs[0] = sb->bq_dev;
    bufs[1] = sb->aq_dev;
    bufs[2] = sb->cq_dev;
}

static int bmm_exact_sync(s600_ctx *ctx, int idx, int M, double *t_us)
{
    const s600_tae_bmm_shape_t *ks =
        bmm_find_kernel(M, bmm_logical_shapes[idx].Kp,
                        bmm_logical_shapes[idx].Np);
    if (!ks)
        return -1;
    void *bufs[3];
    bmm_exact_bufs(idx, M, bufs);
    return s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull, (1ull << 2), t_us);
}

static int bmm_exact_async(s600_stream *stream, int idx, int M)
{
    const s600_tae_bmm_shape_t *ks =
        bmm_find_kernel(M, bmm_logical_shapes[idx].Kp,
                        bmm_logical_shapes[idx].Np);
    if (!ks)
        return -1;
    void *bufs[3];
    bmm_exact_bufs(idx, M, bufs);
    return s600_run_ext_async(stream, ks->kernel, bufs, 3, 0ull, (1ull << 2));
}

static int bmm_exact_combine(int idx, int B, int M, int N, float *c)
{
    const bmm_logical_t *ls = &bmm_logical_shapes[idx];
    struct bmm_shape_bufs *sb = &g_sb_bufs[idx];
    struct bmm_combine_ctx cc;
    cc.cq_dev = (const float *)sb->cq_dev;
    cc.sa = g_sa;
    cc.sb = g_sb;
    cc.c = g_c_out;
    cc.M = M;
    cc.N = N;
    cc.Np = ls->Np;
    for (int h = 0; h < BMM_HEADS; ++h)
        bmm_combine_head(&cc, h);
    memcpy(c, g_c_out, (size_t)B * (size_t)M * (size_t)N * sizeof(float));
    return 0;
}

int s600_tae_bmm_f32(s600_ctx *ctx, int B, int M, int K, int N,
                     const float *a, const float *b, float *c)
{
    if (!ctx || !a || !b || !c)
        return -2;
    if (B != BMM_HEADS)
        return -1;
    const bmm_logical_t *ls = bmm_find_logical(M, K, N);
    if (!ls) {
        if (B == BMM_HEADS && M == 1 && K == 128 && N > 0) {
            s600__tae_bmm_init_static();
            /* GQA packing only pays off when it reduces the number of
             * 64-key launches, i.e. N > 64.  For N <= 64 the generic path
             * is one launch too and avoids the full pair-scan of b (which
             * is expensive when b lives in flag-0 device memory). */
            if (N > 64 && bmm_pairs_equal(b, (size_t)128 * (size_t)N))
                return bmm_long_qk_gqa(ctx, N, a, b, c);
            return bmm_long_qk(ctx, N, a, b, c);
        }
        if (B == BMM_HEADS && M == 1 && N == 128 && K > 0) {
            s600__tae_bmm_init_static();
            if (K > 64 && bmm_pairs_equal(b, (size_t)K * 128))
                return bmm_long_pv_gqa(ctx, K, a, b, c);
            return bmm_long_pv(ctx, K, a, b, c);
        }
        /* Prefill / multi-token BMM: 16-row blocks on the existing
         * prefill kernels.  (M=1 keeps the decode long path above.) */
        if (M >= 2 && K == 128 && N > 0) {
            s600__tae_bmm_init_static();
            return bmm_prefill_qk(ctx, M, N, a, 0, 0, 1.0f, b, 0, 0, 16,
                                  1, c, 0, 0);
        }
        if (M >= 2 && N == 128 && K > 0) {
            s600__tae_bmm_init_static();
            return bmm_prefill_pv(ctx, M, K, a, 0, 0, b, 0, 0, 16, 1, c,
                                  NULL, 0, 0);
        }
        return -1;
    }
    int idx = bmm_exact_prepare(B, M, K, N, a, b);
    if (idx < 0)
        return idx == -1 ? -1 : -2;
    if (bmm_exact_sync(ctx, idx, M, NULL) != 0)
        return -2;
    return bmm_exact_combine(idx, B, M, N, c);
}

/* ---- Prepared / async bmm API ------------------------------------- */
static int gqa_qk_prepare_one(int L, const float *a, const float *b)
{
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
    if (!ks || bmm_ensure_long() != 0)
        return -2;
    size_t bq_bytes = (size_t)BMM_SLOTS * 128 * 64;
    gqa_qk_prepare_a(a);
    memcpy(g_laq_dev, g_laq, (size_t)BMM_SLOTS * 16 * 128);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev,
                           (uint64_t)BMM_SLOTS * 16 * 128,
                           BPU_MEM_CLEAN);
    struct gqa_qk_ctx qc;
    qc.b = b;
    qc.L = L;
    qc.st = 0;
    qc.cnt0 = L > 64 ? 64 : L;
    qc.cnt1 = L > 64 ? (L - 64 > 64 ? 64 : L - 64) : 0;
    qc.bq = g_lbq;
    qc.sb = g_long_sb;
    s600__tae_parallel_for(&qc, 16, gqa_qk_b);
    memcpy(g_lbq_dev, g_lbq, bq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                           BPU_MEM_CLEAN);
    return 0;
}

static void gqa_qk_finish_one(int L, float *c)
{
    const float *cq = (const float *)g_lcq_dev;
    int cnt0 = L > 64 ? 64 : L;
    int cnt1 = L > 64 ? (L - 64 > 64 ? 64 : L - 64) : 0;
    for (int ci = 0; ci < 2; ++ci) {
        int cnt = ci == 0 ? cnt0 : cnt1;
        if (cnt <= 0)
            continue;
        for (int g = 0; g < 8; ++g) {
            int base_slot = ci * 24 + g * 3;
            for (int r = 0; r < 2; ++r) {
                int h = 2 * g + r;
                float o0[64], o1[64], o2[64];
                size_t roff = (size_t)r * 64;
                memcpy(o0, cq + ((size_t)(base_slot + 0) * 16 * 64) + roff,
                       (size_t)cnt * sizeof(float));
                memcpy(o1, cq + ((size_t)(base_slot + 1) * 16 * 64) + roff,
                       (size_t)cnt * sizeof(float));
                memcpy(o2, cq + ((size_t)(base_slot + 2) * 16 * 64) + roff,
                       (size_t)cnt * sizeof(float));
                float *dst = c + (size_t)h * (size_t)L + ci * 64;
                float sa = g_long_sa[h];
                const float *sb = g_long_sb + (size_t)(ci * 8 + g) * 64;
                for (int n = 0; n < cnt; ++n) {
                    float acc = 65536.0f * o0[n] +
                                256.0f * (o1[n] + o2[n]);
                    dst[n] = acc * (sa * sb[n]);
                }
            }
        }
    }
}

static int gqa_pv_prepare_one(int L, const float *a, const float *b)
{
    if (bmm_ensure_long() != 0)
        return -2;
    size_t aq_bytes = (size_t)BMM_SLOTS * 16 * 64;
    size_t bq_bytes = (size_t)BMM_SLOTS * 64 * 128;
    struct gqa_pv_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.L = L;
    qc.st = 0;
    qc.cnt0 = L > 64 ? 64 : L;
    qc.cnt1 = L > 64 ? (L - 64 > 64 ? 64 : L - 64) : 0;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    s600__tae_parallel_for(&qc, 16, gqa_pv_task);
    memcpy(g_laq_dev, g_laq, aq_bytes);
    memcpy(g_lbq_dev, g_lbq, bq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev, bq_bytes,
                           BPU_MEM_CLEAN);
    return 0;
}

static void gqa_pv_finish_one(int L, float *c)
{
    const float *cq = (const float *)g_lcq_dev;
    int cnt0 = L > 64 ? 64 : L;
    int cnt1 = L > 64 ? (L - 64 > 64 ? 64 : L - 64) : 0;
    memset(g_long_pv_acc, 0, sizeof(g_long_pv_acc));
    for (int ci = 0; ci < 2; ++ci) {
        int cnt = ci == 0 ? cnt0 : cnt1;
        if (cnt <= 0)
            continue;
        for (int g = 0; g < 8; ++g) {
            int base_slot = ci * 24 + g * 3;
            const float *sb = g_long_sb + (size_t)(ci * 8 + g) * 128;
            for (int r = 0; r < 2; ++r) {
                int h = 2 * g + r;
                float o0[128], o1[128], o2[128];
                size_t roff = (size_t)r * 128;
                memcpy(o0, cq + ((size_t)(base_slot + 0) * 16 * 128) + roff,
                       128 * sizeof(float));
                memcpy(o1, cq + ((size_t)(base_slot + 1) * 16 * 128) + roff,
                       128 * sizeof(float));
                memcpy(o2, cq + ((size_t)(base_slot + 2) * 16 * 128) + roff,
                       128 * sizeof(float));
                float *acc = g_long_pv_acc + (size_t)h * 128;
                float sa = g_long_sa[ci * 16 + h];
                for (int d = 0; d < 128; ++d) {
                    float part = (65536.0f * o0[d] +
                                  256.0f * (o1[d] + o2[d])) *
                                 (sa * sb[d]);
                    acc[d] += part;
                }
            }
        }
    }
    memcpy(c, g_long_pv_acc, sizeof(g_long_pv_acc));
}

/* Generic single-launch (L <= 64) prepared paths used by the plan API.
 * They reuse long_qk_head / long_pv_head with st=0 and one chunk. */
static int gen_qk_prepare_one(int L, const float *a, const float *b)
{
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
    if (!ks || bmm_ensure_long() != 0)
        return -2;
    struct long_qk_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.L = L;
    qc.st = 0;
    qc.cnt = L;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    s600__tae_parallel_for(&qc, BMM_HEADS, long_qk_head);
    memcpy(g_laq_dev, g_laq, (size_t)BMM_SLOTS * 16 * 128);
    memcpy(g_lbq_dev, g_lbq, (size_t)BMM_SLOTS * 128 * 64);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev,
                           (uint64_t)BMM_SLOTS * 16 * 128,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev,
                           (uint64_t)BMM_SLOTS * 128 * 64,
                           BPU_MEM_CLEAN);
    return 0;
}

static void gen_qk_finish_one(int L, float *c)
{
    const float *cq = (const float *)g_lcq_dev;
    for (int h = 0; h < BMM_HEADS; ++h) {
        float o0[64], o1[64], o2[64];
        size_t base0 = (size_t)(3 * h + 0) * 16 * 64;
        size_t base1 = (size_t)(3 * h + 1) * 16 * 64;
        size_t base2 = (size_t)(3 * h + 2) * 16 * 64;
        memcpy(o0, cq + base0, (size_t)L * sizeof(float));
        memcpy(o1, cq + base1, (size_t)L * sizeof(float));
        memcpy(o2, cq + base2, (size_t)L * sizeof(float));
        float *dst = c + (size_t)h * (size_t)L;
        float sa = g_long_sa[h];
        const float *sb = g_long_sb + (size_t)h * 64;
        for (int n = 0; n < L; ++n) {
            float acc = 65536.0f * o0[n] + 256.0f * (o1[n] + o2[n]);
            dst[n] = acc * (sa * sb[n]);
        }
    }
}

static int gen_pv_prepare_one(int L, const float *a, const float *b)
{
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
    if (!ks || bmm_ensure_long() != 0)
        return -2;
    struct long_pv_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.L = L;
    qc.st = 0;
    qc.cnt = L;
    qc.aq = g_laq;
    qc.bq = g_lbq;
    qc.sa = g_long_sa;
    qc.sb = g_long_sb;
    s600__tae_parallel_for(&qc, BMM_HEADS, long_pv_head);
    memcpy(g_laq_dev, g_laq, (size_t)BMM_SLOTS * 16 * 64);
    memcpy(g_lbq_dev, g_lbq, (size_t)BMM_SLOTS * 64 * 128);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_laq_dev,
                           (uint64_t)BMM_SLOTS * 16 * 64,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_lbq_dev,
                           (uint64_t)BMM_SLOTS * 64 * 128,
                           BPU_MEM_CLEAN);
    return 0;
}

static void gen_pv_finish_one(int L, float *c)
{
    (void)L;
    const float *cq = (const float *)g_lcq_dev;
    for (int h = 0; h < BMM_HEADS; ++h) {
        float o0[128], o1[128], o2[128];
        size_t base0 = (size_t)(3 * h + 0) * 16 * 128;
        size_t base1 = (size_t)(3 * h + 1) * 16 * 128;
        size_t base2 = (size_t)(3 * h + 2) * 16 * 128;
        memcpy(o0, cq + base0, 128 * sizeof(float));
        memcpy(o1, cq + base1, 128 * sizeof(float));
        memcpy(o2, cq + base2, 128 * sizeof(float));
        float *dst = c + (size_t)h * 128;
        float sa = g_long_sa[h];
        const float *sb = g_long_sb + (size_t)h * 128;
        for (int d = 0; d < 128; ++d) {
            float part = (65536.0f * o0[d] + 256.0f * (o1[d] + o2[d])) *
                         (sa * sb[d]);
            dst[d] = part;
        }
    }
}

struct s600_tae_bmm_plan {
    int B, M, K, N;
    int kind; /* 0 exact, 1 long QK, 2 long PV */
    int idx;
    int pending; /* 0 idle, 1 single launch, 2 g_c_out, 3 g_long_pv_acc */
    int used_gqa;
    s600_stream *stream;
};

int s600_tae_bmm_plan_create(int B, int M, int K, int N,
                             s600_tae_bmm_plan_t **out)
{
    if (!out || B != BMM_HEADS || M <= 0 || K <= 0 || N <= 0)
        return -1;
    int kind = -1;
    const bmm_logical_t *ls = bmm_find_logical(M, K, N);
    if (ls)
        kind = 0;
    else if (M == 1 && K == 128)
        kind = 1;
    else if (M == 1 && N == 128)
        kind = 2;
    else
        return -1;
    s600_tae_bmm_plan_t *p = (s600_tae_bmm_plan_t *)calloc(1, sizeof(*p));
    if (!p)
        return -2;
    p->B = B;
    p->M = M;
    p->K = K;
    p->N = N;
    p->kind = kind;
    p->idx = ls ? (int)(ls - bmm_logical_shapes) : -1;
    *out = p;
    return 0;
}

void s600_tae_bmm_plan_destroy(s600_tae_bmm_plan_t *plan)
{
    free(plan);
}

int s600_tae_bmm_plan_submit(s600_tae_bmm_plan_t *plan, s600_ctx *ctx,
                             s600_stream *stream, const float *a,
                             const float *b)
{
    if (!plan || !ctx || !a || !b || plan->pending)
        return -1;
    int B = plan->B, M = plan->M, K = plan->K, N = plan->N;
    plan->stream = stream;
    plan->used_gqa = 0;
    if (plan->kind == 0) {
        s600__tae_bmm_init_static();
        int idx = bmm_exact_prepare(B, M, K, N, a, b);
        if (idx < 0)
            return idx == -1 ? -1 : -2;
        plan->idx = idx;
        if (stream) {
            if (bmm_exact_async(stream, idx, M) != 0)
                return -2;
        } else {
            if (bmm_exact_sync(ctx, idx, M, NULL) != 0)
                return -2;
        }
        plan->pending = 1;
        return 0;
    }
    /* Long paths.  Single-launch shapes (generic L <= 64, or GQA-packed
     * L <= 128 with L > 64) can be enqueued asynchronously; other long
     * shapes execute synchronously into the shared result buffer in
     * submit() and are copied in finish(). */
    s600__tae_bmm_init_static();
    if (plan->kind == 1) {
        int L = N;
        int paired = L > 64 &&
                     bmm_pairs_equal(b, (size_t)128 * (size_t)L);
        if (L <= 64 || (paired && L <= 128)) {
            const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 128, 64);
            int prep;
            if (!ks)
                return -2;
            prep = L <= 64 ? gen_qk_prepare_one(L, a, b)
                           : gqa_qk_prepare_one(L, a, b);
            if (prep != 0)
                return -2;
            void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
            int rc;
            if (stream)
                rc = s600_run_ext_async(stream, ks->kernel, bufs, 3, 0ull,
                                        (1ull << 2));
            else
                rc = s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull,
                                     (1ull << 2), NULL);
            if (rc != 0)
                return -2;
            plan->pending = 1;
            plan->used_gqa = L > 64;
            return 0;
        }
        if ((size_t)BMM_HEADS * (size_t)L > sizeof(g_c_out) / sizeof(float))
            return -1;
        int rc = paired ? bmm_long_qk_gqa(ctx, L, a, b, g_c_out)
                        : bmm_long_qk(ctx, L, a, b, g_c_out);
        if (rc != 0)
            return rc;
        plan->pending = 2;
        return 0;
    }
    /* kind == 2: PV */
    {
        int L = K;
        int paired = L > 64 &&
                     bmm_pairs_equal(b, (size_t)L * 128);
        if (L <= 64 || (paired && L <= 128)) {
            const s600_tae_bmm_shape_t *ks = bmm_find_kernel(16, 64, 128);
            int prep;
            if (!ks)
                return -2;
            prep = L <= 64 ? gen_pv_prepare_one(L, a, b)
                           : gqa_pv_prepare_one(L, a, b);
            if (prep != 0)
                return -2;
            void *bufs[3] = { g_lbq_dev, g_laq_dev, g_lcq_dev };
            int rc;
            if (stream)
                rc = s600_run_ext_async(stream, ks->kernel, bufs, 3, 0ull,
                                        (1ull << 2));
            else
                rc = s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0ull,
                                     (1ull << 2), NULL);
            if (rc != 0)
                return -2;
            plan->pending = 1;
            plan->used_gqa = L > 64;
            return 0;
        }
        int rc = paired ? bmm_long_pv_gqa(ctx, L, a, b, g_long_pv_acc)
                        : bmm_long_pv(ctx, L, a, b, g_long_pv_acc);
        if (rc != 0)
            return rc;
        plan->pending = 3;
        return 0;
    }
}

int s600_tae_bmm_plan_finish(s600_tae_bmm_plan_t *plan, float *c)
{
    if (!plan || !c || !plan->pending)
        return -1;
    int rc = 0;
    if (plan->pending == 1) {
        if (plan->stream && s600_stream_sync(plan->stream) != 0)
            return -2;
        if (plan->kind == 0)
            rc = bmm_exact_combine(plan->idx, plan->B, plan->M, plan->N, c);
        else if (plan->kind == 1) {
            if (plan->used_gqa)
                gqa_qk_finish_one(plan->N, c);
            else
                gen_qk_finish_one(plan->N, c);
        } else if (plan->kind == 2) {
            if (plan->used_gqa)
                gqa_pv_finish_one(plan->K, c);
            else
                gen_pv_finish_one(plan->K, c);
        }
        else
            rc = -1;
    } else if (plan->pending == 2) {
        memcpy(c, g_c_out,
               (size_t)plan->B * (size_t)plan->M * (size_t)plan->N *
                   sizeof(float));
    } else if (plan->pending == 3) {
        memcpy(c, g_long_pv_acc,
               (size_t)plan->B * (size_t)plan->M * (size_t)plan->N *
                   sizeof(float));
    }
    plan->pending = 0;
    return rc;
}

int s600_tae_bmm_plan_exec(s600_tae_bmm_plan_t *plan, s600_ctx *ctx,
                           const float *a, const float *b, float *c)
{
    int rc = s600_tae_bmm_plan_submit(plan, ctx, NULL, a, b);
    if (rc != 0)
        return rc;
    return s600_tae_bmm_plan_finish(plan, c);
}
