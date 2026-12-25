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
static int8_t g_aq[BMM_MAX_AQ];
static int8_t g_bq[BMM_MAX_BQ];
static float g_sa[BMM_MAX_SA];
static float g_sb[BMM_MAX_SB];

static void *g_aq_dev;
static void *g_bq_dev;
static void *g_cq_dev;
static int g_bmm_dev_tried;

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

static int bmm_ensure_device(void)
{
    if (g_bmm_dev_tried)
        return (g_aq_dev && g_bq_dev && g_cq_dev) ? 0 : -1;
    g_bmm_dev_tried = 1;
    bpu_addr_t a = hb_bpu_mem_alloc(BMM_MAX_AQ, BPU_CACHEABLE);
    bpu_addr_t b = hb_bpu_mem_alloc(BMM_MAX_BQ, BPU_CACHEABLE);
    bpu_addr_t c = hb_bpu_mem_alloc((uint64_t)BMM_MAX_CQ * sizeof(float),
                                    BPU_CACHEABLE);
    if (!a || !b || !c) {
        if (a)
            hb_bpu_mem_free(a);
        if (b)
            hb_bpu_mem_free(b);
        if (c)
            hb_bpu_mem_free(c);
        return -1;
    }
    g_aq_dev = (void *)(uintptr_t)a;
    g_bq_dev = (void *)(uintptr_t)b;
    g_cq_dev = (void *)(uintptr_t)c;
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
    const int8_t zero = 0;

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
        int k = 0;
        for (; k < K; ++k) {
            float x = row[k];
            int8_t qh = bmm_q_i8(x * inv);
            float r = x * inv256 - (float)qh * 256.0f;
            int8_t ql = bmm_q_i8(r);
            hi0[k] = qh;
            hi1[k] = qh;
            lo[k] = ql;
        }
        for (; k < Kp; ++k) {
            hi0[k] = zero;
            hi1[k] = zero;
            lo[k] = zero;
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
    for (int n = N; n < Np; ++n) {
        sinv[n] = 0.0f;
        sinv256[n] = 0.0f;
    }
    for (int k = 0; k < Kp; ++k) {
        int8_t *row0 = c->bq + (((size_t)(3 * h + 0) * Kp + k) * Np);
        int8_t *row1 = c->bq + (((size_t)(3 * h + 1) * Kp + k) * Np);
        int8_t *row2 = c->bq + (((size_t)(3 * h + 2) * Kp + k) * Np);
        if (k < K) {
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
            for (int n = N; n < Np; ++n) {
                row0[n] = zero;
                row1[n] = zero;
                row2[n] = zero;
            }
        } else {
            memset(row0, 0, (size_t)Np);
            memset(row1, 0, (size_t)Np);
            memset(row2, 0, (size_t)Np);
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
               (size_t)Np * sizeof(float));
        memcpy(o1, c->cq_dev + (((size_t)(3 * h + 1) * M + m) * Np),
               (size_t)Np * sizeof(float));
        memcpy(o2, c->cq_dev + (((size_t)(3 * h + 2) * M + m) * Np),
               (size_t)Np * sizeof(float));
        float *dst = c->c + ((size_t)h * M + m) * N;
        float sa = c->sa[h * M + m];
        for (int n = 0; n < N; ++n) {
            float acc = 65536.0f * o0[n] + 256.0f * (o1[n] + o2[n]);
            dst[n] = acc * (sa * c->sb[h * N + n]);
        }
    }
}

int s600_tae_bmm_f32(s600_ctx *ctx, int B, int M, int K, int N,
                     const float *a, const float *b, float *c)
{
    if (!ctx || !a || !b || !c)
        return -2;
    if (B != BMM_HEADS)
        return -1;
    const bmm_logical_t *ls = bmm_find_logical(M, K, N);
    if (!ls)
        return -1;
    s600__tae_bmm_init_static();
    const s600_tae_bmm_shape_t *ks = bmm_find_kernel(M, ls->Kp, ls->Np);
    if (!ks)
        return -1;
    if (bmm_ensure_device() != 0)
        return -2;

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

    /* One parallel phase: per-head bulk copy from caller (flag-0 safe) +
     * hi/lo quantization/zero-padded packing into g_aq/g_bq. */
    struct bmm_quant_ctx qc;
    qc.a = a;
    qc.b = b;
    qc.M = M;
    qc.K = K;
    qc.N = N;
    qc.Kp = ls->Kp;
    qc.Np = ls->Np;
    qc.aq = g_aq;
    qc.bq = g_bq;
    qc.sa = g_sa;
    qc.sb = g_sb;
    s600__tae_parallel_for(&qc, BMM_HEADS, bmm_quant_head);

    /* Padded batch operands are fixed per-process cacheable BPU buffers. */
    memcpy(g_aq_dev, g_aq, aq_bytes);
    memcpy(g_bq_dev, g_bq, bq_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_aq_dev, aq_bytes,
                           BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_bq_dev, bq_bytes,
                           BPU_MEM_CLEAN);

    void *bufs[3];
    bufs[0] = g_bq_dev; /* kernel buf0 = B (K x N) */
    bufs[1] = g_aq_dev; /* kernel buf1 = A (M x K) */
    bufs[2] = g_cq_dev; /* kernel buf2 = out f32 */
    double t_us = 0.0;
    if (s600_run_ext_ex(ctx, ks->kernel, bufs, 3, 0, 1ull << 2, &t_us) != 0)
        return -2;

    /* One parallel phase: copy each head's 3 output rows from BPU + combine
     * directly into the host C buffer, then one bulk copy to the caller. */
    struct bmm_combine_ctx cc;
    cc.cq_dev = (const float *)g_cq_dev;
    cc.sa = g_sa;
    cc.sb = g_sb;
    cc.c = g_c_out;
    cc.M = M;
    cc.N = N;
    cc.Np = ls->Np;
    s600__tae_parallel_for(&cc, BMM_HEADS, bmm_combine_head);

    memcpy(c, g_c_out, c_bytes);
    return 0;
}
