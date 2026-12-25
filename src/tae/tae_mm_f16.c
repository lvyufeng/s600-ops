/*
 * Qwen3 fp16 matmul on TAE via 3-term int8 hi/lo decomposition.
 *
 * A (M x K, half) and B (K x N, half) are split on the host as
 *     x ~= s * (256 * q_hi + q_lo),  q_hi, q_lo in [-128,127],
 * with per-row scales sA[m] and per-column scales sB[n]
 * (s = max|x| / 32512).  The ACU-only int8 kernels compute
 *     o1 = Ahi @ Bhi,  o2 = Ahi @ Blo,  o3 = Alo @ Bhi
 * exactly as f32 (scale 1.0); the host combines
 *     C = sA[m] * sB[n] * (65536*o1 + 256*(o2 + o3)).
 *
 * Weights are preprocessed once by s600_tae_mm_f16_weight_prepare() and
 * cached as hi/lo int8 in BPU device memory + per-column scales on the host,
 * so the decode/prefill paths do not re-quantize or copy weights.
 *
 * Important performance notes (torch_fl / flagos integration):
 *  - Device tensors are hb_bpu_mem_alloc(..., 0) (non-cacheable) mappings.
 *    Scalar loads from them are ~100x slower than host memory, so this file
 *    NEVER reads/writes a caller buffer element-by-element.  A, B and C are
 *    moved with memcpy (parallel for B) and all quantization/scaling work is
 *    done in ordinary host memory.
 *  - weight_prepare() copies the fp16 source to a host buffer in parallel
 *    (18 threads reach ~12.7 GB/s flag0->host vs 1.5 GB/s for one thread),
 *    runs a NEON+multi-threaded hi/lo quantization, then copies the result to
 *    BPU memory once.  Numerically it uses the same formulas as the original
 *    scalar implementation (and falls back to scalar for non-multiple-of-8
 *    tails).
 */
#include "s600tae.h"
#include "tae_mm_f16_internal.h"

#include <hb_bpu_mem.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define TAE_MM_HAVE_NEON 1
#endif

typedef _Float16 s600_half_t;

#define S600_HILO_SMAX 32512.0f
#define S600_TAE_MM_EXT_ELEMS (16ull * 1024ull * 1024ull)
#define TAE_MAX_THREADS 32
#define TAE_PAR_CHUNK 16384u

static int shape_exists(int M, int K, int N);

struct s600_tae_mm_f16_weight {
    int K, N;
    void *b_dev;     /* one BPU allocation: hi then lo, 2*K*N bytes */
    int8_t *hi_dev;  /* K x N, row-major (kernel buffer 0 layout) */
    int8_t *lo_dev;  /* K x N, row-major; b_dev + K*N */
    int8_t *hi_host; /* optional host copy for the copy path (small weights) */
    int8_t *lo_host;
    float *scale;    /* N per-column scales */
};

/* ------------------------------------------------------------------ */
/* scalar fallbacks / reference formulas                              */
/* ------------------------------------------------------------------ */

static inline float h2f(uint16_t h)
{
    s600_half_t v;
    memcpy(&v, &h, sizeof(h));
    return (float)v;
}

static inline uint16_t f2h(float f)
{
    s600_half_t v = (s600_half_t)f;
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

static inline float absf_local(float x)
{
    return x < 0.0f ? -x : x;
}

/* Round to nearest integer and clamp to int8.  (x != x) is NaN. */
static inline int8_t q_i8(float x)
{
    if (x != x)
        return 0;
    if (x >= 127.0f)
        return 127;
    if (x <= -128.0f)
        return -128;
    return (int8_t)(x >= 0.0f ? (int)(x + 0.5f) : (int)(x - 0.5f));
}

static float max_abs_row_scalar(const uint16_t *src, int K)
{
    float amax = 0.0f;
    int k;
    for (k = 0; k < K; ++k) {
        float ax = absf_local(h2f(src[k]));
        if (ax > amax)
            amax = ax;
    }
    return amax;
}

/* Scalar quantization of one row with a fixed per-row scale. */
static void __attribute__((unused))
quant_row_scalar(const uint16_t *src, int K, float inv, int8_t *hi, int8_t *lo)
{
    float inv256 = inv * 256.0f;
    int k;
    for (k = 0; k < K; ++k) {
        float x = h2f(src[k]);
        int qh = q_i8(x * inv);
        float r = x * inv256 - (float)qh * 256.0f;
        int ql = q_i8(r);
        hi[k] = (int8_t)qh;
        lo[k] = (int8_t)ql;
    }
}

/* ------------------------------------------------------------------ */
/* NEON helpers                                                       */
/* ------------------------------------------------------------------ */

#ifdef TAE_MM_HAVE_NEON
static inline void tae_load8_half(const uint16_t *p, float32x4_t *lo,
                                  float32x4_t *hi)
{
    uint16x8_t u = vld1q_u16(p);
    float16x8_t h = vreinterpretq_f16_u16(u);
    *lo = vcvt_f32_f16(vget_low_f16(h));
    *hi = vcvt_f32_f16(vget_high_f16(h));
}

static inline int32x4_t tae_round_clamp_i32(float32x4_t y)
{
    const float32x4_t zero = vdupq_n_f32(0.0f);
    uint32x4_t is_neg = vcltq_f32(y, zero);
    float32x4_t add = vbslq_f32(is_neg, vdupq_n_f32(-0.5f),
                                vdupq_n_f32(0.5f));
    float32x4_t r = vaddq_f32(y, add);
    int32x4_t i = vcvtq_s32_f32(r);
    i = vmaxq_s32(i, vdupq_n_s32(-128));
    i = vminq_s32(i, vdupq_n_s32(127));
    /* NaN -> 0 (scalar q_i8 returns 0 for NaN). */
    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(y, y));
    return vbslq_s32(is_nan, vdupq_n_s32(0), i);
}

static inline int8x8_t tae_pack_i8(int32x4_t a, int32x4_t b)
{
    int16x4_t a16 = vqmovn_s32(a);
    int16x4_t b16 = vqmovn_s32(b);
    return vqmovn_s16(vcombine_s16(a16, b16));
}

/* Quantize 8 halfs with fixed per-lane scales.  inv0/inv1 hold 1/(256*s),
 * inv256_0/inv256_1 hold inv*256.  Matches the scalar formula:
 *   qh = q_i8(x*inv);
 *   r  = x*inv256 - (float)qh*256.0f;
 *   ql = q_i8(r);
 */
static inline void tae_quant8_inv(const float32x4_t x0,
                                  const float32x4_t x1, float32x4_t inv0,
                                  float32x4_t inv1, float32x4_t inv256_0,
                                  float32x4_t inv256_1, int8x8_t *qhi,
                                  int8x8_t *qlo)
{
    float32x4_t y0 = vmulq_f32(x0, inv0);
    float32x4_t y1 = vmulq_f32(x1, inv1);
    int32x4_t qh0 = tae_round_clamp_i32(y0);
    int32x4_t qh1 = tae_round_clamp_i32(y1);
    *qhi = tae_pack_i8(qh0, qh1);

    const float32x4_t c256 = vdupq_n_f32(256.0f);
    float32x4_t qhf0 = vcvtq_f32_s32(qh0);
    float32x4_t qhf1 = vcvtq_f32_s32(qh1);
    float32x4_t t0 = vmulq_f32(qhf0, c256);
    float32x4_t t1 = vmulq_f32(qhf1, c256);
    /* The scalar formula r = x*inv256 - (float)qh*256 was compiled with
     * FMA on the board; use the same single-rounding form so ql matches the
     * previous implementation bit-for-bit. */
    float32x4_t r0 = vfmaq_f32(vnegq_f32(t0), x0, inv256_0);
    float32x4_t r1 = vfmaq_f32(vnegq_f32(t1), x1, inv256_1);
    int32x4_t ql0 = tae_round_clamp_i32(r0);
    int32x4_t ql1 = tae_round_clamp_i32(r1);
    *qlo = tae_pack_i8(ql0, ql1);
}

static inline void tae_quant8(const float32x4_t x0, const float32x4_t x1,
                              float32x4_t inv, float32x4_t inv256,
                              int8x8_t *qhi, int8x8_t *qlo)
{
    tae_quant8_inv(x0, x1, inv, inv, inv256, inv256, qhi, qlo);
}

static float tae_max_abs_row(const uint16_t *src, int K)
{
    float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        float32x4_t a, b;
        tae_load8_half(src + k, &a, &b);
        m0 = vmaxq_f32(m0, vabsq_f32(a));
        m1 = vmaxq_f32(m1, vabsq_f32(b));
    }
    float32x4_t m = vmaxq_f32(m0, m1);
    float amax = vmaxvq_f32(m);
    if (amax != amax) {
        /* NaN present; reproduce scalar max semantics exactly. */
        return max_abs_row_scalar(src, K);
    }
    for (; k < K; ++k) {
        float ax = absf_local(h2f(src[k]));
        if (ax > amax)
            amax = ax;
    }
    return amax;
}

static void tae_quant_row(const uint16_t *src, int K, float inv, int8_t *hi,
                          int8_t *lo)
{
    float inv256 = inv * 256.0f;
    float32x4_t vinv = vdupq_n_f32(inv);
    float32x4_t vinv256 = vdupq_n_f32(inv256);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        float32x4_t x0, x1;
        int8x8_t qh, ql;
        tae_load8_half(src + k, &x0, &x1);
        tae_quant8(x0, x1, vinv, vinv256, &qh, &ql);
        vst1_s8(hi + k, qh);
        vst1_s8(lo + k, ql);
    }
    for (; k < K; ++k) {
        float x = h2f(src[k]);
        int qh = q_i8(x * inv);
        float r = x * inv256 - (float)qh * 256.0f;
        hi[k] = (int8_t)qh;
        lo[k] = (int8_t)q_i8(r);
    }
}
#else /* !TAE_MM_HAVE_NEON */
static float tae_max_abs_row(const uint16_t *src, int K)
{
    return max_abs_row_scalar(src, K);
}

static void tae_quant_row(const uint16_t *src, int K, float inv, int8_t *hi,
                          int8_t *lo)
{
    quant_row_scalar(src, K, inv, hi, lo);
}
#endif

/* ------------------------------------------------------------------ */
/* persistent worker pool                                             */
/* ------------------------------------------------------------------ */

static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pool_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_pool_done = PTHREAD_COND_INITIALIZER;
static int g_pool_init = 0;
static int g_pool_nthreads = 1; /* total threads, including the caller */
static pthread_t g_pool_threads[TAE_MAX_THREADS - 1];
static unsigned long g_pool_gen = 0;
static int g_pool_active = 0;
static int g_pool_ntasks = 0;
static int g_pool_next = 0;
static s600_tae_task_fn g_pool_fn = NULL;
static void *g_pool_ctx = NULL;
static int g_pool_stop = 0;

static void *tae_pool_worker(void *arg)
{
    unsigned long my_gen = 0;
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_pool_mu);
        while (!g_pool_stop && g_pool_gen == my_gen)
            pthread_cond_wait(&g_pool_start, &g_pool_mu);
        if (g_pool_stop) {
            pthread_mutex_unlock(&g_pool_mu);
            break;
        }
        my_gen = g_pool_gen;
        s600_tae_task_fn fn = g_pool_fn;
        void *ctx = g_pool_ctx;
        int ntasks = g_pool_ntasks;
        pthread_mutex_unlock(&g_pool_mu);
        for (;;) {
            int idx = __atomic_fetch_add(&g_pool_next, 1, __ATOMIC_RELAXED);
            if (idx >= ntasks)
                break;
            if (fn)
                fn(ctx, idx);
        }
        pthread_mutex_lock(&g_pool_mu);
        if (--g_pool_active == 0)
            pthread_cond_signal(&g_pool_done);
        pthread_mutex_unlock(&g_pool_mu);
    }
    return NULL;
}

static int tae_pool_threads(void)
{
    if (g_pool_init)
        return g_pool_nthreads;
    int n = (int)sysconf(_SC_NPROCESSORS_ONLN);
    const char *e = getenv("S600_TAE_THREADS");
    if (e && *e) {
        int v = atoi(e);
        if (v > 0)
            n = v;
    }
    if (n < 1)
        n = 1;
    if (n > TAE_MAX_THREADS)
        n = TAE_MAX_THREADS;
    g_pool_init = 1;
    g_pool_nthreads = 1;
    for (int i = 1; i < n; ++i) {
        if (pthread_create(&g_pool_threads[i - 1], NULL, tae_pool_worker,
                           NULL) != 0) {
            fprintf(stderr, "s600_tae_mm_f16: pthread_create failed, "
                            "using %d threads\n", g_pool_nthreads);
            break;
        }
        g_pool_nthreads++;
    }
    return g_pool_nthreads;
}

/* Run ntasks independent calls fn(ctx, task), task in [0, ntasks).
 * The caller's thread participates in executing tasks. */
static void tae_parallel_for(void *ctx, int ntasks, s600_tae_task_fn fn)
{
    if (ntasks <= 0)
        return;
    int nthreads = tae_pool_threads();
    int nw = nthreads - 1;
    if (nw <= 0 || ntasks == 1) {
        for (int i = 0; i < ntasks; ++i)
            fn(ctx, i);
        return;
    }
    pthread_mutex_lock(&g_pool_mu);
    g_pool_fn = fn;
    g_pool_ctx = ctx;
    g_pool_ntasks = ntasks;
    g_pool_next = 0;
    g_pool_active = nw;
    g_pool_gen++;
    pthread_cond_broadcast(&g_pool_start);
    pthread_mutex_unlock(&g_pool_mu);
    for (;;) {
        int idx = __atomic_fetch_add(&g_pool_next, 1, __ATOMIC_RELAXED);
        if (idx >= ntasks)
            break;
        fn(ctx, idx);
    }
    pthread_mutex_lock(&g_pool_mu);
    while (g_pool_active > 0)
        pthread_cond_wait(&g_pool_done, &g_pool_mu);
    pthread_mutex_unlock(&g_pool_mu);
}

static int tae_tasks_for_size(size_t n, size_t chunk)
{
    if (n < chunk)
        return 1;
    int nthreads = tae_pool_threads();
    if (nthreads <= 1)
        return 1;
    size_t t = (n + chunk - 1) / chunk;
    if (t > (size_t)nthreads)
        t = (size_t)nthreads;
    return (int)t;
}

/* ------------------------------------------------------------------ */
/* host scratch buffers                                               */
/* ------------------------------------------------------------------ */

static int grow_host_buf(void **p, size_t *cap, size_t need)
{
    if (need <= *cap)
        return 0;
    void *np = malloc(need ? need : 1);
    if (!np)
        return -1;
    free(*p);
    *p = np;
    *cap = need;
    return 0;
}

/* Per-call host scratch.  The API is not thread-safe (documented). */
static uint16_t *g_a_host;
static size_t g_a_host_cap;
static int8_t *g_a_hi_host, *g_a_lo_host;
static size_t g_a_hi_cap, g_a_lo_cap;
static float *g_acc_host, *g_tmp_host;
static size_t g_acc_cap, g_tmp_cap;
static uint16_t *g_out16_host;
static size_t g_out16_cap;

static int ensure_mm_host(size_t a_elems, size_t out_elems)
{
    if (grow_host_buf((void **)&g_a_host, &g_a_host_cap,
                      a_elems * sizeof(uint16_t)) != 0)
        return -1;
    if (grow_host_buf((void **)&g_a_hi_host, &g_a_hi_cap, a_elems) != 0 ||
        grow_host_buf((void **)&g_a_lo_host, &g_a_lo_cap, a_elems) != 0)
        return -1;
    if (grow_host_buf((void **)&g_acc_host, &g_acc_cap,
                      out_elems * sizeof(float)) != 0 ||
        grow_host_buf((void **)&g_tmp_host, &g_tmp_cap,
                      out_elems * sizeof(float)) != 0)
        return -1;
    if (grow_host_buf((void **)&g_out16_host, &g_out16_cap,
                      out_elems * sizeof(uint16_t)) != 0)
        return -1;
    return 0;
}

/* BPU scratch (only needed by the ext path). */
static void *g_a_hi, *g_a_lo, *g_out;
static size_t g_a_cap, g_out_cap;

static int ensure_scratch(size_t a_bytes, size_t out_bytes)
{
    if (a_bytes > g_a_cap) {
        size_t cap = a_bytes < 65536u ? 65536u : a_bytes;
        bpu_addr_t hi = hb_bpu_mem_alloc((uint64_t)cap, BPU_CACHEABLE);
        bpu_addr_t lo = hb_bpu_mem_alloc((uint64_t)cap, BPU_CACHEABLE);
        if (!hi || !lo) {
            if (hi)
                hb_bpu_mem_free(hi);
            if (lo)
                hb_bpu_mem_free(lo);
            return -1;
        }
        if (g_a_hi)
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_a_hi);
        if (g_a_lo)
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_a_lo);
        g_a_hi = (void *)(uintptr_t)hi;
        g_a_lo = (void *)(uintptr_t)lo;
        g_a_cap = cap;
    }
    if (out_bytes > g_out_cap) {
        size_t cap = out_bytes;
        bpu_addr_t addr = hb_bpu_mem_alloc((uint64_t)cap, BPU_CACHEABLE);
        if (!addr)
            return -1;
        if (g_out)
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_out);
        g_out = (void *)(uintptr_t)addr;
        g_out_cap = cap;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* weight_prepare: parallel source copy + NEON quantization + transpose */
/* ------------------------------------------------------------------ */

#define TAE_NB 64

struct copy_ctx {
    const uint8_t *src;
    uint8_t *dst;
    size_t nbytes;
    int ntasks;
};

static void copy_task(void *vctx, int tid)
{
    struct copy_ctx *c = (struct copy_ctx *)vctx;
    size_t base = c->nbytes / (size_t)c->ntasks;
    size_t rem = c->nbytes % (size_t)c->ntasks;
    size_t off = base * (size_t)tid +
                 ((size_t)tid < rem ? (size_t)tid : rem);
    size_t len = base + ((size_t)tid < rem ? 1 : 0);
    if (len)
        memcpy(c->dst + off, c->src + off, len);
}

static void parallel_memcpy(void *dst, const void *src, size_t nbytes)
{
    if (nbytes == 0)
        return;
    int ntasks = tae_tasks_for_size(nbytes, 65536);
    if (ntasks <= 1) {
        memcpy(dst, src, nbytes);
        return;
    }
    struct copy_ctx c;
    c.src = (const uint8_t *)src;
    c.dst = (uint8_t *)dst;
    c.nbytes = nbytes;
    c.ntasks = ntasks;
    tae_parallel_for(&c, ntasks, copy_task);
}

/* Internal entry point shared with tae_bmm.c (same persistent pool). */
void s600__tae_parallel_for(void *ctx, int ntasks, s600_tae_task_fn fn)
{
    tae_parallel_for(ctx, ntasks, fn);
}

/* Transpose [nb][K] int8 rows to dest[K][N] starting at column n0. */
static void transpose_store(int8_t *dst_hi, int8_t *dst_lo,
                            const int8_t *hi_rows, const int8_t *lo_rows, int K,
                            int N, int n0, int nb)
{
    int8_t th[TAE_NB][TAE_NB];
    int8_t tl[TAE_NB][TAE_NB];
    int k0;
    for (k0 = 0; k0 < K; k0 += TAE_NB) {
        int klen = K - k0 < TAE_NB ? K - k0 : TAE_NB;
        int j, kk;
        for (j = 0; j < nb; ++j) {
            const int8_t *rh = hi_rows + (size_t)j * K + k0;
            const int8_t *rl = lo_rows + (size_t)j * K + k0;
            for (kk = 0; kk < klen; ++kk) {
                th[kk][j] = rh[kk];
                tl[kk][j] = rl[kk];
            }
        }
        for (kk = 0; kk < klen; ++kk) {
            memcpy(dst_hi + (size_t)(k0 + kk) * N + n0, th[kk], (size_t)nb);
            memcpy(dst_lo + (size_t)(k0 + kk) * N + n0, tl[kk], (size_t)nb);
        }
    }
}

struct prep_bnk1_ctx {
    const uint16_t *src; /* host, N x K */
    int K, N, nblocks, ntasks;
    int8_t *hi, *lo; /* host, K x N */
    float *scale;    /* N */
    uint8_t *ws;     /* per-task workspace: hi_rows NB*K, lo_rows NB*K */
    size_t ws_stride;
};

static void prep_bnk1_task(void *vctx, int tid)
{
    struct prep_bnk1_ctx *c = (struct prep_bnk1_ctx *)vctx;
    int8_t *hi_rows = (int8_t *)(c->ws + (size_t)tid * c->ws_stride);
    int8_t *lo_rows = hi_rows + (size_t)TAE_NB * c->K;
    int bi;
    for (bi = tid; bi < c->nblocks; bi += c->ntasks) {
        int n0 = bi * TAE_NB;
        int nb = c->N - n0 < TAE_NB ? c->N - n0 : TAE_NB;
        int j;
        for (j = 0; j < nb; ++j) {
            const uint16_t *row = c->src + (size_t)(n0 + j) * c->K;
            float amax = tae_max_abs_row(row, c->K);
            float s = amax > 0.0f ? amax / S600_HILO_SMAX : 1.0f;
            float inv = 1.0f / (256.0f * s);
            c->scale[n0 + j] = s;
            tae_quant_row(row, c->K, inv, hi_rows + (size_t)j * c->K,
                          lo_rows + (size_t)j * c->K);
        }
        transpose_store(c->hi, c->lo, hi_rows, lo_rows, c->K, c->N, n0, nb);
    }
}

struct prep_bnk0_ctx {
    const uint16_t *src; /* host, K x N */
    int K, N, nblocks, ntasks;
    int8_t *hi, *lo; /* host, K x N */
    float *scale;    /* N */
};

static void prep_bnk0_task(void *vctx, int tid)
{
    struct prep_bnk0_ctx *c = (struct prep_bnk0_ctx *)vctx;
    float amax[TAE_NB];
    float inv[TAE_NB];
    float inv256[TAE_NB];
    int bi;
    for (bi = tid; bi < c->nblocks; bi += c->ntasks) {
        int n0 = bi * TAE_NB;
        int nb = c->N - n0 < TAE_NB ? c->N - n0 : TAE_NB;
        int k, j;
        for (j = 0; j < nb; ++j)
            amax[j] = 0.0f;
        /* pass 1: per-column abs max (contiguous along columns) */
        for (k = 0; k < c->K; ++k) {
            const uint16_t *row = c->src + (size_t)k * c->N + n0;
            j = 0;
#ifdef TAE_MM_HAVE_NEON
            float32x4_t av[TAE_NB / 4];
            int g, ng = nb / 4;
            for (g = 0; g < ng; ++g)
                av[g] = vdupq_n_f32(0.0f);
            for (; j + 4 <= nb; j += 4) {
                uint16x4_t u = vld1_u16(row + j);
                float32x4_t x = vcvt_f32_f16(vreinterpret_f16_u16(u));
                av[j / 4] = vmaxq_f32(av[j / 4], vabsq_f32(x));
            }
            for (g = 0; g < ng; ++g) {
                float tmp[4];
                vst1q_f32(tmp, av[g]);
                for (int t = 0; t < 4; ++t) {
                    float ax = tmp[t];
                    if (ax > amax[4 * g + t])
                        amax[4 * g + t] = ax;
                }
            }
#endif
            for (; j < nb; ++j) {
                float ax = absf_local(h2f(row[j]));
                if (ax > amax[j])
                    amax[j] = ax;
            }
        }
        for (j = 0; j < nb; ++j) {
            float s = amax[j] > 0.0f ? amax[j] / S600_HILO_SMAX : 1.0f;
            c->scale[n0 + j] = s;
            inv[j] = 1.0f / (256.0f * s);
            inv256[j] = inv[j] * 256.0f;
        }
        /* pass 2: quantize 8 columns at a time */
        j = 0;
#ifdef TAE_MM_HAVE_NEON
        for (; j + 8 <= nb; j += 8) {
            float32x4_t vi0 = vld1q_f32(inv + j);
            float32x4_t vi1 = vld1q_f32(inv + j + 4);
            float32x4_t v2560 = vld1q_f32(inv256 + j);
            float32x4_t v2561 = vld1q_f32(inv256 + j + 4);
            for (k = 0; k < c->K; ++k) {
                const uint16_t *row = c->src + (size_t)k * c->N + n0 + j;
                float32x4_t x0, x1;
                int8x8_t qh, ql;
                tae_load8_half(row, &x0, &x1);
                tae_quant8_inv(x0, x1, vi0, vi1, v2560, v2561, &qh, &ql);
                vst1_s8(c->hi + (size_t)k * c->N + n0 + j, qh);
                vst1_s8(c->lo + (size_t)k * c->N + n0 + j, ql);
            }
        }
#endif
        for (; j < nb; ++j) {
            for (k = 0; k < c->K; ++k) {
                float x = h2f(c->src[(size_t)k * c->N + n0 + j]);
                int qh = q_i8(x * inv[j]);
                float r = x * inv256[j] - (float)qh * 256.0f;
                c->hi[(size_t)k * c->N + n0 + j] = (int8_t)qh;
                c->lo[(size_t)k * c->N + n0 + j] = (int8_t)q_i8(r);
            }
        }
    }
}

static void free_weight(struct s600_tae_mm_f16_weight *w)
{
    if (!w)
        return;
    if (w->b_dev)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)w->b_dev);
    free(w->hi_host);
    free(w->lo_host);
    free(w->scale);
    free(w);
}

void s600_tae_mm_f16_weight_free(s600_tae_mm_f16_weight_t *w)
{
    free_weight(w);
}

void s600_tae_mm_f16_free(s600_tae_mm_f16_weight_t *w)
{
    free_weight(w);
}

int s600_tae_mm_f16_weight_prepare(int K, int N, const uint16_t *b_f16,
                                   int b_nk,
                                   s600_tae_mm_f16_weight_t **out)
{
    struct s600_tae_mm_f16_weight *w;
    uint16_t *src_host = NULL;
    int8_t *tmp_hi = NULL, *tmp_lo = NULL;
    int8_t *dst_hi, *dst_lo;
    size_t elems;
    int keep_host;

    if (out)
        *out = NULL;
    if (K <= 0 || N <= 0 || !b_f16 || !out) {
        fprintf(stderr, "s600_tae_mm_f16_weight_prepare: bad arguments\n");
        return -1;
    }
    if (K % 8 != 0) {
        /* keep the hot SIMD paths simple; all supported shapes are /8 */
        fprintf(stderr, "s600_tae_mm_f16_weight_prepare: K must be multiple "
                        "of 8\n");
        return -1;
    }
    if (!(shape_exists(1, K, N) || shape_exists(16, K, N))) {
        fprintf(stderr, "s600_tae_mm_f16_weight_prepare: unsupported "
                        "(K=%d,N=%d)\n", K, N);
        return -1;
    }
    elems = (size_t)K * (size_t)N;
    keep_host = (uint64_t)K * (uint64_t)N < S600_TAE_MM_EXT_ELEMS;

    w = (struct s600_tae_mm_f16_weight *)calloc(1, sizeof(*w));
    if (!w)
        return -1;
    w->K = K;
    w->N = N;
    w->scale = (float *)malloc((size_t)N * sizeof(float));
    {
        bpu_addr_t b = hb_bpu_mem_alloc((uint64_t)2 * (uint64_t)elems,
                                        BPU_CACHEABLE);
        if (!b || !w->scale) {
            if (b)
                hb_bpu_mem_free(b);
            free_weight(w);
            return -1;
        }
        w->b_dev = (void *)(uintptr_t)b;
        w->hi_dev = (int8_t *)w->b_dev;
        w->lo_dev = w->hi_dev + elems;
    }
    if (keep_host) {
        w->hi_host = (int8_t *)malloc(elems);
        w->lo_host = (int8_t *)malloc(elems);
        if (!w->hi_host || !w->lo_host) {
            free_weight(w);
            return -1;
        }
        dst_hi = w->hi_host;
        dst_lo = w->lo_host;
    } else {
        tmp_hi = (int8_t *)malloc(elems);
        tmp_lo = (int8_t *)malloc(elems);
        if (!tmp_hi || !tmp_lo) {
            free(tmp_hi);
            free(tmp_lo);
            free_weight(w);
            return -1;
        }
        dst_hi = tmp_hi;
        dst_lo = tmp_lo;
    }
    src_host = (uint16_t *)malloc((size_t)2 * elems);
    if (!src_host) {
        free(tmp_hi);
        free(tmp_lo);
        free_weight(w);
        return -1;
    }

    /* Bring the weight into cacheable host memory.  This is a bulk memcpy
     * (parallelised for flag0/device sources where one thread only gets
     * ~1.5 GB/s). */
    parallel_memcpy(src_host, b_f16, (size_t)2 * elems);

    if (b_nk) {
        struct prep_bnk1_ctx c;
        int nblocks = (N + TAE_NB - 1) / TAE_NB;
        int nthreads = tae_pool_threads();
        int ntasks = nblocks < nthreads ? nblocks : nthreads;
        if (ntasks < 1)
            ntasks = 1;
        size_t ws_stride = (size_t)2 * TAE_NB * (size_t)K;
        uint8_t *ws = (uint8_t *)malloc((size_t)ntasks * ws_stride);
        if (!ws) {
            free(src_host);
            free(tmp_hi);
            free(tmp_lo);
            free_weight(w);
            return -1;
        }
        c.src = src_host;
        c.K = K;
        c.N = N;
        c.nblocks = nblocks;
        c.ntasks = ntasks;
        c.hi = dst_hi;
        c.lo = dst_lo;
        c.scale = w->scale;
        c.ws = ws;
        c.ws_stride = ws_stride;
        tae_parallel_for(&c, ntasks, prep_bnk1_task);
        free(ws);
    } else {
        struct prep_bnk0_ctx c;
        int nblocks = (N + TAE_NB - 1) / TAE_NB;
        int nthreads = tae_pool_threads();
        int ntasks = nblocks < nthreads ? nblocks : nthreads;
        if (ntasks < 1)
            ntasks = 1;
        c.src = src_host;
        c.K = K;
        c.N = N;
        c.nblocks = nblocks;
        c.ntasks = ntasks;
        c.hi = dst_hi;
        c.lo = dst_lo;
        c.scale = w->scale;
        tae_parallel_for(&c, ntasks, prep_bnk0_task);
    }
    free(src_host);

    if (keep_host) {
        memcpy(w->hi_dev, w->hi_host, elems);
        memcpy(w->lo_dev, w->lo_host, elems);
    } else {
        memcpy(w->hi_dev, tmp_hi, elems);
        memcpy(w->lo_dev, tmp_lo, elems);
        free(tmp_hi);
        free(tmp_lo);
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)w->b_dev,
                           (uint64_t)2 * (uint64_t)elems, BPU_MEM_CLEAN);
    *out = w;
    return 0;
}

/* ------------------------------------------------------------------ */
/* activation split (host scratch, never scalar-reads device memory)  */
/* ------------------------------------------------------------------ */

struct act_ctx {
    const uint16_t *a; /* caller A (may be flag0 device memory) */
    uint16_t *a_host;  /* host copy, M x K */
    int8_t *ahi, *alo; /* host, M x K */
    float *sa;         /* M */
    int M, K, ntasks;
};

static void act_task(void *vctx, int tid)
{
    struct act_ctx *c = (struct act_ctx *)vctx;
    int m;
    for (m = tid; m < c->M; m += c->ntasks) {
        uint16_t *row = c->a_host + (size_t)m * c->K;
        memcpy(row, c->a + (size_t)m * c->K, (size_t)c->K * 2);
        float amax = tae_max_abs_row(row, c->K);
        float s = amax > 0.0f ? amax / S600_HILO_SMAX : 1.0f;
        float inv = 1.0f / (256.0f * s);
        c->sa[m] = s;
        tae_quant_row(row, c->K, inv, c->ahi + (size_t)m * c->K,
                      c->alo + (size_t)m * c->K);
    }
}

static void split_activation(const uint16_t *a, int M, int K, uint16_t *a_host,
                             int8_t *ahi, int8_t *alo, float *sa)
{
    struct act_ctx c;
    int ntasks = tae_pool_threads();
    if (ntasks > M)
        ntasks = M;
    if (ntasks < 1)
        ntasks = 1;
    c.a = a;
    c.a_host = a_host;
    c.ahi = ahi;
    c.alo = alo;
    c.sa = sa;
    c.M = M;
    c.K = K;
    c.ntasks = ntasks;
    tae_parallel_for(&c, ntasks, act_task);
}

/* ------------------------------------------------------------------ */
/* output combine helpers (host memory; may run on the worker pool)   */
/* ------------------------------------------------------------------ */

struct lin_ctx {
    float *dst;
    const float *src;
    size_t n;
    float factor;
    int op; /* 0: dst = dst * factor; 1: dst += factor * src */
    int ntasks;
};

static void lin_task(void *vctx, int tid)
{
    struct lin_ctx *c = (struct lin_ctx *)vctx;
    size_t start = (c->n * (size_t)tid) / (size_t)c->ntasks;
    size_t end = (c->n * (size_t)(tid + 1)) / (size_t)c->ntasks;
    size_t i;
    if (c->op == 0) {
        for (i = start; i < end; ++i)
            c->dst[i] = c->dst[i] * c->factor;
    } else {
        for (i = start; i < end; ++i)
            c->dst[i] = c->dst[i] + c->factor * c->src[i];
    }
}

static void lin_apply(float *dst, const float *src, size_t n, float factor,
                      int op)
{
    if (n == 0)
        return;
    int ntasks = tae_tasks_for_size(n, TAE_PAR_CHUNK);
    if (ntasks <= 1) {
        size_t i;
        if (op == 0) {
            for (i = 0; i < n; ++i)
                dst[i] = dst[i] * factor;
        } else {
            for (i = 0; i < n; ++i)
                dst[i] = dst[i] + factor * src[i];
        }
        return;
    }
    struct lin_ctx c;
    c.dst = dst;
    c.src = src;
    c.n = n;
    c.factor = factor;
    c.op = op;
    c.ntasks = ntasks;
    tae_parallel_for(&c, ntasks, lin_task);
}

struct fin_ctx {
    float *acc;
    const float *scale;
    const float *sa;
    uint16_t *out16;
    int M, N, chunks, chunk;
    int to_f16;
    int ntasks;
};

static void fin_task(void *vctx, int tid)
{
    struct fin_ctx *c = (struct fin_ctx *)vctx;
    int total = c->M * c->chunks;
    int t;
    for (t = tid; t < total; t += c->ntasks) {
        int m = t / c->chunks;
        int ch = t % c->chunks;
        int n0 = ch * c->chunk;
        int n1 = n0 + c->chunk;
        float sa = c->sa[m];
        if (n1 > c->N)
            n1 = c->N;
        for (int n = n0; n < n1; ++n) {
            size_t idx = (size_t)m * c->N + n;
            float v = c->acc[idx] * (sa * c->scale[n]);
            if (c->to_f16)
                c->out16[idx] = f2h(v);
            else
                c->acc[idx] = v;
        }
    }
}

static void finalize_output(float *acc, const float *scale, const float *sa,
                            int M, int N, uint16_t *out16, int to_f16)
{
    struct fin_ctx c;
    int chunks = (N + (int)TAE_PAR_CHUNK - 1) / (int)TAE_PAR_CHUNK;
    int total = M * chunks;
    int ntasks = tae_pool_threads();
    if (ntasks > total)
        ntasks = total;
    if (ntasks < 1)
        ntasks = 1;
    c.acc = acc;
    c.scale = scale;
    c.sa = sa;
    c.out16 = out16;
    c.M = M;
    c.N = N;
    c.chunks = chunks;
    c.chunk = (int)TAE_PAR_CHUNK;
    c.to_f16 = to_f16;
    c.ntasks = ntasks;
    tae_parallel_for(&c, ntasks, fin_task);
}

/* ------------------------------------------------------------------ */
/* kernel lookup / submit / mm_core                                   */
/* ------------------------------------------------------------------ */

static const s600_kernel_t *find_kernel(int M, int K, int N)
{
    int i;
    s600__tae_i8_init_static();
    for (i = 0; i < s600__tae_i8_nshapes; ++i) {
        const s600_tae_i8_shape_t *s = &s600__tae_i8_shapes[i];
        if (s->M == M && s->K == K && s->N == N)
            return s->kernel;
    }
    return NULL;
}

static int shape_exists(int M, int K, int N)
{
    int i;
    for (i = 0; i < s600__tae_i8_nshapes; ++i) {
        const s600_tae_i8_shape_t *s = &s600__tae_i8_shapes[i];
        if (s->M == M && s->K == K && s->N == N)
            return 1;
    }
    return 0;
}

int s600_tae_mm_f16_supported(int M, int K, int N)
{
    return shape_exists(M, K, N);
}

/* Default is the ext path (B stays in BPU memory; new runtime rebinds /
 * caches sessions cheaply).  For benchmarking:
 *   S600_TAE_MM_MODE=copy -> s600_run copy path
 *   S600_TAE_MM_MODE=ext  -> s600_run_ext_ex (all shapes)
 *   S600_TAE_MM_MODE=auto -> legacy size heuristic (lm_head only) */
static int mm_use_ext(int K, int N)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("S600_TAE_MM_MODE");
        if (e && strcmp(e, "copy") == 0)
            mode = 0;
        else if (e && strcmp(e, "auto") == 0)
            mode = 2;
        else
            mode = 1;
    }
    if (mode == 0)
        return 0;
    if (mode == 1)
        return 1;
    return (uint64_t)K * (uint64_t)N >= S600_TAE_MM_EXT_ELEMS;
}

static int submit_term(s600_ctx *ctx, const s600_kernel_t *kern, void *b,
                       void *a, void *out, size_t out_bytes, int use_ext,
                       double *t)
{
    if (use_ext) {
        void *bufs[3];
        bufs[0] = b;
        bufs[1] = a;
        bufs[2] = out;
        /* B (idx 0) is prepared and cleaned once in weight_prepare(); A
         * (idx 1) was cleaned by mm_core() after this call's split; the
         * output (idx 2) only needs INVALIDATE so the CPU sees the device
         * result. */
        return s600_run_ext_ex(ctx, kern, bufs, 3, 0ull, (1ull << 2), t);
    } else {
        const void *inputs[2];
        inputs[0] = b;
        inputs[1] = a;
        return s600_run(ctx, kern, inputs, 2, out, out_bytes, t);
    }
}

static int mm_core(s600_ctx *ctx, int M, int K, int N, const uint16_t *a_f16,
                   const struct s600_tae_mm_f16_weight *w, float *c_f32,
                   uint16_t *c_f16, double *time_us)
{
    const s600_kernel_t *kern;
    float *acc, *tmp;
    float *out_buf = NULL;
    void *b_hi, *b_lo;
    size_t a_elems, n_out, a_bytes, out_bytes;
    float sa[16];
    int use_ext;
    double total_us = 0.0, t;

    if (time_us)
        *time_us = 0.0;
    if (!ctx || !a_f16 || !w || (!c_f32 && !c_f16) || K != w->K || N != w->N) {
        fprintf(stderr, "s600_tae_mm_f16: bad arguments\n");
        return -1;
    }
    kern = find_kernel(M, K, N);
    if (!kern) {
        fprintf(stderr, "s600_tae_mm_f16: unsupported shape M=%d K=%d N=%d\n",
                M, K, N);
        return -1;
    }

    a_elems = (size_t)M * (size_t)K;
    n_out = (size_t)M * (size_t)N;
    a_bytes = a_elems;
    out_bytes = n_out * sizeof(float);
    use_ext = mm_use_ext(K, N);
    if (ensure_mm_host(a_elems, n_out) != 0) {
        fprintf(stderr, "s600_tae_mm_f16: out of host memory for scratch\n");
        return -1;
    }
    if (use_ext) {
        if (ensure_scratch(a_bytes, out_bytes) != 0) {
            fprintf(stderr, "s600_tae_mm_f16: out of BPU memory for scratch\n");
            return -1;
        }
        out_buf = (float *)g_out;
    }
    acc = g_acc_host;
    tmp = g_tmp_host;

    split_activation(a_f16, M, K, g_a_host, g_a_hi_host, g_a_lo_host, sa);
    if (use_ext) {
        memcpy(g_a_hi, g_a_hi_host, a_bytes);
        memcpy(g_a_lo, g_a_lo_host, a_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_a_hi,
                               (uint64_t)a_bytes, BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_a_lo,
                               (uint64_t)a_bytes, BPU_MEM_CLEAN);
    }
    b_hi = (use_ext || !w->hi_host) ? (void *)w->hi_dev : (void *)w->hi_host;
    b_lo = (use_ext || !w->lo_host) ? (void *)w->lo_dev : (void *)w->lo_host;

    if (use_ext) {
        /* 1) Ahi @ Bhi */
        if (submit_term(ctx, kern, b_hi, g_a_hi, out_buf, out_bytes, 1, &t) !=
            0)
            return -1;
        total_us += t;
        memcpy(acc, out_buf, out_bytes);
        lin_apply(acc, NULL, n_out, 65536.0f, 0);

        /* 2) Ahi @ Blo */
        if (submit_term(ctx, kern, b_lo, g_a_hi, out_buf, out_bytes, 1, &t) !=
            0)
            return -1;
        total_us += t;
        memcpy(tmp, out_buf, out_bytes);
        lin_apply(acc, tmp, n_out, 256.0f, 1);

        /* 3) Alo @ Bhi */
        if (submit_term(ctx, kern, b_hi, g_a_lo, out_buf, out_bytes, 1, &t) !=
            0)
            return -1;
        total_us += t;
        memcpy(tmp, out_buf, out_bytes);
        lin_apply(acc, tmp, n_out, 256.0f, 1);
    } else {
        /* Copy path: s600_run writes directly into host buffers. */
        if (submit_term(ctx, kern, b_hi, g_a_hi_host, acc, out_bytes, 0, &t) !=
            0)
            return -1;
        total_us += t;
        lin_apply(acc, NULL, n_out, 65536.0f, 0);

        if (submit_term(ctx, kern, b_lo, g_a_hi_host, tmp, out_bytes, 0, &t) !=
            0)
            return -1;
        total_us += t;
        lin_apply(acc, tmp, n_out, 256.0f, 1);

        if (submit_term(ctx, kern, b_hi, g_a_lo_host, tmp, out_bytes, 0, &t) !=
            0)
            return -1;
        total_us += t;
        lin_apply(acc, tmp, n_out, 256.0f, 1);
    }

    if (c_f32) {
        finalize_output(acc, w->scale, sa, M, N, NULL, 0);
        memcpy(c_f32, acc, out_bytes);
    } else {
        finalize_output(acc, w->scale, sa, M, N, g_out16_host, 1);
        memcpy(c_f16, g_out16_host, n_out * sizeof(uint16_t));
    }
    if (time_us)
        *time_us = total_us;
    return 0;
}

int s600_tae_mm_f16(s600_ctx *ctx, int M, int K, int N,
                    const uint16_t *a_f16,
                    const s600_tae_mm_f16_weight_t *w,
                    uint16_t *c_f16, double *time_us)
{
    if (!c_f16)
        return -1;
    return mm_core(ctx, M, K, N, a_f16, w, NULL, c_f16, time_us);
}

int s600_tae_mm_f16_f32out(s600_ctx *ctx, int M, int K, int N,
                           const uint16_t *a_f16,
                           const s600_tae_mm_f16_weight_t *w,
                           float *c_f32, double *time_us)
{
    if (!c_f32) {
        if (time_us)
            *time_us = 0.0;
        return -1;
    }
    return mm_core(ctx, M, K, N, a_f16, w, c_f32, NULL, time_us);
}

int s600_tae_mm_f16_oneshot(s600_ctx *ctx, int M, int K, int N,
                            const uint16_t *a_f16, const uint16_t *b_f16,
                            int b_nk, uint16_t *c_f16, double *time_us)
{
    s600_tae_mm_f16_weight_t *w = NULL;
    int rc;
    if (time_us)
        *time_us = 0.0;
    rc = s600_tae_mm_f16_weight_prepare(K, N, b_f16, b_nk, &w);
    if (rc != 0)
        return rc;
    rc = s600_tae_mm_f16(ctx, M, K, N, a_f16, w, c_f16, time_us);
    s600_tae_mm_f16_weight_free(w);
    return rc;
}
