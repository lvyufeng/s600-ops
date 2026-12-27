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
#include <time.h>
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
static const s600_kernel_t *find_kernel(int M, int K, int N);

struct s600_tae_mm_f16_weight {
    int K, N;
    void *b_dev;     /* one BPU allocation: hi then lo, 2*K*N bytes */
    int8_t *hi_dev;  /* K x N, row-major (kernel buffer 0 layout) */
    int8_t *lo_dev;  /* K x N, row-major; b_dev + K*N */
    int8_t *hi_host; /* optional host copy for the copy path (small weights) */
    int8_t *lo_host;
    float *scale;    /* N per-column scales */
    void *b_cat_dev; /* optional K x (2N) = [Bhi_row | Blo_row] for the
                      * M=16 row-stacked 1-launch k/v path */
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

/* Hi-only quantization for w8 1-term / 2-term (Ahi-only) modes. */
static void tae_quant_row_hi(const uint16_t *src, int K, float inv,
                             int8_t *hi)
{
    for (int k = 0; k < K; ++k) {
        float x = h2f(src[k]);
        hi[k] = (int8_t)q_i8(x * inv);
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

static void tae_quant_row_hi(const uint16_t *src, int K, float inv,
                             int8_t *hi)
{
    for (int k = 0; k < K; ++k) {
        float x = h2f(src[k]);
        hi[k] = (int8_t)q_i8(x * inv);
    }
}
#endif

/* ------------------------------------------------------------------ */
/* persistent worker pool                                             */
/* ------------------------------------------------------------------ */

static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_pool_call_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_pool_init_mu = PTHREAD_MUTEX_INITIALIZER;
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
    pthread_mutex_lock(&g_pool_init_mu);
    if (g_pool_init) {
        int n = g_pool_nthreads;
        pthread_mutex_unlock(&g_pool_init_mu);
        return n;
    }
    /* Cap the default host worker pool at 8: the board has 18 ARM CPUs but
     * small TAE host regions (A split, B quant, combine) wake more threads
     * than there is work for, and 18-way wakeups are slower than 4-8 for
     * both decode bmm and M=16 batch.  S600_TAE_THREADS overrides. */
    int n = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 8)
        n = 8;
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
    {
        int r = g_pool_nthreads;
        pthread_mutex_unlock(&g_pool_init_mu);
        return r;
    }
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
    /* One dispatch at a time: several caller threads may use the shared
     * pool concurrently (multi-core TAE calls); the pool's task state is
     * global, so serialize host-side parallel regions. */
    pthread_mutex_lock(&g_pool_call_mu);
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
    pthread_mutex_unlock(&g_pool_call_mu);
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

/* Per-thread host scratch, so several threads can call s600_tae_mm_f16()
 * concurrently on different s600_ctx/core handles with shared weight
 * handles.  Buffers are allocated lazily and kept until thread exit (bounded
 * by the largest shape the thread runs). */
static __thread uint16_t *g_a_host;
static __thread size_t g_a_host_cap;
static __thread int8_t *g_a_hi_host, *g_a_lo_host;
static __thread size_t g_a_hi_cap, g_a_lo_cap;
static __thread float *g_acc_host, *g_tmp_host;
static __thread size_t g_acc_cap, g_tmp_cap;
static __thread uint16_t *g_out16_host;
static __thread size_t g_out16_cap;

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

/* BPU scratch (only needed by the ext path); per thread for concurrency. */
static __thread void *g_a_hi, *g_a_lo, *g_out;
static __thread size_t g_a_cap, g_out_cap;

/* ------------------------------------------------------------------ */
/* Recycled BPU allocations                                           */
/*                                                                     */
/* The runtime caches EXT sessions/bindings per (kernel, exact buffer    */
/* pointer set).  A cached binding records the device IOVA of each      */
/* buffer; it is only re-patched when the pointer set changes.  If we   */
/* hb_bpu_mem_free() a weight/scratch block and a later allocation      */
/* receives the same CPU VA with a different IOVA, the cached binding   */
/* keeps pointing at the old (now stale/freed) device memory, which     */
/* shows up as wrong/zero outputs on the 3rd+ prepare/free cycle and    */
/* can corrupt memory (observed on 1024x1024 k/v weights).              */
/*                                                                     */
/* Keep TAE-owned BPU blocks alive and recycle them by exact byte size  */
/* instead of returning them to hb_bpu_mem_free(): a recycled block     */
/* keeps the same VA and IOVA for the lifetime of the process, so every */
/* cached runtime binding that references it remains valid.  The set of */
/* sizes used by TAE is small and bounded by the supported shapes, so   */
/* the retained pool is bounded by the per-size peak concurrent TAE     */
/* allocations.                                                         */
/* ------------------------------------------------------------------ */

struct tae_bpu_pool_node {
    void *ptr;
    size_t size;
    struct tae_bpu_pool_node *next;
};

static pthread_mutex_t g_bpu_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static struct tae_bpu_pool_node *g_bpu_pool;

static bpu_addr_t tae_bpu_alloc(size_t bytes)
{
    if (bytes == 0)
        bytes = 1;
    void *reuse = NULL;
    pthread_mutex_lock(&g_bpu_pool_mu);
    struct tae_bpu_pool_node **pp = &g_bpu_pool;
    while (*pp) {
        if ((*pp)->size == bytes) {
            struct tae_bpu_pool_node *n = *pp;
            *pp = n->next;
            reuse = n->ptr;
            pthread_mutex_unlock(&g_bpu_pool_mu);
            free(n);
            return (bpu_addr_t)(uintptr_t)reuse;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_bpu_pool_mu);
    return hb_bpu_mem_alloc((uint64_t)bytes, BPU_CACHEABLE);
}

static void tae_bpu_free(void *ptr, size_t bytes)
{
    if (!ptr)
        return;
    if (bytes == 0)
        bytes = 1;
    struct tae_bpu_pool_node *n =
        (struct tae_bpu_pool_node *)malloc(sizeof(*n));
    if (!n)
        return; /* leak one block rather than return a stale-IOVA block */
    n->ptr = ptr;
    n->size = bytes;
    pthread_mutex_lock(&g_bpu_pool_mu);
    n->next = g_bpu_pool;
    g_bpu_pool = n;
    pthread_mutex_unlock(&g_bpu_pool_mu);
}

static int ensure_scratch(size_t a_bytes, size_t out_bytes)
{
    if (a_bytes > g_a_cap) {
        size_t cap = a_bytes < 65536u ? 65536u : a_bytes;
        bpu_addr_t hi = tae_bpu_alloc(cap);
        bpu_addr_t lo = tae_bpu_alloc(cap);
        if (!hi || !lo) {
            if (hi)
                tae_bpu_free((void *)(uintptr_t)hi, cap);
            if (lo)
                tae_bpu_free((void *)(uintptr_t)lo, cap);
            return -1;
        }
        if (g_a_hi)
            tae_bpu_free(g_a_hi, g_a_cap);
        if (g_a_lo)
            tae_bpu_free(g_a_lo, g_a_cap);
        g_a_hi = (void *)(uintptr_t)hi;
        g_a_lo = (void *)(uintptr_t)lo;
        g_a_cap = cap;
    }
    if (out_bytes > g_out_cap) {
        size_t cap = out_bytes;
        bpu_addr_t addr = tae_bpu_alloc(cap);
        if (!addr)
            return -1;
        if (g_out)
            tae_bpu_free(g_out, g_out_cap);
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
    size_t elems = (size_t)w->K * (size_t)w->N;
    if (w->b_dev)
        tae_bpu_free(w->b_dev, (size_t)2 * elems);
    if (w->b_cat_dev)
        tae_bpu_free(w->b_cat_dev, (size_t)2 * elems);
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

/* Export the exact 2-term Bcat + per-column scales produced by
 * weight_prepare()/transpose_store() for the isa2 2-term supertask format:
 *   bcat_out:   K x 2N int8, row k = [Bhi[k,0..N-1] | Blo[k,0..N-1]]
 *   scale_out:  N floats, sB[n] = max_k |W[k,n]| / 32512 (or 1 if all zero)
 * The bcat buffer is the same one used by the f16 rowstack path (b_cat_dev),
 * so this is byte-identical to what the M=16 bcat kernels consume.
 * Returns 0 on success, -2 if this (K,N) has no M=16 2N kernel / bcat. */
int s600_tae_mm_f16_export_bcat(int K, int N, const uint16_t *b_f16, int b_nk,
                                int8_t *bcat_out, float *scale_out)
{
    if (!bcat_out || !scale_out || K <= 0 || N <= 0)
        return -1;
    s600_tae_mm_f16_weight_t *w = NULL;
    int rc = s600_tae_mm_f16_weight_prepare(K, N, b_f16, b_nk, &w);
    if (rc != 0 || !w)
        return -1;
    if (!w->b_cat_dev) {
        s600_tae_mm_f16_weight_free(w);
        return -2;
    }
    memcpy(bcat_out, (const void *)(uintptr_t)w->b_cat_dev,
           (size_t)2 * (size_t)K * (size_t)N);
    memcpy(scale_out, w->scale, (size_t)N * sizeof(float));
    s600_tae_mm_f16_weight_free(w);
    return 0;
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
        bpu_addr_t b = tae_bpu_alloc((size_t)2 * elems);
        if (!b || !w->scale) {
            if (b)
                tae_bpu_free((void *)(uintptr_t)b, (size_t)2 * elems);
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
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)w->b_dev,
                           (uint64_t)2 * (uint64_t)elems, BPU_MEM_CLEAN);
    /* For shapes that have an M=16 kernel at twice the N (k/v: K=1024,
     * N=1024 -> kernel 1024x2048), keep a row-interleaved K x 2N copy
     * [Bhi_row | Blo_row] so one M=16 launch computes o1/o2/o3 at once. */
    if (find_kernel(16, K, 2 * N)) {
        bpu_addr_t bc = tae_bpu_alloc((size_t)2 * elems);
        if (bc) {
            int8_t *dst = (int8_t *)(uintptr_t)bc;
            for (int k = 0; k < K; ++k) {
                memcpy(dst + (size_t)k * 2 * (size_t)N,
                       dst_hi + (size_t)k * (size_t)N, (size_t)N);
                memcpy(dst + (size_t)k * 2 * (size_t)N + N,
                       dst_lo + (size_t)k * (size_t)N, (size_t)N);
            }
            hb_bpu_mem_cache_flush(bc, (uint64_t)2 * (uint64_t)elems,
                                   BPU_MEM_CLEAN);
            w->b_cat_dev = (void *)(uintptr_t)bc;
        }
    }
    if (!keep_host) {
        free(tmp_hi);
        free(tmp_lo);
    }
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
    int M, K, ntasks, need_lo;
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
        if (c->need_lo)
            tae_quant_row(row, c->K, inv, c->ahi + (size_t)m * c->K,
                          c->alo + (size_t)m * c->K);
        else
            tae_quant_row_hi(row, c->K, inv,
                             c->ahi + (size_t)m * c->K);
    }
}

static void split_activation(const uint16_t *a, int M, int K, uint16_t *a_host,
                             int8_t *ahi, int8_t *alo, float *sa, int need_lo)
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
    c.need_lo = need_lo;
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

#define TAE_I8_MAX_DYN 64
static s600_tae_i8_shape_t g_dyn_shapes[TAE_I8_MAX_DYN];
static s600_kernel_t g_dyn_kernels[TAE_I8_MAX_DYN];
static int g_dyn_nshapes;
static const s600_reloc_t g_dummy_reloc[1];
static pthread_mutex_t g_dyn_lock = PTHREAD_MUTEX_INITIALIZER;

/* Generated extra-shape object (src/tae/tae_i8_newdata.c).  A plain
 * reference (not weak) is required so a static archive link pulls the
 * member in; constructors in an unreferenced archive member are not run.
 * The generated file is part of the repository (tracked); its
 * s600__tae_i8_newdata_register() is idempotent and also called by its
 * constructor for shared-library/whole-archive builds. */
extern void s600__tae_i8_newdata_register(void);
static void tae_i8_ensure_dynamic(void)
{
    static int tried;
    if (!tried) {
        tried = 1;
        s600__tae_i8_newdata_register();
    }
}

int s600_tae_i8_register_shape(const s600_tae_i8_desc_t *d)
{
    if (!d || !d->name || d->M <= 0 || d->K <= 0 || d->N <= 0 ||
        !d->image || !d->image_len || !d->blob || !d->blob_len ||
        !d->bufs || !d->nbufs || !d->patches || !d->npatches)
        return -1;
    if (d->nrelocs && !d->relocs)
        return -1;
    pthread_mutex_lock(&g_dyn_lock);
    int n = g_dyn_nshapes;
    for (int i = 0; i < n; ++i) {
        if (g_dyn_shapes[i].M == d->M && g_dyn_shapes[i].K == d->K &&
            g_dyn_shapes[i].N == d->N) {
            s600_kernel_t *k = &g_dyn_kernels[i];
            int same = (k->image == d->image && k->blob == d->blob &&
                        k->bufs == d->bufs && k->patches == d->patches &&
                        k->image_len == d->image_len &&
                        k->blob_len == d->blob_len);
            pthread_mutex_unlock(&g_dyn_lock);
            return same ? 1 : -1;
        }
    }
    if (n >= TAE_I8_MAX_DYN) {
        pthread_mutex_unlock(&g_dyn_lock);
        return -1;
    }
    s600_kernel_t *k = &g_dyn_kernels[n];
    k->name = d->name;
    k->blob = d->blob;
    k->blob_len = d->blob_len;
    k->image = d->image;
    k->image_len = d->image_len;
    k->bufs = d->bufs;
    k->nbufs = d->nbufs;
    k->patches = d->patches;
    k->npatches = d->npatches;
    k->reloc = d->nrelocs ? d->relocs : g_dummy_reloc;
    k->nreloc = d->nrelocs;
    g_dyn_shapes[n].M = d->M;
    g_dyn_shapes[n].K = d->K;
    g_dyn_shapes[n].N = d->N;
    g_dyn_shapes[n].kernel = k;
    __atomic_store_n(&g_dyn_nshapes, n + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_dyn_lock);
    return 0;
}

static const s600_kernel_t *find_kernel(int M, int K, int N)
{
    int i;
    s600__tae_i8_init_static();
    tae_i8_ensure_dynamic();
    for (i = 0; i < s600__tae_i8_nshapes; ++i) {
        const s600_tae_i8_shape_t *s = &s600__tae_i8_shapes[i];
        if (s->M == M && s->K == K && s->N == N)
            return s->kernel;
    }
    int nd = __atomic_load_n(&g_dyn_nshapes, __ATOMIC_ACQUIRE);
    for (i = 0; i < nd; ++i) {
        const s600_tae_i8_shape_t *s = &g_dyn_shapes[i];
        if (s->M == M && s->K == K && s->N == N)
            return s->kernel;
    }
    return NULL;
}

static int shape_exists(int M, int K, int N)
{
    int i;
    s600__tae_i8_init_static();
    tae_i8_ensure_dynamic();
    for (i = 0; i < s600__tae_i8_nshapes; ++i) {
        const s600_tae_i8_shape_t *s = &s600__tae_i8_shapes[i];
        if (s->M == M && s->K == K && s->N == N)
            return 1;
    }
    int nd = __atomic_load_n(&g_dyn_nshapes, __ATOMIC_ACQUIRE);
    for (i = 0; i < nd; ++i) {
        const s600_tae_i8_shape_t *s = &g_dyn_shapes[i];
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
    static __thread int mode = -1;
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

/* Number of hi/lo terms to execute.  Default 3 is the reference hi/lo
 * decomposition (Ahi*Bhi, Ahi*Blo, Alo*Bhi -> 3 B/weight).  For accuracy /
 * throughput experiments:
 *   2  : asymmetric Ahi-only (Ahi*Bhi + Ahi*Blo, 2 B/weight)
 *   2b : Bhi-only (Ahi*Bhi + Alo*Bhi, 2 B/weight, Bhi read twice)
 *   1  : single term Ahi*Bhi (1 B/weight)
 * Select with S600_TAE_MM_TERMS=3|2|2b|1; default rs (M=16 rowstack). */
static int g_terms_override;

static int mm_terms_mode(void)
{
    int ov = __atomic_load_n(&g_terms_override, __ATOMIC_RELAXED);
    if (ov >= 1 && ov <= 5)
        return ov;
    static __thread int mode = -1;
    if (mode < 0) {
        const char *e = getenv("S600_TAE_MM_TERMS");
        mode = 5; /* default: M=16 row-stacked full 3-term path */
        if (e && strcmp(e, "3") == 0)
            mode = 3;
        else if (e && strcmp(e, "2") == 0)
            mode = 2;
        else if (e && strcmp(e, "2b") == 0)
            mode = 4;
        else if (e && strcmp(e, "1") == 0)
            mode = 1;
        else if (e && (strcmp(e, "rs") == 0 || strcmp(e, "rowstack") == 0))
            mode = 5;
    }
    return mode;
}

/* Force the term mode for subsequent s600_tae_mm_f16() / _batch() calls.
 * terms: 1 (Ahi*Bhi), 2 (Ahi*Bhi + Ahi*Blo), 3 (full 3-term, old M=1
 * path), 4 (2b: Ahi*Bhi + Alo*Bhi), 5 (M=16 row-stacked full 3-term,
 * default), 0 (reset to S600_TAE_MM_TERMS / default 5). */
void s600_tae_mm_f16_set_terms(int terms)
{
    if (terms == 0 || (terms >= 1 && terms <= 5))
        __atomic_store_n(&g_terms_override, terms, __ATOMIC_RELAXED);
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

/* M=1 row-stacked path using existing M=16 kernels:
 *   A16 row0 = Ahi, row1 = Alo, rows 2..15 = 0
 *   launch 1: B = Bhi  -> row0 = Ahi@Bhi (o1), row1 = Alo@Bhi (o3)
 *   launch 2: B = Blo  -> row0 = Ahi@Blo (o2)
 *   C = 65536*o1 + 256*(o2 + o3)
 * Full 3-term hi/lo accuracy with 2 launches and 2 B/weight (Bhi read once).
 * For k/v (K=1024,N=1024) the prepared weight also has a K x 2N copy
 * [Bhi_row | Blo_row] so ONE M=16 K x 2N launch yields o1,o2,o3. */
static int mm_core_rowstack(s600_ctx *ctx, int K, int N,
                            const uint16_t *a_f16,
                            const struct s600_tae_mm_f16_weight *w,
                            float *c_f32, uint16_t *c_f16, double *time_us)
{
    const s600_kernel_t *k16 = find_kernel(16, K, N);
    const s600_kernel_t *kcat = find_kernel(16, K, 2 * N);
    int use_cat = (w->b_cat_dev != NULL && kcat != NULL);
    int N2 = use_cat ? 2 * N : N;
    size_t a16_bytes = (size_t)16 * (size_t)K;
    size_t out16_bytes = (size_t)16 * (size_t)N2 * sizeof(float);
    size_t host_out_elems = use_cat ? (size_t)4 * N : (size_t)2 * N;
    float sa[1];
    double t = 0.0, total = 0.0;
    int rc;

    if (!k16) {
        fprintf(stderr, "s600_tae_mm_f16: rowstack missing M=16 kernel "
                        "K=%d N=%d\n", K, N);
        return -1;
    }
    if (ensure_mm_host(a16_bytes, host_out_elems) != 0) {
        fprintf(stderr, "s600_tae_mm_f16: out of host memory for rowstack\n");
        return -1;
    }
    if (ensure_scratch(a16_bytes, out16_bytes) != 0) {
        fprintf(stderr, "s600_tae_mm_f16: out of BPU memory for rowstack\n");
        return -1;
    }
    split_activation(a_f16, 1, K, g_a_host, g_a_hi_host, g_a_lo_host, sa, 1);

    /* g_a_hi: rows [Ahi; Alo; 0...]; g_a_lo: rows [Ahi; 0...]. */
    memset(g_a_hi, 0, a16_bytes);
    memcpy(g_a_hi, g_a_hi_host, (size_t)K);
    memcpy((int8_t *)g_a_hi + K, g_a_lo_host, (size_t)K);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_a_hi,
                           (uint64_t)a16_bytes, BPU_MEM_CLEAN);
    memset(g_a_lo, 0, a16_bytes);
    memcpy(g_a_lo, g_a_hi_host, (size_t)K);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_a_lo,
                           (uint64_t)a16_bytes, BPU_MEM_CLEAN);

    if (use_cat) {
        void *bufs[3];
        bufs[0] = w->b_cat_dev;
        bufs[1] = g_a_hi;
        bufs[2] = g_out;
        rc = s600_run_ext_ex(ctx, kcat, bufs, 3, 0ull, (1ull << 2), &t);
        if (rc != 0)
            return -1;
        total += t;
        /* output rows: row0 = [o1 | o2] (2N), row1 = [o3 | ...] (2N). */
        memcpy(g_tmp_host, g_out, (size_t)N2 * sizeof(float));
        memcpy(g_tmp_host + N2,
               (float *)g_out + N2, (size_t)N2 * sizeof(float));
        for (int n = 0; n < N; ++n)
            g_acc_host[n] = 65536.0f * g_tmp_host[n] +
                            256.0f * (g_tmp_host[N + n] +
                                      g_tmp_host[N2 + n]);
    } else {
        void *bufs[3];
        bufs[0] = w->hi_dev;
        bufs[1] = g_a_hi;
        bufs[2] = g_out;
        rc = s600_run_ext_ex(ctx, k16, bufs, 3, 0ull, (1ull << 2), &t);
        if (rc != 0)
            return -1;
        total += t;
        /* row0 = o1, row1 = o3 (row stride = N floats). */
        memcpy(g_tmp_host, g_out, (size_t)N * sizeof(float));
        memcpy(g_tmp_host + N, (float *)g_out + N,
               (size_t)N * sizeof(float));
        bufs[0] = w->lo_dev;
        bufs[1] = g_a_lo;
        bufs[2] = g_out;
        rc = s600_run_ext_ex(ctx, k16, bufs, 3, 0ull, (1ull << 2), &t);
        if (rc != 0)
            return -1;
        total += t;
        memcpy(g_acc_host, g_out, (size_t)N * sizeof(float));
        for (int n = 0; n < N; ++n)
            g_acc_host[n] = 65536.0f * g_tmp_host[n] +
                            256.0f * (g_tmp_host[N + n] + g_acc_host[n]);
    }
    if (c_f16) {
        finalize_output(g_acc_host, w->scale, sa, 1, N, g_out16_host, 1);
        memcpy(c_f16, g_out16_host, (size_t)N * sizeof(uint16_t));
    }
    if (c_f32) {
        finalize_output(g_acc_host, w->scale, sa, 1, N, NULL, 0);
        memcpy(c_f32, g_acc_host, (size_t)N * sizeof(float));
    }
    if (time_us)
        *time_us = total;
    return 0;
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
    if (M == 1 && mm_use_ext(K, N) && mm_terms_mode() == 5)
        return mm_core_rowstack(ctx, K, N, a_f16, w, c_f32, c_f16, time_us);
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

    int terms = mm_terms_mode();
    int need_lo = !(terms == 1 || terms == 2);
    split_activation(a_f16, M, K, g_a_host, g_a_hi_host, g_a_lo_host, sa,
                     need_lo);
    if (use_ext) {
        memcpy(g_a_hi, g_a_hi_host, a_bytes);
        if (need_lo)
            memcpy(g_a_lo, g_a_lo_host, a_bytes);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_a_hi,
                               (uint64_t)a_bytes, BPU_MEM_CLEAN);
        if (need_lo)
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_a_lo,
                                   (uint64_t)a_bytes, BPU_MEM_CLEAN);
    }
    b_hi = (use_ext || !w->hi_host) ? (void *)w->hi_dev : (void *)w->hi_host;
    b_lo = (use_ext || !w->lo_host) ? (void *)w->lo_dev : (void *)w->lo_host;

    if (terms == 5)
        terms = 3;
    if (use_ext) {
        /* 1) Ahi @ Bhi */
        if (submit_term(ctx, kern, b_hi, g_a_hi, out_buf, out_bytes, 1, &t) !=
            0)
            return -1;
        total_us += t;
        memcpy(acc, out_buf, out_bytes);
        lin_apply(acc, NULL, n_out, 65536.0f, 0);

        if (terms != 1) {
            /* 2) Ahi @ Blo (included in 3-term and asymmetric 2-term) */
            if (terms == 2 || terms == 3) {
                if (submit_term(ctx, kern, b_lo, g_a_hi, out_buf, out_bytes,
                                1, &t) != 0)
                    return -1;
                total_us += t;
                memcpy(tmp, out_buf, out_bytes);
                lin_apply(acc, tmp, n_out, 256.0f, 1);
            }
            /* 3) Alo @ Bhi (included in 3-term and Bhi-only 2-term) */
            if (terms == 3 || terms == 4) {
                if (submit_term(ctx, kern, b_hi, g_a_lo, out_buf, out_bytes,
                                1, &t) != 0)
                    return -1;
                total_us += t;
                memcpy(tmp, out_buf, out_bytes);
                lin_apply(acc, tmp, n_out, 256.0f, 1);
            }
        }
    } else {
        /* Copy path: s600_run writes directly into host buffers. */
        if (submit_term(ctx, kern, b_hi, g_a_hi_host, acc, out_bytes, 0, &t) !=
            0)
            return -1;
        total_us += t;
        lin_apply(acc, NULL, n_out, 65536.0f, 0);

        if (terms != 1) {
            if (terms == 2 || terms == 3) {
                if (submit_term(ctx, kern, b_lo, g_a_hi_host, tmp, out_bytes,
                                0, &t) != 0)
                    return -1;
                total_us += t;
                lin_apply(acc, tmp, n_out, 256.0f, 1);
            }
            if (terms == 3 || terms == 4) {
                if (submit_term(ctx, kern, b_hi, g_a_lo_host, tmp, out_bytes,
                                0, &t) != 0)
                    return -1;
                total_us += t;
                lin_apply(acc, tmp, n_out, 256.0f, 1);
            }
        }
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

/* ------------------------------------------------------------------ */
/* multi-core batch scheduler: independent GEMMs sharing 1..4 cores    */
/* ------------------------------------------------------------------ */

#define TAE_BATCH_MAX_JOBS 16
#define TAE_BATCH_MAX_TASKS (TAE_BATCH_MAX_JOBS * 3)

/* Persistent per-thread BPU scratch for batch calls.  Reusing the same
 * buffer addresses across calls lets the runtime reuse cached bindings
 * instead of building a new binding (pointer set) every layer. */
struct tae_batch_slot {
    void *out[3];            /* per-task output buffers */
    size_t out_cap[3];
};

static __thread struct tae_batch_slot g_batch_slots[TAE_BATCH_MAX_JOBS];

/* Per-call A buffers, deduplicated by (a_f16, M, K): QKV shares one hidden
 * activation and gate+up shares one norm activation, so they quantize and
 * upload A once instead of once per job. */
struct tae_batch_abuf {
    void *a_hi, *a_lo;
    size_t a_cap_hi, a_cap_lo;
    int hi_zeroed, lo_zeroed;
};

static __thread struct tae_batch_abuf g_batch_abufs[TAE_BATCH_MAX_JOBS];

static int grow_bpu_buf(void **p, size_t *cap, size_t need)
{
    if (need == 0)
        need = 1;
    if (need <= *cap)
        return 0;
    size_t ncap = need < 65536u ? 65536u : need;
    bpu_addr_t addr = tae_bpu_alloc(ncap);
    if (!addr)
        return -1;
    if (*p)
        tae_bpu_free(*p, *cap);
    *p = (void *)(uintptr_t)addr;
    *cap = ncap;
    return 0;
}

struct batch_job_state {
    int M, K, N;
    const uint16_t *a_f16;
    const s600_tae_mm_f16_weight_t *w;
    uint16_t *c_f16;
    float *c_f32;
    const s600_kernel_t *kern;
    float sa[16];
    struct tae_batch_slot *slot;
    struct tae_batch_abuf *abuf;
    int a_canon;
    int nterms;
    size_t out_bytes;       /* result f32 bytes (M*N*4) */
    size_t task_out_bytes;  /* per-task BPU output bytes */
    int rs;                 /* rowstack M=16 path */
    int use_cat;
    int N2;                 /* 2N for cat, N otherwise */
    const s600_kernel_t *k16, *kcat;
    int term_ti[3];         /* task index of each normal term */
};

struct batch_task_state {
    int job;
    int term;    /* normal: 0=o1,1/2=256 term; rs: 1=hi,2=lo,3=cat */
    int kind;    /* 0=normal, 1=rs_hi, 2=rs_lo, 3=rs_cat */
    const s600_kernel_t *kern;
    void *b, *a, *out;
    size_t out_bytes;
    int core;
};

struct batch_sort_ref {
    int task;
    double cost;
};

static int batch_sort_desc(const void *pa, const void *pb)
{
    const struct batch_sort_ref *a = (const struct batch_sort_ref *)pa;
    const struct batch_sort_ref *b = (const struct batch_sort_ref *)pb;
    if (a->cost < b->cost)
        return 1;
    if (a->cost > b->cost)
        return -1;
    return a->task - b->task;
}

static double batch_now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static int batch_prof_on(void)
{
    const char *e = getenv("S600_TAE_BATCH_PROF");
    return e && e[0] && e[0] != '0';
}

/* Fused, parallel normal-path combine (M=16 / non-rowstack jobs).
 * Replaces serial BPU->host copies + lin_apply passes + finalize with one
 * chunked pass per output element, keeping the exact arithmetic order of
 * the old combine: acc=o0*65536; acc+=256*o1; acc+=256*o2;
 * out=acc*(sa[m]*w_scale[n]). */
#define BATCH_COMBINE_CHUNK 512

struct batch_combine_job {
    int M, N, nterms, chunks;
    const float *out[3];
    const float *scale;
    const float *sa;
    uint16_t *c16;
    float *c32;
    int start, count;
};

struct batch_combine_ctx {
    const struct batch_combine_job *jobs;
    int njobs, total, ntasks;
};

static void batch_combine_task(void *vctx, int tid)
{
    struct batch_combine_ctx *c = (struct batch_combine_ctx *)vctx;
    for (int item = tid; item < c->total; item += c->ntasks) {
        int j = 0;
        while (j < c->njobs && item >= c->jobs[j].start + c->jobs[j].count)
            ++j;
        if (j >= c->njobs)
            break;
        const struct batch_combine_job *cj = &c->jobs[j];
        int local = item - cj->start;
        int m = local / cj->chunks;
        int ch = local % cj->chunks;
        int n0 = ch * BATCH_COMBINE_CHUNK;
        int n1 = n0 + BATCH_COMBINE_CHUNK;
        if (n1 > cj->N)
            n1 = cj->N;
        int len = n1 - n0;
        if (len <= 0)
            continue;
        float o0[BATCH_COMBINE_CHUNK], o1[BATCH_COMBINE_CHUNK],
            o2[BATCH_COMBINE_CHUNK];
        const size_t roff = (size_t)m * (size_t)cj->N + (size_t)n0;
        memcpy(o0, cj->out[0] + roff, (size_t)len * sizeof(float));
        if (cj->nterms > 1)
            memcpy(o1, cj->out[1] + roff, (size_t)len * sizeof(float));
        if (cj->nterms > 2)
            memcpy(o2, cj->out[2] + roff, (size_t)len * sizeof(float));
        float sa = cj->sa[m];
        const float *scale = cj->scale + n0;
        uint16_t *out16 =
            cj->c16 ? cj->c16 + (size_t)m * (size_t)cj->N + (size_t)n0
                    : NULL;
        float *out32 =
            cj->c32 ? cj->c32 + (size_t)m * (size_t)cj->N + (size_t)n0
                    : NULL;
        for (int n = 0; n < len; ++n) {
            float acc = o0[n] * 65536.0f;
            if (cj->nterms > 1)
                acc = acc + 256.0f * o1[n];
            if (cj->nterms > 2)
                acc = acc + 256.0f * o2[n];
            float v = acc * (sa * scale[n]);
            if (out16)
                out16[n] = f2h(v);
            if (out32)
                out32[n] = v;
        }
    }
}

/* Run n_jobs independent M=1/M=16 GEMMs across ncores core-bound contexts.
 * In normal mode (S600_TAE_MM_TERMS=3/2/2b/1) each job expands to 1..3
 * predictor terms; in rowstack mode (S600_TAE_MM_TERMS=rs or set_terms(5),
 * M=1 jobs) each job expands to 2 M=16 kernel launches (or 1 for k/v using
 * the K x 2N concatenated weight).  All tasks of all jobs are scheduled
 * greedily (largest weight bytes first) onto per-core async streams; after
 * syncing, the host combines each job into c_f32 and/or c_f16. */
int s600_tae_mm_f16_batch(s600_ctx *const *ctxs, int ncores, int n_jobs,
                          const s600_tae_mm_f16_job_t *jobs, double *time_us)
{
    double wall0 = batch_now_us();
    double prof_t = wall0;
    double prof[6] = { 0, 0, 0, 0, 0, 0 };
    int prof_on = batch_prof_on();
    struct batch_job_state jst[TAE_BATCH_MAX_JOBS];
    struct batch_task_state tasks[TAE_BATCH_MAX_TASKS];
    struct batch_sort_ref order[TAE_BATCH_MAX_TASKS];
    s600_stream *streams[S600_MAX_CORES];
    double load[S600_MAX_CORES];
    int terms, nterms, ntasks = 0, rc = -1, sync_mode = 0;
    int max_a_elems = 0, use_ext_any = 0;
    int used_core[S600_MAX_CORES];
    size_t max_out_elems_sz = 0;
    int rs;

    if (time_us)
        *time_us = 0.0;
    if (!ctxs || ncores < 1 || ncores > S600_MAX_CORES || !jobs ||
        n_jobs < 1 || n_jobs > TAE_BATCH_MAX_JOBS) {
        fprintf(stderr, "s600_tae_mm_f16_batch: bad arguments\n");
        return -1;
    }
    for (int i = 0; i < ncores; ++i) {
        if (!ctxs[i]) {
            fprintf(stderr, "s600_tae_mm_f16_batch: NULL ctx %d\n", i);
            return -1;
        }
    }
    terms = mm_terms_mode();
    rs = (terms == 5);
    for (int i = 0; i < n_jobs; ++i) {
        const s600_tae_mm_f16_job_t *job = &jobs[i];
        if ((job->M != 1 && job->M != 16) || job->K <= 0 || job->N <= 0 ||
            !job->a_f16 || !job->w || (!job->c_f16 && !job->c_f32) ||
            job->K != job->w->K || job->N != job->w->N) {
            fprintf(stderr, "s600_tae_mm_f16_batch: bad job %d\n", i);
            return -1;
        }
        if (rs && job->M == 1) {
            if (!find_kernel(16, job->K, job->N)) {
                fprintf(stderr, "s600_tae_mm_f16_batch: rowstack missing "
                                "M=16 kernel K=%d N=%d\n", job->K, job->N);
                return -1;
            }
            if (mm_use_ext(job->K, job->N))
                use_ext_any = 1;
        } else {
            if (!find_kernel(job->M, job->K, job->N)) {
                fprintf(stderr, "s600_tae_mm_f16_batch: unsupported shape "
                                "M=%d K=%d N=%d\n", job->M, job->K, job->N);
                return -1;
            }
            use_ext_any |= mm_use_ext(job->K, job->N);
        }
    }
    if (!use_ext_any) {
        /* Copy path: no async/core overlap; run serially on ctx 0. */
        double tot = 0.0, t = 0.0;
        for (int i = 0; i < n_jobs; ++i) {
            const s600_tae_mm_f16_job_t *job = &jobs[i];
            if (mm_core(ctxs[0], job->M, job->K, job->N, job->a_f16,
                        job->w, job->c_f32, job->c_f16, &t) != 0)
                return -1;
            tot += t;
        }
        if (time_us)
            *time_us = tot;
        return 0;
    }
    {
        const char *e = getenv("S600_TAE_BATCH_SYNC");
        sync_mode = (e && strcmp(e, "1") == 0);
    }
    nterms = terms == 3 ? 3 : (terms == 1 ? 1 : 2);

    for (int i = 0; i < n_jobs; ++i) {
        struct batch_job_state *jb = &jst[i];
        const s600_tae_mm_f16_job_t *job = &jobs[i];
        jb->M = job->M;
        jb->K = job->K;
        jb->N = job->N;
        jb->a_f16 = job->a_f16;
        jb->w = job->w;
        jb->c_f16 = job->c_f16;
        jb->c_f32 = job->c_f32;
        jb->slot = &g_batch_slots[i];
        jb->abuf = NULL;
        jb->a_canon = -1;
        jb->out_bytes = (size_t)job->M * (size_t)job->N * sizeof(float);
        jb->rs = rs && job->M == 1;
        jb->nterms = jb->rs ? 0 : (terms == 5 ? 3 : nterms);
        jb->use_cat = 0;
        jb->N2 = job->N;
        jb->kern = NULL;
        jb->k16 = NULL;
        jb->kcat = NULL;
        if (jb->rs) {
            jb->k16 = find_kernel(16, job->K, job->N);
            jb->kcat = find_kernel(16, job->K, 2 * job->N);
            jb->use_cat = (job->w->b_cat_dev && jb->kcat) ? 1 : 0;
            jb->N2 = jb->use_cat ? 2 * job->N : job->N;
            jb->task_out_bytes = (size_t)16 * (size_t)jb->N2 * sizeof(float);
            if ((size_t)job->K > (size_t)max_a_elems)
                max_a_elems = job->K;
            size_t need = jb->use_cat ? (size_t)4 * job->N
                                      : (size_t)2 * job->N;
            if (need > max_out_elems_sz)
                max_out_elems_sz = need;
        } else {
            jb->kern = find_kernel(job->M, job->K, job->N);
            jb->task_out_bytes = jb->out_bytes;
            if ((size_t)job->M * (size_t)job->K > (size_t)max_a_elems)
                max_a_elems = job->M * job->K;
            if ((size_t)job->M * (size_t)job->N > max_out_elems_sz)
                max_out_elems_sz = (size_t)job->M * (size_t)job->N;
        }
    }
    if (ensure_mm_host((size_t)max_a_elems, max_out_elems_sz) != 0) {
        fprintf(stderr, "s600_tae_mm_f16_batch: out of host memory\n");
        return -1;
    }
    if (prof_on) {
        double t = batch_now_us();
        prof[0] = t - prof_t;
        prof_t = t;
    }
    /* Split activations and upload A operands to per-slot BPU buffers. */
    for (int i = 0; i < n_jobs; ++i) {
        struct batch_job_state *jb = &jst[i];
        for (int c = 0; c < i; ++c) {
            if (jobs[c].a_f16 == jobs[i].a_f16 &&
                jobs[c].M == jobs[i].M && jobs[c].K == jobs[i].K) {
                jb->a_canon = jst[c].a_canon;
                jb->abuf = jst[c].abuf;
                memcpy(jb->sa, jst[c].sa, sizeof(jb->sa));
                break;
            }
        }
        if (!jb->abuf) {
            jb->a_canon = i;
            jb->abuf = &g_batch_abufs[i];
        }
        if (jb->rs) {
            if (jb->a_canon == i) {
                size_t a16bytes = (size_t)16 * (size_t)jb->K;
                struct tae_batch_abuf *ab = jb->abuf;
                void *old_hi = ab->a_hi, *old_lo = ab->a_lo;
                split_activation(jb->a_f16, 1, jb->K, g_a_host, g_a_hi_host,
                                 g_a_lo_host, jb->sa, 1);
                if (grow_bpu_buf(&ab->a_hi, &ab->a_cap_hi, a16bytes) != 0 ||
                    grow_bpu_buf(&ab->a_lo, &ab->a_cap_lo, a16bytes) != 0) {
                    fprintf(stderr, "s600_tae_mm_f16_batch: BPU A16 alloc "
                                    "failed\n");
                    goto cleanup;
                }
                if (ab->a_hi != old_hi)
                    ab->hi_zeroed = 0;
                if (!ab->hi_zeroed) {
                    memset(ab->a_hi, 0, a16bytes);
                    hb_bpu_mem_cache_flush(
                        (bpu_addr_t)(uintptr_t)ab->a_hi,
                        (uint64_t)a16bytes, BPU_MEM_CLEAN);
                    ab->hi_zeroed = 1;
                }
                memcpy(ab->a_hi, g_a_hi_host, (size_t)jb->K);
                memcpy((int8_t *)ab->a_hi + jb->K, g_a_lo_host,
                       (size_t)jb->K);
                hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ab->a_hi,
                                       (uint64_t)2 * (uint64_t)jb->K,
                                       BPU_MEM_CLEAN);
                if (ab->a_lo != old_lo)
                    ab->lo_zeroed = 0;
                if (!ab->lo_zeroed) {
                    memset(ab->a_lo, 0, a16bytes);
                    hb_bpu_mem_cache_flush(
                        (bpu_addr_t)(uintptr_t)ab->a_lo,
                        (uint64_t)a16bytes, BPU_MEM_CLEAN);
                    ab->lo_zeroed = 1;
                }
                memcpy(ab->a_lo, g_a_hi_host, (size_t)jb->K);
                hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ab->a_lo,
                                       (uint64_t)jb->K, BPU_MEM_CLEAN);
            }
            if (jb->use_cat) {
                if (grow_bpu_buf(&jb->slot->out[0], &jb->slot->out_cap[0],
                                 jb->task_out_bytes) != 0) {
                    fprintf(stderr, "s600_tae_mm_f16_batch: BPU out alloc "
                                    "failed\n");
                    goto cleanup;
                }
                struct batch_task_state *tk = &tasks[ntasks];
                tk->job = i;
                tk->term = 3;
                tk->kind = 3;
                tk->kern = jb->kcat;
                tk->b = jb->w->b_cat_dev;
                tk->a = jb->abuf->a_hi;
                tk->out = jb->slot->out[0];
                tk->out_bytes = jb->task_out_bytes;
                tk->core = 0;
                order[ntasks].task = ntasks;
                order[ntasks].cost = (double)jb->K * 2.0 * jb->N + 65536.0;
                ntasks++;
            } else {
                if (grow_bpu_buf(&jb->slot->out[0], &jb->slot->out_cap[0],
                                 jb->task_out_bytes) != 0 ||
                    grow_bpu_buf(&jb->slot->out[1], &jb->slot->out_cap[1],
                                 jb->task_out_bytes) != 0) {
                    fprintf(stderr, "s600_tae_mm_f16_batch: BPU out alloc "
                                    "failed\n");
                    goto cleanup;
                }
                struct batch_task_state *tk = &tasks[ntasks];
                tk->job = i;
                tk->term = 1;
                tk->kind = 1;
                tk->kern = jb->k16;
                tk->b = jb->w->hi_dev;
                tk->a = jb->abuf->a_hi;
                tk->out = jb->slot->out[0];
                tk->out_bytes = jb->task_out_bytes;
                tk->core = 0;
                order[ntasks].task = ntasks;
                order[ntasks].cost = (double)jb->K * jb->N + 65536.0;
                ntasks++;
                tk = &tasks[ntasks];
                tk->job = i;
                tk->term = 2;
                tk->kind = 2;
                tk->kern = jb->k16;
                tk->b = jb->w->lo_dev;
                tk->a = jb->abuf->a_lo;
                tk->out = jb->slot->out[1];
                tk->out_bytes = jb->task_out_bytes;
                tk->core = 0;
                order[ntasks].task = ntasks;
                order[ntasks].cost = (double)jb->K * jb->N + 65536.0;
                ntasks++;
            }
            continue;
        }
        if (jb->a_canon == i) {
            size_t abytes = (size_t)jb->M * (size_t)jb->K;
            struct tae_batch_abuf *ab = jb->abuf;
            int need_lo = !(terms == 1 || terms == 2);
            split_activation(jb->a_f16, jb->M, jb->K, g_a_host, g_a_hi_host,
                             g_a_lo_host, jb->sa, need_lo);
            if (grow_bpu_buf(&ab->a_hi, &ab->a_cap_hi, abytes) != 0 ||
                (need_lo &&
                 grow_bpu_buf(&ab->a_lo, &ab->a_cap_lo, abytes) != 0)) {
                fprintf(stderr, "s600_tae_mm_f16_batch: BPU A alloc failed\n");
                goto cleanup;
            }
            memcpy(ab->a_hi, g_a_hi_host, abytes);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ab->a_hi,
                                   (uint64_t)abytes, BPU_MEM_CLEAN);
            if (need_lo) {
                memcpy(ab->a_lo, g_a_lo_host, abytes);
                hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ab->a_lo,
                                       (uint64_t)abytes, BPU_MEM_CLEAN);
            }
        }
        for (int t = 0; t < jb->nterms; ++t) {
            if (grow_bpu_buf(&jb->slot->out[t], &jb->slot->out_cap[t],
                             jb->task_out_bytes) != 0) {
                fprintf(stderr, "s600_tae_mm_f16_batch: BPU out alloc failed\n");
                goto cleanup;
            }
            struct batch_task_state *tk = &tasks[ntasks];
            tk->job = i;
            tk->term = t;
            tk->kind = 0;
            tk->kern = jb->kern;
            tk->out = jb->slot->out[t];
            tk->out_bytes = jb->task_out_bytes;
            if (t == 0) {
                tk->b = jb->w->hi_dev;
                tk->a = jb->abuf->a_hi;
            } else if (terms == 2) { /* asymmetric: o2 = Ahi @ Blo */
                tk->b = jb->w->lo_dev;
                tk->a = jb->abuf->a_hi;
            } else if (terms == 4) { /* Bhi-only: o3 = Alo @ Bhi */
                tk->b = jb->w->hi_dev;
                tk->a = jb->abuf->a_lo;
            } else { /* 3-term: t1=o2 Ahi@Blo, t2=o3 Alo@Bhi */
                if (t == 1) {
                    tk->b = jb->w->lo_dev;
                    tk->a = jb->abuf->a_hi;
                } else {
                    tk->b = jb->w->hi_dev;
                    tk->a = jb->abuf->a_lo;
                }
            }
            tk->core = 0;
            order[ntasks].task = ntasks;
            order[ntasks].cost = (double)jb->K * (double)jb->N + 65536.0;
            jb->term_ti[t] = ntasks;
            ntasks++;
        }
    }
    if (prof_on) {
        double t = batch_now_us();
        prof[1] = t - prof_t;
        prof_t = t;
    }
    qsort(order, (size_t)ntasks, sizeof(order[0]), batch_sort_desc);
    for (int c = 0; c < ncores; ++c)
        load[c] = 0.0;
    for (int s = 0; s < ntasks; ++s) {
        int ti = order[s].task;
        int best = 0;
        for (int c = 1; c < ncores; ++c) {
            if (load[c] < load[best])
                best = c;
        }
        tasks[ti].core = best;
        load[best] += order[s].cost;
    }
    if (!sync_mode) {
        for (int c = 0; c < ncores; ++c) {
            streams[c] = s600_stream_create(ctxs[c]);
            if (!streams[c]) {
                fprintf(stderr, "s600_tae_mm_f16_batch: stream_create failed "
                                "on core %d\n", c);
                for (int k = 0; k < c; ++k)
                    s600_stream_destroy(streams[k]);
                goto cleanup;
            }
            used_core[c] = 0;
        }
    }
    if (prof_on) {
        double t = batch_now_us();
        prof[2] = t - prof_t;
        prof_t = t;
    }
    /* Submit in decreasing-cost order (all streams are independent cores). */
    if (sync_mode) {
        for (int s = 0; s < ntasks; ++s) {
            int ti = order[s].task;
            struct batch_task_state *tk = &tasks[ti];
            void *bufs[3];
            bufs[0] = tk->b;
            bufs[1] = tk->a;
            bufs[2] = tk->out;
            if (s600_run_ext_ex(ctxs[tk->core], tk->kern, bufs, 3, 0ull,
                                (1ull << 2), NULL) != 0) {
                fprintf(stderr, "s600_tae_mm_f16_batch: sync run failed\n");
                goto cleanup;
            }
        }
    } else {
        for (int s = 0; s < ntasks; ++s) {
            int ti = order[s].task;
            struct batch_task_state *tk = &tasks[ti];
            void *bufs[3];
            bufs[0] = tk->b;
            bufs[1] = tk->a;
            bufs[2] = tk->out;
            if (s600_run_ext_async(streams[tk->core], tk->kern, bufs, 3,
                                   0ull, (1ull << 2)) != 0) {
                fprintf(stderr, "s600_tae_mm_f16_batch: async enqueue failed\n");
                goto cleanup_streams;
            }
            used_core[tk->core] = 1;
        }
        for (int c = 0; c < ncores; ++c) {
            if (used_core[c] &&
                s600_stream_sync(streams[c]) != 0) {
                fprintf(stderr, "s600_tae_mm_f16_batch: stream sync failed "
                                "on core %d\n", c);
                goto cleanup_streams;
            }
        }
    }
    if (prof_on) {
        double t = batch_now_us();
        prof[3] = t - prof_t;
        prof_t = t;
    }
    /* Combine: rowstack M=1 jobs (tiny, serial) and normal jobs (M=16 /
     * non-rowstack) in one fused parallel pass over all normal jobs. */
    struct batch_combine_job cbj[TAE_BATCH_MAX_JOBS];
    struct batch_combine_ctx cbc;
    int ncbj = 0;
    cbc.jobs = cbj;
    cbc.njobs = 0;
    cbc.total = 0;
    cbc.ntasks = 0;
    for (int i = 0; i < n_jobs; ++i) {
        struct batch_job_state *jb = &jst[i];
        if (!jb->rs) {
            struct batch_combine_job *cj = &cbj[ncbj++];
            cj->M = jb->M;
            cj->N = jb->N;
            cj->nterms = jb->nterms;
            for (int t = 0; t < jb->nterms; ++t)
                cj->out[t] = (const float *)tasks[jb->term_ti[t]].out;
            cj->scale = jb->w->scale;
            cj->sa = jb->sa;
            cj->c16 = jb->c_f16;
            cj->c32 = jb->c_f32;
            cj->chunks = (jb->N + BATCH_COMBINE_CHUNK - 1) /
                         BATCH_COMBINE_CHUNK;
            cj->start = cbc.total;
            cj->count = jb->M * cj->chunks;
            cbc.total += cj->count;
            continue;
        }
        size_t n_out = (size_t)jb->M * (size_t)jb->N;
        float *acc = g_acc_host;
        float *tmp = g_tmp_host;
        if (jb->use_cat) {
            int ti = -1;
            for (int q = 0; q < ntasks; ++q)
                if (tasks[q].job == i && tasks[q].kind == 3)
                    ti = q;
            if (ti < 0) {
                fprintf(stderr, "s600_tae_mm_f16_batch: internal rs map\n");
                goto cleanup_streams;
            }
            int n2 = jb->N2;
            memcpy(tmp, tasks[ti].out, (size_t)n2 * sizeof(float));
            memcpy(tmp + n2, (float *)tasks[ti].out + n2,
                   (size_t)n2 * sizeof(float));
            for (int n = 0; n < jb->N; ++n)
                acc[n] = 65536.0f * tmp[n] +
                         256.0f * (tmp[jb->N + n] + tmp[n2 + n]);
        } else {
            int thi = -1, tlo = -1;
            for (int q = 0; q < ntasks; ++q) {
                if (tasks[q].job == i && tasks[q].kind == 1)
                    thi = q;
                if (tasks[q].job == i && tasks[q].kind == 2)
                    tlo = q;
            }
            if (thi < 0 || tlo < 0) {
                fprintf(stderr, "s600_tae_mm_f16_batch: internal rs map\n");
                goto cleanup_streams;
            }
            memcpy(tmp, tasks[thi].out, (size_t)jb->N * sizeof(float));
            memcpy(tmp + jb->N, (float *)tasks[thi].out + jb->N,
                   (size_t)jb->N * sizeof(float));
            memcpy(acc, tasks[tlo].out, (size_t)jb->N * sizeof(float));
            for (int n = 0; n < jb->N; ++n)
                acc[n] = 65536.0f * tmp[n] +
                         256.0f * (tmp[jb->N + n] + acc[n]);
        }
        size_t res_bytes = n_out * sizeof(float);
        if (jb->c_f16) {
            finalize_output(acc, jb->w->scale, jb->sa, jb->M, jb->N,
                            g_out16_host, 1);
            memcpy(jb->c_f16, g_out16_host, n_out * sizeof(uint16_t));
        }
        if (jb->c_f32) {
            finalize_output(acc, jb->w->scale, jb->sa, jb->M, jb->N, NULL, 0);
            memcpy(jb->c_f32, acc, res_bytes);
        }
    }
    if (ncbj > 0) {
        cbc.njobs = ncbj;
        int nt = tae_pool_threads();
        if (nt > cbc.total)
            nt = cbc.total;
        if (nt < 1)
            nt = 1;
        cbc.ntasks = nt;
        tae_parallel_for(&cbc, nt, batch_combine_task);
    }
    if (prof_on) {
        double t = batch_now_us();
        prof[4] = t - prof_t;
        prof_t = t;
    }
    rc = 0;
cleanup_streams:
    if (!sync_mode) {
        for (int c = 0; c < ncores; ++c)
            s600_stream_destroy(streams[c]);
    }
cleanup:
    if (prof_on) {
        double t = batch_now_us();
        prof[5] = t - prof_t;
        fprintf(stderr,
                "BPROF jobs=%d cores=%d setup=%.1f upload=%.1f "
                "streams=%.1f launch=%.1f combine=%.1f cleanup=%.1f "
                "total=%.1f us\n",
                n_jobs, ncores, prof[0], prof[1], prof[2], prof[3],
                prof[4], prof[5], t - wall0);
    }
    if (time_us && rc == 0)
        *time_us = batch_now_us() - wall0;
    return rc;
}

/* ------------------------------------------------------------------ */
/* w8 single-term device-resident weights (single int8 A x int8 B)    */
/*                                                                    */
/* The ACU-only Qwen i8 kernels already compute C = A_i8 @ B_i8 as    */
/* f32 (scale 1.0).  The w8 path therefore needs no hi/lo split, no    */
/* b_cat and no 2*K*N weight slab: one K*N int8 weight slab is passed  */
/* straight to the existing M=1/M=16 kernel once.  The caller applies   */
/* scales afterwards: true_C[m,n] = raw_C[m,n] * a_scale[m] * w_scale[n]. */
/* ------------------------------------------------------------------ */

struct w8_scaled_kern {
    s600_kernel_t kern;
    uint8_t *image;
    uint8_t *blob;
    s600_patch_t *patches;
    char name[64];
};

struct s600_tae_mm_w8_weight {
    int K, N;
    int8_t *b_dev;   /* K x N int8, row-major (kernel buffer 0 layout) */
    int owns_b;      /* 1: allocated by prepare(); 0: bound to caller */
    int scaled_output; /* 1: kernel rodata q[1]=w_scale, output already
                        * multiplied by w_scale[n]; only a_scale remains */
    struct w8_scaled_kern *scaled_m1;
    struct w8_scaled_kern *scaled_m16;
};

static void w8_free_scaled_kern(struct w8_scaled_kern *sk)
{
    if (!sk)
        return;
    free(sk->image);
    free(sk->blob);
    free(sk->patches);
    free(sk);
}

/* Build a compact per-weight kernel image: copy the Qwen i8 kernel's ACU
 * text and rodata into a small image (rodata @0x1000) and write per-channel
 * scales into quantInfo q[1] (sumin_scale).  The TAE kernel then multiplies
 * each raw output column by scales[n].  Derived from the static kernel's
 * *_IMG patches (kinds 4/5/6 with buf < 0 give the rodata/ACU offsets). */
static struct w8_scaled_kern *w8_build_scaled_kern(const s600_kernel_t *base,
                                                   int M, int K, int N,
                                                   const float *scales)
{
    if (!base || !base->image || !base->blob || base->blob_len < 0x264)
        return NULL;
    uint64_t ro = 0, acu = 0;
    int has_ro = 0, has_acu = 0;
    for (size_t i = 0; i < base->npatches; ++i) {
        const s600_patch_t *p = &base->patches[i];
        if (p->kind < S600_PATCH_IMGDEV || p->kind > S600_PATCH_IMGADDR ||
            p->buf >= 0)
            continue;
        if (!has_ro) {
            ro = p->delta;
            has_ro = 1;
        } else if (p->delta != ro && (!has_acu || p->delta < acu)) {
            acu = p->delta;
            has_acu = 1;
        }
    }
    if (!has_ro || !has_acu || acu < ro)
        return NULL;
    if (has_ro && has_acu && acu < ro) {
        uint64_t t = ro;
        ro = acu;
        acu = t;
    }
    if (ro > acu) {
        uint64_t t = ro;
        ro = acu;
        acu = t;
    }
    uint32_t text_bytes = 0;
    memcpy(&text_bytes, base->blob + 0x260, 4);
    size_t ro_len = 16u * (size_t)N;
    if (ro + ro_len > base->image_len ||
        acu + (size_t)text_bytes > base->image_len || text_bytes == 0)
        return NULL;
    size_t new_ro = 0x1000;
    size_t new_acu = (new_ro + ro_len + 0xFFu) & ~(size_t)0xFFu;
    size_t new_len = (new_acu + text_bytes + 0xFFFu) & ~(size_t)0xFFFu;
    if (new_len < 0x2000)
        new_len = 0x2000;
    struct w8_scaled_kern *sk = (struct w8_scaled_kern *)calloc(1, sizeof(*sk));
    if (!sk)
        return NULL;
    sk->image = (uint8_t *)calloc(1, new_len);
    sk->blob = (uint8_t *)malloc(base->blob_len);
    sk->patches = (s600_patch_t *)malloc(
        (base->npatches ? base->npatches : 1) * sizeof(s600_patch_t));
    if (!sk->image || !sk->blob || !sk->patches) {
        w8_free_scaled_kern(sk);
        return NULL;
    }
    memcpy(sk->image + new_ro, base->image + ro, ro_len);
    memcpy(sk->image + new_acu, base->image + acu, text_bytes);
    for (int n = 0; n < N; ++n) {
        float v = scales ? scales[n] : 1.0f;
        memcpy(sk->image + new_ro + (size_t)n * 16 + 4, &v, 4);
    }
    memcpy(sk->blob, base->blob, base->blob_len);
    for (size_t i = 0; i < base->npatches; ++i) {
        sk->patches[i] = base->patches[i];
        s600_patch_t *p = &sk->patches[i];
        if (p->kind >= S600_PATCH_IMGDEV &&
            p->kind <= S600_PATCH_IMGADDR && p->buf < 0) {
            if (p->delta == ro)
                p->delta = new_ro;
            else if (p->delta == acu)
                p->delta = new_acu;
        }
    }
    sk->kern.name = sk->name;
    sk->kern.blob = sk->blob;
    sk->kern.blob_len = base->blob_len;
    sk->kern.image = sk->image;
    sk->kern.image_len = new_len;
    sk->kern.bufs = base->bufs;
    sk->kern.nbufs = base->nbufs;
    sk->kern.patches = sk->patches;
    sk->kern.npatches = base->npatches;
    sk->kern.reloc = base->reloc;
    sk->kern.nreloc = base->nreloc;
    snprintf(sk->name, sizeof(sk->name), "w8s_m%d_k%d_n%d_%p", M, K, N,
             (void *)sk);
    return sk;
}

static const s600_kernel_t *w8_kernel_for(
    const struct s600_tae_mm_w8_weight *ww, int M, int K, int N)
{
    if (M != 1 && M != 16)
        return NULL;
    if (ww->scaled_output) {
        struct w8_scaled_kern *sk = M == 1 ? ww->scaled_m1 : ww->scaled_m16;
        return sk ? &sk->kern : NULL;
    }
    return find_kernel(M, K, N);
}

int s600_tae_mm_w8_weight_prepare(int K, int N, const int8_t *b_i8, int b_nk,
                                  s600_tae_mm_w8_weight_t **out)
{
    if (!b_i8 || !out || K <= 0 || N <= 0)
        return -1;
    if (!find_kernel(1, K, N) && !find_kernel(16, K, N))
        return -1;
    size_t elems = (size_t)K * (size_t)N;
    if (elems / (size_t)K != (size_t)N)
        return -1;
    bpu_addr_t b = tae_bpu_alloc(elems);
    if (!b)
        return -1;
    int8_t *dst = (int8_t *)(uintptr_t)b;
    if (!b_nk) {
        memcpy(dst, b_i8, elems);
    } else {
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                dst[(size_t)k * (size_t)N + (size_t)n] =
                    b_i8[(size_t)n * (size_t)K + (size_t)k];
    }
    hb_bpu_mem_cache_flush(b, (uint64_t)elems, BPU_MEM_CLEAN);
    struct s600_tae_mm_w8_weight *w =
        (struct s600_tae_mm_w8_weight *)calloc(1, sizeof(*w));
    if (!w) {
        tae_bpu_free(dst, elems);
        return -1;
    }
    w->K = K;
    w->N = N;
    w->b_dev = dst;
    w->owns_b = 1;
    *out = (s600_tae_mm_w8_weight_t *)w;
    return 0;
}

int s600_tae_mm_w8_weight_prepare_f16(int K, int N,
                                     const uint16_t *b_f16, int b_nk,
                                     s600_tae_mm_w8_weight_t **out,
                                     float **scale_out)
{
    if (!b_f16 || !out || K <= 0 || N <= 0)
        return -1;
    if (!find_kernel(1, K, N) && !find_kernel(16, K, N))
        return -1;
    size_t elems = (size_t)K * (size_t)N;
    if (elems / (size_t)K != (size_t)N)
        return -1;
    int8_t *tmp = (int8_t *)malloc(elems);
    float *scale = (float *)malloc((size_t)N * sizeof(float));
    if (!tmp || !scale) {
        free(tmp);
        free(scale);
        return -1;
    }
    for (int n = 0; n < N; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            uint16_t h = b_nk ? b_f16[(size_t)n * (size_t)K + (size_t)k]
                              : b_f16[(size_t)k * (size_t)N + (size_t)n];
            float ax = h2f(h);
            if (ax < 0)
                ax = -ax;
            if (ax > amax)
                amax = ax;
        }
        float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
        scale[n] = sc;
        for (int k = 0; k < K; ++k) {
            uint16_t h = b_nk ? b_f16[(size_t)n * (size_t)K + (size_t)k]
                              : b_f16[(size_t)k * (size_t)N + (size_t)n];
            float q = h2f(h) / sc;
            int v = (int)(q >= 0 ? q + 0.5f : q - 0.5f);
            if (v > 127)
                v = 127;
            if (v < -127)
                v = -127;
            tmp[(size_t)k * (size_t)N + (size_t)n] = (int8_t)v;
        }
    }
    int rc = s600_tae_mm_w8_weight_prepare(K, N, tmp, 0, out);
    free(tmp);
    if (rc != 0) {
        free(scale);
        return rc;
    }
    if (scale_out)
        *scale_out = scale;
    else
        free(scale);
    return 0;
}

int s600_tae_mm_w8_weight_bind_scaled(int K, int N, const int8_t *b_dev,
                                      const float *w_scale,
                                      s600_tae_mm_w8_weight_t **out)
{
    if (!b_dev || !w_scale || !out || K <= 0 || N <= 0)
        return -1;
    struct s600_tae_mm_w8_weight *ww =
        (struct s600_tae_mm_w8_weight *)calloc(1, sizeof(*ww));
    if (!ww)
        return -1;
    ww->K = K;
    ww->N = N;
    ww->b_dev = (int8_t *)b_dev;
    ww->owns_b = 0;
    const s600_kernel_t *b1 = find_kernel(1, K, N);
    const s600_kernel_t *b16 = find_kernel(16, K, N);
    if (b1) {
        ww->scaled_m1 = w8_build_scaled_kern(b1, 1, K, N, w_scale);
        if (!ww->scaled_m1)
            goto fail;
    }
    if (b16) {
        ww->scaled_m16 = w8_build_scaled_kern(b16, 16, K, N, w_scale);
        if (!ww->scaled_m16)
            goto fail;
    }
    if (!b1 && !b16)
        goto fail;
    ww->scaled_output = 1;
    *out = (s600_tae_mm_w8_weight_t *)ww;
    return 0;
fail:
    w8_free_scaled_kern(ww->scaled_m1);
    w8_free_scaled_kern(ww->scaled_m16);
    free(ww);
    return -1;
}

static int w8_prepare_f16_scaled_impl(int K, int N,
                                      const uint16_t *b_f16, int b_nk,
                                      float a_scale,
                                      s600_tae_mm_w8_weight_t **out)
{
    if (!b_f16 || !out || K <= 0 || N <= 0 || !(a_scale > 0.0f))
        return -1;
    s600_tae_mm_w8_weight_t *w = NULL;
    float *scales = NULL;
    if (s600_tae_mm_w8_weight_prepare_f16(K, N, b_f16, b_nk, &w,
                                           &scales) != 0 ||
        !w || !scales)
        return -1;
    for (int n = 0; n < N; ++n)
        scales[n] *= a_scale;
    struct s600_tae_mm_w8_weight *ww = (struct s600_tae_mm_w8_weight *)w;
    const s600_kernel_t *b1 = find_kernel(1, K, N);
    const s600_kernel_t *b16 = find_kernel(16, K, N);
    if (b1) {
        ww->scaled_m1 = w8_build_scaled_kern(b1, 1, K, N, scales);
        if (!ww->scaled_m1)
            goto fail;
    }
    if (b16) {
        ww->scaled_m16 = w8_build_scaled_kern(b16, 16, K, N, scales);
        if (!ww->scaled_m16)
            goto fail;
    }
    if (!b1 && !b16)
        goto fail;
    ww->scaled_output = 1;
    free(scales);
    *out = w;
    return 0;
fail:
    free(scales);
    w8_free_scaled_kern(ww->scaled_m1);
    w8_free_scaled_kern(ww->scaled_m16);
    s600_tae_mm_w8_weight_free(w);
    return -1;
}

int s600_tae_mm_w8_weight_bind_scaled_ascale(
    int K, int N, const int8_t *b_dev, const float *w_scale, float a_scale,
    s600_tae_mm_w8_weight_t **out)
{
    if (!w_scale || !(a_scale > 0.0f))
        return -1;
    float *sc = (float *)malloc((size_t)N * sizeof(float));
    if (!sc)
        return -1;
    for (int n = 0; n < N; ++n)
        sc[n] = w_scale[n] * a_scale;
    int rc = s600_tae_mm_w8_weight_bind_scaled(K, N, b_dev, sc, out);
    free(sc);
    return rc;
}

int s600_tae_mm_w8_weight_prepare_f16_scaled(int K, int N,
                                             const uint16_t *b_f16, int b_nk,
                                             s600_tae_mm_w8_weight_t **out)
{
    return w8_prepare_f16_scaled_impl(K, N, b_f16, b_nk, 1.0f, out);
}

int s600_tae_mm_w8_weight_prepare_f16_scaled_ascale(
    int K, int N, const uint16_t *b_f16, int b_nk, float a_scale,
    s600_tae_mm_w8_weight_t **out)
{
    return w8_prepare_f16_scaled_impl(K, N, b_f16, b_nk, a_scale, out);
}

int s600_tae_mm_w8_quant_a_f16(int M, int K, const uint16_t *a_f16,
                               int per_row, int8_t *a_i8, float *a_scale)
{
    if (M <= 0 || K <= 0 || !a_f16 || !a_i8 || !a_scale)
        return -1;
    if (!per_row) {
        float amax = 0.0f;
        for (size_t i = 0; i < (size_t)M * (size_t)K; ++i) {
            float ax = h2f(a_f16[i]);
            if (ax < 0)
                ax = -ax;
            if (ax > amax)
                amax = ax;
        }
        float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
        a_scale[0] = sc;
        for (size_t i = 0; i < (size_t)M * (size_t)K; ++i) {
            float q = h2f(a_f16[i]) / sc;
            int v = (int)(q >= 0 ? q + 0.5f : q - 0.5f);
            if (v > 127)
                v = 127;
            if (v < -127)
                v = -127;
            a_i8[i] = (int8_t)v;
        }
        return 0;
    }
    for (int m = 0; m < M; ++m) {
        const uint16_t *row = a_f16 + (size_t)m * (size_t)K;
        int8_t *dst = a_i8 + (size_t)m * (size_t)K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float ax = h2f(row[k]);
            if (ax < 0)
                ax = -ax;
            if (ax > amax)
                amax = ax;
        }
        float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
        a_scale[m] = sc;
        for (int k = 0; k < K; ++k) {
            float q = h2f(row[k]) / sc;
            int v = (int)(q >= 0 ? q + 0.5f : q - 0.5f);
            if (v > 127)
                v = 127;
            if (v < -127)
                v = -127;
            dst[k] = (int8_t)v;
        }
    }
    return 0;
}

int s600_tae_mm_w8_weight_bind(int K, int N, const int8_t *b_dev,
                               s600_tae_mm_w8_weight_t **out)
{
    if (!b_dev || !out || K <= 0 || N <= 0)
        return -1;
    if (!find_kernel(1, K, N) && !find_kernel(16, K, N))
        return -1;
    struct s600_tae_mm_w8_weight *w =
        (struct s600_tae_mm_w8_weight *)calloc(1, sizeof(*w));
    if (!w)
        return -1;
    w->K = K;
    w->N = N;
    w->b_dev = (int8_t *)b_dev;
    w->owns_b = 0;
    *out = (s600_tae_mm_w8_weight_t *)w;
    return 0;
}

void s600_tae_mm_w8_weight_free(s600_tae_mm_w8_weight_t *w)
{
    struct s600_tae_mm_w8_weight *ww =
        (struct s600_tae_mm_w8_weight *)w;
    if (!ww)
        return;
    if (ww->owns_b && ww->b_dev)
        tae_bpu_free(ww->b_dev, (size_t)ww->K * (size_t)ww->N);
    w8_free_scaled_kern(ww->scaled_m1);
    w8_free_scaled_kern(ww->scaled_m16);
    free(ww);
}

int s600_tae_mm_w8_f32out(s600_ctx *ctx, int M, int K, int N,
                          const int8_t *a_i8,
                          const s600_tae_mm_w8_weight_t *w,
                          float *c_f32, double *time_us)
{
    if (time_us)
        *time_us = 0.0;
    if (!ctx || !a_i8 || !w || !c_f32 || K <= 0 || N <= 0)
        return -1;
    const struct s600_tae_mm_w8_weight *ww =
        (const struct s600_tae_mm_w8_weight *)w;
    if (K != ww->K || N != ww->N)
        return -1;
    const s600_kernel_t *kern = w8_kernel_for(ww, M, K, N);
    if (!kern)
        return -1;
    size_t a_bytes = (size_t)M * (size_t)K;
    size_t out_bytes = (size_t)M * (size_t)N * sizeof(float);
    if (ensure_scratch(a_bytes, out_bytes) != 0)
        return -1;
    memcpy(g_a_hi, a_i8, a_bytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_a_hi, (uint64_t)a_bytes,
                           BPU_MEM_CLEAN);
    void *bufs[3];
    bufs[0] = (void *)ww->b_dev;
    bufs[1] = g_a_hi;
    bufs[2] = g_out;
    double t = 0.0;
    int rc = s600_run_ext_ex(ctx, kern, bufs, 3, 0ull, (1ull << 2), &t);
    if (rc != 0)
        return rc;
    memcpy(c_f32, g_out, out_bytes);
    if (time_us)
        *time_us = t;
    return 0;
}

void s600_tae_mm_w8_scale_f32(const float *raw, float *out, int M, int N,
                              const float *a_scale, const float *w_scale)
{
    if (!raw || !out || M <= 0 || N <= 0)
        return;
    for (int m = 0; m < M; ++m) {
        float sa = a_scale ? a_scale[m] : 1.0f;
        const float *src = raw + (size_t)m * (size_t)N;
        float *dst = out + (size_t)m * (size_t)N;
        if (w_scale) {
            for (int n = 0; n < N; ++n)
                dst[n] = src[n] * sa * w_scale[n];
        } else {
            for (int n = 0; n < N; ++n)
                dst[n] = src[n] * sa;
        }
    }
}

int s600_tae_mm_w8_run_dev(s600_ctx *ctx, int M, int K, int N,
                           const int8_t *a_dev,
                           const s600_tae_mm_w8_weight_t *w,
                           float *c_dev, uint64_t clean_mask,
                           uint64_t invalidate_mask, double *time_us)
{
    if (time_us)
        *time_us = 0.0;
    if (!ctx || !a_dev || !w || !c_dev)
        return -1;
    const struct s600_tae_mm_w8_weight *ww =
        (const struct s600_tae_mm_w8_weight *)w;
    if (K != ww->K || N != ww->N)
        return -1;
    const s600_kernel_t *kern = w8_kernel_for(ww, M, K, N);
    if (!kern)
        return -1;
    void *bufs[3];
    bufs[0] = (void *)ww->b_dev;
    bufs[1] = (void *)a_dev;
    bufs[2] = (void *)c_dev;
    return s600_run_ext_ex(ctx, kern, bufs, 3, clean_mask, invalidate_mask,
                           time_us);
}

int s600_tae_mm_w8_graph_add_ex(s600_graph *g, int M, int K, int N,
                                const s600_tae_mm_w8_weight_t *w,
                                const int8_t *a_dev, float *c_dev,
                                uint64_t clean_mask,
                                uint64_t invalidate_mask,
                                uint64_t retarget_mask, size_t *node_idx)
{
    if (!g || !w || !a_dev || !c_dev)
        return -1;
    const struct s600_tae_mm_w8_weight *ww =
        (const struct s600_tae_mm_w8_weight *)w;
    const s600_kernel_t *kern = w8_kernel_for(ww, M, K, N);
    if (!kern)
        return -1;
    void *bufs[3];
    bufs[0] = (void *)ww->b_dev;
    bufs[1] = (void *)a_dev;
    bufs[2] = (void *)c_dev;
    int rc = s600_graph_add_node_ex(g, kern, bufs, 3, clean_mask,
                                    invalidate_mask, retarget_mask);
    if (rc == 0 && node_idx)
        *node_idx = s600_graph_node_count(g) - 1;
    return rc;
}

int s600_tae_mm_w8_output_is_scaled(const s600_tae_mm_w8_weight_t *w)
{
    const struct s600_tae_mm_w8_weight *ww =
        (const struct s600_tae_mm_w8_weight *)w;
    return ww ? ww->scaled_output : 0;
}

const s600_kernel_t *s600_tae_mm_w8_weight_kernel(
    const s600_tae_mm_w8_weight_t *w, int M)
{
    if (!w)
        return NULL;
    const struct s600_tae_mm_w8_weight *ww =
        (const struct s600_tae_mm_w8_weight *)w;
    if (ww->scaled_output)
        return M == 1 ? (ww->scaled_m1 ? &ww->scaled_m1->kern : NULL)
                      : (ww->scaled_m16 ? &ww->scaled_m16->kern : NULL);
    return find_kernel(M, ww->K, ww->N);
}

const s600_kernel_t *s600_tae_mm_w8_kernel(int M, int K, int N)
{
    return find_kernel(M, K, N);
}

const void *s600_tae_mm_w8_weight_dev(const s600_tae_mm_w8_weight_t *w)
{
    const struct s600_tae_mm_w8_weight *ww =
        (const struct s600_tae_mm_w8_weight *)w;
    return ww ? (const void *)ww->b_dev : NULL;
}

int s600_tae_mm_w8_graph_add(s600_graph *g, int M, int K, int N,
                             const s600_tae_mm_w8_weight_t *w,
                             const int8_t *a_dev, float *c_dev,
                             uint64_t clean_mask, uint64_t invalidate_mask,
                             size_t *node_idx)
{
    if (!g || !w || !a_dev || !c_dev)
        return -1;
    const struct s600_tae_mm_w8_weight *ww =
        (const struct s600_tae_mm_w8_weight *)w;
    const s600_kernel_t *kern = w8_kernel_for(ww, M, K, N);
    if (!kern)
        return -1;
    void *bufs[3];
    bufs[0] = (void *)ww->b_dev;
    bufs[1] = (void *)a_dev;
    bufs[2] = (void *)c_dev;
    int rc = s600_graph_add_node(g, kern, bufs, 3, clean_mask,
                                 invalidate_mask);
    if (rc == 0 && node_idx)
        *node_idx = s600_graph_node_count(g) - 1;
    return rc;
}
