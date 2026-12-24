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
 */
#include "s600tae.h"
#include "tae_mm_f16_internal.h"

#include <hb_bpu_mem.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef _Float16 s600_half_t;

#define S600_HILO_SMAX 32512.0f

struct s600_tae_mm_f16_weight {
    int K, N;
    void *b_dev;     /* one BPU allocation: hi then lo, 2*K*N bytes */
    int8_t *hi_dev;  /* K x N, row-major (kernel buffer 0 layout) */
    int8_t *lo_dev;  /* K x N, row-major; b_dev + K*N */
    int8_t *hi_host; /* optional host copy for the copy path (small weights) */
    int8_t *lo_host;
    float *scale;    /* N per-column scales */
};

#define S600_TAE_MM_EXT_ELEMS (16ull * 1024ull * 1024ull)

/* Per-call scratch: A_hi/A_lo (int8, M x K) and the f32 M x N kernel output.
 * Kept in BPU memory so s600_run_ext() can submit without host->device
 * copies.  The buffers are grown on demand up to the largest supported shape
 * (A: 16*3072, out: 16*151936*4).  The API is not thread-safe (like a
 * single s600_ctx). */
static void *g_a_hi, *g_a_lo, *g_out;
static size_t g_a_cap, g_out_cap;
/* Host A scratch for the copy path (cpu memcpy source). */
static int8_t *g_a_hi_host, *g_a_lo_host;
static size_t g_a_host_cap;

static int ensure_host_a(size_t a_bytes)
{
    int8_t *hi, *lo;
    if (a_bytes <= g_a_host_cap)
        return 0;
    hi = (int8_t *)malloc(a_bytes);
    lo = (int8_t *)malloc(a_bytes);
    if (!hi || !lo) {
        free(hi);
        free(lo);
        return -1;
    }
    free(g_a_hi_host);
    free(g_a_lo_host);
    g_a_hi_host = hi;
    g_a_lo_host = lo;
    g_a_host_cap = a_bytes;
    return 0;
}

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

/* Split one row of half values: x ~= s*(256*qh + ql). */
static void split_row(const uint16_t *src, int K, int8_t *hi, int8_t *lo,
                      float *scale_out, int stride)
{
    float amax = 0.0f, s, inv;
    int k;
    for (k = 0; k < K; ++k) {
        float ax = absf_local(h2f(src[k]));
        if (ax > amax)
            amax = ax;
    }
    s = amax > 0.0f ? amax / S600_HILO_SMAX : 1.0f;
    inv = 1.0f / (256.0f * s);
    if (scale_out)
        *scale_out = s;
    for (k = 0; k < K; ++k) {
        float x = h2f(src[k]);
        int qh = q_i8(x * inv);
        float r = x * (inv * 256.0f) - (float)qh * 256.0f;
        int ql = q_i8(r);
        hi[(size_t)k * stride] = (int8_t)qh;
        lo[(size_t)k * stride] = (int8_t)ql;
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
    size_t elems;
    int n, k;

    if (out)
        *out = NULL;
    if (K <= 0 || N <= 0 || !b_f16 || !out) {
        fprintf(stderr, "s600_tae_mm_f16_weight_prepare: bad arguments\n");
        return -1;
    }
    if (!(shape_exists(1, K, N) || shape_exists(16, K, N))) {
        fprintf(stderr, "s600_tae_mm_f16_weight_prepare: unsupported "
                        "(K=%d,N=%d)\n", K, N);
        return -1;
    }
    elems = (size_t)K * (size_t)N;
    w = (struct s600_tae_mm_f16_weight *)calloc(1, sizeof(*w));
    if (!w)
        return -1;
    w->K = K;
    w->N = N;
    if ((uint64_t)K * (uint64_t)N < S600_TAE_MM_EXT_ELEMS) {
        w->hi_host = (int8_t *)malloc(elems);
        w->lo_host = (int8_t *)malloc(elems);
        if (!w->hi_host || !w->lo_host) {
            free_weight(w);
            return -1;
        }
    }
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
    if (!w->hi_dev || !w->lo_dev || !w->scale) {
        free_weight(w);
        return -1;
    }

    if (b_nk) {
        /* B is N x K row-major (PyTorch Linear weight layout).  Process a
         * block of columns at a time so the transposed K x N stores are
         * contiguous and the K-long source rows stay cache-resident. */
        enum { NB = 64 };
        for (n = 0; n < N; n += NB) {
            int nb = N - n < NB ? N - n : NB;
            float s[NB], inv[NB];
            int j;
            for (j = 0; j < nb; ++j) {
                const uint16_t *row = b_f16 + (size_t)(n + j) * K;
                float a = 0.0f;
                for (k = 0; k < K; ++k) {
                    float ax = absf_local(h2f(row[k]));
                    if (ax > a)
                        a = ax;
                }
                s[j] = a > 0.0f ? a / S600_HILO_SMAX : 1.0f;
                inv[j] = 1.0f / (256.0f * s[j]);
                w->scale[n + j] = s[j];
            }
            for (k = 0; k < K; ++k) {
                int8_t *oh = (w->hi_host ? w->hi_host : w->hi_dev) +
                             (size_t)k * N + n;
                int8_t *ol = (w->lo_host ? w->lo_host : w->lo_dev) +
                             (size_t)k * N + n;
                for (j = 0; j < nb; ++j) {
                    float x = h2f(b_f16[(size_t)(n + j) * K + k]);
                    int qh = q_i8(x * inv[j]);
                    float r = x * (inv[j] * 256.0f) - (float)qh * 256.0f;
                    int ql = q_i8(r);
                    oh[j] = (int8_t)qh;
                    ol[j] = (int8_t)ql;
                }
            }
        }
    } else {
        /* B is K x N row-major. */
        float *inv = (float *)malloc((size_t)N * sizeof(float));
        if (!inv) {
            free_weight(w);
            return -1;
        }
        memset(inv, 0, (size_t)N * sizeof(float));
        for (k = 0; k < K; ++k) {
            const uint16_t *row = b_f16 + (size_t)k * N;
            for (n = 0; n < N; ++n) {
                float ax = absf_local(h2f(row[n]));
                if (ax > inv[n])
                    inv[n] = ax;
            }
        }
        for (n = 0; n < N; ++n) {
            float s = inv[n] > 0.0f ? inv[n] / S600_HILO_SMAX : 1.0f;
            w->scale[n] = s;
            inv[n] = 1.0f / (256.0f * s);
        }
        for (k = 0; k < K; ++k) {
            const uint16_t *row = b_f16 + (size_t)k * N;
            int8_t *oh = (w->hi_host ? w->hi_host : w->hi_dev) +
                         (size_t)k * N;
            int8_t *ol = (w->lo_host ? w->lo_host : w->lo_dev) +
                         (size_t)k * N;
            for (n = 0; n < N; ++n) {
                float x = h2f(row[n]);
                float iv = inv[n];
                int qh = q_i8(x * iv);
                float r = x * (iv * 256.0f) - (float)qh * 256.0f;
                int ql = q_i8(r);
                oh[n] = (int8_t)qh;
                ol[n] = (int8_t)ql;
            }
        }
        free(inv);
    }
    if (w->hi_host && w->lo_host) {
        memcpy(w->hi_dev, w->hi_host, elems);
        memcpy(w->lo_dev, w->lo_host, elems);
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)w->b_dev,
                           (uint64_t)2 * (uint64_t)elems, BPU_MEM_CLEAN);
    *out = w;
    return 0;
}

static int split_activation(const uint16_t *a, int M, int K, int8_t *ahi,
                            int8_t *alo, float *sa)
{
    int m;
    for (m = 0; m < M; ++m) {
        split_row(a + (size_t)m * K, K, ahi + (size_t)m * K,
                  alo + (size_t)m * K, &sa[m], 1);
    }
    return 0;
}

/* Weights always live in BPU memory after weight_prepare().  For small
 * weights the copy path (s600_run, whose session cache is keyed by the kernel
 * only) is much faster than s600_run_ext, because each of the three hi/lo
 * terms changes the B/A pointers and would force a session rebuild in
 * s600_run_ext.  For lm_head-sized weights (K*N >= 16M elements) the resident
 * path avoids 3 x 155 MB of host->device copies and wins.
 *
 * The default heuristic can be overridden for benchmarking with
 * S600_TAE_MM_MODE=copy|ext|auto (parsed once). */
static int mm_use_ext(int K, int N)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("S600_TAE_MM_MODE");
        if (e && strcmp(e, "copy") == 0)
            mode = 0;
        else if (e && strcmp(e, "ext") == 0)
            mode = 1;
        else
            mode = 2;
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
         * result.  clean_mask=0 avoids re-cleaning the large B weights on
         * every call. */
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
    int8_t *ahi, *alo;
    float *sa = NULL, *acc;
    float *out_buf = NULL, *tmp = NULL;
    void *b_hi, *b_lo;
    size_t a_bytes, out_bytes, n_out, i;
    int acc_alloc = 0;
    int use_ext;
    double total_us = 0.0, t;
    int m, n;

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

    a_bytes = (size_t)M * K;
    n_out = (size_t)M * N;
    out_bytes = n_out * sizeof(float);
    use_ext = mm_use_ext(K, N);
    if (use_ext) {
        if (ensure_scratch(a_bytes, out_bytes) != 0) {
            fprintf(stderr, "s600_tae_mm_f16: out of BPU memory for scratch\n");
            return -1;
        }
        ahi = (int8_t *)g_a_hi;
        alo = (int8_t *)g_a_lo;
        out_buf = (float *)g_out;
    } else {
        if (ensure_host_a(a_bytes) != 0) {
            fprintf(stderr, "s600_tae_mm_f16: out of host memory for A\n");
            return -1;
        }
        ahi = g_a_hi_host;
        alo = g_a_lo_host;
    }
    sa = (float *)malloc((size_t)M * sizeof(float));
    acc = c_f32;
    if (!acc) {
        acc = (float *)malloc(out_bytes);
        acc_alloc = 1;
    }
    if (!sa || !acc) {
        free(sa);
        if (acc_alloc)
            free(acc);
        return -1;
    }
    if (!use_ext) {
        tmp = (float *)malloc(out_bytes);
        if (!tmp) {
            free(sa);
            if (acc_alloc)
                free(acc);
            return -1;
        }
    }
    split_activation(a_f16, M, K, ahi, alo, sa);
    if (use_ext) {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)ahi, (uint64_t)a_bytes,
                               BPU_MEM_CLEAN);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)alo, (uint64_t)a_bytes,
                               BPU_MEM_CLEAN);
    }
    /* The copy path (s600_run) reads B with a CPU memcpy; reading it from
     * BPU host-mapped memory is much slower than from a normal host buffer,
     * so small weights keep a host hi/lo copy.  The ext path uses the
     * device-resident weights directly. */
    b_hi = (use_ext || !w->hi_host) ? (void *)w->hi_dev : (void *)w->hi_host;
    b_lo = (use_ext || !w->lo_host) ? (void *)w->lo_dev : (void *)w->lo_host;

    if (use_ext) {
        /* 1) Ahi @ Bhi -> BPU out_buf */
        if (submit_term(ctx, kern, b_hi, ahi, out_buf, out_bytes, 1, &t) != 0)
            goto fail;
        total_us += t;
        for (i = 0; i < n_out; ++i)
            acc[i] = out_buf[i] * 65536.0f;

        /* 2) Ahi @ Blo -> BPU out_buf */
        if (submit_term(ctx, kern, b_lo, ahi, out_buf, out_bytes, 1, &t) != 0)
            goto fail;
        total_us += t;
        for (i = 0; i < n_out; ++i)
            acc[i] += 256.0f * out_buf[i];

        /* 3) Alo @ Bhi -> BPU out_buf */
        if (submit_term(ctx, kern, b_hi, alo, out_buf, out_bytes, 1, &t) != 0)
            goto fail;
        total_us += t;
        for (i = 0; i < n_out; ++i)
            acc[i] += 256.0f * out_buf[i];
    } else {
        /* Copy path: s600_run writes directly into host buffers. */
        if (submit_term(ctx, kern, b_hi, ahi, acc, out_bytes, 0, &t) != 0)
            goto fail;
        total_us += t;
        for (i = 0; i < n_out; ++i)
            acc[i] *= 65536.0f;

        if (submit_term(ctx, kern, b_lo, ahi, tmp, out_bytes, 0, &t) != 0)
            goto fail;
        total_us += t;
        for (i = 0; i < n_out; ++i)
            acc[i] += 256.0f * tmp[i];

        if (submit_term(ctx, kern, b_hi, alo, tmp, out_bytes, 0, &t) != 0)
            goto fail;
        total_us += t;
        for (i = 0; i < n_out; ++i)
            acc[i] += 256.0f * tmp[i];
    }

    for (m = 0; m < M; ++m) {
        for (n = 0; n < N; ++n) {
            size_t idx = (size_t)m * N + n;
            float v = acc[idx] * (sa[m] * w->scale[n]);
            if (c_f32)
                c_f32[idx] = v;
            else
                c_f16[idx] = f2h(v);
        }
    }
    if (time_us)
        *time_us = total_us;
    free(sa);
    free(tmp);
    if (acc_alloc)
        free(acc);
    return 0;

fail:
    free(sa);
    free(tmp);
    if (acc_alloc)
        free(acc);
    return -1;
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
    if (s600_tae_mm_f16_weight_prepare(K, N, b_f16, b_nk, &w) != 0)
        return -1;
    rc = mm_core(ctx, M, K, N, a_f16, w, NULL, c_f16, time_us);
    s600_tae_mm_f16_weight_free(w);
    return rc;
}
