/* tests/test_tae_mm_f16.c -- board-side test/bench for Qwen3 fp16 matmul.
 *
 * Uses the ACU-only int8 hi/lo 3-term kernels in kernels/tae/ir_qwen/.
 * For every supported shape it
 *   - generates fp16 A (M x K) and B (N x K, PyTorch Linear layout),
 *   - computes a float reference on the host from the same half inputs,
 *   - calls the library (f32 output for accuracy, fp16 output for timing),
 *   - prints relL2/maxabs and averaged wall/device time.
 *
 * Build:  make bin/tests/test_tae_mm_f16
 * Run:    ./bin/tests/test_tae_mm_f16 [M K N [iters]]
 */
#include "s600ops.h"
#include "s600tae.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef _Float16 half_t;

static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static int g_verbose;

#define VLOG(...)                                    \
    do {                                             \
        if (g_verbose) {                             \
            fprintf(stderr, __VA_ARGS__);            \
            fflush(stderr);                          \
        }                                            \
    } while (0)

static double urand(void)
{
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return (double)(g_state >> 11) / (double)(1ull << 53);
}

static float h2f(uint16_t h)
{
    half_t v;
    memcpy(&v, &h, sizeof(h));
    return (float)v;
}

static uint16_t f2h(float f)
{
    half_t v = (half_t)f;
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double my_sqrt(double x)
{
    double r;
    int i;
    if (x <= 0.0)
        return 0.0;
    r = x > 1.0 ? x : 1.0;
    for (i = 0; i < 80; ++i)
        r = 0.5 * (r + x / r);
    return r;
}

static const struct {
    int K, N;
    int mult;              /* projections with this (K,N) per layer */
} pairs[] = {
    { 1024, 1024, 2 },     /* k_proj, v_proj */
    { 1024, 2048, 1 },     /* q_proj */
    { 1024, 3072, 2 },     /* gate_proj, up_proj */
    { 2048, 1024, 1 },     /* o_proj */
    { 3072, 1024, 1 },     /* down_proj */
    { 1024, 151936, 1 },   /* lm_head */
};

#define NPAIRS ((int)(sizeof(pairs) / sizeof(pairs[0])))

static int pair_index(int K, int N)
{
    int i;
    for (i = 0; i < NPAIRS; ++i) {
        if (pairs[i].K == K && pairs[i].N == N)
            return i;
    }
    return -1;
}

static double wall_us[2][NPAIRS];
static double dev_us[2][NPAIRS];
static int got[2][NPAIRS];

static int run_shape(s600_ctx *ctx, int M, int K, int N, int iters)
{
    uint16_t *a_f16 = NULL, *b_nk_f16 = NULL, *c_f16 = NULL;
    float *a_f32 = NULL, *b_nk_f32 = NULL, *ref = NULL, *c_f32 = NULL;
    s600_tae_mm_f16_weight_t *w = NULL;
    size_t elems_b = (size_t)K * N;
    double t_us = 0.0;
    int m, k, n, i, rc;
    double total_wall = 0.0, total_dev = 0.0;
    double num = 0.0, den = 0.0, maxabs = 0.0;
    double num16 = 0.0, den16 = 0.0, maxabs16 = 0.0;
    double rel, rel16;

    g_state ^= 0x123456789abcdef0ull
               ^ ((uint64_t)M << 48) ^ ((uint64_t)K << 24) ^ (uint64_t)N;
    a_f16 = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
    b_nk_f16 = (uint16_t *)malloc(elems_b * sizeof(uint16_t));
    b_nk_f32 = (float *)malloc(elems_b * sizeof(float));
    a_f32 = (float *)malloc((size_t)M * K * sizeof(float));
    c_f16 = (uint16_t *)malloc((size_t)M * N * sizeof(uint16_t));
    c_f32 = (float *)malloc((size_t)M * N * sizeof(float));
    ref = (float *)malloc((size_t)M * N * sizeof(float));
    if (!a_f16 || !b_nk_f16 || !b_nk_f32 || !a_f32 || !c_f16 || !c_f32 ||
        !ref) {
        fprintf(stderr, "M=%d K=%d N=%d: out of memory\n", M, K, N);
        rc = -1;
        goto done;
    }
    VLOG("shape M=%d K=%d N=%d: generating inputs\n", M, K, N);

    /* B: N x K fp16 (PyTorch Linear layout), per-column scale 0.25..1.0. */
    for (n = 0; n < N; ++n) {
        float cscale = (float)(0.25 + 0.75 * urand());
        uint16_t *row_h = b_nk_f16 + (size_t)n * K;
        float *row_f = b_nk_f32 + (size_t)n * K;
        for (k = 0; k < K; ++k) {
            float x = (float)((urand() * 2.0 - 1.0) * 0.08) * cscale;
            uint16_t h = f2h(x);
            row_h[k] = h;
            row_f[k] = h2f(h);
        }
    }
    /* A: M x K fp16 with per-row scale 0.25..1.0. */
    for (m = 0; m < M; ++m) {
        float rscale = (float)(0.25 + 0.75 * urand());
        for (k = 0; k < K; ++k) {
            float x = (float)((urand() * 2.0 - 1.0) * rscale);
            uint16_t h = f2h(x);
            a_f16[(size_t)m * K + k] = h;
            a_f32[(size_t)m * K + k] = h2f(h);
        }
    }

    if (s600_tae_mm_f16_weight_prepare(K, N, b_nk_f16, 1, &w) != 0) {
        fprintf(stderr, "M=%d K=%d N=%d: weight_prepare failed\n", M, K, N);
        rc = -1;
        goto done;
    }
    VLOG("  weight_prepare done\n");

    /* Reference: dot product along K, using contiguous B rows. */
    for (m = 0; m < M; ++m) {
        const float *arow = a_f32 + (size_t)m * K;
        for (n = 0; n < N; ++n) {
            const float *brow = b_nk_f32 + (size_t)n * K;
            float acc = 0.0f;
            for (k = 0; k < K; ++k)
                acc += arow[k] * brow[k];
            ref[(size_t)m * N + n] = acc;
        }
    }
    VLOG("  reference done\n");

    rc = s600_tae_mm_f16_f32out(ctx, M, K, N, a_f16, w, c_f32, &t_us);
    if (rc != 0) {
        fprintf(stderr, "M=%d K=%d N=%d: mm f32out failed\n", M, K, N);
        goto done;
    }
    VLOG("  f32out done (device %.1f us)\n", t_us);
    for (i = 0; i < M * N; ++i) {
        double d = (double)c_f32[i] - (double)ref[i];
        double ad = d < 0 ? -d : d;
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        if (ad > maxabs)
            maxabs = ad;
    }
    rel = my_sqrt(num / (den + 1e-300));

    /* fp16 output path: check accuracy and measure. */
    rc = s600_tae_mm_f16(ctx, M, K, N, a_f16, w, c_f16, &t_us);
    if (rc != 0) {
        fprintf(stderr, "M=%d K=%d N=%d: mm f16 failed\n", M, K, N);
        goto done;
    }
    VLOG("  f16 done (device %.1f us)\n", t_us);
    for (i = 0; i < M * N; ++i) {
        double v = (double)h2f(c_f16[i]);
        double d = v - (double)ref[i];
        double ad = d < 0 ? -d : d;
        num16 += d * d;
        den16 += (double)ref[i] * (double)ref[i];
        if (ad > maxabs16)
            maxabs16 = ad;
    }
    rel16 = my_sqrt(num16 / (den16 + 1e-300));

    /* Warm up (session build is not part of the averaged time), then bench. */
    (void)s600_tae_mm_f16(ctx, M, K, N, a_f16, w, c_f16, &t_us);
    VLOG("  warmup done\n");
    for (i = 0; i < iters; ++i) {
        double t0 = now_s();
        rc = s600_tae_mm_f16(ctx, M, K, N, a_f16, w, c_f16, &t_us);
        double t1 = now_s();
        if (rc != 0) {
            fprintf(stderr, "M=%d K=%d N=%d: bench failed\n", M, K, N);
            goto done;
        }
        total_wall += (t1 - t0) * 1e6;
        total_dev += t_us;
    }

    {
        int pi = pair_index(K, N);
        double avg_wall = total_wall / iters;
        double avg_dev = total_dev / iters;
        printf("M=%2d K=%4d N=%6d  f32 relL2=%.3e maxabs=%.3e  "
               "fp16 relL2=%.3e maxabs=%.3e  wall=%.3f ms dev=%.3f ms "
               "(iters=%d)\n",
               M, K, N, rel, maxabs, rel16, maxabs16, avg_wall / 1e3,
               avg_dev / 1e3, iters);
        fflush(stdout);
        if (pi >= 0) {
            int mi = (M == 1) ? 0 : 1;
            wall_us[mi][pi] = avg_wall;
            dev_us[mi][pi] = avg_dev;
            got[mi][pi] = 1;
        }
        if (!(rel < 1e-3)) {
            fprintf(stderr, "FAIL: relL2 %.3e >= 1e-3\n", rel);
            rc = -1;
            goto done;
        }
    }

    /* Also exercise the K x N weight layout on the first shape only. */
    if (M == 1 && K == 1024 && N == 1024) {
        uint16_t *b_kn_16 = (uint16_t *)malloc(elems_b * sizeof(uint16_t));
        s600_tae_mm_f16_weight_t *w2 = NULL;
        float *c2 = (float *)malloc((size_t)M * N * sizeof(float));
        if (b_kn_16 && c2) {
            for (n = 0; n < N; ++n)
                for (k = 0; k < K; ++k)
                    b_kn_16[(size_t)k * N + n] = b_nk_f16[(size_t)n * K + k];
            if (s600_tae_mm_f16_weight_prepare(K, N, b_kn_16, 0, &w2) == 0 &&
                s600_tae_mm_f16_f32out(ctx, M, K, N, a_f16, w2, c2, NULL) == 0) {
                int same = 1;
                for (i = 0; i < M * N; ++i) {
                    if (memcmp(&c2[i], &c_f32[i], sizeof(float)) != 0) {
                        same = 0;
                        break;
                    }
                }
                printf("  weight layout b_nk=0 vs b_nk=1: %s\n",
                       same ? "identical" : "DIFFER");
                if (!same)
                    rc = -1;
            } else {
                fprintf(stderr, "b_nk=0 path failed\n");
                rc = -1;
            }
        }
        s600_tae_mm_f16_weight_free(w2);
        free(c2);
        free(b_kn_16);
        if (rc != 0)
            goto done;
    }

done:
    s600_tae_mm_f16_weight_free(w);
    free(a_f16);
    free(b_nk_f16);
    free(b_nk_f32);
    free(a_f32);
    free(c_f16);
    free(c_f32);
    free(ref);
    return rc;
}

int main(int argc, char **argv)
{
    s600_ctx *ctx;
    int filter = 0, fm = 0, fk = 0, fn = 0, fiters = 0;
    int mi, pi, rc = 0;

    if (argc != 1 && argc != 4 && argc != 5) {
        fprintf(stderr, "usage: %s [M K N [iters]]\n", argv[0]);
        return 2;
    }
    if (argc >= 4) {
        filter = 1;
        fm = atoi(argv[1]);
        fk = atoi(argv[2]);
        fn = atoi(argv[3]);
        if (argc == 5)
            fiters = atoi(argv[4]);
    }
    g_verbose = getenv("TAE_MM_VERBOSE") != NULL;
    ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    for (mi = 0; mi < 2; ++mi) {
        int M = mi ? 16 : 1;
        for (pi = 0; pi < NPAIRS; ++pi) {
            int K = pairs[pi].K, N = pairs[pi].N;
            int iters = fiters;
            if (filter && !(M == fm && K == fk && N == fn))
                continue;
            if (iters <= 0) {
                double ops = (double)M * K * N;
                iters = ops > 1e9 ? 3 : (ops > 1e8 ? 5 : 20);
            }
            if (run_shape(ctx, M, K, N, iters) != 0)
                rc = 1;
        }
    }
    s600_close(ctx);

    if (!filter) {
        double dec_proj_wall = 0, dec_proj_dev = 0, dec_lm_wall = 0, dec_lm_dev = 0;
        double pre_proj_wall = 0, pre_proj_dev = 0, pre_lm_wall = 0, pre_lm_dev = 0;
        for (pi = 0; pi < NPAIRS; ++pi) {
            if (pairs[pi].K == 1024 && pairs[pi].N == 151936) {
                if (got[0][pi]) {
                    dec_lm_wall = wall_us[0][pi];
                    dec_lm_dev = dev_us[0][pi];
                }
                if (got[1][pi]) {
                    pre_lm_wall = wall_us[1][pi];
                    pre_lm_dev = dev_us[1][pi];
                }
            } else {
                if (got[0][pi]) {
                    dec_proj_wall += pairs[pi].mult * wall_us[0][pi];
                    dec_proj_dev += pairs[pi].mult * dev_us[0][pi];
                }
                if (got[1][pi]) {
                    pre_proj_wall += pairs[pi].mult * wall_us[1][pi];
                    pre_proj_dev += pairs[pi].mult * dev_us[1][pi];
                }
            }
        }
        {
            const int layers = 28;
            printf("\nQwen3-0.6B estimate (7 projections per layer, "
                   "%d layers + lm_head once):\n", layers);
            printf("  M=1  per-layer 7 projections: wall %.3f ms, device "
                   "%.3f ms\n", dec_proj_wall / 1e3, dec_proj_dev / 1e3);
            printf("       x28 layers:               wall %.3f ms, device "
                   "%.3f ms\n", dec_proj_wall * layers / 1e3,
                   dec_proj_dev * layers / 1e3);
            printf("       lm_head once:             wall %.3f ms, device "
                   "%.3f ms\n", dec_lm_wall / 1e3, dec_lm_dev / 1e3);
            printf("       per-token total:          wall %.3f ms, device "
                   "%.3f ms\n",
                   (dec_proj_wall * layers + dec_lm_wall) / 1e3,
                   (dec_proj_dev * layers + dec_lm_dev) / 1e3);
            printf("  M=16 per-layer 7 projections: wall %.3f ms, device "
                   "%.3f ms\n", pre_proj_wall / 1e3, pre_proj_dev / 1e3);
            printf("       x28 layers:               wall %.3f ms, device "
                   "%.3f ms\n", pre_proj_wall * layers / 1e3,
                   pre_proj_dev * layers / 1e3);
            printf("       lm_head once:             wall %.3f ms, device "
                   "%.3f ms\n", pre_lm_wall / 1e3, pre_lm_dev / 1e3);
            printf("       per-token total:          wall %.3f ms, device "
                   "%.3f ms\n",
                   (pre_proj_wall * layers + pre_lm_wall) / 1e3,
                   (pre_proj_dev * layers + pre_lm_dev) / 1e3);
            printf("  (CPU fallback reference decode: 0.84 s/token)\n");
        }
    }
    return rc ? 1 : 0;
}
