/* tests/test_tae_mm_f16_seq.c -- mixed-shape Qwen3 decode-sequence bench.
 *
 * The per-shape test hides runtime session rebuilds caused by changing
 * kernels between calls.  This benchmark prepares the five projection weight
 * shapes once, then runs the real layer order (q,k,v,o,gate,up,down) for
 * `layers` iterations (and optionally lm_head once) on a single s600_ctx,
 * measuring end-to-end wall time and the sum of device times.
 *
 * Build:  make bin/tests/test_tae_mm_f16_seq
 * Run:    ./bin/tests/test_tae_mm_f16_seq [M] [layers] [include_lm]
 *         S600_TAE_MM_MODE=auto|copy|ext (read by s600_tae_mm_f16)
 */
#include "s600ops.h"
#include "s600tae.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct uniq_shape {
    int K, N;
    const char *name;
};

/* order: 0=kv, 1=q, 2=gate/up, 3=o, 4=down */
static const struct uniq_shape uniq[5] = {
    { 1024, 1024, "kv" },
    { 1024, 2048, "q" },
    { 1024, 3072, "gate/up" },
    { 2048, 1024, "o" },
    { 3072, 1024, "down" },
};

struct proj {
    int ui;
    const char *name;
};

static const struct proj layer_projs[7] = {
    { 1, "q" }, { 0, "k" }, { 0, "v" }, { 3, "o" },
    { 2, "gate" }, { 2, "up" }, { 4, "down" },
};

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv)
{
    int M = 1, layers = 28, include_lm = 1;
    s600_ctx *ctx;
    s600_tae_mm_f16_weight_t *w[5] = {0};
    s600_tae_mm_f16_weight_t *w_lm = NULL;
    uint16_t *a[5] = {0};
    uint16_t *c = NULL;
    int i, l, rc = 0;
    double t0, t1, wall, dev_total, t;
    double lm_wall = 0.0, lm_dev = 0.0, lm_wall_first = 0.0;
    const char *mode = getenv("S600_TAE_MM_MODE");

    if (argc >= 2)
        M = atoi(argv[1]);
    if (argc >= 3)
        layers = atoi(argv[2]);
    if (argc >= 4)
        include_lm = atoi(argv[3]) != 0;
    if (M != 1 && M != 16) {
        fprintf(stderr, "M must be 1 or 16\n");
        return 2;
    }
    ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    printf("seq bench: M=%d layers=%d lm_head=%d mode=%s\n", M, layers,
           include_lm, mode ? mode : "auto(default)");

    /* Zero weights are enough for timing; the TAE does not skip zeros. */
    t0 = now_s();
    for (i = 0; i < 5; ++i) {
        size_t elems = (size_t)uniq[i].K * uniq[i].N;
        uint16_t *b = (uint16_t *)calloc(elems, sizeof(uint16_t));
        a[i] = (uint16_t *)malloc((size_t)M * uniq[i].K *
                                  sizeof(uint16_t));
        if (!b || !a[i]) {
            fprintf(stderr, "oom\n");
            return 2;
        }
        /* fill A with half 1.0 (0x3c00) */
        for (l = 0; l < M * uniq[i].K; ++l)
            a[i][l] = 0x3c00u;
        rc = s600_tae_mm_f16_weight_prepare(uniq[i].K, uniq[i].N, b, 1, &w[i]);
        free(b);
        if (rc != 0) {
            fprintf(stderr, "prepare %s failed rc=%d\n", uniq[i].name, rc);
            return 1;
        }
    }
    c = (uint16_t *)malloc((size_t)M * 151936 * sizeof(uint16_t));
    if (!c) {
        fprintf(stderr, "oom\n");
        return 2;
    }
    if (include_lm) {
        size_t elems = (size_t)1024 * 151936;
        uint16_t *b = (uint16_t *)calloc(elems, sizeof(uint16_t));
        if (!b)
            return 2;
        rc = s600_tae_mm_f16_weight_prepare(1024, 151936, b, 1, &w_lm);
        free(b);
        if (rc != 0) {
            fprintf(stderr, "prepare lm_head failed rc=%d\n", rc);
            return 1;
        }
    }
    t1 = now_s();
    printf("prepared 5 projection weights%s in %.1f ms\n",
           include_lm ? " + lm_head" : "", (t1 - t0) * 1e3);

    /* Warm up every shape once (core open / first session build). */
    for (i = 0; i < 5; ++i)
        (void)s600_tae_mm_f16(ctx, M, uniq[i].K, uniq[i].N, a[i], w[i], c,
                              &t);
    if (include_lm)
        (void)s600_tae_mm_f16(ctx, M, 1024, 151936, a[0], w_lm, c, &t);

    /* Mixed projection sequence. */
    dev_total = 0.0;
    t0 = now_s();
    for (l = 0; l < layers; ++l) {
        for (i = 0; i < 7; ++i) {
            int u = layer_projs[i].ui;
            rc = s600_tae_mm_f16(ctx, M, uniq[u].K, uniq[u].N, a[u], w[u],
                                 c, &t);
            if (rc != 0) {
                fprintf(stderr, "mm %s failed rc=%d\n",
                        layer_projs[i].name, rc);
                return 1;
            }
            dev_total += t;
        }
    }
    t1 = now_s();
    wall = (t1 - t0) * 1e3;
    printf("projections: %d layers x 7 = %d calls: wall %.3f ms "
           "(%.3f ms/layer, %.3f ms/call), device %.3f ms (%.3f ms/layer)\n",
           layers, layers * 7, wall, wall / layers, wall / (layers * 7),
           dev_total / 1e3, dev_total / layers / 1e3);

    if (include_lm) {
        /* One lm_head per token; first call follows a down_proj shape switch
         * and is the realistic one.  Also report the warm average of 3. */
        double sum_w = 0.0, sum_d = 0.0;
        for (i = 0; i < 3; ++i) {
            t0 = now_s();
            rc = s600_tae_mm_f16(ctx, M, 1024, 151936, a[0], w_lm, c, &t);
            t1 = now_s();
            if (rc != 0) {
                fprintf(stderr, "mm lm_head failed rc=%d\n", rc);
                return 1;
            }
            if (i == 0) {
                lm_wall_first = (t1 - t0) * 1e3;
                lm_wall = lm_wall_first;
                lm_dev = t;
            }
            sum_w += (t1 - t0) * 1e3;
            sum_d += t;
        }
        printf("lm_head: first(after down) wall %.3f ms dev %.3f ms; "
               "avg3 wall %.3f ms dev %.3f ms\n",
               lm_wall_first, lm_dev / 1e3, sum_w / 3.0, sum_d / 3.0 / 1e3);
    }

    {
        double proj28_wall = wall / layers * 28.0;
        double proj28_dev = dev_total / layers * 28.0 / 1e3;
        double lm_dev_ms = lm_dev / 1e3;
        printf("per-token (28 layers): projections wall %.3f ms dev %.3f ms",
               proj28_wall, proj28_dev);
        if (include_lm)
            printf("; + lm_head(first) wall %.3f ms dev %.3f ms; "
                   "total wall %.3f ms dev %.3f ms",
                   lm_wall, lm_dev_ms, proj28_wall + lm_wall,
                   proj28_dev + lm_dev_ms);
        printf("\n");
    }

    s600_close(ctx);
    for (i = 0; i < 5; ++i) {
        s600_tae_mm_f16_weight_free(w[i]);
        free(a[i]);
    }
    if (w_lm)
        s600_tae_mm_f16_free(w_lm); /* alias check */
    free(c);
    return 0;
}
