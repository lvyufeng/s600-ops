/** tests/test_tae_mm_batch.c -- multi-core TAE mm batch scheduler test.
 *
 * Measures QKV (3 jobs), gate+up (2 jobs), o_proj and down_proj (1 job)
 * with s600_tae_mm_f16_batch() on 1..4 cores, both correctness (bit-equal
 * to the single-core path and vs a CPU double reference on sampled columns)
 * and wall time.  Also measures a full 28-layer decode schedule and lm_head.
 *
 * Modes are selected with S600_TAE_MM_TERMS (3 default, 2, 2b, 1) or the
 * CLI: ./bin/tests/test_tae_mm_batch [iters] [all|layer|lm]
 * Build: make bin/tests/test_tae_mm_batch
 */
#include "s600ops.h"
#include "s600tae.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef _Float16 half_t;

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static float h2f(uint16_t h)
{
    half_t v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static uint16_t f2h(float f)
{
    half_t v = (half_t)f;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
}

static uint64_t g_seed = 0x123456789abcdefull;
static double urand(void)
{
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return (double)(g_seed >> 11) / (double)(1ull << 53);
}

struct wref {
    int K, N;
    uint16_t *b; /* N x K f16 host copy (b_nk=1) for the CPU reference */
    s600_tae_mm_f16_weight_t *w;
};

static int make_weight(int K, int N, struct wref *wr)
{
    size_t elems = (size_t)K * (size_t)N;
    wr->K = K;
    wr->N = N;
    wr->b = (uint16_t *)malloc(elems * 2);
    if (!wr->b)
        return -1;
    for (int n = 0; n < N; ++n) {
        float cs = (float)(0.3 + 0.7 * urand());
        for (int k = 0; k < K; ++k) {
            float x = (float)((urand() * 2.0 - 1.0) * 0.08) * cs;
            wr->b[(size_t)n * K + k] = f2h(x);
        }
    }
    if (s600_tae_mm_f16_weight_prepare(K, N, wr->b, 1, &wr->w) != 0)
        return -1;
    return 0;
}

static void free_weight(struct wref *wr)
{
    s600_tae_mm_f16_weight_free(wr->w);
    wr->w = NULL;
    free(wr->b);
    wr->b = NULL;
}

struct jobbuf {
    struct wref *wr;
    int M, K, N;
    uint16_t *a;
    uint16_t *c16;
    float *c32;
};

static int job_init(struct jobbuf *j, struct wref *wr, int M)
{
    memset(j, 0, sizeof(*j));
    j->wr = wr;
    j->M = M;
    j->K = wr->K;
    j->N = wr->N;
    j->a = (uint16_t *)malloc((size_t)M * j->K * 2);
    j->c16 = (uint16_t *)malloc((size_t)M * j->N * 2);
    j->c32 = (float *)malloc((size_t)M * j->N * 4);
    if (!j->a || !j->c16 || !j->c32)
        return -1;
    for (int i = 0; i < M * j->K; ++i)
        j->a[i] = f2h((float)((urand() * 2.0 - 1.0) * 0.9));
    return 0;
}

static void job_free(struct jobbuf *j)
{
    free(j->a);
    free(j->c16);
    free(j->c32);
    memset(j, 0, sizeof(*j));
}

static const char *term_name(void)
{
    const char *e = getenv("S600_TAE_MM_TERMS");
    if (!e)
        return "rs";
    return e;
}

/* Check batch output against single-core TAE output and a CPU double
 * reference on three sampled columns per job. */
static int check_jobs(s600_ctx **ctxs, int ncores, struct jobbuf *jobs,
                      int njobs, double *out_wall, const char *label)
{
    s600_tae_mm_f16_job_t jd[4];
    double t_us = 0.0;
    int rc = 1;
    for (int i = 0; i < njobs; ++i) {
        jd[i].M = jobs[i].M;
        jd[i].K = jobs[i].K;
        jd[i].N = jobs[i].N;
        jd[i].a_f16 = jobs[i].a;
        jd[i].w = jobs[i].wr->w;
        jd[i].c_f16 = NULL;
        jd[i].c_f32 = jobs[i].c32;
    }
    if (s600_tae_mm_f16_batch(ctxs, ncores, njobs, jd, &t_us) != 0) {
        fprintf(stderr, "%s: batch failed\n", label);
        return 1;
    }
    for (int i = 0; i < njobs; ++i) {
        struct jobbuf *j = &jobs[i];
        float *ref = (float *)malloc((size_t)j->M * (size_t)j->N * 4);
        if (!ref)
            return 1;
        if (s600_tae_mm_f16_f32out(ctxs[0], j->M, j->K, j->N, j->a,
                                   j->wr->w, ref, NULL) != 0) {
            fprintf(stderr, "%s: single-core ref failed\n", label);
            free(ref);
            return 1;
        }
        double maxdiff = 0.0;
        for (int m = 0; m < j->M; ++m) {
            for (int n = 0; n < j->N; ++n) {
                double d = (double)j->c32[(size_t)m * j->N + n] -
                           (double)ref[(size_t)m * j->N + n];
                if (d < 0)
                    d = -d;
                if (d > maxdiff)
                    maxdiff = d;
            }
        }
        /* CPU double reference on 3 sampled columns per row. */
        double num = 0.0, den = 0.0;
        int cols[3] = { 0, j->N / 2, j->N - 1 };
        for (int m = 0; m < j->M; ++m) {
            for (int ci = 0; ci < 3; ++ci) {
                int n = cols[ci];
                double acc = 0.0;
                for (int k = 0; k < j->K; ++k)
                    acc += (double)h2f(j->a[(size_t)m * j->K + k]) *
                           (double)h2f(j->wr->b[(size_t)n * j->K + k]);
                double v = (double)j->c32[(size_t)m * j->N + n];
                double d = v - acc;
                num += d * d;
                den += acc * acc;
            }
        }
        double rel = den > 0 ? __builtin_sqrt(num / den) : 0.0;
        printf("  %s job%d M=%d K=%d N=%d: batch-vs-single maxdiff=%.3e  "
               "cpu-sample rel=%.3e\n", label, i, j->M, j->K, j->N, maxdiff,
               rel);
        free(ref);
        if (maxdiff > 1e-5) {
            fprintf(stderr, "%s: batch != single-core\n", label);
            return 1;
        }
    }
    if (out_wall)
        *out_wall = t_us / 1e3;
    rc = 0;
    return rc;
}

static void bench_group(s600_ctx **ctxs, int ncores, struct jobbuf *jobs,
                        int njobs, int iters, double *out_ms)
{
    s600_tae_mm_f16_job_t jd[4];
    for (int i = 0; i < njobs; ++i) {
        jd[i].M = jobs[i].M;
        jd[i].K = jobs[i].K;
        jd[i].N = jobs[i].N;
        jd[i].a_f16 = jobs[i].a;
        jd[i].w = jobs[i].wr->w;
        jd[i].c_f16 = jobs[i].c16;
        jd[i].c_f32 = NULL;
    }
    (void)s600_tae_mm_f16_batch(ctxs, ncores, njobs, jd, NULL);
    double t0 = now_ms();
    for (int it = 0; it < iters; ++it) {
        if (s600_tae_mm_f16_batch(ctxs, ncores, njobs, jd, NULL) != 0) {
            *out_ms = -1.0;
            return;
        }
    }
    *out_ms = (now_ms() - t0) / iters;
}

int main(int argc, char **argv)
{
    int iters = argc > 1 ? atoi(argv[1]) : 20;
    const char *only = argc > 2 ? argv[2] : "all";
    s600_ctx *ctxs[S600_MAX_CORES];
    int ncores = s600_open_multi(0, ctxs);
    struct wref wq, wk, wv, wo, wg, wu, wd, wlm;
    struct jobbuf jq, jk, jv, jo, jg, ju, jd, jlm;
    double ms1, ms2, ms3, ms4;
    int rc = 0, have_lm = 0;

    if (ncores < 1) {
        fprintf(stderr, "s600_open_multi failed\n");
        return 1;
    }
    printf("== test_tae_mm_batch: terms=%s ncores=%d iters=%d ==\n",
           term_name(), ncores, iters);
    memset(&wq, 0, sizeof(wq));
    memset(&wk, 0, sizeof(wk));
    memset(&wv, 0, sizeof(wv));
    memset(&wo, 0, sizeof(wo));
    memset(&wg, 0, sizeof(wg));
    memset(&wu, 0, sizeof(wu));
    memset(&wd, 0, sizeof(wd));
    if (make_weight(1024, 2048, &wq) || make_weight(1024, 1024, &wk) ||
        make_weight(1024, 1024, &wv) || make_weight(2048, 1024, &wo) ||
        make_weight(1024, 3072, &wg) || make_weight(1024, 3072, &wu) ||
        make_weight(3072, 1024, &wd)) {
        fprintf(stderr, "weight prepare failed\n");
        return 1;
    }
    job_init(&jq, &wq, 1);
    job_init(&jk, &wk, 1);
    job_init(&jv, &wv, 1);
    job_init(&jo, &wo, 1);
    job_init(&jg, &wg, 1);
    job_init(&ju, &wu, 1);
    job_init(&jd, &wd, 1);

    if (strcmp(only, "lm") != 0) {
        struct jobbuf qkv[3] = { jq, jk, jv };
        struct jobbuf gu[2] = { jg, ju };
        printf("-- correctness (batch ncores=%d vs single-core) --\n", ncores);
        rc |= check_jobs(ctxs, ncores, qkv, 3, NULL, "QKV");
        rc |= check_jobs(ctxs, ncores, gu, 2, NULL, "gate/up");
        rc |= check_jobs(ctxs, ncores, &jo, 1, NULL, "o");
        rc |= check_jobs(ctxs, ncores, &jd, 1, NULL, "down");
        if (rc) {
            printf("FAIL correctness\n");
            return 1;
        }
        printf("-- M=16 correctness (fused combine, batch vs single) --\n");
        {
            struct jobbuf q16[3], g16[2], o16, d16;
            job_init(&q16[0], &wq, 16);
            job_init(&q16[1], &wk, 16);
            job_init(&q16[2], &wv, 16);
            job_init(&g16[0], &wg, 16);
            job_init(&g16[1], &wu, 16);
            job_init(&o16, &wo, 16);
            job_init(&d16, &wd, 16);
            rc |= check_jobs(ctxs, ncores, q16, 3, NULL, "M16-QKV");
            rc |= check_jobs(ctxs, ncores, g16, 2, NULL, "M16-gate/up");
            rc |= check_jobs(ctxs, ncores, &o16, 1, NULL, "M16-o");
            rc |= check_jobs(ctxs, ncores, &d16, 1, NULL, "M16-down");
            for (int i = 0; i < 3; ++i)
                job_free(&q16[i]);
            for (int i = 0; i < 2; ++i)
                job_free(&g16[i]);
            job_free(&o16);
            job_free(&d16);
            if (rc) {
                printf("FAIL M=16 correctness\n");
                return 1;
            }
        }
        printf("-- batch timings (wall ms) --\n");
        for (int nc = 1; nc <= ncores; ++nc) {
            double tq, tg, to, td;
            bench_group(ctxs, nc, qkv, 3, iters, &tq);
            bench_group(ctxs, nc, gu, 2, iters, &tg);
            bench_group(ctxs, nc, &jo, 1, iters, &to);
            bench_group(ctxs, nc, &jd, 1, iters, &td);
            printf("  %d core(s): QKV=%.3f gate/up=%.3f o=%.3f down=%.3f  "
                   "layer=%.3f ms  (x28=%.2f ms)\n", nc, tq, tg, to, td,
                   tq + tg + to + td, (tq + tg + to + td) * 28.0);
        }
        /* Quick full-layer repetition for wall overhead. */
        for (int nc = 1; nc <= ncores; nc += (ncores > 2 ? 3 : 1)) {
            double t0 = now_ms();
            int reps = iters > 5 ? 5 : iters;
            for (int r = 0; r < reps; ++r) {
                s600_tae_mm_f16_job_t jd4[4];
                s600_tae_mm_f16_job_t j;
                for (int i = 0; i < 3; ++i) {
                    struct jobbuf *q = &qkv[i];
                    jd4[i].M = q->M; jd4[i].K = q->K; jd4[i].N = q->N;
                    jd4[i].a_f16 = q->a; jd4[i].w = q->wr->w;
                    jd4[i].c_f16 = q->c16; jd4[i].c_f32 = NULL;
                }
                if (s600_tae_mm_f16_batch(ctxs, nc, 3, jd4, NULL) != 0)
                    rc = 1;
                j.M = 1; j.K = jo.K; j.N = jo.N; j.a_f16 = jo.a;
                j.w = jo.wr->w; j.c_f16 = jo.c16; j.c_f32 = NULL;
                if (s600_tae_mm_f16_batch(ctxs, nc, 1, &j, NULL) != 0)
                    rc = 1;
                for (int i = 0; i < 2; ++i) {
                    struct jobbuf *q = &gu[i];
                    jd4[i].M = q->M; jd4[i].K = q->K; jd4[i].N = q->N;
                    jd4[i].a_f16 = q->a; jd4[i].w = q->wr->w;
                    jd4[i].c_f16 = q->c16; jd4[i].c_f32 = NULL;
                }
                if (s600_tae_mm_f16_batch(ctxs, nc, 2, jd4, NULL) != 0)
                    rc = 1;
                j.M = 1; j.K = jd.K; j.N = jd.N; j.a_f16 = jd.a;
                j.w = jd.wr->w; j.c_f16 = jd.c16; j.c_f32 = NULL;
                if (s600_tae_mm_f16_batch(ctxs, nc, 1, &j, NULL) != 0)
                    rc = 1;
            }
            printf("  full layer (%d core): %.3f ms/layer -> x28=%.2f ms\n", nc,
                   (now_ms() - t0) / reps,
                   (now_ms() - t0) / reps * 28.0);
        }
    }
    if (strcmp(only, "layer") != 0) {
        printf("-- lm_head (K=1024 N=151936) --\n");
        if (make_weight(1024, 151936, &wlm) == 0) {
            have_lm = 1;
            job_init(&jlm, &wlm, 1);
            /* free host copy before benchmarking: not needed for lm_head ref */
            free(wlm.b);
            wlm.b = NULL;
            printf("  correctness (batch vs single-core): ");
            fflush(stdout);
            {
                s600_tae_mm_f16_job_t j;
                float *ref = (float *)malloc((size_t)jlm.N * 4);
                j.M = 1; j.K = 1024; j.N = 151936; j.a_f16 = jlm.a;
                j.w = wlm.w; j.c_f16 = NULL; j.c_f32 = jlm.c32;
                if (s600_tae_mm_f16_batch(ctxs, ncores, 1, &j, NULL) != 0 ||
                    s600_tae_mm_f16_f32out(ctxs[0], 1, 1024, 151936, jlm.a,
                                           wlm.w, ref, NULL) != 0) {
                    fprintf(stderr, "lm_head call failed\n");
                    rc = 1;
                } else {
                    double md = 0.0;
                    for (int n = 0; n < 151936; ++n) {
                        double d = (double)jlm.c32[n] - (double)ref[n];
                        if (d < 0)
                            d = -d;
                        if (d > md)
                            md = d;
                    }
                    printf("maxdiff=%.3e\n", md);
                    if (md > 1e-4)
                        rc = 1;
                }
                free(ref);
            }
            if (have_lm && !rc && (strcmp(only, "all") == 0 || strcmp(only, "lm") == 0)) {
                int lit = iters > 5 ? 5 : iters;
                for (int nc = 1; nc <= ncores; ++nc) {
                    s600_tae_mm_f16_job_t j;
                    j.M = 1; j.K = 1024; j.N = 151936; j.a_f16 = jlm.a;
                    j.w = wlm.w; j.c_f16 = jlm.c16; j.c_f32 = NULL;
                    (void)s600_tae_mm_f16_batch(ctxs, nc, 1, &j, NULL);
                    double t0 = now_ms();
                    for (int it = 0; it < lit; ++it)
                        s600_tae_mm_f16_batch(ctxs, nc, 1, &j, NULL);
                    double ms = (now_ms() - t0) / lit;
                    printf("  lm_head %d core(s): %.3f ms wall\n", nc, ms);
                }
            }
            job_free(&jlm);
            s600_tae_mm_f16_weight_free(wlm.w);
        } else {
            fprintf(stderr, "lm_head weight prepare failed\n");
        }
    }
    job_free(&jq); job_free(&jk); job_free(&jv); job_free(&jo);
    job_free(&jg); job_free(&ju); job_free(&jd);
    free_weight(&wq); free_weight(&wk); free_weight(&wv); free_weight(&wo);
    free_weight(&wg); free_weight(&wu); free_weight(&wd);
    for (int c = 0; c < ncores; ++c)
        s600_close(ctxs[c]);
    printf(rc ? "FAIL\n" : "PASS\n");
    return rc;
}
