/* tests/test_tae_mm_threads.c -- per-thread scratch / concurrent mm calls.
 *
 * Four threads call the ordinary s600_tae_mm_f16_f32out() concurrently on
 * four core-bound contexts (sharing one read-only weight handle).  Checks
 * per-thread host/BPU scratch correctness and compares concurrent wall time
 * with the serialised 4-call baseline.
 *
 * Build: make bin/tests/test_tae_mm_threads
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
static float h2f(uint16_t h){ half_t v; memcpy(&v,&h,2); return (float)v; }
static uint16_t f2h(float f){ half_t v=(half_t)f; uint16_t h; memcpy(&h,&v,2); return h; }
static uint64_t g_seed=0x1234abcd5678ull;
static double urand(void){ g_seed^=g_seed<<13; g_seed^=g_seed>>7; g_seed^=g_seed<<17; return (double)(g_seed>>11)/(double)(1ull<<53); }

#define NTHREADS 4
struct targ {
    int id;
    s600_ctx *ctx;
    const s600_tae_mm_f16_weight_t *w;
    const uint16_t *a;
    float *c;
    double ms;
    int rc;
};
static void *worker(void *p)
{
    struct targ *t = (struct targ *)p;
    t->rc |= s600_tae_mm_f16_f32out(t->ctx, 1, 1024, 2048, t->a, t->w,
                                    t->c, NULL); /* warmup */
    double t0 = now_ms();
    for (int it = 0; it < 10; ++it)
        t->rc |= s600_tae_mm_f16_f32out(t->ctx, 1, 1024, 2048, t->a, t->w,
                                        t->c, NULL);
    t->ms = (now_ms() - t0) / 10.0;
    return NULL;
}
int main(void)
{
    const int K = 1024, N = 2048;
    s600_ctx *ctxs[S600_MAX_CORES];
    int nc = s600_open_multi(0, ctxs);
    if (nc < NTHREADS) {
        fprintf(stderr, "need at least %d cores, got %d\n", NTHREADS, nc);
        return 1;
    }
    uint16_t *b = (uint16_t *)malloc((size_t)N * K * 2);
    for (int n = 0; n < N; ++n) {
        float cs = (float)(0.3 + 0.7 * urand());
        for (int k = 0; k < K; ++k)
            b[(size_t)n * K + k] = f2h((float)((urand() * 2.0 - 1.0) * 0.08) * cs);
    }
    s600_tae_mm_f16_weight_t *w = NULL;
    if (s600_tae_mm_f16_weight_prepare(K, N, b, 1, &w) != 0)
        return 1;
    uint16_t *a[NTHREADS]; float *c[NTHREADS], *ref[NTHREADS];
    for (int t = 0; t < NTHREADS; ++t) {
        a[t] = (uint16_t *)malloc((size_t)K * 2);
        c[t] = (float *)malloc((size_t)N * 4);
        ref[t] = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; ++k)
            a[t][k] = f2h((float)((urand() * 2.0 - 1.0) * 0.9));
        if (s600_tae_mm_f16_f32out(ctxs[0], 1, K, N, a[t], w, ref[t], NULL) != 0)
            return 1;
    }
    double t0 = now_ms();
    for (int t = 0; t < NTHREADS; ++t)
        if (s600_tae_mm_f16_f32out(ctxs[0], 1, K, N, a[t], w, c[t], NULL) != 0)
            return 1;
    double serial_ms = (now_ms() - t0) / NTHREADS;
    pthread_t th[NTHREADS];
    struct targ ta[NTHREADS];
    for (int t = 0; t < NTHREADS; ++t) {
        ta[t] = (struct targ){ t, ctxs[t], w, a[t], c[t], 0.0, 0 };
        pthread_create(&th[t], NULL, worker, &ta[t]);
    }
    for (int t = 0; t < NTHREADS; ++t)
        pthread_join(th[t], NULL);
    double conc_max = 0.0;
    int rc = 0;
    for (int t = 0; t < NTHREADS; ++t) {
        double md = 0.0;
        for (int n = 0; n < N; ++n) {
            double d = (double)c[t][n] - (double)ref[t][n];
            if (d < 0) d = -d;
            if (d > md) md = d;
        }
        printf("  thread %d: maxdiff_vs_serial=%.3e wall=%.3f ms rc=%d\n",
               t, md, ta[t].ms, ta[t].rc);
        if (md > 1e-6 || ta[t].rc != 0)
            rc = 1;
        if (ta[t].ms > conc_max) conc_max = ta[t].ms;
    }
    printf("serial avg per call: %.3f ms; concurrent max thread avg: %.3f ms "
           "(per-thread scratch safe; use batch API for throughput)\n",
           serial_ms, conc_max);
    for (int t = 0; t < NTHREADS; ++t) {
        free(a[t]); free(c[t]); free(ref[t]);
    }
    s600_tae_mm_f16_weight_free(w);
    free(b);
    for (int cix = 0; cix < nc; ++cix)
        s600_close(ctxs[cix]);
    printf("%s\n", rc ? "FAIL" : "PASS");
    return rc;
}
