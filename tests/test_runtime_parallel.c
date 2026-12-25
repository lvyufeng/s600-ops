/* tests/test_runtime_parallel.c
 *
 * Multi-core graph/event helpers: per-core independent request chains
 * (multi-request), prefill token-parallel chains, and 4-core partial-sum
 * fan-in (lm_head-like split).  Requires 4 cores; uses s600_open_multi(4).
 *
 * Build: make bin/tests/test_runtime_parallel
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int g_fails;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                    \
            fprintf(stderr, "\n");                                           \
            g_fails++;                                                       \
        }                                                                    \
    } while (0)

static void fill(float *p, float v)
{
    for (int i = 0; i < 1024; ++i)
        p[i] = v;
}

int main(void)
{
    enum { NC = 4 };
    s600_ctx *ctx[NC];
    s600_stream *st[NC];
    memset(ctx, 0, sizeof(ctx));
    memset(st, 0, sizeof(st));
    int n = s600_open_multi(NC, ctx);
    CHECK(n == NC, "open_multi expected %d, got %d", NC, n);
    if (n != NC) {
        for (int i = 0; i < n; ++i)
            s600_close(ctx[i]);
        return 1;
    }
    int rc = 0;
    for (int i = 0; i < NC; ++i) {
        st[i] = s600_stream_create(ctx[i]);
        if (!st[i]) rc = -1;
    }
    CHECK(rc == 0, "stream create");

    void *B = s600_mem_alloc(4096, 0, S600_MEM_CAT_WEIGHT);
    void *A[NC], *X[NC], *O[NC], *P[NC], *T = NULL, *U = NULL;
    memset(A, 0, sizeof(A));
    memset(X, 0, sizeof(X));
    memset(O, 0, sizeof(O));
    memset(P, 0, sizeof(P));
    int alloc_ok = B != NULL;
    for (int i = 0; i < NC && alloc_ok; ++i) {
        A[i] = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        X[i] = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        O[i] = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        P[i] = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
        if (!A[i] || !X[i] || !O[i] || !P[i]) alloc_ok = 0;
    }
    T = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
    U = s600_mem_alloc(4096, 0, S600_MEM_CAT_ACTIVATION);
    if (!T || !U) alloc_ok = 0;
    CHECK(alloc_ok, "parallel buffers alloc");
    if (!alloc_ok)
        goto cleanup;

    fill((float *)B, 2.0f);
    for (int i = 0; i < NC; ++i) {
        fill((float *)A[i], 1.0f + (float)i);
        fill((float *)X[i], 0.0f);
        fill((float *)O[i], 0.0f);
        fill((float *)P[i], 0.0f);
    }
    for (int i = 0; i < NC; ++i) {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)A[i], 4096, BPU_MEM_CLEAN);
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)B, 4096, BPU_MEM_CLEAN);

    /* ---- 1) per-core chains: 4 requests or 4 token-parallel prefill rows */
    s600_graph *g[NC];
    memset(g, 0, sizeof(g));
    for (int i = 0; i < NC; ++i) {
        g[i] = s600_graph_create(ctx[i]);
        CHECK(g[i] != NULL, "chain graph create %d", i);
        if (!g[i]) continue;
        void *b0[3] = { A[i], B, X[i] };
        void *b1[3] = { X[i], B, O[i] };
        CHECK(s600_graph_add_node(g[i], &s600_kernel_vpu_mul, b0, 3,
                                  0x3, 0x4) == 0, "chain mul %d", i);
        CHECK(s600_graph_add_node(g[i], &s600_kernel_vpu_add, b1, 3,
                                  0x0, 0x4) == 0, "chain add %d", i);
        CHECK(s600_graph_finalize(g[i]) == 0, "chain finalize %d", i);
    }
    CHECK(s600_graph_launch_multi(g, st, NC, 0) == 0,
          "launch_multi chains");
    CHECK(s600_graph_sync_multi(g, NC) == 0, "sync_multi chains");
    for (int i = 0; i < NC; ++i) {
        float exp = (1.0f + (float)i) * 2.0f + 2.0f;
        CHECK(fabsf(((float *)O[i])[0] - exp) < 1e-5f,
              "chain core%d out=%g exp=%g", i, (double)((float *)O[i])[0],
              (double)exp);
    }
    /* Second pass with new input contents (same static pointers). */
    for (int i = 0; i < NC; ++i) {
        fill((float *)A[i], 2.0f * (1.0f + (float)i));
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)A[i], 4096, BPU_MEM_CLEAN);
    }
    CHECK(s600_graph_launch_multi(g, st, NC, S600_GRAPH_LAUNCH_TRUST_IOVA) == 0,
          "launch_multi chains pass2");
    CHECK(s600_graph_sync_multi(g, NC) == 0, "sync_multi chains pass2");
    for (int i = 0; i < NC; ++i) {
        float exp = 2.0f * (1.0f + (float)i) * 2.0f + 2.0f;
        CHECK(fabsf(((float *)O[i])[0] - exp) < 1e-5f,
              "chain pass2 core%d out=%g exp=%g", i,
              (double)((float *)O[i])[0], (double)exp);
    }
    printf("  per-core chains (multi-request / token-parallel): OK\n");

    /* ---- 2) 4-core partial outputs -> events -> fan-in reduce on core0 */
    s600_graph *pg[NC];
    memset(pg, 0, sizeof(pg));
    s600_event *ev[NC];
    memset(ev, 0, sizeof(ev));
    for (int i = 0; i < NC; ++i) {
        pg[i] = s600_graph_create(ctx[i]);
        ev[i] = s600_event_create(ctx[i]);
        CHECK(pg[i] && ev[i], "partial graph/event %d", i);
        if (!pg[i]) continue;
        void *bp[3] = { A[i], B, P[i] };
        CHECK(s600_graph_add_node(pg[i], &s600_kernel_vpu_mul, bp, 3,
                                  0x3, 0x4) == 0, "partial node %d", i);
        CHECK(s600_graph_finalize(pg[i]) == 0, "partial finalize %d", i);
    }
    s600_graph *rg = s600_graph_create(ctx[0]);
    CHECK(rg != NULL, "reduce graph create");
    if (rg) {
        void *r0[3] = { P[0], P[1], T };
        void *r1[3] = { T, P[2], U };
        void *r2[3] = { U, P[3], O[0] };
        CHECK(s600_graph_add_node(rg, &s600_kernel_vpu_add, r0, 3, 0x0, 0x4)
              == 0, "reduce node0");
        CHECK(s600_graph_add_node(rg, &s600_kernel_vpu_add, r1, 3, 0x0, 0x4)
              == 0, "reduce node1");
        CHECK(s600_graph_add_node(rg, &s600_kernel_vpu_add, r2, 3, 0x0, 0x4)
              == 0, "reduce node2");
        CHECK(s600_graph_finalize(rg) == 0, "reduce finalize");
        /* A[i] currently = 2*(i+1); P[i] = A[i]*B = 4*(i+1). */
        CHECK(s600_graph_launch_multi(pg, st, NC, 0) == 0,
              "launch_multi partials");
        CHECK(s600_event_record_multi(ev, st, NC) == 0,
              "record_multi partial events");
        CHECK(s600_stream_wait_events(st[0], ev, NC) == 0,
              "stream_wait_events fan-in");
        for (int i = 0; i < NC; ++i) {
            float exp = 2.0f * (1.0f + (float)i) * 2.0f;
            CHECK(fabsf(((float *)P[i])[0] - exp) < 1e-5f,
                  "partial core%d val=%g exp=%g", i,
                  (double)((float *)P[i])[0], (double)exp);
        }
        CHECK(s600_graph_launch_ex(rg, st[0], 0) == 0,
              "launch reduce graph");
        CHECK(s600_graph_sync_multi(&rg, 1) == 0, "sync reduce graph");
        /* sum 4*(1+2+3+4) = 40. */
        CHECK(fabsf(((float *)O[0])[0] - 40.0f) < 1e-5f,
              "fan-in reduce out=%g exp=40", (double)((float *)O[0])[0]);
        printf("  4-core partials -> event fan-in -> reduce: OK (40)\n");
        s600_graph_destroy(rg);
    }
    for (int i = 0; i < NC; ++i) {
        if (ev[i]) s600_event_destroy(ev[i]);
        if (pg[i]) s600_graph_destroy(pg[i]);
        if (g[i]) s600_graph_destroy(g[i]);
    }

cleanup:
    if (T) s600_mem_free(T);
    if (U) s600_mem_free(U);
    for (int i = 0; i < NC; ++i) {
        if (st[i]) s600_stream_destroy(st[i]);
        if (ctx[i]) s600_close(ctx[i]);
        if (A[i]) s600_mem_free(A[i]);
        if (X[i]) s600_mem_free(X[i]);
        if (O[i]) s600_mem_free(O[i]);
        if (P[i]) s600_mem_free(P[i]);
    }
    if (B) s600_mem_free(B);
    if (g_fails == 0) {
        printf("\nPARALLEL TEST PASS\n");
        return 0;
    }
    printf("\nPARALLEL TEST FAIL (%d)\n", g_fails);
    return 1;
}
