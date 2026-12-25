/* tests/test_own_kvwrite.c -- board test for s600_own_kv_write_f16.
 *
 * Verifies the token-major [t, nkv, D] -> head-major [L, H, S, D] KV write
 * (GQA n_rep expansion and 8-head native layout), then times the sync path
 * and the async stream path against an equivalent host memcpy loop.
 */
#include "s600own_kvwrite.h"
#include "s600ops.h"
#include "s600vpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void fill_src(uint16_t *k, uint16_t *v, int t, int nkv, int D, int tag)
{
    for (int n = 0; n < t; ++n)
        for (int g = 0; g < nkv; ++g)
            for (int d = 0; d < D; ++d) {
                size_t off = ((size_t)n * nkv + g) * D + d;
                k[off] = (uint16_t)((n * 1009 + g * 97 + d * 3 + tag) & 0xFFFF);
                v[off] = (uint16_t)((n * 2017 + g * 53 + d * 5 + tag + 7) &
                                    0xFFFF);
            }
}

static void fill_src_hm(uint16_t *k, uint16_t *v, int t, int nkv, int D,
                        int tag)
{
    for (int g = 0; g < nkv; ++g)
        for (int n = 0; n < t; ++n)
            for (int d = 0; d < D; ++d) {
                size_t off = ((size_t)g * t + n) * D + d;
                k[off] = (uint16_t)((n * 1009 + g * 97 + d * 3 + tag) & 0xFFFF);
                v[off] = (uint16_t)((n * 2017 + g * 53 + d * 5 + tag + 7) &
                                    0xFFFF);
            }
}

static size_t src_idx(int hm, int n, int nkv, int g, int D, int d)
{
    return hm ? (((size_t)g * 16 + n) * D + d)
              : (((size_t)n * nkv + g) * D + d);
}

static int verify(uint16_t *kv_k, uint16_t *kv_v, const uint16_t *k,
                  const uint16_t *v, int n_rep, int layer, int pos, int t,
                  int H, int S, int D, int hm)
{
    int nkv = H / n_rep, bad = 0;
    for (int n = 0; n < t; ++n)
        for (int g = 0; g < nkv; ++g)
            for (int r = 0; r < n_rep; ++r) {
                int h = g * n_rep + r;
                for (int d = 0; d < D; ++d) {
                    size_t dst = (((size_t)layer * H + h) * S + (pos + n)) *
                                     (size_t)D + d;
                    size_t src = src_idx(hm, n, nkv, g, D, d);
                    if (kv_k[dst] != k[src] || kv_v[dst] != v[src]) {
                        if (bad < 4)
                            printf("  mismatch lay=%d h=%d pos=%d d=%d\n",
                                   layer, h, pos + n, d);
                        ++bad;
                    }
                }
            }
    return bad;
}

static void host_ref_write(uint16_t *kv_k, uint16_t *kv_v, const uint16_t *k,
                           const uint16_t *v, int n_rep, int layer, int pos,
                           int t, int H, int S, int D, int hm)
{
    int nkv = H / n_rep;
    size_t row = (size_t)D * sizeof(uint16_t);
    for (int g = 0; g < nkv; ++g)
        for (int r = 0; r < n_rep; ++r) {
            int h = g * n_rep + r;
            for (int n = 0; n < t; ++n) {
                size_t dst = (((size_t)layer * H + h) * S + (pos + n)) *
                             (size_t)D;
                size_t src = src_idx(hm, n, nkv, g, D, 0);
                memcpy(kv_k + dst, k + src, row);
                memcpy(kv_v + dst, v + src, row);
            }
        }
}

static int verify_tm(uint16_t *kv_k, uint16_t *kv_v, const uint16_t *k,
                     const uint16_t *v, int layer, int pos, int t, int S,
                     int nkv, int D)
{
    int bad = 0;
    for (int n = 0; n < t; ++n)
        for (int g = 0; g < nkv; ++g)
            for (int d = 0; d < D; ++d) {
                size_t dst = (((size_t)layer * S + (pos + n)) * nkv + g) *
                                 (size_t)D + d;
                size_t src = ((size_t)n * nkv + g) * (size_t)D + d;
                if (kv_k[dst] != k[src] || kv_v[dst] != v[src]) {
                    if (bad < 4)
                        printf("  tm mismatch lay=%d pos=%d g=%d d=%d\n", layer,
                               pos + n, g, d);
                    ++bad;
                }
            }
    return bad;
}

static void host_ref_write_tm(uint16_t *kv_k, uint16_t *kv_v, const uint16_t *k,
                              const uint16_t *v, int layer, int pos, int t,
                              int S, int nkv, int D)
{
    size_t off = ((size_t)layer * S + pos) * nkv * D;
    size_t bytes = (size_t)t * nkv * D * 2;
    memcpy(kv_k + off, k, bytes);
    memcpy(kv_v + off, v, bytes);
}

int main(void)
{
    const int L = 4, S = 512, D = 128, Hmax = 16;
    const size_t kv_elems = (size_t)L * Hmax * S * D;
    uint16_t *kv_k, *kv_v, *k, *v, *kexp, *vexp;
    int fails = 0;
    s600_stream *st;
    s600_ctx *ctx;

    if (!s600_own_kv_write_available()) {
        printf("FAIL: kv write not available\n");
        return 1;
    }
    printf("INFO kv write available=1 batch(multi-seg)=%d\n",
           s600_own_kv_write_batch_available());
    kv_k = (uint16_t *)s600_mem_alloc(kv_elems * 2, S600_MEM_FLAG_NON_CACHEABLE,
                                      S600_MEM_CAT_KV);
    kv_v = (uint16_t *)s600_mem_alloc(kv_elems * 2, S600_MEM_FLAG_NON_CACHEABLE,
                                      S600_MEM_CAT_KV);
    k = (uint16_t *)s600_mem_alloc((size_t)16 * 8 * D * 2,
                                   S600_MEM_FLAG_NON_CACHEABLE,
                                   S600_MEM_CAT_USER);
    v = (uint16_t *)s600_mem_alloc((size_t)16 * 8 * D * 2,
                                   S600_MEM_FLAG_NON_CACHEABLE,
                                   S600_MEM_CAT_USER);
    kexp = (uint16_t *)malloc((size_t)16 * 8 * D * 2);
    vexp = (uint16_t *)malloc((size_t)16 * 8 * D * 2);
    if (!kv_k || !kv_v || !k || !v || !kexp || !vexp) {
        printf("FAIL: alloc\n");
        return 1;
    }

    struct { int n_rep, H, layer, pos, t; } cases[] = {
        {2, 16, 0, 0, 1},   {2, 16, 1, 5, 1},   {2, 16, 3, 511, 1},
        {1, 8, 0, 0, 1},    {1, 8, 2, 17, 1},
        {2, 16, 0, 0, 16},  {2, 16, 1, 16, 16}, {2, 16, 3, 496, 16},
        {1, 8, 0, 0, 16},   {1, 8, 2, 32, 16},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        int n_rep = cases[ci].n_rep, H = cases[ci].H;
        int nkv = H / n_rep, t = cases[ci].t;
        memset(kv_k, 0, kv_elems * 2);
        memset(kv_v, 0, kv_elems * 2);
        fill_src(k, v, t, nkv, D, 11 + (int)ci);
        memcpy(kexp, k, (size_t)t * nkv * D * 2);
        memcpy(vexp, v, (size_t)t * nkv * D * 2);
        if (s600_own_kv_write_f16(kv_k, kv_v, k, v, n_rep,
                                  cases[ci].layer, cases[ci].pos, t,
                                  H, S, D) != 0) {
            printf("FAIL call case %zu\n", ci);
            ++fails;
            continue;
        }
        {
            int bad = verify(kv_k, kv_v, kexp, vexp, n_rep, cases[ci].layer,
                             cases[ci].pos, t, H, S, D, 0);
            printf("%s kvwrite n_rep=%d H=%2d lay=%d pos=%3d t=%2d mismatch=%d\n",
                   bad ? "FAIL" : "OK  ", n_rep, H, cases[ci].layer,
                   cases[ci].pos, t, bad);
            if (bad) ++fails;
        }
        /* async variant via caller stream */
        ctx = s600_open();
        st = ctx ? s600_stream_create(ctx) : NULL;
        if (ctx && st) {
            memset(kv_k, 0, kv_elems * 2);
            memset(kv_v, 0, kv_elems * 2);
            int rc = s600_own_kv_write_f16_async(st, kv_k, kv_v, k, v, n_rep,
                                                 cases[ci].layer,
                                                 cases[ci].pos, t, H, S, D);
            if (rc == 0) rc = s600_own_kv_sync(st);
            if (rc != 0) {
                printf("FAIL async call case %zu\n", ci);
                ++fails;
            } else {
                int bad = verify(kv_k, kv_v, kexp, vexp, n_rep,
                                 cases[ci].layer, cases[ci].pos, t, H, S, D, 0);
                if (bad) {
                    printf("FAIL async verify case %zu mismatch=%d\n", ci, bad);
                    ++fails;
                }
            }
        } else {
            printf("FAIL ctx/stream\n");
            ++fails;
        }
        if (st) s600_stream_destroy(st);
        if (ctx) s600_close(ctx);
    }

    /* head-major source cases ([nkv, t, D]): prefill t=16, 8 and 16 heads */
    for (int ci = 0; ci < 4; ++ci) {
        int n_rep = (ci < 2) ? 2 : 1, H = (ci < 2) ? 16 : 8;
        int nkv = H / n_rep, t = 16, layer = ci % 4, pos = (ci & 1) ? 48 : 0;
        int bad;
        memset(kv_k, 0, kv_elems * 2);
        memset(kv_v, 0, kv_elems * 2);
        fill_src_hm(k, v, t, nkv, D, 21 + ci);
        if (s600_own_kv_write_f16_headmajor(kv_k, kv_v, k, v, n_rep, layer,
                                            pos, t, H, S, D) != 0) {
            printf("FAIL hm call case %d\n", ci);
            ++fails;
            continue;
        }
        bad = verify(kv_k, kv_v, k, v, n_rep, layer, pos, t, H, S, D, 1);
        printf("%s kvwrite_hm n_rep=%d H=%2d lay=%d pos=%3d t=%2d mismatch=%d\n",
               bad ? "FAIL" : "OK  ", n_rep, H, layer, pos, t, bad);
        if (bad) ++fails;
    }

    /* token-major cache [L,S,8,D] (K/V each one contiguous segment) */
    for (int ci = 0; ci < 4; ++ci) {
        int t = (ci & 1) ? 16 : 1, layer = ci % 4, pos = (ci & 1) ? 32 : 511;
        int nkv = 8, bad;
        if (t == 16 && pos + t > S) pos = 0;
        memset(kv_k, 0, kv_elems * 2);
        memset(kv_v, 0, kv_elems * 2);
        fill_src(k, v, t, nkv, D, 31 + ci);
        if (s600_own_kv_write_f16_tm(kv_k, kv_v, k, v, layer, pos, t, S, nkv,
                                     D) != 0) {
            printf("FAIL tm call case %d\n", ci);
            ++fails;
            continue;
        }
        bad = verify_tm(kv_k, kv_v, k, v, layer, pos, t, S, nkv, D);
        printf("%s kvwrite_tm nkv=%d lay=%d pos=%3d t=%2d mismatch=%d\n",
               bad ? "FAIL" : "OK  ", nkv, layer, pos, t, bad);
        if (bad) ++fails;
    }

    /* timing: one sync call (all layers of a decode step = 28x layer0) and
     * one prefill chunk, versus the equivalent host memcpy loop */
    {
        const int iters = 50;
        double t0, t1, us_sync, us_async, us_host;
        fill_src(k, v, 1, 8, D, 3);
        (void)s600_own_kv_write_f16(kv_k, kv_v, k, v, 2, 0, 0, 1, 16, S, D);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            s600_own_kv_write_f16(kv_k, kv_v, k, v, 2, 0, 0, 1, 16, S, D);
        t1 = now_us();
        us_sync = (t1 - t0) / iters;
        ctx = s600_open();
        st = s600_stream_create(ctx);
        t0 = now_us();
        for (int i = 0; i < iters; ++i) {
            s600_own_kv_write_f16_async(st, kv_k, kv_v, k, v, 2, 0, 0, 1,
                                        16, S, D);
            s600_own_kv_sync(st);
        }
        t1 = now_us();
        us_async = (t1 - t0) / iters;
        s600_stream_destroy(st);
        s600_close(ctx);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            host_ref_write(kv_k, kv_v, k, v, 2, 0, 0, 1, 16, S, D, 0);
        t1 = now_us();
        us_host = (t1 - t0) / iters;
        printf("TIMING decode-token (layer0, t=1, 16-head expanded) sync=%.2f us "
               "async+sync=%.2f us host_memcpy=%.2f us  28 layers x sync=%.2f us\n",
               us_sync, us_async, us_host, us_sync * 28.0);
    }
    {
        const int iters = 50;
        double t0, t1, us_sync, us_host;
        fill_src(k, v, 1, 8, D, 4);
        (void)s600_own_kv_write_f16(kv_k, kv_v, k, v, 1, 0, 0, 1, 8, S, D);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            s600_own_kv_write_f16(kv_k, kv_v, k, v, 1, 0, 0, 1, 8, S, D);
        t1 = now_us();
        us_sync = (t1 - t0) / iters;
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            host_ref_write(kv_k, kv_v, k, v, 1, 0, 0, 1, 8, S, D, 0);
        t1 = now_us();
        us_host = (t1 - t0) / iters;
        printf("TIMING decode-token (layer0, t=1, 8-head native) sync=%.2f us "
               "host_memcpy=%.2f us  28 layers x sync=%.2f us\n",
               us_sync, us_host, us_sync * 28.0);
    }
    {
        const int iters = 20;
        double t0, t1, us_sync, us_host;
        fill_src(k, v, 16, 8, D, 5);
        (void)s600_own_kv_write_f16(kv_k, kv_v, k, v, 2, 0, 0, 16, 16, S, D);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            s600_own_kv_write_f16(kv_k, kv_v, k, v, 2, 0, 0, 16, 16, S, D);
        t1 = now_us();
        us_sync = (t1 - t0) / iters;
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            host_ref_write(kv_k, kv_v, k, v, 2, 0, 0, 16, 16, S, D, 0);
        t1 = now_us();
        us_host = (t1 - t0) / iters;
        printf("TIMING prefill-chunk (layer0, t=16, 16-head expanded) sync=%.2f us "
               "host_memcpy=%.2f us  28 layers x sync=%.2f us\n",
               us_sync, us_host, us_sync * 28.0);
    }
    {
        const int iters = 20;
        double t0, t1, us_sync, us_host;
        fill_src_hm(k, v, 16, 8, D, 6);
        (void)s600_own_kv_write_f16_headmajor(kv_k, kv_v, k, v, 1, 0, 0, 16,
                                              8, S, D);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            s600_own_kv_write_f16_headmajor(kv_k, kv_v, k, v, 1, 0, 0, 16, 8,
                                            S, D);
        t1 = now_us();
        us_sync = (t1 - t0) / iters;
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            host_ref_write(kv_k, kv_v, k, v, 1, 0, 0, 16, 8, S, D, 1);
        t1 = now_us();
        us_host = (t1 - t0) / iters;
        printf("TIMING prefill-chunk head-major (layer0, t=16, 8-head native) "
               "sync=%.2f us host_memcpy=%.2f us  28 layers x sync=%.2f us\n",
               us_sync, us_host, us_sync * 28.0);
    }
    {
        const int iters = 20;
        double t0, t1, us_sync, us_host;
        fill_src_hm(k, v, 16, 8, D, 7);
        (void)s600_own_kv_write_f16_headmajor(kv_k, kv_v, k, v, 2, 0, 0, 16,
                                              16, S, D);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            s600_own_kv_write_f16_headmajor(kv_k, kv_v, k, v, 2, 0, 0, 16, 16,
                                            S, D);
        t1 = now_us();
        us_sync = (t1 - t0) / iters;
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            host_ref_write(kv_k, kv_v, k, v, 2, 0, 0, 16, 16, S, D, 1);
        t1 = now_us();
        us_host = (t1 - t0) / iters;
        printf("TIMING prefill-chunk head-major (layer0, t=16, 16-head expanded) "
               "sync=%.2f us host_memcpy=%.2f us  28 layers x sync=%.2f us\n",
               us_sync, us_host, us_sync * 28.0);
    }
    {
        const int iters = 50;
        double t0, t1, us_sync, us_async, us_host;
        fill_src(k, v, 1, 8, D, 8);
        (void)s600_own_kv_write_f16_tm(kv_k, kv_v, k, v, 0, 0, 1, S, 8, D);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            s600_own_kv_write_f16_tm(kv_k, kv_v, k, v, 0, 0, 1, S, 8, D);
        t1 = now_us();
        us_sync = (t1 - t0) / iters;
        ctx = s600_open();
        st = s600_stream_create(ctx);
        t0 = now_us();
        for (int i = 0; i < iters; ++i) {
            s600_own_kv_write_f16_tm_async(st, kv_k, kv_v, k, v, 0, 0, 1, S, 8,
                                           D);
            s600_own_kv_sync(st);
        }
        t1 = now_us();
        us_async = (t1 - t0) / iters;
        s600_stream_destroy(st);
        s600_close(ctx);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            host_ref_write_tm(kv_k, kv_v, k, v, 0, 0, 1, S, 8, D);
        t1 = now_us();
        us_host = (t1 - t0) / iters;
        printf("TIMING decode-token token-major cache (t=1, 8-head) sync=%.2f us "
               "async+sync=%.2f us host_memcpy=%.2f us  28 layers x sync=%.2f us\n",
               us_sync, us_async, us_host, us_sync * 28.0);
    }
    {
        const int iters = 20;
        double t0, t1, us_sync, us_async, us_host;
        fill_src(k, v, 16, 8, D, 9);
        (void)s600_own_kv_write_f16_tm(kv_k, kv_v, k, v, 0, 0, 16, S, 8, D);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            s600_own_kv_write_f16_tm(kv_k, kv_v, k, v, 0, 0, 16, S, 8, D);
        t1 = now_us();
        us_sync = (t1 - t0) / iters;
        ctx = s600_open();
        st = s600_stream_create(ctx);
        t0 = now_us();
        for (int i = 0; i < iters; ++i) {
            s600_own_kv_write_f16_tm_async(st, kv_k, kv_v, k, v, 0, 0, 16, S,
                                           8, D);
            s600_own_kv_sync(st);
        }
        t1 = now_us();
        us_async = (t1 - t0) / iters;
        s600_stream_destroy(st);
        s600_close(ctx);
        t0 = now_us();
        for (int i = 0; i < iters; ++i)
            host_ref_write_tm(kv_k, kv_v, k, v, 0, 0, 16, S, 8, D);
        t1 = now_us();
        us_host = (t1 - t0) / iters;
        printf("TIMING prefill-chunk token-major cache (t=16, 8-head) sync=%.2f us "
               "async+sync=%.2f us host_memcpy=%.2f us  28 layers x sync=%.2f us\n",
               us_sync, us_async, us_host, us_sync * 28.0);
    }
    s600_mem_free(kv_k);
    s600_mem_free(kv_v);
    s600_mem_free(k);
    s600_mem_free(v);
    free(kexp);
    free(vexp);
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
