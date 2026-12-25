/* s600own_kvwrite.c -- device KV-cache write via the runtime copy engine.
 *
 * Layout recap (all f16, uint16_t elements):
 *   static cache: [L, H, S, D] head-major.
 *   source k/v  : [t, nkv, D] token-major (raw projection output).
 * Destination for KV head g (repeated to cache heads g*n_rep+r):
 *   cache[(layer*H + (g*n_rep+r))*S + (pos+n)] row = src[(n*nkv + g)*D]
 * for n = 0..t-1.  For one (g,r) destination these t rows are contiguous in
 * the cache, so a single s600_gather_rows_async() job with t row indices
 * performs the whole head.  The host only builds the index/address arrays.
 */
#include "s600own_kvwrite.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define OWN_KV_MAX_ROWS 1024

/* Batched device-copy API (one runtime job with many segments), declared in
 * s600ops.h.  A weak redeclaration keeps the module linkable against an older
 * static lib that only has the single-segment / gather APIs. */
extern int s600_copy_segs_async(s600_stream *st, const s600_copy_seg_t *segs,
                                size_t nsegs) __attribute__((weak));

typedef struct {
    s600_ctx *ctx;
    s600_stream *st;
} own_kv_sync_state;

static pthread_mutex_t g_kv_mu = PTHREAD_MUTEX_INITIALIZER;
static own_kv_sync_state g_kv;

static int own_kv_validate(void *kv_k, void *kv_v, const void *k,
                           const void *v, int n_rep, int layer, int pos,
                           int t, int H, int S, int D)
{
    if (!kv_k || !kv_v || !k || !v) return -1;
    if (n_rep < 1 || H < 1 || S < 1 || D < 1) return -1;
    if (H % n_rep != 0) return -1;
    if (layer < 0 || pos < 0 || t < 1 || pos > S - t) return -1;
    if (t > OWN_KV_MAX_ROWS) return -1;
    return 0;
}

static int own_kv_submit(s600_stream *st, void *kv_k, void *kv_v,
                         const void *k, const void *v,
                         int n_rep, int layer, int pos, int t,
                         int H, int S, int D)
{
    const int nkv = H / n_rep;
    const size_t row_bytes = (size_t)D * sizeof(uint16_t);
    const size_t head_stride = (size_t)S * (size_t)D;
    const size_t layer_stride = (size_t)H * head_stride;
    uint64_t idx[OWN_KV_MAX_ROWS];
    int g, r, n;

    for (g = 0; g < nkv; ++g) {
        for (n = 0; n < t; ++n)
            idx[n] = (uint64_t)n * (uint64_t)nkv + (uint64_t)g;
        for (r = 0; r < n_rep; ++r) {
            const size_t h = (size_t)g * (size_t)n_rep + (size_t)r;
            const size_t off =
                (size_t)layer * layer_stride +
                h * head_stride +
                (size_t)pos * (size_t)D;
            uint16_t *dk = (uint16_t *)kv_k + off;
            uint16_t *dv = (uint16_t *)kv_v + off;
            if (s600_gather_rows_async(st, dk, k, idx, (size_t)t,
                                       row_bytes) != 0)
                return -1;
            if (s600_gather_rows_async(st, dv, v, idx, (size_t)t,
                                       row_bytes) != 0)
                return -1;
        }
    }
    return 0;
}

int s600_own_kv_write_available(void)
{
    /* The engine is compiled into libs600ops when s600_gather_rows_async is
     * linked; a weak fallback keeps older static libs linkable. */
    return 1;
}

int s600_own_kv_write_batch_available(void)
{
    return s600_copy_segs_async != NULL;
}

static int own_kv_submit_batch(s600_stream *st, void *kv_k, void *kv_v,
                               const void *k, const void *v,
                               int n_rep, int layer, int pos, int t,
                               int H, int S, int D, int head_major)
{
    const int nkv = H / n_rep;
    const size_t row_bytes = (size_t)D * sizeof(uint16_t);
    const size_t head_stride = (size_t)S * (size_t)D;
    const size_t layer_stride = (size_t)H * head_stride;
    const size_t nseg = head_major
                            ? (size_t)nkv * (size_t)n_rep * 2u
                            : (size_t)nkv * (size_t)n_rep * (size_t)t * 2u;
    s600_copy_seg_t *segs;
    size_t si = 0;
    int g, r, n;
    if (nseg > (size_t)OWN_KV_MAX_ROWS * 64u) return -1;
    segs = (s600_copy_seg_t *)malloc(nseg * sizeof(*segs));
    if (!segs) return -1;
    if (head_major) {
        for (g = 0; g < nkv; ++g) {
            const size_t src_off = (size_t)g * (size_t)t * (size_t)D;
            for (r = 0; r < n_rep; ++r) {
                const size_t h = (size_t)g * (size_t)n_rep + (size_t)r;
                const size_t dst_off =
                    (size_t)layer * layer_stride +
                    h * head_stride +
                    (size_t)pos * (size_t)D;
                segs[si].dst = (uint16_t *)kv_k + dst_off;
                segs[si].src = (const uint16_t *)k + src_off;
                segs[si].bytes = row_bytes * (size_t)t;
                ++si;
                segs[si].dst = (uint16_t *)kv_v + dst_off;
                segs[si].src = (const uint16_t *)v + src_off;
                segs[si].bytes = row_bytes * (size_t)t;
                ++si;
            }
        }
    } else {
        for (g = 0; g < nkv; ++g) {
            for (n = 0; n < t; ++n) {
                const size_t src_off = ((size_t)n * (size_t)nkv + (size_t)g) *
                                       (size_t)D;
                for (r = 0; r < n_rep; ++r) {
                    const size_t h = (size_t)g * (size_t)n_rep + (size_t)r;
                    const size_t dst_off =
                        (size_t)layer * layer_stride +
                        h * head_stride +
                        (size_t)(pos + n) * (size_t)D;
                    segs[si].dst = (uint16_t *)kv_k + dst_off;
                    segs[si].src = (const uint16_t *)k + src_off;
                    segs[si].bytes = row_bytes;
                    ++si;
                    segs[si].dst = (uint16_t *)kv_v + dst_off;
                    segs[si].src = (const uint16_t *)v + src_off;
                    segs[si].bytes = row_bytes;
                    ++si;
                }
            }
        }
    }
    {
        int rc = s600_copy_segs_async(st, segs, si);
        free(segs);
        return rc == 0 ? 0 : -1;
    }
}

static int own_kv_submit_headmajor(s600_stream *st, void *kv_k, void *kv_v,
                                   const void *k, const void *v,
                                   int n_rep, int layer, int pos, int t,
                                   int H, int S, int D)
{
    const int nkv = H / n_rep;
    const size_t bytes = (size_t)t * (size_t)D * sizeof(uint16_t);
    const size_t head_stride = (size_t)S * (size_t)D;
    const size_t layer_stride = (size_t)H * head_stride;
    int g, r;
    for (g = 0; g < nkv; ++g) {
        const size_t src_off = (size_t)g * (size_t)t * (size_t)D;
        for (r = 0; r < n_rep; ++r) {
            const size_t h = (size_t)g * (size_t)n_rep + (size_t)r;
            const size_t dst_off = (size_t)layer * layer_stride +
                                   h * head_stride +
                                   (size_t)pos * (size_t)D;
            if (s600_copy_async(st, (uint16_t *)kv_k + dst_off,
                                (const uint16_t *)k + src_off,
                                bytes) != 0)
                return -1;
            if (s600_copy_async(st, (uint16_t *)kv_v + dst_off,
                                (const uint16_t *)v + src_off,
                                bytes) != 0)
                return -1;
        }
    }
    return 0;
}

int s600_own_kv_write_f16_async(s600_stream *st, void *kv_k, void *kv_v,
                                const void *k, const void *v,
                                int n_rep, int layer, int pos, int t,
                                int H, int S, int D)
{
    if (!st) return -1;
    if (own_kv_validate(kv_k, kv_v, k, v, n_rep, layer, pos, t, H, S, D) != 0)
        return -1;
    if (s600_copy_segs_async)
        return own_kv_submit_batch(st, kv_k, kv_v, k, v, n_rep, layer, pos, t,
                                   H, S, D, 0);
    return own_kv_submit(st, kv_k, kv_v, k, v, n_rep, layer, pos, t, H, S, D);
}

int s600_own_kv_write_f16_headmajor_async(s600_stream *st, void *kv_k,
                                          void *kv_v, const void *k_hm,
                                          const void *v_hm, int n_rep,
                                          int layer, int pos, int t, int H,
                                          int S, int D)
{
    if (!st) return -1;
    if (own_kv_validate(kv_k, kv_v, k_hm, v_hm, n_rep, layer, pos, t, H, S,
                        D) != 0)
        return -1;
    if (s600_copy_segs_async)
        return own_kv_submit_batch(st, kv_k, kv_v, k_hm, v_hm, n_rep, layer,
                                   pos, t, H, S, D, 1);
    return own_kv_submit_headmajor(st, kv_k, kv_v, k_hm, v_hm, n_rep, layer,
                                   pos, t, H, S, D);
}

int s600_own_kv_sync(s600_stream *st)
{
    if (!st) return -1;
    return s600_stream_sync(st);
}

int s600_own_kv_write_f16(void *kv_k, void *kv_v,
                          const void *k, const void *v,
                          int n_rep, int layer, int pos, int t,
                          int H, int S, int D)
{
    int rc;
    pthread_mutex_lock(&g_kv_mu);
    if (!g_kv.st) {
        g_kv.ctx = s600_open();
        if (g_kv.ctx)
            g_kv.st = s600_stream_create(g_kv.ctx);
    }
    if (!g_kv.st) {
        pthread_mutex_unlock(&g_kv_mu);
        return -1;
    }
    if (own_kv_validate(kv_k, kv_v, k, v, n_rep, layer, pos, t, H, S, D) != 0) {
        pthread_mutex_unlock(&g_kv_mu);
        return -1;
    }
    if (s600_copy_segs_async)
        rc = own_kv_submit_batch(g_kv.st, kv_k, kv_v, k, v, n_rep, layer, pos,
                                 t, H, S, D, 0);
    else
        rc = own_kv_submit(g_kv.st, kv_k, kv_v, k, v, n_rep, layer, pos, t,
                           H, S, D);
    if (rc == 0)
        rc = s600_stream_sync(g_kv.st);
    else
        (void)s600_stream_sync(g_kv.st);
    pthread_mutex_unlock(&g_kv_mu);
    return rc == 0 ? 0 : -1;
}

int s600_own_kv_write_f16_headmajor(void *kv_k, void *kv_v,
                                    const void *k_hm, const void *v_hm,
                                    int n_rep, int layer, int pos, int t,
                                    int H, int S, int D)
{
    int rc;
    pthread_mutex_lock(&g_kv_mu);
    if (!g_kv.st) {
        g_kv.ctx = s600_open();
        if (g_kv.ctx)
            g_kv.st = s600_stream_create(g_kv.ctx);
    }
    if (!g_kv.st ||
        own_kv_validate(kv_k, kv_v, k_hm, v_hm, n_rep, layer, pos, t, H, S,
                        D) != 0) {
        pthread_mutex_unlock(&g_kv_mu);
        return -1;
    }
    if (s600_copy_segs_async)
        rc = own_kv_submit_batch(g_kv.st, kv_k, kv_v, k_hm, v_hm, n_rep, layer,
                                 pos, t, H, S, D, 1);
    else
        rc = own_kv_submit_headmajor(g_kv.st, kv_k, kv_v, k_hm, v_hm, n_rep,
                                     layer, pos, t, H, S, D);
    if (rc == 0)
        rc = s600_stream_sync(g_kv.st);
    else
        (void)s600_stream_sync(g_kv.st);
    pthread_mutex_unlock(&g_kv_mu);
    return rc == 0 ? 0 : -1;
}

/* ------------------------------------------------------------------ */
/* Token-major cache: K/V each one contiguous segment.                 */
/* ------------------------------------------------------------------ */
static int own_kv_tm_validate(const void *kv_k, const void *kv_v,
                              const void *k, const void *v, int layer, int pos,
                              int t, int S, int nkv, int D)
{
    if (!kv_k || !kv_v || !k || !v) return -1;
    if (layer < 0 || pos < 0 || t < 1 || S < 1 || nkv < 1 || D < 1) return -1;
    if (pos > S - t) return -1;
    return 0;
}

static int own_kv_tm_submit(s600_stream *st, void *kv_k, void *kv_v,
                            const void *k, const void *v, int layer, int pos,
                            int t, int S, int nkv, int D)
{
    const size_t elems = (size_t)t * (size_t)nkv * (size_t)D;
    const size_t bytes = elems * sizeof(uint16_t);
    const size_t off = ((size_t)layer * (size_t)S + (size_t)pos) *
                       (size_t)nkv * (size_t)D;
    uint16_t *dk = (uint16_t *)kv_k + off;
    uint16_t *dv = (uint16_t *)kv_v + off;
    if (s600_copy_segs_async) {
        s600_copy_seg_t segs[2];
        segs[0].dst = dk; segs[0].src = k; segs[0].bytes = bytes;
        segs[1].dst = dv; segs[1].src = v; segs[1].bytes = bytes;
        return s600_copy_segs_async(st, segs, 2) == 0 ? 0 : -1;
    }
    if (s600_copy_async(st, dk, k, bytes) != 0) return -1;
    if (s600_copy_async(st, dv, v, bytes) != 0) return -1;
    return 0;
}

int s600_own_kv_write_f16_tm_async(s600_stream *st, void *kv_k, void *kv_v,
                                   const void *k, const void *v,
                                   int layer, int pos, int t,
                                   int S, int nkv, int D)
{
    if (!st) return -1;
    if (own_kv_tm_validate(kv_k, kv_v, k, v, layer, pos, t, S, nkv, D) != 0)
        return -1;
    return own_kv_tm_submit(st, kv_k, kv_v, k, v, layer, pos, t, S, nkv, D);
}

int s600_own_kv_write_f16_tm(void *kv_k, void *kv_v,
                             const void *k, const void *v,
                             int layer, int pos, int t,
                             int S, int nkv, int D)
{
    int rc;
    pthread_mutex_lock(&g_kv_mu);
    if (!g_kv.st) {
        g_kv.ctx = s600_open();
        if (g_kv.ctx)
            g_kv.st = s600_stream_create(g_kv.ctx);
    }
    if (!g_kv.st ||
        own_kv_tm_validate(kv_k, kv_v, k, v, layer, pos, t, S, nkv, D) != 0) {
        pthread_mutex_unlock(&g_kv_mu);
        return -1;
    }
    rc = own_kv_tm_submit(g_kv.st, kv_k, kv_v, k, v, layer, pos, t, S, nkv,
                          D);
    if (rc == 0)
        rc = s600_stream_sync(g_kv.st);
    else
        (void)s600_stream_sync(g_kv.st);
    pthread_mutex_unlock(&g_kv_mu);
    return rc == 0 ? 0 : -1;
}
