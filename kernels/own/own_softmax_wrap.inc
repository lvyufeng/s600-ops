#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int s600_own_softmax_available(void) { return 1; }

/* Geometry for one (T, kv_len):
 *   Lpad = 256/512/1024/2048 (T=16), 2048 (T=1)
 *   slice_rows: rows per task (16 for Lpad<=512, 8 for 1024, 4 for 2048, 1)
 *   slices = T / slice_rows
 *   pass_size = min(slice_bs, 16384)
 *   slice_bs = slice_rows * Lpad * 4
 *   full_bs = T * Lpad * 4
 */
static int own_sm_geom2(int T, int kv_len, int *Lpad_out, int *slice_rows_out,
                        int *pass_out, int *npass_out, int *slice_bs_out,
                        int *slices_out)
{
    int Lpad, slice_rows, pass_size, npass, slice_bs, slices;
    if (T != 16 && T != 1) return -1;
    if (kv_len < 1 || kv_len > 2048) return -1;
    if (T == 1) {
        Lpad = 2048;
        slice_rows = 1;
    } else {
        Lpad = s600_own_softmax_pad_len(kv_len);
        if (!Lpad) return -1;
        if (Lpad <= 512) slice_rows = 16;
        else if (Lpad == 1024) slice_rows = 8;
        else slice_rows = 4;
    }
    slices = T / slice_rows;
    slice_bs = slice_rows * Lpad * 4;
    pass_size = slice_bs < 16384 ? slice_bs : 16384;
    npass = slice_bs / pass_size;
    if (Lpad_out) *Lpad_out = Lpad;
    if (slice_rows_out) *slice_rows_out = slice_rows;
    if (pass_out) *pass_out = pass_size;
    if (npass_out) *npass_out = npass;
    if (slice_bs_out) *slice_bs_out = slice_bs;
    if (slices_out) *slices_out = slices;
    return 0;
}

int s600_own_softmax_lpad(int T, int kv_len)
{
    int Lpad;
    if (own_sm_geom2(T, kv_len, &Lpad, NULL, NULL, NULL, NULL, NULL) != 0)
        return 0;
    return Lpad;
}

int s600_own_softmax_slices(int T, int kv_len)
{
    int slices;
    if (own_sm_geom2(T, kv_len, NULL, NULL, NULL, NULL, NULL, &slices) != 0)
        return 0;
    return slices;
}

size_t s600_own_softmax_bufsize(int T, int kv_len)
{
    int Lpad;
    if (own_sm_geom2(T, kv_len, &Lpad, NULL, NULL, NULL, NULL, NULL) != 0)
        return 0;
    return (size_t)T * (size_t)Lpad * 4u;
}

size_t s600_own_softmax_slice_bufsize(int T, int kv_len)
{
    int sbs;
    if (own_sm_geom2(T, kv_len, NULL, NULL, NULL, NULL, &sbs, NULL) != 0)
        return 0;
    return (size_t)sbs;
}

int s600_own_softmax_fill_param(void *param_dev, int T, int kv_len, int past,
                                int row_base)
{
    int Lpad, slice_rows, pass_size, npass, p;
    uint8_t *base = (uint8_t *)param_dev;
    if (!base || past < 0 || row_base < 0) return -1;
    if (own_sm_geom2(T, kv_len, &Lpad, &slice_rows, &pass_size, &npass, NULL,
                     NULL) != 0)
        return -1;
    if (row_base + slice_rows > T) return -1;
    if (kv_len < T || past > kv_len - T) return -1;
    {
        int rows_per_pass = pass_size / (Lpad * 4);
        if (rows_per_pass < 1) return -1;
        for (p = 0; p < npass; ++p) {
            uint32_t h = ((uint32_t)(kv_len - 1) << 16) |
                         ((uint32_t)(past + row_base + p * rows_per_pass) &
                          0xFFFFu);
            memcpy(base + (size_t)p * (size_t)pass_size +
                       (size_t)(pass_size - 1024), &h, 4);
        }
    }
    return 0;
}

struct own_sm_cache {
    int ready;
    uint8_t *img;
    s600_kernel_t k;
};
static struct own_sm_cache g_sm_cache[8];
static pthread_mutex_t g_sm_mu = PTHREAD_MUTEX_INITIALIZER;

static int own_sm_idx(int T, int kv_len)
{
    int Lpad = (T == 1) ? 2048 : s600_own_softmax_pad_len(kv_len);
    if (T == 1) return 5;
    if (Lpad == 256) return 0;
    if (Lpad == 512) return 1;
    if (Lpad == 1024) return 2;
    if (Lpad == 2048) return 3;
    return -1;
}

static const struct own_sm_cache *own_sm_get_kernel(int T, int kv_len)
{
    int idx = own_sm_idx(T, kv_len);
    if (idx < 0) return NULL;
    pthread_mutex_lock(&g_sm_mu);
    if (!g_sm_cache[idx].ready) {
        uint8_t *img = (uint8_t *)calloc(1, S600_VPU_IMAGE_LEN);
        int rc;
        if (!img) { pthread_mutex_unlock(&g_sm_mu); return NULL; }
        rc = s600_own_softmax_make(T, kv_len, &g_sm_cache[idx].k, img);
        if (rc != 0) {
            free(img);
            pthread_mutex_unlock(&g_sm_mu);
            return NULL;
        }
        g_sm_cache[idx].img = img;
        g_sm_cache[idx].ready = 1;
    }
    pthread_mutex_unlock(&g_sm_mu);
    return &g_sm_cache[idx];
}

int s600_own_softmax_run(s600_ctx *ctx, const void *scores_dev,
                         void *probs_dev, void *param_dev,
                         int T, int kv_len, int past, double *task_us)
{
    const struct own_sm_cache *c;
    int Lpad, slice_rows, slice_bs, slices, s;
    double total = 0.0, us = 0.0;
    if (!ctx || !scores_dev || !probs_dev || !param_dev) return -1;
    if (own_sm_geom2(T, kv_len, &Lpad, &slice_rows, NULL, NULL, &slice_bs,
                     &slices) != 0)
        return -1;
    c = own_sm_get_kernel(T, kv_len);
    if (!c) return -1;
    for (s = 0; s < slices; ++s) {
        int row_base = s * slice_rows;
        const void *ins[2];
        int rc;
        if (s600_own_softmax_fill_param(param_dev, T, kv_len, past,
                                        row_base) != 0)
            return -1;
        ins[0] = param_dev;
        ins[1] = (const uint8_t *)scores_dev +
                 (size_t)row_base * (size_t)Lpad * 4u;
        rc = s600_run(ctx, &c->k, ins, 2,
                      (uint8_t *)probs_dev +
                      (size_t)row_base * (size_t)Lpad * 4u,
                      (size_t)slice_bs, &us);
        if (rc != 0) return -1;
        total += us;
    }
    if (task_us) *task_us = total;
    return 0;
}

static pthread_mutex_t g_sm_run_mu = PTHREAD_MUTEX_INITIALIZER;
static s600_ctx *g_sm_ctx;
static void *g_sm_param;
static size_t g_sm_param_cap;

int s600_own_softmax_f32(const void *scores_dev, void *probs_dev,
                         int T, int kv_len, int past)
{
    size_t sbs;
    int rc = -1;
    if (!scores_dev || !probs_dev) return -1;
    sbs = s600_own_softmax_slice_bufsize(T, kv_len);
    if (!sbs) return -1;
    pthread_mutex_lock(&g_sm_run_mu);
    if (!g_sm_ctx) g_sm_ctx = s600_open();
    if (g_sm_ctx && !g_sm_param) {
        g_sm_param = s600_mem_alloc(16u * 2048u * 4u,
                                    S600_MEM_FLAG_NON_CACHEABLE,
                                    S600_MEM_CAT_USER);
        g_sm_param_cap = 16u * 2048u * 4u;
    }
    if (g_sm_ctx && g_sm_param && sbs <= g_sm_param_cap) {
        rc = s600_own_softmax_run(g_sm_ctx, scores_dev, probs_dev, g_sm_param,
                                  T, kv_len, past, NULL);
    }
    pthread_mutex_unlock(&g_sm_run_mu);
    return rc;
}
