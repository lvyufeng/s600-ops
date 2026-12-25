#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int s600_own_softmax_available(void) { return 1; }

/* Geometry for one (T, kv_len) in the legacy single-head API:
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

/* Fill per-16KiB-pass headers for `rows` rows starting at row_base.
 * Row index is flattened [head][token] so the causal token of a pass is
 * (row_base + pass*rows_per_pass) % Ttokens; Ttokens is 16 (prefill) or
 * 1 (decode).  For Ttokens=1 the kernel's row_local is clamped by the
 * kv_len-1 header field, so every row allows all keys. */
static int own_sm_fill_rows(void *param, int Ttokens, int kv_len, int past,
                            int row_base, int rows, int Lpad)
{
    uint8_t *base = (uint8_t *)param;
    int row_bytes = Lpad * 4;
    int full_bs = rows * row_bytes;
    int pass_size = full_bs < 16384 ? full_bs : 16384;
    int rows_per_pass, npass, p;
    if (!base || past < 0 || row_base < 0 || rows <= 0) return -1;
    if (Lpad < 256 || (Lpad & (Lpad - 1)) || Lpad > 2048) return -1;
    if (full_bs % pass_size != 0) return -1;
    rows_per_pass = pass_size / row_bytes;
    if (rows_per_pass < 1) return -1;
    npass = full_bs / pass_size;
    for (p = 0; p < npass; ++p) {
        int token_base = (row_base + p * rows_per_pass) % Ttokens;
        uint32_t h = ((uint32_t)(kv_len - 1) << 16) |
                     ((uint32_t)(past + token_base) & 0xFFFFu);
        memcpy(base + (size_t)p * (size_t)pass_size +
                   (size_t)(pass_size - 1024), &h, 4);
    }
    return 0;
}

int s600_own_softmax_fill_param(void *param_dev, int T, int kv_len, int past,
                                int row_base)
{
    int Lpad, slice_rows;
    if (!param_dev || past < 0 || row_base < 0) return -1;
    if (own_sm_geom2(T, kv_len, &Lpad, &slice_rows, NULL, NULL, NULL, NULL) !=
        0)
        return -1;
    if (row_base + slice_rows > T) return -1;
    if (kv_len < T || past > kv_len - T) return -1;
    return own_sm_fill_rows(param_dev, T, kv_len, past, row_base, slice_rows,
                            Lpad);
}

struct own_sm_cache {
    int ready;
    uint8_t *img;
    s600_kernel_t k;
};
static struct own_sm_cache g_sm_cache[8];
static struct own_sm_cache g_sm_bcache[16];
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

static void own_sm_make_from_prog(const own_sm_prog_t *p, s600_kernel_t *out,
                                  uint8_t *img)
{
    memset(img, 0, S600_VPU_IMAGE_LEN);
    memcpy(img, p->image, p->image_len);
    memset(out, 0, sizeof(*out));
    out->name = p->name;
    out->blob = p->blob;
    out->blob_len = p->blob_len;
    out->image = img;
    out->image_len = p->image_len;
    out->bufs = p->bufs;
    out->nbufs = p->nbufs;
    out->patches = p->patches;
    out->npatches = p->npatches;
    out->reloc = p->reloc;
    out->nreloc = p->nreloc;
}

static const struct own_sm_cache *own_sm_get_kernel(int T, int kv_len)
{
    int idx = own_sm_idx(T, kv_len);
    if (idx < 0) return NULL;
    pthread_mutex_lock(&g_sm_mu);
    if (!g_sm_cache[idx].ready) {
        int Lpad = (T == 1) ? 2048 : s600_own_softmax_pad_len(kv_len);
        const own_sm_prog_t *p = own_sm_pick(T, Lpad);
        uint8_t *img;
        if (!p) { pthread_mutex_unlock(&g_sm_mu); return NULL; }
        img = (uint8_t *)calloc(1, S600_VPU_IMAGE_LEN);
        if (!img) { pthread_mutex_unlock(&g_sm_mu); return NULL; }
        own_sm_make_from_prog(p, &g_sm_cache[idx].k, img);
        g_sm_cache[idx].img = img;
        g_sm_cache[idx].ready = 1;
    }
    pthread_mutex_unlock(&g_sm_mu);
    return &g_sm_cache[idx];
}

static const struct own_sm_cache *own_sm_get_batch_kernel(int Lpad, size_t bs)
{
    const own_sm_prog_t *p = own_sm_pick_bs(Lpad, bs, 0);
    ptrdiff_t pi;
    if (!p) return NULL;
    pi = p - own_sm_progs;
    if (pi < 0 || pi >= (ptrdiff_t)(sizeof(g_sm_bcache) /
                                    sizeof(g_sm_bcache[0])))
        return NULL;
    pthread_mutex_lock(&g_sm_mu);
    if (!g_sm_bcache[pi].ready) {
        uint8_t *img = (uint8_t *)calloc(1, S600_VPU_IMAGE_LEN);
        if (!img) { pthread_mutex_unlock(&g_sm_mu); return NULL; }
        own_sm_make_from_prog(p, &g_sm_bcache[pi].k, img);
        g_sm_bcache[pi].img = img;
        g_sm_bcache[pi].ready = 1;
    }
    pthread_mutex_unlock(&g_sm_mu);
    return &g_sm_bcache[pi];
}

static struct own_sm_cache g_sm_bcache_i8[16];

static const struct own_sm_cache *own_sm_get_batch_kernel_i8(int Lpad, size_t bs)
{
    const own_sm_prog_t *p = own_sm_pick_bs(Lpad, bs, 1);
    ptrdiff_t pi;
    if (!p) return NULL;
    pi = p - own_sm_progs;
    if (pi < 0 || pi >= (ptrdiff_t)(sizeof(g_sm_bcache_i8) /
                                    sizeof(g_sm_bcache_i8[0])))
        return NULL;
    pthread_mutex_lock(&g_sm_mu);
    if (!g_sm_bcache_i8[pi].ready) {
        uint8_t *img = (uint8_t *)calloc(1, S600_VPU_IMAGE_LEN);
        if (!img) { pthread_mutex_unlock(&g_sm_mu); return NULL; }
        own_sm_make_from_prog(p, &g_sm_bcache_i8[pi].k, img);
        g_sm_bcache_i8[pi].img = img;
        g_sm_bcache_i8[pi].ready = 1;
    }
    pthread_mutex_unlock(&g_sm_mu);
    return &g_sm_bcache_i8[pi];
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

/* ---------------- head-batched API (layout [H, T, Lpad]) ---------------- */

struct own_sm_task {
    int row_base, rows, bs;
};

/* Lpad for the head-batched API.  T=16 uses next_pow2(max(256,kv_len)).
 * T=1 H=16 (decode) also uses pad_len(kv_len) so the 16 head rows are one
 * 16/32/64 KiB task for L<=1024; L>1024 uses 2048.  T=1 other H falls back
 * to the legacy per-head kernel with Lpad=2048. */
int s600_own_softmax_heads_lpad(int T, int H, int kv_len)
{
    if ((T != 16 && T != 1) || H < 1 || kv_len < 1 || kv_len > 2048) return 0;
    if (T == 1 && H != 16) return 2048;
    return s600_own_softmax_pad_len(kv_len);
}

/* Plan for H=16 heads.  Every task starts at a row multiple of the 16 KiB
 * pass row count (rows_per_pass) and is <= 96 KiB (6 passes; the largest
 * packed bucket that is reliable for this kernel; 128 KiB buckets fail). */
static int own_sm_batch_plan(int T, int H, int kv_len, struct own_sm_task *t,
                             int max_tasks)
{
    int Lpad = s600_own_softmax_heads_lpad(T, H, kv_len);
    int n = 0, row = 0, i;
    if (H != 16 || (T != 16 && T != 1) || kv_len < 1 || kv_len > 2048 ||
        !Lpad)
        return -1;
    if (T == 16 && Lpad == 256) {
        static const int rows[3] = {96, 96, 64};
        static const int bss[3] = {98304, 98304, 65536};
        for (i = 0; i < 3; ++i) {
            if (n >= max_tasks) return -1;
            t[n].row_base = row; t[n].rows = rows[i]; t[n].bs = bss[i];
            row += rows[i]; ++n;
        }
    } else if (T == 16 && Lpad == 512) {
        for (i = 0; i < 5; ++i) {
            if (n >= max_tasks) return -1;
            t[n].row_base = row; t[n].rows = 48; t[n].bs = 98304;
            row += 48; ++n;
        }
        if (n >= max_tasks) return -1;
        t[n].row_base = row; t[n].rows = 16; t[n].bs = 32768;
        row += 16; ++n;
    } else if (T == 16 && Lpad == 1024) {
        for (i = 0; i < 10; ++i) {
            if (n >= max_tasks) return -1;
            t[n].row_base = row; t[n].rows = 24; t[n].bs = 98304;
            row += 24; ++n;
        }
        if (n >= max_tasks) return -1;
        t[n].row_base = row; t[n].rows = 16; t[n].bs = 65536;
        row += 16; ++n;
    } else if (T == 16 && Lpad == 2048) {
        for (i = 0; i < 21; ++i) {
            if (n >= max_tasks) return -1;
            t[n].row_base = row; t[n].rows = 12; t[n].bs = 98304;
            row += 12; ++n;
        }
        if (n >= max_tasks) return -1;
        t[n].row_base = row; t[n].rows = 4; t[n].bs = 32768;
        row += 4; ++n;
    } else if (T == 1 && Lpad == 256) {
        if (n >= max_tasks) return -1;
        t[n].row_base = 0; t[n].rows = 16; t[n].bs = 16384; row = 16; ++n;
    } else if (T == 1 && Lpad == 512) {
        if (n >= max_tasks) return -1;
        t[n].row_base = 0; t[n].rows = 16; t[n].bs = 32768; row = 16; ++n;
    } else if (T == 1 && Lpad == 1024) {
        if (n >= max_tasks) return -1;
        t[n].row_base = 0; t[n].rows = 16; t[n].bs = 65536; row = 16; ++n;
    } else if (T == 1 && Lpad == 2048) {
        if (n >= max_tasks) return -1;
        t[n].row_base = 0; t[n].rows = 12; t[n].bs = 98304; row = 12; ++n;
        if (n >= max_tasks) return -1;
        t[n].row_base = 12; t[n].rows = 4; t[n].bs = 32768; row = 16; ++n;
    } else {
        return -1;
    }
    return row == H * T ? n : -1;
}

size_t s600_own_softmax_heads_bufsize(int T, int H, int kv_len)
{
    int Lpad = s600_own_softmax_heads_lpad(T, H, kv_len);
    if (!Lpad) return 0;
    return (size_t)H * (size_t)T * (size_t)Lpad * 4u;
}

size_t s600_own_softmax_heads_slice_bufsize(int T, int H, int kv_len)
{
    if (H == 16 && (T == 16 || T == 1) && kv_len >= 1 && kv_len <= 2048)
        return 98304u;
    return s600_own_softmax_slice_bufsize(T, kv_len);
}

int s600_own_softmax_heads_slices(int T, int H, int kv_len)
{
    struct own_sm_task tasks[32];
    int n;
    if (H == 16) {
        n = own_sm_batch_plan(T, H, kv_len, tasks, 32);
        return n > 0 ? n : 0;
    }
    {
        int per = s600_own_softmax_slices(T, kv_len);
        if (per <= 0 || H < 1) return 0;
        return H * per;
    }
}

int s600_own_softmax_heads_run(s600_ctx *ctx, const void *scores_dev,
                               void *probs_dev, void *param_dev,
                               int T, int H, int kv_len, int past,
                               double *task_us)
{
    int Lpad = s600_own_softmax_heads_lpad(T, H, kv_len);
    double total = 0.0;
    if (!ctx || !scores_dev || !probs_dev || !param_dev) return -1;
    if ((T != 16 && T != 1) || H < 1 || !Lpad || kv_len > 2048) return -1;
    if (past < 0 || kv_len < T || past > kv_len - T) return -1;
    if (H == 16) {
        struct own_sm_task tasks[32];
        int n = own_sm_batch_plan(T, H, kv_len, tasks, 32);
        int i;
        if (n <= 0) return -1;
        for (i = 0; i < n; ++i) {
            const struct own_sm_cache *c;
            const void *ins[2];
            double us = 0.0;
            int rc;
            if (own_sm_fill_rows(param_dev, T, kv_len, past,
                                 tasks[i].row_base, tasks[i].rows,
                                 Lpad) != 0)
                return -1;
            c = own_sm_get_batch_kernel(Lpad, (size_t)tasks[i].bs);
            if (!c) return -1;
            ins[0] = param_dev;
            ins[1] = (const uint8_t *)scores_dev +
                     (size_t)tasks[i].row_base * (size_t)Lpad * 4u;
            rc = s600_run(ctx, &c->k, ins, 2,
                          (uint8_t *)probs_dev +
                              (size_t)tasks[i].row_base * (size_t)Lpad * 4u,
                          (size_t)tasks[i].bs, &us);
            if (rc != 0) return -1;
            total += us;
        }
        if (task_us) *task_us = total;
        return 0;
    }
    /* generic fallback: per-head (legacy Lpad: T=1 -> 2048) */
    {
        int h;
        int lpad = (T == 1) ? 2048 : s600_own_softmax_pad_len(kv_len);
        for (h = 0; h < H; ++h) {
            double us = 0.0;
            int rc = s600_own_softmax_run(
                ctx,
                (const uint8_t *)scores_dev +
                    (size_t)h * (size_t)T * (size_t)lpad * 4u,
                (uint8_t *)probs_dev +
                    (size_t)h * (size_t)T * (size_t)lpad * 4u,
                param_dev, T, kv_len, past, &us);
            if (rc != 0) return -1;
            total += us;
        }
    }
    if (task_us) *task_us = total;
    return 0;
}

/* 2-term per-row int8 probs, block-sparse (Lpad=256 only).
 * Output block per row (row stride Lpad*4 = 1024B):
 *   +0    hi dense int8 [0..255]
 *   +256  s_row f32 repeated (read word0)
 *   +512  lo dense int8 [0..255]
 *   +768  unused
 * Reconstruction: prob ~= s_row * (256*hi + lo).
 * Supports T=16 (kv<=256, plan 96+96+64 rows) and T=1 (kv<=256, 16 rows). */
int s600_own_softmax_heads_i8_run(s600_ctx *ctx, const void *scores_dev,
                                  void *probs_i8_dev, void *param_dev,
                                  int T, int H, int kv_len, int past,
                                  double *task_us)
{
    int Lpad = s600_own_softmax_heads_lpad(T, H, kv_len);
    double total = 0.0;
    struct own_sm_task tasks[32];
    int n, i;
    if (!ctx || !scores_dev || !probs_i8_dev || !param_dev) return -1;
    if (H != 16 || (T != 16 && T != 1) || Lpad != 256) return -1;
    if (past < 0 || kv_len < T || past > kv_len - T) return -1;
    n = own_sm_batch_plan(T, H, kv_len, tasks, 32);
    if (n <= 0) return -1;
    for (i = 0; i < n; ++i) {
        const struct own_sm_cache *c;
        const void *ins[2];
        double us = 0.0;
        int rc;
        if (own_sm_fill_rows(param_dev, T, kv_len, past, tasks[i].row_base,
                             tasks[i].rows, Lpad) != 0)
            return -1;
        c = own_sm_get_batch_kernel_i8(Lpad, (size_t)tasks[i].bs);
        if (!c) return -1;
        ins[0] = param_dev;
        ins[1] = (const uint8_t *)scores_dev +
                 (size_t)tasks[i].row_base * (size_t)Lpad * 4u;
        rc = s600_run(ctx, &c->k, ins, 2,
                      (uint8_t *)probs_i8_dev +
                          (size_t)tasks[i].row_base * (size_t)Lpad * 4u,
                      (size_t)tasks[i].bs, &us);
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

static int own_sm_ensure_ctx(void)
{
    if (!g_sm_ctx) g_sm_ctx = s600_open();
    if (g_sm_ctx && !g_sm_param) {
        g_sm_param = s600_mem_alloc(16u * 2048u * 4u,
                                    S600_MEM_FLAG_NON_CACHEABLE,
                                    S600_MEM_CAT_USER);
        g_sm_param_cap = 16u * 2048u * 4u;
    }
    return (g_sm_ctx && g_sm_param) ? 0 : -1;
}

int s600_own_softmax_f32(const void *scores_dev, void *probs_dev,
                         int T, int kv_len, int past)
{
    size_t sbs;
    int rc = -1;
    if (!scores_dev || !probs_dev) return -1;
    sbs = s600_own_softmax_slice_bufsize(T, kv_len);
    if (!sbs) return -1;
    pthread_mutex_lock(&g_sm_run_mu);
    if (own_sm_ensure_ctx() == 0 && sbs <= g_sm_param_cap)
        rc = s600_own_softmax_run(g_sm_ctx, scores_dev, probs_dev, g_sm_param,
                                  T, kv_len, past, NULL);
    pthread_mutex_unlock(&g_sm_run_mu);
    return rc;
}

int s600_own_softmax_heads_f32(const void *scores_dev, void *probs_dev,
                               int T, int H, int kv_len, int past)
{
    size_t sbs;
    int rc = -1;
    if (!scores_dev || !probs_dev) return -1;
    sbs = s600_own_softmax_heads_slice_bufsize(T, H, kv_len);
    if (!sbs) return -1;
    pthread_mutex_lock(&g_sm_run_mu);
    if (own_sm_ensure_ctx() == 0 && sbs <= g_sm_param_cap)
        rc = s600_own_softmax_heads_run(g_sm_ctx, scores_dev, probs_dev,
                                        g_sm_param, T, H, kv_len, past, NULL);
    pthread_mutex_unlock(&g_sm_run_mu);
    return rc;
}
