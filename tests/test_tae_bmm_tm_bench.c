/* bench token-major prefill QK/PV (host-quant stage) + host byte counts. */
#include "s600ops.h"
#include "s600tae.h"
#include <hb_bpu_mem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int run(int M, int L, int Lpad, int iters)
{
    size_t qn = (size_t)M * 16 * 128, kn = (size_t)L * 8 * 128;
    uint16_t *q = malloc(qn * 2), *k = malloc(kn * 2), *v = malloc(kn * 2);
    float *p = calloc((size_t)16 * M * Lpad, 4);
    float *sc = calloc((size_t)16 * M * Lpad, 4);
    float *out = calloc((size_t)16 * M * 128, 4);
    for (size_t i = 0; i < qn; ++i) q[i] = 0x3800;
    for (size_t i = 0; i < kn; ++i) { k[i] = 0x3800; v[i] = 0x3800; }
    for (size_t i = 0; i < (size_t)16 * M * L; ++i) p[i] = 1.0f / (float)L;
    void *qd = (void *)(uintptr_t)hb_bpu_mem_alloc(qn * 2, BPU_CACHEABLE);
    void *kd = (void *)(uintptr_t)hb_bpu_mem_alloc(kn * 2, BPU_CACHEABLE);
    void *vd = (void *)(uintptr_t)hb_bpu_mem_alloc(kn * 2, BPU_CACHEABLE);
    memcpy(qd, q, qn * 2); memcpy(kd, k, kn * 2); memcpy(vd, v, kn * 2);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)qd, qn * 2, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)kd, kn * 2, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)vd, kn * 2, BPU_MEM_CLEAN);
    s600_ctx *ctx = s600_open();
    if (!ctx) return 1;
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i)
        s600_tae_bmm_qk_gqa_tm_pad(ctx, M, L, Lpad, qd, kd, 1, 1, 0.088388f,
                                   sc, 0);
    double tq = (now_ms() - t0) / iters;
    t0 = now_ms();
    for (int i = 0; i < iters; ++i)
        s600_tae_bmm_pv_gqa_tm_pad(ctx, M, L, Lpad, p, 0, vd, 1, out, NULL, 0);
    double tp = (now_ms() - t0) / iters;
    /* host bytes read/written by the host quantizer/combine */
    double qk_read = (double)qn * 2 + (double)kn * 2;
    double qk_write = (double)16 * M * L * 4;
    double pv_read = (double)16 * M * L * 4 + (double)kn * 2;
    double pv_write = (double)16 * M * 128 * 4;
    printf("M=%2d L=%3d Lpad=%4d QK %6.1f us (host r/w %.0fKB/%.0fKB)  "
           "PV %6.1f us (host r/w %.0fKB/%.0fKB)  QK+PV %6.1f us\n",
           M, L, Lpad, tq * 1e3, (qk_read + qk_write) / 1024.0,
           qk_write / 1024.0, tp * 1e3, (pv_read + pv_write) / 1024.0,
           pv_write / 1024.0, (tq + tp) * 1e3);
    (void)qk_write;
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)qd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)kd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vd);
    s600_close(ctx);
    free(q); free(k); free(v); free(p); free(sc); free(out);
    return 0;
}

int main(void)
{
    run(16, 16, 64, 10);
    run(16, 128, 128, 10);
    run(16, 256, 256, 10);
    return 0;
}
