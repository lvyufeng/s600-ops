/* test_tae_w8_proj_quant.c -- end-to-end w8 single projection with device
 * own_quant (f16 -> dense int8 A + scale) -> TAE w8 compact scaled kernel.
 *   fixed path:  quant(fixed=1) -> weight_prepare_f16_scaled_ascale -> run_dev
 *   dyn path  :  quant(fixed=0) -> weight_prepare_f16_scaled -> run_dev ->
 *               w8_scale_f32(a_scale)
 */
#include "s600ops.h"
#include "s600tae.h"
#include "s600own_quant.h"
#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float frand(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    return ((float)((*s >> 8) & 0xffff) / 32768.0f) - 1.0f;
}

static uint16_t f2h(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = (x >> 13) & 0x3ffu;
    if (e <= 0)
        return (uint16_t)sign;
    if (e >= 31)
        return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}

static float h2f(uint16_t h)
{
    _Float16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

int main(void)
{
    const int K = 1024, N = 1024;
    uint16_t *w = malloc((size_t)K * N * 2);
    uint16_t *a = malloc((size_t)K * 2);
    float *ref = malloc((size_t)N * 4);
    int8_t *ai = malloc((size_t)K);
    unsigned seed = 1234;
    for (size_t i = 0; i < (size_t)K * N; ++i)
        w[i] = f2h(frand(&seed) * 0.08f);
    for (int i = 0; i < K; ++i)
        a[i] = f2h(frand(&seed) * 1.5f);
    float amax = 0.0f;
    for (int i = 0; i < K; ++i) {
        float x = h2f(a[i]);
        if (fabsf(x) > amax)
            amax = fabsf(x);
    }
    float a_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    for (int i = 0; i < K; ++i) {
        float v = h2f(a[i]) / a_scale;
        int q = (int)lrintf(v);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        ai[i] = (int8_t)q;
    }
    for (int n = 0; n < N; ++n) {
        double s = 0.0;
        for (int k = 0; k < K; ++k)
            s += (double)h2f(a[k]) * (double)h2f(w[(size_t)k * N + n]);
        ref[n] = (float)s;
    }
    s600_ctx *ctx = s600_open();
    if (!ctx)
        return 2;
    size_t inb = s600_own_quant_in_bytes(1, K);
    size_t outb = s600_own_quant_out_bytes(1, K);
    void *xdev = (void *)(uintptr_t)hb_bpu_mem_alloc(
        (uint64_t)(inb > (size_t)K * 2 ? inb : (size_t)K * 2), BPU_CACHEABLE);
    int8_t *a8dev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(outb, BPU_CACHEABLE);
    float *sdev = (float *)(uintptr_t)hb_bpu_mem_alloc(4, BPU_CACHEABLE);
    float *cdev = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)N * 4,
                                                       BPU_CACHEABLE);
    memset(xdev, 0, inb > (size_t)K * 2 ? inb : (size_t)K * 2);
    memcpy(xdev, a, (size_t)K * 2);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)xdev,
                           (uint64_t)(inb > (size_t)K * 2 ? inb : (size_t)K * 2),
                           BPU_MEM_CLEAN);
    int fail = 0;
    double maxd = 0.0, reln = 0.0, reld = 0.0, tq = 0.0, tk = 0.0;
    double qscale = 0.0;

    /* ---- fixed path ---- */
    s600_tae_mm_w8_weight_t *wf = NULL;
    if (s600_tae_mm_w8_weight_prepare_f16_scaled_ascale(K, N, w, 0, a_scale,
                                                        &wf) != 0 || !wf) {
        printf("fixed prepare FAIL\n");
        return 1;
    }
    int okq = 0;
    for (int tries = 0; tries < 4 && !okq; ++tries) {
        int rc = s600_own_quant_f16(ctx, 1, K, 1, a_scale, xdev, a8dev, NULL,
                                    &tq);
        if (rc != 0)
            continue;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a8dev, (uint64_t)K,
                               BPU_MEM_INVALIDATE);
        int diffs = 0;
        for (int i = 0; i < K; ++i) {
            int d = (int)a8dev[i] - (int)ai[i];
            if (d < 0) d = -d;
            if (d > diffs) diffs = d;
        }
        okq = (diffs <= 1);
    }
    printf("fixed quant: qmaxdiff<=1 %s us=%.1f\n", okq ? "OK" : "FAIL", tq);
    if (!okq)
        fail = 1;
    double t = 0.0;
    if (s600_tae_mm_w8_run_dev(ctx, 1, K, N, a8dev, wf, cdev, 0ull, 1ull << 2,
                               &t) != 0) {
        printf("fixed run_dev FAIL\n");
        fail = 1;
    } else {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)cdev, (uint64_t)N * 4,
                               BPU_MEM_INVALIDATE);
        for (int n = 0; n < N; ++n) {
            double d = fabs((double)cdev[n] - (double)ref[n]);
            if (d > maxd) maxd = d;
            reln += d * d; reld += (double)ref[n] * ref[n];
        }
        double rel = sqrt(reln / (reld + 1e-30));
        printf("fixed e2e: q=%.1fus kernel=%.3fms relL2=%.3e maxabs=%.3e %s\n",
               tq, t / 1000.0, rel, maxd, rel < 2e-2 ? "OK" : "FAIL");
        if (rel >= 2e-2)
            fail = 1;
    }
    s600_tae_mm_w8_weight_free(wf);

    /* ---- dyn per-row path ---- */
    s600_tae_mm_w8_weight_t *wd = NULL;
    if (s600_tae_mm_w8_weight_prepare_f16_scaled(K, N, w, 0, &wd) != 0 || !wd) {
        printf("dyn prepare FAIL\n");
        return 1;
    }
    double maxd2 = 0.0, reln2 = 0.0, reld2 = 0.0, tq2 = 0.0, tk2 = 0.0;
    int okq2 = 0;
    for (int tries = 0; tries < 4 && !okq2; ++tries) {
        memset(sdev, 0, 4);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sdev, 4, BPU_MEM_CLEAN);
        int rc = s600_own_quant_f16(ctx, 1, K, 0, 0.0f, xdev, a8dev, sdev, &tq2);
        if (rc != 0)
            continue;
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)sdev, 4, BPU_MEM_INVALIDATE);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)a8dev, (uint64_t)K,
                               BPU_MEM_INVALIDATE);
        qscale = sdev[0];
        int diffs = 0;
        for (int i = 0; i < K; ++i) {
            int d = (int)a8dev[i] - (int)ai[i];
            if (d < 0) d = -d;
            if (d > diffs) diffs = d;
        }
        double srel = fabs(qscale - a_scale) / (a_scale + 1e-30);
        okq2 = (diffs <= 1 && srel < 1e-5);
    }
    printf("dyn quant: qmaxdiff<=1 & scale=%.6g (ref %.6g) %s us=%.1f\n",
           qscale, a_scale, okq2 ? "OK" : "FAIL", tq2);
    if (!okq2)
        fail = 1;
    double t2 = 0.0;
    if (s600_tae_mm_w8_run_dev(ctx, 1, K, N, a8dev, wd, cdev, 0ull, 1ull << 2,
                               &t2) != 0) {
        printf("dyn run_dev FAIL\n");
        fail = 1;
    } else {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)cdev, (uint64_t)N * 4,
                               BPU_MEM_INVALIDATE);
        float sc = (float)qscale;
        for (int n = 0; n < N; ++n) {
            double got = (double)cdev[n] * sc;
            double d = fabs(got - (double)ref[n]);
            if (d > maxd2) maxd2 = d;
            reln2 += d * d; reld2 += (double)ref[n] * ref[n];
        }
        double rel2 = sqrt(reln2 / (reld2 + 1e-30));
        printf("dyn e2e: q=%.1fus kernel=%.3fms relL2=%.3e maxabs=%.3e %s\n",
               tq2, t2 / 1000.0, rel2, maxd2, rel2 < 2e-2 ? "OK" : "FAIL");
        if (rel2 >= 2e-2)
            fail = 1;
    }
    (void)tk; (void)tk2;
    s600_tae_mm_w8_weight_free(wd);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)xdev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)a8dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)sdev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)cdev);
    s600_close(ctx);
    free(w); free(a); free(ref); free(ai);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
