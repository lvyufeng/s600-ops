/* test_tae_w8_proj.c -- w8 single projection integration prototype:
 * fixed activation scale + per-channel weight scale baked in compact kernel.
 * Mirrors the final FD path: quant device A_i8 (host stand-in here) ->
 * TAE w8 compact scaled kernel (device A/C) -> true f32 output.
 */
#include "s600ops.h"
#include "s600tae.h"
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
    /* calibration / oracle fixed activation scale (host stand-in for own_quant) */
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
    s600_tae_mm_w8_weight_t *wr = NULL;
    double maxd = 0.0, reln = 0.0, reld = 0.0;
    if (s600_tae_mm_w8_weight_prepare_f16_scaled_ascale(
            K, N, w, 0, a_scale, &wr) != 0 || !wr) {
        printf("prepare scaled_ascale FAIL\n");
        return 1;
    }
    const s600_kernel_t *kern = s600_tae_mm_w8_weight_kernel(wr, 1);
    /* device A/C path, matching the FD quant output contract */
    int8_t *adev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)K, BPU_CACHEABLE);
    float *cdev = (float *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)N * 4, BPU_CACHEABLE);
    memcpy(adev, ai, (size_t)K);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)adev, (uint64_t)K, BPU_MEM_CLEAN);
    double t = 0.0;
    if (s600_tae_mm_w8_run_dev(ctx, 1, K, N, adev, wr, cdev, 0ull, 1ull << 2,
                               &t) != 0) {
        printf("run_dev FAIL\n");
        return 1;
    }
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)cdev, (uint64_t)N * 4,
                           BPU_MEM_INVALIDATE);
    for (int n = 0; n < N; ++n) {
        double d = fabs((double)cdev[n] - (double)ref[n]);
        if (d > maxd)
            maxd = d;
        reln += d * d;
        reld += (double)ref[n] * ref[n];
    }
    double rel = sqrt(reln / (reld + 1e-30));
    printf("w8 proj M=1 K=%d N=%d a_scale=%.5g img=%zu t=%.3fms "
           "relL2=%.3e maxabs=%.3e %s\n",
           K, N, a_scale, kern ? kern->image_len : 0, t / 1000.0, rel, maxd,
           rel < 2e-2 ? "OK" : "FAIL");
    /* graph path with the same scaled kernel */
    s600_graph *g = s600_graph_create(ctx);
    size_t node = 0;
    int gf = 0;
    if (!g || s600_tae_mm_w8_graph_add_ex(g, 1, K, N, wr, adev, cdev, 0ull,
                                          1ull << 2, 0ull, &node) != 0 ||
        s600_graph_finalize(g) != 0 ||
        s600_graph_launch(g, NULL) != 0) {
        gf = 1;
    } else {
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)cdev, (uint64_t)N * 4,
                               BPU_MEM_INVALIDATE);
        double md = 0.0;
        for (int n = 0; n < N; ++n) {
            double d = fabs((double)cdev[n] - (double)ref[n]);
            if (d > md)
                md = d;
        }
        printf("w8 proj graph node=%zu maxabs=%.3e %s\n", node, md,
               md < 0.1 ? "OK" : "FAIL");
        if (md >= 0.1)
            gf = 1;
    }
    if (g)
        s600_graph_destroy(g);
    s600_tae_mm_w8_weight_free(wr);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)adev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)cdev);
    s600_close(ctx);
    free(w); free(a); free(ref); free(ai);
    if (rel >= 2e-2 || maxd > 1.0)
        gf = 1;
    printf("%s\n", gf ? "FAIL" : "PASS");
    return gf;
}
