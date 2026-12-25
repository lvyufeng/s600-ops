/* test_tae_w8_lmhead.c -- w8 per-channel scaled compact lm_head (K=N big). */
#include "s600ops.h"
#include "s600tae.h"
#include <hb_bpu_mem.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    const int K = 1024, N = 151936;
    size_t bn = (size_t)K * N;
    int8_t *b = (int8_t *)malloc(bn);
    int8_t *a = (int8_t *)malloc(K);
    float *sc = (float *)malloc((size_t)N * sizeof(float));
    float *out = (float *)malloc((size_t)N * sizeof(float));
    if (!b || !a || !sc || !out)
        return 2;
    for (size_t i = 0; i < bn; ++i)
        b[i] = (int8_t)((int)((i * 37 + 11) % 17) - 8);
    for (int i = 0; i < K; ++i)
        a[i] = (int8_t)((int)((i * 13 + 5) % 17) - 8);
    for (int n = 0; n < N; ++n)
        sc[n] = (float)(1u << (n % 3)) * 0.5f;
    int8_t *bdev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(bn, BPU_CACHEABLE);
    if (!bdev)
        return 2;
    memcpy(bdev, b, bn);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bdev, (uint64_t)bn,
                           BPU_MEM_CLEAN);
    s600_ctx *ctx = s600_open();
    if (!ctx)
        return 2;
    s600_tae_mm_w8_weight_t *w = NULL;
    int fail = 0;
    if (s600_tae_mm_w8_weight_bind_scaled(K, N, bdev, sc, &w) != 0 || !w) {
        printf("lm_head scaled bind FAIL\n");
        fail = 1;
    } else {
        const s600_kernel_t *k1 = s600_tae_mm_w8_weight_kernel(w, 1);
        const s600_kernel_t *k16 = s600_tae_mm_w8_weight_kernel(w, 16);
        double t = 0.0;
        if (s600_tae_mm_w8_f32out(ctx, 1, K, N, a, w, out, &t) != 0) {
            printf("lm_head scaled run FAIL\n");
            fail = 1;
        } else {
            double maxd = 0.0, reln = 0.0, reld = 0.0;
            for (int n = 0; n < N; ++n) {
                double raw = 0.0;
                for (int k = 0; k < K; ++k)
                    raw += (double)a[k] * (double)b[(size_t)k * N + n];
                double want = raw * (double)sc[n];
                double d = fabs((double)out[n] - want);
                if (d > maxd)
                    maxd = d;
                reln += d * d;
                reld += want * want;
            }
            double rel = sqrt(reln / (reld + 1e-30));
            printf("lm_head w8 scaled: img1=%zu img16=%zu t=%.3fms "
                   "maxdiff=%.3e relL2=%.3e %s\n",
                   k1 ? k1->image_len : 0, k16 ? k16->image_len : 0,
                   t / 1e3, maxd, rel, (maxd == 0.0) ? "OK" : "FAIL");
            if (maxd != 0.0)
                fail = 1;
        }
        s600_tae_mm_w8_weight_free(w);
    }
    s600_close(ctx);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bdev);
    free(b); free(a); free(sc); free(out);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
