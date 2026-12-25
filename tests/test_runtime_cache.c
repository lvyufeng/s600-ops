/* tests/test_runtime_cache.c -- session cache content-fingerprint check.
 *
 * Reproduces the pointer-reuse hazard reported for per-weight compact w8
 * kernels: a small image is changed in place (same image/blob/patches/reloc
 * addresses and lengths, different rodata q[1] contents).  A cached session
 * keyed only by pointer identity would keep running the old image; runtime
 * must detect the content change and refresh.
 *
 * Build: make bin/tests/test_runtime_cache
 */
#include "s600ops.h"
#include "s600tae.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int8_t qval(int i)
{
    return (int8_t)(((i * 37 + 11) % 17) - 8);
}

int main(void)
{
    const int K = 1024, N = 1024, M = 1;
    size_t bn = (size_t)K * N;
    int8_t *b = (int8_t *)malloc(bn);
    int8_t *a = (int8_t *)malloc((size_t)K);
    float *w_scale = (float *)malloc((size_t)N * sizeof(float));
    float *out1 = (float *)malloc((size_t)N * sizeof(float));
    float *out2 = (float *)malloc((size_t)N * sizeof(float));
    if (!b || !a || !w_scale || !out1 || !out2) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    for (size_t i = 0; i < bn; ++i)
        b[i] = qval((int)(i * 3 + 5));
    for (int k = 0; k < K; ++k)
        a[k] = qval(k * 7 + 1);
    for (int n = 0; n < N; ++n)
        w_scale[n] = 0.25f + 0.01f * (float)(n % 5);

    int8_t *bdev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(bn, BPU_CACHEABLE);
    if (!bdev) {
        fprintf(stderr, "bpu alloc failed\n");
        return 1;
    }
    memcpy(bdev, b, bn);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bdev, (uint64_t)bn,
                           BPU_MEM_CLEAN);

    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    s600_tae_mm_w8_weight_t *w = NULL;
    int rc = s600_tae_mm_w8_weight_bind_scaled(K, N, bdev, w_scale, &w);
    if (rc != 0 || !w) {
        fprintf(stderr, "bind_scaled failed rc=%d\n", rc);
        return 1;
    }
    const s600_kernel_t *kern = s600_tae_mm_w8_weight_kernel(w, M);
    if (!kern || !kern->image || kern->image_len == 0 ||
        kern->image_len > S600_SESSION_HASH_MAX) {
        fprintf(stderr, "unexpected compact kernel image_len=%zu\n",
                kern ? kern->image_len : 0);
        return 1;
    }
    printf("compact kernel image_len=%zu (hash threshold=%u)\n",
           kern->image_len, (unsigned)S600_SESSION_HASH_MAX);

    int fail = 0;
    if (s600_tae_mm_w8_f32out(ctx, M, K, N, a, w, out1, NULL) != 0) {
        fprintf(stderr, "first f32out failed\n");
        fail = 1;
    }
    /* Same kernel image address/len/blob/patches/reloc, different content:
     * double the per-channel w_scale baked into rodata q[1] at 0x1000+n*16+4
     * (compact layout used by tae w8 scaled kernels). */
    const size_t ro_off = 0x1000;
    if (kern->image_len < ro_off + (size_t)N * 16) {
        fprintf(stderr, "image too small for compact rodata\n");
        fail = 1;
    } else {
        uint8_t *img = (uint8_t *)(uintptr_t)kern->image; /* test-only mutation */
        for (int n = 0; n < N; ++n) {
            float v;
            memcpy(&v, img + ro_off + (size_t)n * 16 + 4, sizeof(v));
            v *= 2.0f;
            memcpy(img + ro_off + (size_t)n * 16 + 4, &v, sizeof(v));
        }
        if (s600_tae_mm_w8_f32out(ctx, M, K, N, a, w, out2, NULL) != 0) {
            fprintf(stderr, "second f32out failed\n");
            fail = 1;
        } else {
            double maxd = 0.0, maxv = 0.0;
            for (int n = 0; n < N; ++n) {
                double want = 2.0 * (double)out1[n];
                double d = fabs((double)out2[n] - want);
                if (d > maxd)
                    maxd = d;
                if (fabs(want) > maxv)
                    maxv = fabs(want);
            }
            double rel = maxv > 0.0 ? maxd / maxv : maxd;
            printf("content change detected: maxdiff=%.3e rel=%.3e %s\n",
                   maxd, rel, rel < 1e-5 ? "OK" : "FAIL");
            if (!(rel < 1e-5))
                fail = 1;
        }
    }
    /* Also exercise explicit invalidation for callers that reuse large image
     * storage: evict the cached session, double q[1] again, expect 4x. */
    int inv = s600_kernel_invalidate(ctx, kern);
    printf("s600_kernel_invalidate -> %d\n", inv);
    if (inv < 0)
        fail = 1;
    if (!fail) {
        uint8_t *img = (uint8_t *)(uintptr_t)kern->image;
        for (int n = 0; n < N; ++n) {
            float v;
            memcpy(&v, img + ro_off + (size_t)n * 16 + 4, sizeof(v));
            v *= 2.0f;
            memcpy(img + ro_off + (size_t)n * 16 + 4, &v, sizeof(v));
        }
        float *out3 = (float *)malloc((size_t)N * sizeof(float));
        if (!out3 || s600_tae_mm_w8_f32out(ctx, M, K, N, a, w, out3, NULL) != 0) {
            fprintf(stderr, "third f32out failed\n");
            fail = 1;
        } else {
            double maxd = 0.0, maxv = 0.0;
            for (int n = 0; n < N; ++n) {
                double want = 4.0 * (double)out1[n];
                double d = fabs((double)out3[n] - want);
                if (d > maxd)
                    maxd = d;
                if (fabs(want) > maxv)
                    maxv = fabs(want);
            }
            double rel = maxv > 0.0 ? maxd / maxv : maxd;
            printf("invalidate rebuild: maxdiff=%.3e rel=%.3e %s\n",
                   maxd, rel, rel < 1e-5 ? "OK" : "FAIL");
            if (!(rel < 1e-5))
                fail = 1;
        }
        free(out3);
    }
    s600_tae_mm_w8_weight_free(w);
    s600_close(ctx);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bdev);
    free(b); free(a); free(w_scale); free(out1); free(out2);
    if (!fail)
        printf("RUNTIME CACHE TEST PASS\n");
    return fail;
}
