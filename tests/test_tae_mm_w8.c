/* tests/test_tae_mm_w8.c -- w8 single-term (single int8 A x B) TAE path.
 *
 * Verifies raw integer exactness of s600_tae_mm_w8_f32out() against a CPU
 * reference for all existing Qwen decode/prefill shapes, the device-resident
 * bind path, the per-channel scale helper, and reports a synthetic per-channel
 * int8 weight/activation quantization relL2.
 *
 * Build: make bin/tests/test_tae_mm_w8
 */
#include "s600ops.h"
#include "s600tae.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static s600_tae_mm_w8_weight_t *g_keep[4];
static int g_nkeep;

static int8_t qval(int i)
{
    return (int8_t)(((i * 37 + 11) % 17) - 8);
}

static int run_shape(s600_ctx *ctx, int M, int K, int N, int use_bind)
{
    size_t an = (size_t)M * K, bn = (size_t)K * N, cn = (size_t)M * N;
    int8_t *a = (int8_t *)malloc(an);
    int8_t *b = (int8_t *)malloc(bn);
    float *out = (float *)malloc(cn * sizeof(float));
    float *ref = (float *)malloc(cn * sizeof(float));
    if (!a || !b || !out || !ref) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    for (size_t i = 0; i < an; ++i)
        a[i] = qval((int)i);
    for (size_t i = 0; i < bn; ++i)
        b[i] = qval((int)(i * 3 + 1));

    s600_tae_mm_w8_weight_t *w = NULL;
    int8_t *bdev = NULL;
    int rc;
    if (use_bind) {
        bdev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(bn, BPU_CACHEABLE);
        if (!bdev) {
            rc = -1;
        } else {
            memcpy(bdev, b, bn);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bdev, (uint64_t)bn,
                                   BPU_MEM_CLEAN);
            rc = s600_tae_mm_w8_weight_bind(K, N, bdev, &w);
        }
    } else {
        rc = s600_tae_mm_w8_weight_prepare(K, N, b, 0, &w);
    }
    if (rc != 0 || !w) {
        printf("  M=%2d K=%4d N=%6d prepare/bind FAIL rc=%d\n", M, K, N, rc);
        free(a); free(b); free(out); free(ref);
        return 1;
    }
    double t = 0.0;
    rc = s600_tae_mm_w8_f32out(ctx, M, K, N, a, w, out, &t);
    int fail = 0;
    double rel = 0.0, maxd = 0.0;
    size_t bad = 0;
    if (rc != 0) {
        printf("  M=%2d K=%4d N=%6d run FAIL rc=%d\n", M, K, N, rc);
        fail = 1;
    } else {
        double e = 0.0, s = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double sum = 0.0;
                for (int k = 0; k < K; ++k)
                    sum += (double)a[(size_t)m * K + k] *
                           (double)b[(size_t)k * N + n];
                double d = (double)out[(size_t)m * N + n] - sum;
                if (fabs(d) > 1e-3)
                    ++bad;
                if (fabs(d) > maxd)
                    maxd = fabs(d);
                e += d * d;
                s += sum * sum;
            }
        }
        rel = sqrt(e / (s + 1e-300));
        if (bad)
            fail = 1;
    }
    printf("  M=%2d K=%4d N=%6d %-4s rc=%d dev=%.3fms relL2=%.2e "
           "maxabs=%.2e bad=%zu/%zu %s\n",
           M, K, N, use_bind ? "bind" : "prep", rc, t / 1000.0, rel, maxd,
           bad, cn, fail ? "FAIL" : "OK");
    s600_tae_mm_w8_weight_free(w);
    if (bdev)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bdev);
    free(a); free(b); free(out); free(ref);
    return fail;
}

static int test_scale(s600_ctx *ctx)
{
    const int K = 1024, N = 1024;
    size_t bn = (size_t)K * N;
    int8_t *a = (int8_t *)malloc(K);
    int8_t *b = (int8_t *)malloc(bn);
    float *raw = (float *)malloc((size_t)N * sizeof(float));
    float *out = (float *)malloc((size_t)N * sizeof(float));
    float *sa = (float *)malloc(sizeof(float));
    float *sw = (float *)malloc((size_t)N * sizeof(float));
    if (!a || !b || !raw || !out || !sa || !sw)
        return 1;
    for (int i = 0; i < K; ++i)
        a[i] = qval(i);
    for (size_t i = 0; i < bn; ++i)
        b[i] = qval((int)(i + 7));
    for (int n = 0; n < N; ++n)
        sw[n] = 0.01f * (float)(1 + (n % 7));
    sa[0] = 0.37f;
    s600_tae_mm_w8_weight_t *w = NULL;
    int fail = 0;
    if (s600_tae_mm_w8_weight_prepare(K, N, b, 0, &w) != 0 || !w)
        return 1;
    if (s600_tae_mm_w8_f32out(ctx, 1, K, N, a, w, raw, NULL) != 0)
        fail = 1;
    s600_tae_mm_w8_scale_f32(raw, out, 1, N, sa, sw);
    for (int n = 0; n < N; ++n) {
        float want = raw[n] * sa[0] * sw[n];
        if (fabsf(out[n] - want) > 1e-3f) {
            printf("  scale mismatch n=%d got=%g want=%g\n", n, out[n], want);
            fail = 1;
            break;
        }
    }
    printf("  scale helper: %s\n", fail ? "FAIL" : "OK");
    s600_tae_mm_w8_weight_free(w);
    free(a); free(b); free(raw); free(out); free(sa); free(sw);
    return fail;
}

static float urand(uint64_t *s)
{
    *s = *s * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((double)((*s >> 11) & ((1ull << 53) - 1)) /
                   (double)(1ull << 53));
}

static int test_quant(s600_ctx *ctx)
{
    const int K = 1024, N = 1024;
    size_t an = (size_t)K, bn = (size_t)K * N;
    float *a = (float *)malloc(an * sizeof(float));
    float *w = (float *)malloc(bn * sizeof(float));
    int8_t *ai = (int8_t *)malloc(an);
    int8_t *bi = (int8_t *)malloc(bn);
    float *as = (float *)malloc(sizeof(float));
    float *ws = (float *)malloc((size_t)N * sizeof(float));
    float *raw = (float *)malloc((size_t)N * sizeof(float));
    float *out = (float *)malloc((size_t)N * sizeof(float));
    if (!a || !w || !ai || !bi || !as || !ws || !raw || !out)
        return 1;
    uint64_t seed = 0x123456789abcdefull;
    for (size_t i = 0; i < an; ++i)
        a[i] = urand(&seed) * 2.0f - 1.0f;
    for (size_t i = 0; i < bn; ++i)
        w[i] = (urand(&seed) * 2.0f - 1.0f) * 0.1f;
    float amax = 0.0f;
    for (int k = 0; k < K; ++k)
        if (fabsf(a[k]) > amax)
            amax = fabsf(a[k]);
    as[0] = amax > 0 ? amax / 127.0f : 1.0f;
    for (int k = 0; k < K; ++k) {
        float q = a[k] / as[0];
        ai[k] = (int8_t)(q >= 0 ? q + 0.5f : q - 0.5f);
    }
    for (int n = 0; n < N; ++n) {
        float m = 0.0f;
        for (int k = 0; k < K; ++k)
            if (fabsf(w[(size_t)k * N + n]) > m)
                m = fabsf(w[(size_t)k * N + n]);
        ws[n] = m > 0 ? m / 127.0f : 1.0f;
        for (int k = 0; k < K; ++k) {
            float q = w[(size_t)k * N + n] / ws[n];
            bi[(size_t)k * N + n] = (int8_t)(q >= 0 ? q + 0.5f : q - 0.5f);
        }
    }
    s600_tae_mm_w8_weight_t *wh = NULL;
    if (s600_tae_mm_w8_weight_prepare(K, N, bi, 0, &wh) != 0 || !wh)
        return 1;
    int fail = 0;
    if (s600_tae_mm_w8_f32out(ctx, 1, K, N, ai, wh, raw, NULL) != 0)
        fail = 1;
    s600_tae_mm_w8_scale_f32(raw, out, 1, N, as, ws);
    double e = 0.0, s = 0.0;
    for (int n = 0; n < N; ++n) {
        double ref = 0.0;
        for (int k = 0; k < K; ++k)
            ref += (double)a[k] * (double)w[(size_t)k * N + n];
        double d = (double)out[n] - ref;
        e += d * d;
        s += ref * ref;
    }
    double rel = sqrt(e / (s + 1e-300));
    printf("  w8 per-channel quant (single row, K=N=1024): relL2=%.3e %s\n",
           rel, rel < 2e-2 ? "OK" : "FAIL");
    if (!(rel < 2e-2))
        fail = 1;
    s600_tae_mm_w8_weight_free(wh);
    free(a); free(w); free(ai); free(bi); free(as); free(ws);
    free(raw); free(out);
    return fail;
}

static int test_f16_helpers(s600_ctx *ctx)
{
    const int K = 1024, N = 1024;
    size_t an = (size_t)K, bn = (size_t)K * N;
    float *a = (float *)malloc(an * sizeof(float));
    float *w = (float *)malloc(bn * sizeof(float));
    uint16_t *ah = (uint16_t *)malloc(an * 2);
    uint16_t *wh = (uint16_t *)malloc(bn * 2);
    int8_t *ai = (int8_t *)malloc(an);
    float *as = (float *)malloc(sizeof(float));
    float *raw = (float *)malloc((size_t)N * sizeof(float));
    float *out = (float *)malloc((size_t)N * sizeof(float));
    if (!a || !w || !ah || !wh || !ai || !as || !raw || !out)
        return 1;
    uint64_t seed = 0xabcdef123456789ull;
    for (size_t i = 0; i < an; ++i) {
        a[i] = urand(&seed) * 2.0f - 1.0f;
        _Float16 h = (_Float16)a[i];
        memcpy(&ah[i], &h, 2);
    }
    for (size_t i = 0; i < bn; ++i) {
        w[i] = (urand(&seed) * 2.0f - 1.0f) * 0.1f;
        _Float16 h = (_Float16)w[i];
        memcpy(&wh[i], &h, 2);
    }
    s600_tae_mm_w8_weight_t *whd = NULL;
    float *ws = NULL;
    int fail = 0;
    if (s600_tae_mm_w8_weight_prepare_f16(K, N, wh, 0, &whd, &ws) != 0 ||
        !whd || !ws) {
        printf("  f16 weight helper failed\n");
        return 1;
    }
    if (s600_tae_mm_w8_quant_a_f16(1, K, ah, 1, ai, as) != 0)
        fail = 1;
    if (s600_tae_mm_w8_f32out(ctx, 1, K, N, ai, whd, raw, NULL) != 0)
        fail = 1;
    s600_tae_mm_w8_scale_f32(raw, out, 1, N, as, ws);
    double e = 0.0, s = 0.0;
    for (int n = 0; n < N; ++n) {
        double ref = 0.0;
        for (int k = 0; k < K; ++k)
            ref += (double)a[k] * (double)w[(size_t)k * N + n];
        double d = (double)out[n] - ref;
        e += d * d;
        s += ref * ref;
    }
    double rel = sqrt(e / (s + 1e-300));
    printf("  f16->w8 helpers (per-row A + per-channel W): relL2=%.3e %s\n",
           rel, rel < 2e-2 ? "OK" : "FAIL");
    if (!(rel < 2e-2))
        fail = 1;
    s600_tae_mm_w8_weight_t *wsc = NULL;
    if (s600_tae_mm_w8_weight_bind_scaled(
            K, N, (const int8_t *)s600_tae_mm_w8_weight_dev(whd), ws,
            &wsc) == 0 &&
        wsc) {
        float *sc = (float *)malloc((size_t)N * sizeof(float));
        float *sc2 = (float *)malloc((size_t)N * sizeof(float));
        if (s600_tae_mm_w8_f32out(ctx, 1, K, N, ai, wsc, sc, NULL) != 0)
            fail = 1;
        s600_tae_mm_w8_scale_f32(sc, sc2, 1, N, as, NULL);
        double dmax = 0.0;
        for (int n = 0; n < N; ++n) {
            double d = fabs((double)sc2[n] - (double)out[n]);
            if (d > dmax)
                dmax = d;
        }
        printf("  bind_scaled vs prepare_f16_scaled maxdiff=%.3e %s\n", dmax,
               dmax < 1e-4 ? "OK" : "FAIL");
        if (dmax >= 1e-4)
            fail = 1;
        free(sc);
        free(sc2);
        if (g_nkeep < 4)
            g_keep[g_nkeep++] = wsc;
        else
            s600_tae_mm_w8_weight_free(wsc);
    } else {
        printf("  bind_scaled failed\n");
        fail = 1;
    }
    s600_tae_mm_w8_weight_t *wasc = NULL;
    if (s600_tae_mm_w8_weight_prepare_f16_scaled_ascale(
            K, N, wh, 0, as[0], &wasc) == 0 && wasc) {
        float *out2 = (float *)malloc((size_t)N * sizeof(float));
        if (s600_tae_mm_w8_f32out(ctx, 1, K, N, ai, wasc, out2, NULL) != 0)
            fail = 1;
        double dmax = 0.0;
        for (int n = 0; n < N; ++n) {
            double d = fabs((double)out2[n] - (double)out[n]);
            if (d > dmax)
                dmax = d;
        }
        printf("  scaled_ascale vs per-row+postscale maxdiff=%.3e %s\n",
               dmax, dmax < 1e-4 ? "OK" : "FAIL");
        if (dmax >= 1e-4)
            fail = 1;
        free(out2);
        if (g_nkeep < 4)
            g_keep[g_nkeep++] = wasc;
        else
            s600_tae_mm_w8_weight_free(wasc);
    } else {
        printf("  scaled_ascale prepare failed\n");
        fail = 1;
    }
    s600_tae_mm_w8_weight_free(whd);
    free(ws);
    free(a); free(w); free(ah); free(wh); free(ai); free(as);
    free(raw); free(out);
    return fail;
}

static int test_scaled(s600_ctx *ctx)
{
    const int K = 1024, N = 1024;
    size_t an = (size_t)K, bn = (size_t)K * N;
    float *a = (float *)malloc(an * sizeof(float));
    float *w = (float *)malloc(bn * sizeof(float));
    uint16_t *ah = (uint16_t *)malloc(an * 2);
    uint16_t *wh = (uint16_t *)malloc(bn * 2);
    int8_t *ai = (int8_t *)malloc(an);
    float *as = (float *)malloc(sizeof(float));
    float *scaled = (float *)malloc((size_t)N * sizeof(float));
    float *out = (float *)malloc((size_t)N * sizeof(float));
    if (!a || !w || !ah || !wh || !ai || !as || !scaled || !out)
        return 1;
    uint64_t seed = 0x13579bdf2468aceull;
    for (size_t i = 0; i < an; ++i) {
        a[i] = urand(&seed) * 2.0f - 1.0f;
        _Float16 h = (_Float16)a[i];
        memcpy(&ah[i], &h, 2);
    }
    for (size_t i = 0; i < bn; ++i) {
        w[i] = (urand(&seed) * 2.0f - 1.0f) * 0.1f;
        _Float16 h = (_Float16)w[i];
        memcpy(&wh[i], &h, 2);
    }
    s600_tae_mm_w8_weight_t *whd = NULL;
    int fail = 0;
    if (s600_tae_mm_w8_weight_prepare_f16_scaled(K, N, wh, 0, &whd) != 0 ||
        !whd) {
        printf("  scaled weight prepare failed\n");
        return 1;
    }
    if (!s600_tae_mm_w8_output_is_scaled(whd)) {
        printf("  output_is_scaled wrong\n");
        fail = 1;
    }
    const s600_kernel_t *k1 = s600_tae_mm_w8_weight_kernel(whd, 1);
    const s600_kernel_t *k16 = s600_tae_mm_w8_weight_kernel(whd, 16);
    printf("  scaled compact kernels: M1 img=%zu M16 img=%zu\n",
           k1 ? k1->image_len : 0, k16 ? k16->image_len : 0);
    if (!k1 || !k16 || k1->image_len > 128 * 1024 ||
        k16->image_len > 128 * 1024)
        fail = 1;
    if (s600_tae_mm_w8_quant_a_f16(1, K, ah, 1, ai, as) != 0)
        fail = 1;
    if (s600_tae_mm_w8_f32out(ctx, 1, K, N, ai, whd, scaled, NULL) != 0)
        fail = 1;
    /* scaled handle output already includes w_scale[n]; only a_scale[0]. */
    s600_tae_mm_w8_scale_f32(scaled, out, 1, N, as, NULL);
    double e = 0.0, s = 0.0;
    for (int n = 0; n < N; ++n) {
        double ref = 0.0;
        for (int k = 0; k < K; ++k)
            ref += (double)a[k] * (double)w[(size_t)k * N + n];
        double d = (double)out[n] - ref;
        e += d * d;
        s += ref * ref;
    }
    double rel = sqrt(e / (s + 1e-300));
    printf("  scaled compact w8 (per-channel w in rodata + row a_scale): "
           "relL2=%.3e %s\n", rel, rel < 2e-2 ? "OK" : "FAIL");
    if (!(rel < 2e-2))
        fail = 1;
    s600_tae_mm_w8_weight_free(whd);
    free(a); free(w); free(ah); free(wh); free(ai); free(as);
    free(scaled); free(out);
    return fail;
}

static int test_scaled_m16(s600_ctx *ctx)
{
    const int K = 1024, N = 1024, M = 16;
    size_t bn = (size_t)K * N, an = (size_t)M * K, cn = (size_t)M * N;
    int8_t *b = (int8_t *)malloc(bn);
    int8_t *a = (int8_t *)malloc(an);
    float *sc = (float *)malloc((size_t)N * sizeof(float));
    float *out = (float *)malloc(cn * sizeof(float));
    if (!b || !a || !sc || !out)
        return 1;
    for (size_t i = 0; i < bn; ++i)
        b[i] = qval((int)(i * 3 + 5));
    for (size_t i = 0; i < an; ++i)
        a[i] = qval((int)(i * 7 + 1));
    for (int n = 0; n < N; ++n)
        sc[n] = (float)(1u << (n % 4)) * 0.25f;
    int8_t *bdev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(bn, BPU_CACHEABLE);
    if (!bdev)
        return 1;
    memcpy(bdev, b, bn);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bdev, (uint64_t)bn,
                           BPU_MEM_CLEAN);
    s600_tae_mm_w8_weight_t *w = NULL;
    int fail = 0;
    if (s600_tae_mm_w8_weight_bind_scaled(K, N, bdev, sc, &w) != 0 || !w) {
        fail = 1;
    } else if (s600_tae_mm_w8_f32out(ctx, M, K, N, a, w, out, NULL) != 0) {
        fail = 1;
    } else {
        double maxd = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double raw = 0.0;
                for (int k = 0; k < K; ++k)
                    raw += (double)a[(size_t)m * K + k] *
                           (double)b[(size_t)k * N + n];
                double want = raw * (double)sc[n];
                double d = fabs((double)out[(size_t)m * N + n] - want);
                if (d > maxd)
                    maxd = d;
            }
        }
        printf("  scaled compact M=16 per-channel w_scale maxdiff=%.3e %s\n",
               maxd, maxd < 1e-3 ? "OK" : "FAIL");
        if (maxd >= 1e-3)
            fail = 1;
    }
    s600_tae_mm_w8_weight_free(w);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bdev);
    free(b); free(a); free(sc); free(out);
    return fail;
}

static int test_scaled_lmhead_meta(void)
{
    const int K = 1024, N = 151936;
    float *sc = (float *)malloc((size_t)N * sizeof(float));
    if (!sc)
        return 1;
    for (int n = 0; n < N; ++n)
        sc[n] = 1.0f;
    /* bind_scaled only stores the slab pointer during image build; a fake
     * non-NULL pointer lets us validate the N=151936 compact image layout
     * without allocating a 155 MB slab or running the kernel. */
    s600_tae_mm_w8_weight_t *w = NULL;
    int fail = 0;
    if (s600_tae_mm_w8_weight_bind_scaled(K, N, (const int8_t *)0x1000, sc,
                                          &w) != 0 || !w) {
        printf("  lm_head scaled image build FAIL\n");
        fail = 1;
    } else {
        const s600_kernel_t *k1 = s600_tae_mm_w8_weight_kernel(w, 1);
        const s600_kernel_t *k16 = s600_tae_mm_w8_weight_kernel(w, 16);
        printf("  lm_head scaled compact images: M1=%zu M16=%zu\n",
               k1 ? k1->image_len : 0, k16 ? k16->image_len : 0);
        if (!k1 || !k16 || k1->image_len > 4u * 1024u * 1024u ||
            k16->image_len > 4u * 1024u * 1024u)
            fail = 1;
        s600_tae_mm_w8_weight_free(w);
    }
    free(sc);
    return fail;
}

static int test_dev_zero_copy(s600_ctx *ctx)
{
    const int K = 1024, N = 1024;
    size_t an = (size_t)K, bn = (size_t)K * N;
    int8_t *a = (int8_t *)malloc(an);
    int8_t *b = (int8_t *)malloc(bn);
    if (!a || !b)
        return 1;
    for (size_t i = 0; i < an; ++i)
        a[i] = qval((int)i);
    for (size_t i = 0; i < bn; ++i)
        b[i] = qval((int)(i * 3 + 1));
    s600_tae_mm_w8_weight_t *w = NULL;
    if (s600_tae_mm_w8_weight_prepare(K, N, b, 0, &w) != 0 || !w)
        return 1;
    int8_t *adev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(an, BPU_CACHEABLE);
    float *cdev = (float *)(uintptr_t)hb_bpu_mem_alloc((size_t)N * 4,
                                                       BPU_CACHEABLE);
    int fail = 0;
    if (!adev || !cdev) {
        fail = 1;
    } else {
        memcpy(adev, a, an);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)adev, (uint64_t)an,
                               BPU_MEM_CLEAN);
        double t = 0.0;
        if (s600_tae_mm_w8_run_dev(ctx, 1, K, N, adev, w, cdev, 0ull,
                                   1ull << 2, &t) != 0)
            fail = 1;
        float *out = (float *)malloc((size_t)N * sizeof(float));
        memcpy(out, cdev, (size_t)N * sizeof(float));
        size_t bad = 0;
        for (int n = 0; n < N; ++n) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k)
                sum += (double)a[k] * (double)b[(size_t)k * N + n];
            if ((double)out[n] != sum)
                ++bad;
        }
        printf("  zero-copy dev (w8 1-term): bad=%zu/%d %s (dev=%.3fms)\n",
               bad, N, bad ? "FAIL" : "OK", t / 1000.0);
        if (bad)
            fail = 1;
        free(out);
    }
    if (adev)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)adev);
    if (cdev)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)cdev);
    s600_tae_mm_w8_weight_free(w);
    free(a); free(b);
    return fail;
}

static int test_graph(s600_ctx *ctx)
{
    const int K = 1024, N = 1024;
    size_t an = (size_t)K, bn = (size_t)K * N;
    int8_t *a = (int8_t *)malloc(an);
    int8_t *b = (int8_t *)malloc(bn);
    float *out = (float *)malloc((size_t)N * sizeof(float));
    if (!a || !b || !out)
        return 1;
    for (size_t i = 0; i < an; ++i)
        a[i] = qval((int)i);
    for (size_t i = 0; i < bn; ++i)
        b[i] = qval((int)(i * 3 + 1));
    s600_tae_mm_w8_weight_t *w = NULL;
    if (s600_tae_mm_w8_weight_prepare(K, N, b, 0, &w) != 0 || !w)
        return 1;
    int8_t *adev = (int8_t *)(uintptr_t)hb_bpu_mem_alloc(an, BPU_CACHEABLE);
    float *cdev = (float *)(uintptr_t)hb_bpu_mem_alloc((size_t)N * 4,
                                                       BPU_CACHEABLE);
    int fail = 0;
    if (!adev || !cdev) {
        fail = 1;
    } else {
        memcpy(adev, a, an);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)adev, (uint64_t)an,
                               BPU_MEM_CLEAN);
        s600_graph *g = s600_graph_create(ctx);
        size_t node = 0;
        if (!g) {
            fail = 1;
        } else {
            if (s600_tae_mm_w8_graph_add_ex(g, 1, K, N, w, adev, cdev,
                                            1ull << 1, 1ull << 2, ~0ull,
                                            &node) != 0 ||
                s600_graph_node_count(g) != 1) {
                printf("  graph add failed\n");
                fail = 1;
            } else if (s600_graph_finalize(g) != 0 ||
                       s600_graph_launch(g, NULL) != 0 ||
                       s600_graph_sync(g) != 0) {
                printf("  graph launch/sync failed\n");
                fail = 1;
            } else {
                memcpy(out, cdev, (size_t)N * sizeof(float));
                size_t bad = 0;
                for (int n = 0; n < N; ++n) {
                    double sum = 0.0;
                    for (int k = 0; k < K; ++k)
                        sum += (double)a[k] * (double)b[(size_t)k * N + n];
                    if ((double)out[n] != sum)
                        ++bad;
                }
                printf("  graph node (w8 1-term): node=%zu bad=%zu/%d %s\n",
                       node, bad, N, bad ? "FAIL" : "OK");
                if (bad)
                    fail = 1;
            }
            s600_graph_destroy(g);
        }
    }
    if (adev)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)adev);
    if (cdev)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)cdev);
    s600_tae_mm_w8_weight_free(w);
    free(a); free(b); free(out);
    return fail;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 2;
    }
    int fail = 0;
    printf("== w8 single-term TAE mm ==\n");
    fail |= run_shape(ctx, 1, 1024, 1024, 0);
    fail |= run_shape(ctx, 1, 1024, 2048, 0);
    fail |= run_shape(ctx, 1, 1024, 3072, 0);
    fail |= run_shape(ctx, 1, 2048, 1024, 0);
    fail |= run_shape(ctx, 1, 3072, 1024, 0);
    fail |= run_shape(ctx, 1, 1024, 151936, 0);
    fail |= run_shape(ctx, 16, 1024, 1024, 0);
    fail |= run_shape(ctx, 16, 1024, 2048, 0);
    fail |= run_shape(ctx, 16, 2048, 1024, 0);
    fail |= run_shape(ctx, 1, 1024, 1024, 1);
    fail |= test_scale(ctx);
    fail |= test_quant(ctx);
    fail |= test_f16_helpers(ctx);
    fail |= test_scaled(ctx);
    fail |= test_scaled_m16(ctx);
    fail |= test_scaled_lmhead_meta();
    fail |= test_dev_zero_copy(ctx);
    fail |= test_graph(ctx);
    for (int i = 0; i < g_nkeep; ++i)
        s600_tae_mm_w8_weight_free(g_keep[i]);
    s600_close(ctx);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
