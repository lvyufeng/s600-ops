/* test_tae_bmm_tm.c -- token-major KV decode + new-shape registration/w8. */
#include "s600ops.h"
#include "s600tae.h"
#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t frand16(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    uint16_t v = (uint16_t)((*s >> 8) & 0xffff);
    /* keep exponent finite and magnitude modest */
    v &= 0xbbff; /* sign + exp bits 0..5, mantissa */
    return v;
}

static int test_decode_tm(s600_ctx *ctx, int L)
{
    const int nkv = 8;
    uint16_t *q = malloc((size_t)16 * 128 * sizeof(uint16_t));
    uint16_t *ktm = malloc((size_t)L * nkv * 128 * sizeof(uint16_t));
    uint16_t *vtm = malloc((size_t)L * nkv * 128 * sizeof(uint16_t));
    uint16_t *khm = malloc((size_t)nkv * L * 128 * sizeof(uint16_t));
    uint16_t *vhm = malloc((size_t)nkv * L * 128 * sizeof(uint16_t));
    float *p = malloc((size_t)16 * L * sizeof(float));
    float *s1 = malloc((size_t)16 * L * sizeof(float));
    float *s2 = malloc((size_t)16 * L * sizeof(float));
    float *o1 = malloc((size_t)16 * 128 * sizeof(float));
    float *o2 = malloc((size_t)16 * 128 * sizeof(float));
    unsigned seed = 77u + (unsigned)L;
    for (int i = 0; i < 16 * 128; ++i)
        q[i] = frand16(&seed);
    for (int i = 0; i < L * nkv * 128; ++i) {
        ktm[i] = frand16(&seed);
        vtm[i] = frand16(&seed);
    }
    for (int g = 0; g < nkv; ++g)
        for (int n = 0; n < L; ++n)
            for (int d = 0; d < 128; ++d) {
                size_t src = ((size_t)n * nkv + g) * 128 + d;
                size_t dst = ((size_t)g * L + n) * 128 + d;
                khm[dst] = ktm[src];
                vhm[dst] = vtm[src];
            }
    for (int i = 0; i < 16 * L; ++i) {
        seed = seed * 1103515245u + 12345u;
        p[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f) - 1.0f;
    }
    float scale = 0.088388f;
    int rc1 = s600_tae_bmm_f16_qk(ctx, L, q, khm, nkv, (size_t)L * 128,
                                  scale, s1);
    int rc2 = s600_tae_bmm_f16_qk_tm(ctx, L, q, ktm, nkv, scale, s2);
    double dmax1 = 0.0;
    if (rc1 || rc2)
        return 1;
    for (int i = 0; i < 16 * L; ++i) {
        double d = fabs((double)s1[i] - (double)s2[i]);
        if (d > dmax1)
            dmax1 = d;
    }
    int rc3 = s600_tae_bmm_f16_pv_f32(ctx, L, p, vhm, nkv, (size_t)L * 128,
                                      o1);
    int rc4 = s600_tae_bmm_f16_pv_f32_tm(ctx, L, p, vtm, nkv, o2);
    double dmax2 = 0.0;
    if (rc3 || rc4)
        return 1;
    for (int i = 0; i < 16 * 128; ++i) {
        double d = fabs((double)o1[i] - (double)o2[i]);
        if (d > dmax2)
            dmax2 = d;
    }
    printf("  decode tm L=%3d QK maxdiff=%.3e PV maxdiff=%.3e %s\n", L, dmax1,
           dmax2, (dmax1 <= 1e-5 && dmax2 <= 1e-5) ? "OK" : "FAIL");
    free(q); free(ktm); free(vtm); free(khm); free(vhm);
    free(p); free(s1); free(s2); free(o1); free(o2);
    return !(dmax1 <= 1e-5 && dmax2 <= 1e-5);
}

static int test_new_shapes(s600_ctx *ctx)
{
    int fail = 0;
    const int shapes[4][3] = {{16, 1024, 4096}, {16, 1024, 6144},
                              {1, 1024, 4096},  {1, 1024, 6144}};
    for (int si = 0; si < 4; ++si) {
        int M = shapes[si][0], K = shapes[si][1], N = shapes[si][2];
        if (!s600_tae_mm_f16_supported(M, K, N)) {
            printf("  registration M=%d K=%d N=%d NOT supported FAIL\n", M, K,
                   N);
            fail = 1;
            continue;
        }
        size_t bn = (size_t)K * N, an = (size_t)M * K, cn = (size_t)M * N;
        int8_t *b = malloc(bn), *a = malloc(an);
        float *sc = malloc((size_t)N * sizeof(float));
        float *out = malloc(cn * sizeof(float));
        for (size_t i = 0; i < bn; ++i)
            b[i] = (int8_t)((int)((i * 37 + 11) % 17) - 8);
        for (size_t i = 0; i < an; ++i)
            a[i] = (int8_t)((int)((i * 13 + 5) % 17) - 8);
        for (int n = 0; n < N; ++n)
            sc[n] = (float)(1u << (n % 3)) * 0.5f;
        int8_t *bdev =
            (int8_t *)(uintptr_t)hb_bpu_mem_alloc(bn, BPU_CACHEABLE);
        if (!bdev) { fail = 1; continue; }
        memcpy(bdev, b, bn);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)bdev, (uint64_t)bn,
                               BPU_MEM_CLEAN);
        s600_tae_mm_w8_weight_t *wsc = NULL;
        if (s600_tae_mm_w8_weight_bind_scaled(K, N, bdev, sc, &wsc) != 0 ||
            !wsc) {
            printf("  M=%d K=%d N=%d bind_scaled FAIL\n", M, K, N);
            fail = 1;
        } else {
            const s600_kernel_t *k1 = s600_tae_mm_w8_weight_kernel(wsc, 1);
            const s600_kernel_t *k16 = s600_tae_mm_w8_weight_kernel(wsc, 16);
            if (s600_tae_mm_w8_f32out(ctx, M, K, N, a, wsc, out, NULL) != 0) {
                printf("  M=%d K=%d N=%d run FAIL\n", M, K, N);
                fail = 1;
            } else {
                double maxd = 0.0, scmax = 0.0;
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
                        if (fabs(want) > scmax)
                            scmax = fabs(want);
                    }
                }
                char msg[160];
                snprintf(msg, sizeof msg,
                         "  reg+w8scaled M=%2d K=%d N=%4d img1=%6zu img16=%6zu "
                         "maxdiff=%.3e",
                         M, K, N, k1 ? k1->image_len : 0,
                         k16 ? k16->image_len : 0, maxd);
                printf("%s %s\n", msg,
                       maxd <= 1e-3 * (scmax + 1.0) ? "OK" : "FAIL");
                if (maxd > 1e-3 * (scmax + 1.0))
                    fail = 1;
            }
            s600_tae_mm_w8_weight_free(wsc);
        }
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bdev);
        free(b); free(a); free(sc); free(out);
    }
    return fail;
}

static float h2f_bits(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ffu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint16_t rand16(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    uint16_t v = (uint16_t)((*s >> 8) & 0xffff);
    /* sign from v, exponent 0x0e/0x0f (0.5..1.0), random mantissa */
    return (uint16_t)((v & 0x83ffu) | ((0x0eu + (v % 2)) << 10));
}

static int test_prefill_qk_tm(s600_ctx *ctx, int M, int L, int f16)
{
    size_t qn = (size_t)M * 16 * 128;
    size_t kn = (size_t)L * 8 * 128;
    float *q_f32 = malloc(qn * sizeof(float));
    float *k_f32 = malloc(kn * sizeof(float));
    uint16_t *q16 = malloc(qn * sizeof(uint16_t));
    uint16_t *k16 = malloc(kn * sizeof(uint16_t));
    float *qhm = malloc((size_t)16 * M * 128 * sizeof(float));
    float *khm = malloc((size_t)8 * 128 * L * sizeof(float));
    float *sref = malloc((size_t)16 * M * L * sizeof(float));
    float *stm = malloc((size_t)16 * M * L * sizeof(float));
    unsigned seed = 991u + (unsigned)(M * 17 + L * 3 + f16);
    for (size_t i = 0; i < qn; ++i) {
        if (f16) {
            q16[i] = rand16(&seed);
            q_f32[i] = h2f_bits(q16[i]);
        } else {
            seed = seed * 1103515245u + 12345u;
            q_f32[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f) - 1.0f;
            q16[i] = 0;
        }
    }
    for (size_t i = 0; i < kn; ++i) {
        if (f16) {
            k16[i] = rand16(&seed);
            k_f32[i] = h2f_bits(k16[i]);
        } else {
            seed = seed * 1103515245u + 12345u;
            k_f32[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f) - 1.0f;
            k16[i] = 0;
        }
    }
    float scale = 0.088388f;
    for (int m = 0; m < M; ++m)
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < 128; ++d)
                qhm[((size_t)h * M + m) * 128 + d] =
                    q_f32[((size_t)m * 16 + h) * 128 + d] * scale;
    for (int n = 0; n < L; ++n)
        for (int g = 0; g < 8; ++g)
            for (int d = 0; d < 128; ++d)
                khm[((size_t)g * 128 + d) * L + n] =
                    k_f32[((size_t)n * 8 + g) * 128 + d];
    int rc1 = s600_tae_bmm_f32_gqa(ctx, 8, M, 128, L, qhm, khm, sref);
    size_t qbytes = qn * (f16 ? sizeof(uint16_t) : sizeof(float));
    size_t kbytes = kn * (f16 ? sizeof(uint16_t) : sizeof(float));
    void *qdev = (void *)(uintptr_t)hb_bpu_mem_alloc(qbytes, BPU_CACHEABLE);
    void *kdev = (void *)(uintptr_t)hb_bpu_mem_alloc(kbytes, BPU_CACHEABLE);
    memcpy(qdev, f16 ? (void *)q16 : (void *)q_f32, qbytes);
    memcpy(kdev, f16 ? (void *)k16 : (void *)k_f32, kbytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)qdev, qbytes, BPU_MEM_CLEAN);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)kdev, kbytes, BPU_MEM_CLEAN);
    int rc2 = s600_tae_bmm_qk_gqa_tm(ctx, M, L, qdev, kdev, f16, f16, scale,
                                     stm, 0);
    double maxd = 0.0;
    if (rc1 || rc2) {
        printf("  prefill QK tm M=%d L=%d f16=%d rc=%d/%d FAIL\n", M, L,
               f16, rc1, rc2);
        maxd = 1.0;
    } else {
        for (int i = 0; i < 16 * M * L; ++i) {
            double d = fabs((double)sref[i] - (double)stm[i]);
            if (d > maxd)
                maxd = d;
        }
        printf("  prefill QK tm M=%d L=%3d f16=%d maxdiff=%.3e %s\n", M, L,
               f16, maxd, maxd <= 1e-4 ? "OK" : "FAIL");
    }
    free(q_f32); free(k_f32); free(q16); free(k16);
    free(qhm); free(khm); free(sref); free(stm);
    if (qdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)qdev);
    if (kdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)kdev);
    return !(maxd <= 1e-3);
}

static int test_prefill_pv_lpad(s600_ctx *ctx, int M, int L, int Lpad)
{
    /* probs are token-major [M,16,Lpad]; only first L columns carry values,
     * the rest zero.  Compare against head-major reference with L. */
    size_t vn = (size_t)L * 8 * 128;
    float *v = malloc(vn * sizeof(float));
    uint16_t *v16 = malloc(vn * sizeof(uint16_t));
    float *vhm = malloc((size_t)8 * L * 128 * sizeof(float));
    float *p = malloc((size_t)16 * M * L * sizeof(float));
    float *ptm = calloc((size_t)M * 16 * Lpad, sizeof(float));
    float *oref = malloc((size_t)16 * M * 128 * sizeof(float));
    float *otm = malloc((size_t)16 * M * 128 * sizeof(float));
    unsigned seed = 559u + (unsigned)(M * 23 + Lpad);
    for (size_t i = 0; i < vn; ++i) {
        seed = seed * 1103515245u + 12345u;
        v[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f) - 1.0f;
        v16[i] = (uint16_t)(0x3800u | ((seed >> 16) & 0x3ffu));
        seed = seed * 1103515245u + 12345u;
    }
    for (int n = 0; n < L; ++n)
        for (int g = 0; g < 8; ++g)
            for (int d = 0; d < 128; ++d)
                vhm[((size_t)g * L + n) * 128 + d] = h2f_bits(v16[((size_t)n * 8 + g) * 128 + d]);
    for (size_t i = 0; i < (size_t)16 * M * L; ++i) {
        seed = seed * 1103515245u + 12345u;
        p[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f) * 0.1f;
    }
    for (int m = 0; m < M; ++m)
        for (int h = 0; h < 16; ++h)
            for (int n = 0; n < L; ++n)
                ptm[((size_t)m * 16 + h) * Lpad + n] = p[((size_t)h * M + m) * L + n];
    int rc1 = s600_tae_bmm_f32_gqa(ctx, 8, M, L, 128, p, vhm, oref);
    void *lvdev = (void *)(uintptr_t)hb_bpu_mem_alloc(
        vn * sizeof(uint16_t), BPU_CACHEABLE);
    memcpy(lvdev, v16, vn * sizeof(uint16_t));
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)lvdev,
                           vn * sizeof(uint16_t), BPU_MEM_CLEAN);
    int rc2 = s600_tae_bmm_pv_gqa_tm_pad(ctx, M, L, Lpad, ptm, 1, lvdev, 1,
                                             otm, NULL, 0);
    double maxd = 0.0;
    if (!rc1 && !rc2) {
        for (int i = 0; i < 16 * M * 128; ++i) {
            double d = fabs((double)oref[i] - (double)otm[i]);
            if (d > maxd) maxd = d;
        }
    } else
        maxd = 1.0;
    printf("  prefill PV lpad M=%d L=%d Lpad=%d maxdiff=%.3e %s\n", M, L,
           Lpad, maxd, maxd <= 1e-3 ? "OK" : "FAIL");
    (void)v;
    free(v); free(v16); free(vhm); free(p); free(ptm); free(oref); free(otm);
    if (lvdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)lvdev);
    return !(maxd <= 1e-3);
}

static int test_prefill_pv_tm(s600_ctx *ctx, int M, int L, int f16, int out_tm)
{
    size_t vn = (size_t)L * 8 * 128;
    float *v_f32 = malloc(vn * sizeof(float));
    uint16_t *v16 = malloc(vn * sizeof(uint16_t));
    float *vhm = malloc((size_t)8 * L * 128 * sizeof(float));
    float *p = malloc((size_t)16 * M * L * sizeof(float));
    float *oref = malloc((size_t)16 * M * 128 * sizeof(float));
    float *otm = malloc((size_t)16 * M * 128 * sizeof(float));
    unsigned seed = 337u + (unsigned)(M * 19 + L * 5 + f16 * 2 + out_tm);
    for (size_t i = 0; i < vn; ++i) {
        if (f16) {
            v16[i] = rand16(&seed);
            v_f32[i] = h2f_bits(v16[i]);
        } else {
            seed = seed * 1103515245u + 12345u;
            v_f32[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f) - 1.0f;
            v16[i] = 0;
        }
    }
    for (size_t i = 0; i < (size_t)16 * M * L; ++i) {
        seed = seed * 1103515245u + 12345u;
        p[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f);
    }
    for (int n = 0; n < L; ++n)
        for (int g = 0; g < 8; ++g)
            for (int d = 0; d < 128; ++d)
                vhm[((size_t)g * L + n) * 128 + d] =
                    v_f32[((size_t)n * 8 + g) * 128 + d];
    int rc1 = s600_tae_bmm_f32_gqa(ctx, 8, M, L, 128, p, vhm, oref);
    /* K > 64 sanity: compare against direct CPU reference on a few entries */
    double cpudmax = 0.0;
    if (L > 64) {
        for (int h = 0; h < 16; ++h) {
            for (int m = 0; m < M; ++m) {
                for (int d = 0; d < 128; ++d) {
                    double want = 0.0;
                    int g = h / 2;
                    for (int n = 0; n < L; ++n) {
                        double pv = p[((size_t)h * M + m) * L + n];
                        double vv = f16 ? h2f_bits(v16[((size_t)n * 8 + g) * 128 + d])
                                        : v_f32[((size_t)n * 8 + g) * 128 + d];
                        want += pv * vv;
                    }
                    double d0 = fabs((double)oref[((size_t)h * M + m) * 128 + d] - want);
                    double d1 = fabs((double)v_f32[0] * 0.0);
                    (void)d1;
                    if (d0 > cpudmax) cpudmax = d0;
                }
            }
        }
        printf("  [CPU ref L=%d] f32_gqa PV vs CPU maxdiff=%.3e\n", L, cpudmax);
    }
    size_t vbytes = vn * (f16 ? sizeof(uint16_t) : sizeof(float));
    void *vdev = (void *)(uintptr_t)hb_bpu_mem_alloc(vbytes, BPU_CACHEABLE);
    memcpy(vdev, f16 ? (void *)v16 : (void *)v_f32, vbytes);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)vdev, vbytes, BPU_MEM_CLEAN);
    int rc2 = s600_tae_bmm_pv_gqa_tm(ctx, M, L, p, 0, vdev, f16,
                                     otm, NULL, out_tm);
    double maxd = 0.0;
    int fail_pv = 0;
    if (rc1 || rc2) {
        printf("  prefill PV tm M=%d L=%d f16=%d out_tm=%d rc=%d/%d FAIL\n",
               M, L, f16, out_tm, rc1, rc2);
        maxd = 1.0;
        fail_pv = 1;
    } else {
        if (out_tm) {
            /* compare token-major output against head-major reference */
            float *conv = malloc((size_t)16 * M * 128 * sizeof(float));
            for (int h = 0; h < 16; ++h)
                for (int m = 0; m < M; ++m)
                    for (int d = 0; d < 128; ++d)
                        conv[((size_t)h * M + m) * 128 + d] =
                            otm[((size_t)m * 16 + h) * 128 + d];
            for (int i = 0; i < 16 * M * 128; ++i) {
                double d = fabs((double)oref[i] - (double)conv[i]);
                if (d > maxd)
                    maxd = d;
            }
            free(conv);
        } else {
            for (int i = 0; i < 16 * M * 128; ++i) {
                double d = fabs((double)oref[i] - (double)otm[i]);
                if (d > maxd)
                    maxd = d;
            }
        }
        int ok = (L <= 64) ? (maxd <= 1e-3) : (maxd <= 5e-3);
        printf("  prefill PV tm M=%d L=%3d f16=%d out_tm=%d maxdiff=%.3e %s%s\n",
               M, L, f16, out_tm, maxd, ok ? "OK" : "FAIL",
               (L > 64) ? " (note: multi-chunk host-quant precision ~1e-3)" : "");
        if (!ok)
            fail_pv = 1;
    }
    free(v_f32); free(v16); free(vhm); free(p); free(oref); free(otm);
    if (vdev) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)vdev);
    return fail_pv;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "open failed\n"); return 2; }
    int fail = 0;
    printf("== token-major decode f16 ==\n");
    fail |= test_decode_tm(ctx, 16);
    fail |= test_decode_tm(ctx, 128);
    fail |= test_decode_tm(ctx, 256);
    fail |= test_decode_tm(ctx, 300);
    printf("== token-major prefill GQA ==\n");
    fail |= test_prefill_qk_tm(ctx, 16, 16, 0);
    fail |= test_prefill_qk_tm(ctx, 16, 16, 1);
    fail |= test_prefill_qk_tm(ctx, 32, 128, 1);
    fail |= test_prefill_qk_tm(ctx, 16, 256, 1);
    fail |= test_prefill_pv_tm(ctx, 16, 16, 0, 0);
    fail |= test_prefill_pv_tm(ctx, 16, 16, 1, 0);
    fail |= test_prefill_pv_tm(ctx, 16, 128, 1, 0);
    fail |= test_prefill_pv_tm(ctx, 32, 128, 0, 0);
    fail |= test_prefill_pv_tm(ctx, 32, 128, 1, 0);
    fail |= test_prefill_pv_tm(ctx, 32, 16, 1, 0);
    fail |= test_prefill_pv_tm(ctx, 16, 16, 1, 1);
    fail |= test_prefill_pv_lpad(ctx, 16, 16, 64);
    fail |= test_prefill_pv_lpad(ctx, 16, 128, 128);
    fail |= test_prefill_pv_lpad(ctx, 32, 128, 256);
    printf("== new-shape registration + w8 scaled ==\n");
    fail |= test_new_shapes(ctx);
    s600_close(ctx);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
