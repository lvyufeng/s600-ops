/* test_vpu_f32.c -- board test for the f32 VPU static kernels.
 *
 * Exact ops (add/sub/mul/max/min/id/relu/min0/zero/neg) are checked
 * bit-for-bit against C float arithmetic; transcendental ops and div are
 * checked against precomputed references from tests/gen_vpu_ref.py (Python
 * math, rounded to f32; the same values as numpy float32 within 1 ulp).
 * No libm dependency, so `make bin/tests/test_vpu_f32` works as-is.
 *
 * Output: op, n, exact/n, max_abs, max_rel, us
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vpu_ref_data.inc"

#define N 1024
#define BUF_BYTES (N * 4)

static double dabs(double x) { return x < 0.0 ? -x : x; }

static int kernel_io(const s600_kernel_t *k, size_t *nin, size_t *out_sz)
{
    size_t i;
    *nin = 0;
    *out_sz = 0;
    for (i = 0; i < k->nbufs; ++i) {
        if (k->bufs[i].usage == S600_USAGE_IN)
            ++(*nin);
        else if (k->bufs[i].usage == S600_USAGE_OUT)
            *out_sz = (size_t)k->bufs[i].size;
    }
    return 0;
}

static int run(s600_ctx *ctx, const s600_kernel_t *k,
               const float *a, const float *b, float *out, double *us)
{
    const void *ins[2] = { a, b };
    size_t nin = 0, out_sz = 0;
    kernel_io(k, &nin, &out_sz);
    return s600_run(ctx, k, ins, nin, out, out_sz, us);
}

static void report_ref(const char *name, const float *ref, const float *out,
                       int n, double us)
{
    int i, exact = 0;
    double maxabs = 0.0, maxrel = 0.0;
    for (i = 0; i < n; ++i) {
        double e = dabs((double)out[i] - (double)ref[i]);
        double rel = e / (dabs((double)ref[i]) > 1e-6 ? dabs((double)ref[i]) : 1e-6);
        if (out[i] == ref[i]) ++exact;
        if (e > maxabs) maxabs = e;
        if (rel > maxrel) maxrel = rel;
    }
    printf("%-10s %4d  %4d/%-4d  max_abs=%9.3e  max_rel=%9.3e  %7.2f us\n",
           name, n, exact, n, maxabs, maxrel, us);
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    float *a = aligned_alloc(64, BUF_BYTES);
    float *b = aligned_alloc(64, BUF_BYTES);
    float *out = aligned_alloc(64, BUF_BYTES);
    float ref[N];
    double us;
    int i;

    if (!ctx || !a || !b || !out) {
        fprintf(stderr, "init failed\n");
        return 1;
    }

    /* ---------------- 672B binary (1x1024 f32) ---------------- */
    for (i = 0; i < N; ++i) {
        a[i] = (float)((i * 37) % 101 - 50) / 13.0f;
        b[i] = (float)((i * 53) % 97 - 48) / 11.0f;
        if (b[i] == 0.0f) b[i] = 0.25f;
    }
    {
        struct { const char *name; const s600_kernel_t *k; int kind; } ops[] = {
            { "add", &s600_kernel_vpu_add, 0 },
            { "sub", &s600_kernel_vpu_sub, 1 },
            { "mul", &s600_kernel_vpu_mul, 2 },
            { "max", &s600_kernel_vpu_max, 3 },
            { "min", &s600_kernel_vpu_min, 4 },
        };
        size_t j;
        for (j = 0; j < sizeof(ops) / sizeof(ops[0]); ++j) {
            for (i = 0; i < N; ++i) {
                switch (ops[j].kind) {
                case 0: ref[i] = a[i] + b[i]; break;
                case 1: ref[i] = a[i] - b[i]; break;
                case 2: ref[i] = a[i] * b[i]; break;
                case 3: ref[i] = a[i] > b[i] ? a[i] : b[i]; break;
                default: ref[i] = a[i] < b[i] ? a[i] : b[i]; break;
                }
            }
            if (run(ctx, ops[j].k, a, b, out, &us) != 0) {
                fprintf(stderr, "%s failed\n", ops[j].name);
                return 1;
            }
            report_ref(ops[j].name, ref, out, N, us);
        }
    }

    /* ---------------- 560B unary (1x1024 f32, first 256 checked) ---- */
    {
        struct { const char *name; const s600_kernel_t *k;
                 const float *in; const float *ref; } ops[] = {
            { "exp",   &s600_kernel_vpu_exp,   f32_in_exp,   f32_ref_exp },
            { "sin",   &s600_kernel_vpu_sin,   f32_in_sin,   f32_ref_sin },
            { "cos",   &s600_kernel_vpu_cos,   f32_in_cos,   f32_ref_cos },
            { "sqrt",  &s600_kernel_vpu_sqrt,  f32_in_sqrt,  f32_ref_sqrt },
            { "rec",   &s600_kernel_vpu_rec,   f32_in_rec,   f32_ref_rec },
            { "exp2",  &s600_kernel_vpu_exp2,  f32_in_exp2,  f32_ref_exp2 },
            { "sinpi", &s600_kernel_vpu_sinpi, f32_in_sinpi, f32_ref_sinpi },
            { "cospi", &s600_kernel_vpu_cospi, f32_in_cospi, f32_ref_cospi },
        };
        size_t j;
        for (j = 0; j < sizeof(ops) / sizeof(ops[0]); ++j) {
            memset(a, 0, BUF_BYTES);
            memcpy(a, ops[j].in, 256 * sizeof(float));
            if (run(ctx, ops[j].k, a, NULL, out, &us) != 0) {
                fprintf(stderr, "%s failed\n", ops[j].name);
                return 1;
            }
            report_ref(ops[j].name, ops[j].ref, out, 256, us);
        }
    }

    /* ---------------- 528B unary (1x1024 f32) ---------------- */
    for (i = 0; i < N; ++i)
        a[i] = (float)((i * 41) % 101 - 50) / 17.0f;
    {
        struct { const char *name; const s600_kernel_t *k; int kind; } ops[] = {
            { "id",   &s600_kernel_vpu_id,   0 },
            { "relu", &s600_kernel_vpu_relu, 1 },
            { "min0", &s600_kernel_vpu_min0, 2 },
            { "zero", &s600_kernel_vpu_zero, 3 },
            { "neg",  &s600_kernel_vpu_neg,  4 },
        };
        size_t j;
        for (j = 0; j < sizeof(ops) / sizeof(ops[0]); ++j) {
            for (i = 0; i < N; ++i) {
                switch (ops[j].kind) {
                case 0: ref[i] = a[i]; break;
                case 1: ref[i] = a[i] > 0.0f ? a[i] : 0.0f; break;
                case 2: ref[i] = a[i] < 0.0f ? a[i] : 0.0f; break;
                case 3: ref[i] = 0.0f; break;
                default: ref[i] = -a[i]; break;
                }
            }
            if (run(ctx, ops[j].k, a, NULL, out, &us) != 0) {
                fprintf(stderr, "%s failed\n", ops[j].name);
                return 1;
            }
            report_ref(ops[j].name, ref, out, N, us);
        }
    }

    /* ---------------- 736B binary+unary: div (first 256) ------------ */
    memset(a, 0, BUF_BYTES);
    memset(b, 0, BUF_BYTES);
    memcpy(a, f32_div_a, 256 * sizeof(float));
    memcpy(b, f32_div_b, 256 * sizeof(float));
    if (run(ctx, &s600_kernel_vpu_div, a, b, out, &us) != 0) {
        fprintf(stderr, "div failed\n");
        return 1;
    }
    report_ref("div", f32_div_ref, out, 256, us);

    /* ---------------- parameterised mixed binary (slot mixing) -------- */
    {
        uint8_t *img = aligned_alloc(64, S600_VPU_IMAGE_LEN);
        s600_kernel_t k;
        const char *ops[4] = { "add", "add", "mul", "mul" };
        if (!img || s600_vpu_binary_make(ops, &k, img) != 0) {
            fprintf(stderr, "binary_make failed\n");
            return 1;
        }
        for (i = 0; i < N; ++i) {
            a[i] = (float)((i * 29) % 97 - 48) / 19.0f;
            b[i] = (float)((i * 61) % 89 - 44) / 23.0f;
        }
        if (run(ctx, &k, a, b, out, &us) != 0) {
            fprintf(stderr, "mixed binary failed\n");
            return 1;
        }
        for (i = 0; i < N; ++i) {
            int chunk = i / 64;
            int slot = chunk % 4; /* 0,1 -> add; 2,3 -> mul */
            ref[i] = slot < 2 ? a[i] + b[i] : a[i] * b[i];
        }
        printf("%-10s %4d  (slot2/4=add, slot6/8=mul)\n", "mix_addmul", N);
        report_ref("mix_addmul", ref, out, N, us);
        free(img);
    }

    /* ---------------- parameterised 736: a + 2^b (first 256) -------- */
    {
        uint8_t *img = aligned_alloc(64, S600_VPU_IMAGE_LEN);
        s600_kernel_t k;
        const char *bins[4] = { "add", "add", "add", "add" };
        const char *unys[4] = { "exp2", "exp2", "exp2", "exp2" };
        if (!img || s600_vpu_736_make(bins, unys, &k, img) != 0) {
            fprintf(stderr, "736_make failed\n");
            return 1;
        }
        memset(a, 0, BUF_BYTES);
        memset(b, 0, BUF_BYTES);
        memcpy(a, f32_in_exp, 256 * sizeof(float));
        memcpy(b, f32_in_exp2, 256 * sizeof(float));
        if (run(ctx, &k, a, b, out, &us) != 0) {
            fprintf(stderr, "a+exp2(b) failed\n");
            return 1;
        }
        for (i = 0; i < 256; ++i)
            ref[i] = a[i] + f32_ref_exp2[i];
        report_ref("a+exp2(b)", ref, out, 256, us);
        free(img);
    }

    /* ---------------- benchmark a few kernels ---------------- */
    {
        const s600_kernel_t *bench[] = { &s600_kernel_vpu_mul,
                                         &s600_kernel_vpu_exp,
                                         &s600_kernel_vpu_div };
        const char *names[] = { "mul", "exp", "div" };
        size_t j;
        for (j = 0; j < 3; ++j) {
            size_t nin = 0, out_sz = 0;
            const void *ins[2] = { a, b };
            double avg;
            kernel_io(bench[j], &nin, &out_sz);
            if (s600_bench(ctx, bench[j], ins, nin, out, out_sz, 200, &avg) != 0) {
                fprintf(stderr, "bench %s failed\n", names[j]);
                return 1;
            }
            printf("bench %-6s 200 iters: %.2f us/iter\n", names[j], avg);
        }
    }

    free(a); free(b); free(out);
    s600_close(ctx);
    return 0;
}
