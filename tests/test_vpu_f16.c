/* test_vpu_f16.c -- board test for the f16x2 (half2) VPU kernels.
 *
 *   f16 binary : 2048 f16 per 4KB buffer (672B template, imm bit29 set)
 *   f16 unary  : 64 f16 in the first 128B of a 256B buffer (560B f16 template)
 *
 * Binary refs are computed locally (f16 add/sub/mul/max/min is exact in f32
 * then rounded to f16 RNE, same as numpy float16).  Unary refs come from
 * tests/gen_vpu_ref.py (float32 op then round to f16, as numpy does) so no
 * libm is needed.
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vpu_ref_data.inc"

static uint32_t g_rng = 0x9e3779b9u;
static float frand(float lo, float hi)
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return lo + (hi - lo) * ((float)(g_rng >> 8) / 16777216.0f);
}

/* ---- IEEE 754 binary16 helpers (round to nearest even) ---- */
static float half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            int e = 0;
            do { ++e; man <<= 1; } while (!(man & 0x400u));
            man &= 0x3ffu;
            f = sign | ((uint32_t)(127 - 14 - e) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (man << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    { float out; memcpy(&out, &f, 4); return out; }
}

static uint16_t float_to_half(float x)
{
    uint32_t f;
    uint32_t sign, exp, man;
    int e;
    memcpy(&f, &x, 4);
    sign = (f >> 16) & 0x8000u;
    exp = (f >> 23) & 0xffu;
    man = f & 0x7fffffu;
    if (exp == 0xff)
        return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0u));
    e = (int)exp - 127 + 15;
    if (e >= 31)
        return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        uint32_t m;
        uint32_t sticky;
        if (e < -10)
            return (uint16_t)sign;
        {
            int sh = 1 - e + 13; /* how far to shift the 24-bit significand */
            uint32_t sig = man | 0x800000u;
            m = sig >> sh;
            sticky = sig & ((1u << sh) - 1u);
            if (sticky > (1u << (sh - 1)) ||
                (sticky == (1u << (sh - 1)) && (m & 1u)))
                ++m;
        }
        return (uint16_t)(sign | m);
    }
    {
        uint32_t round_bit = 1u << 12;
        uint32_t m = man >> 13;
        uint32_t rem = man & 0x1fffu;
        if (rem > round_bit || (rem == round_bit && (m & 1u)))
            ++m;
        if (m == 0x400u) { m = 0; ++e; }
        if (e >= 31)
            return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | ((uint32_t)e << 10) | m);
    }
}

static int io_of(const s600_kernel_t *k, size_t *nin, size_t *out_sz)
{
    size_t i;
    *nin = 0; *out_sz = 0;
    for (i = 0; i < k->nbufs; ++i) {
        if (k->bufs[i].usage == S600_USAGE_IN)
            ++(*nin);
        else if (k->bufs[i].usage == S600_USAGE_OUT)
            *out_sz = (size_t)k->bufs[i].size;
    }
    return 0;
}

static int run2(s600_ctx *ctx, const s600_kernel_t *k, const void *a,
                const void *b, void *out, double *us)
{
    const void *ins[2] = { a, b };
    size_t nin = 0, out_sz = 0;
    io_of(k, &nin, &out_sz);
    return s600_run(ctx, k, ins, nin, out, out_sz, us);
}

static void report(const char *name, const uint16_t *ref, const uint16_t *got,
                   int n, double us)
{
    int i, exact = 0;
    double maxabs = 0.0, maxrel = 0.0;
    for (i = 0; i < n; ++i) {
        float r = half_to_float(ref[i]);
        float g = half_to_float(got[i]);
        double e = (double)g - (double)r;
        double rel;
        if (e < 0.0) e = -e;
        rel = e / ((double)r < 0.0 ? -(double)r : (double)r);
        rel = e / (((double)r < 0.0 ? -(double)r : (double)r) > 1e-4
                       ? ((double)r < 0.0 ? -(double)r : (double)r) : 1e-4);
        if (got[i] == ref[i]) ++exact;
        if (e > maxabs) maxabs = e;
        if (rel > maxrel) maxrel = rel;
    }
    printf("%-10s %4d  %4d/%-4d  max_abs=%9.3e  max_rel=%9.3e  %7.2f us\n",
           name, n, exact, n, maxabs, maxrel, us);
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    uint16_t *in0 = aligned_alloc(64, 4096);
    uint16_t *in1 = aligned_alloc(64, 4096);
    uint16_t *out = aligned_alloc(64, 4096);
    uint16_t ref[2048];
    double us;
    int i;

    if (!ctx || !in0 || !in1 || !out) {
        fprintf(stderr, "init failed\n");
        return 1;
    }

    /* ---------------- f16x2 binary: 2048 f16 per 4KB buffer -------- */
    {
        struct { const char *name; const s600_kernel_t *k; int kind; } ops[] = {
            { "f16_add", &s600_kernel_vpu_f16_add, 0 },
            { "f16_sub", &s600_kernel_vpu_f16_sub, 1 },
            { "f16_mul", &s600_kernel_vpu_f16_mul, 2 },
            { "f16_max", &s600_kernel_vpu_f16_max, 3 },
            { "f16_min", &s600_kernel_vpu_f16_min, 4 },
        };
        size_t j;
        for (j = 0; j < sizeof(ops) / sizeof(ops[0]); ++j) {
            int n = 2048;
            for (i = 0; i < n; ++i) {
                in0[i] = float_to_half(frand(-2.0f, 2.0f));
                in1[i] = float_to_half(frand(-2.0f, 2.0f));
            }
            if (run2(ctx, ops[j].k, in0, in1, out, &us) != 0) {
                fprintf(stderr, "%s failed\n", ops[j].name);
                return 1;
            }
            for (i = 0; i < n; ++i) {
                float a = half_to_float(in0[i]), b = half_to_float(in1[i]);
                float r;
                switch (ops[j].kind) {
                case 0: r = a + b; break;
                case 1: r = a - b; break;
                case 2: r = a * b; break;
                case 3: r = a > b ? a : b; break;
                default: r = a < b ? a : b; break;
                }
                ref[i] = float_to_half(r);
            }
            report(ops[j].name, ref, out, n, us);
        }
    }

    /* ---------------- f16x2 unary: 64 f16 in first 128B of 256B ---- */
    {
        struct { const char *name; const s600_kernel_t *k;
                 const uint16_t *in; const uint16_t *ref; } ops[] = {
            { "f16_exp",   &s600_kernel_vpu_f16_exp,   f16_in_exp,   f16_ref_exp },
            { "f16_sin",   &s600_kernel_vpu_f16_sin,   f16_in_sin,   f16_ref_sin },
            { "f16_cos",   &s600_kernel_vpu_f16_cos,   f16_in_cos,   f16_ref_cos },
            { "f16_exp2",  &s600_kernel_vpu_f16_exp2,  f16_in_exp2,  f16_ref_exp2 },
            { "f16_sinpi", &s600_kernel_vpu_f16_sinpi, f16_in_sinpi, f16_ref_sinpi },
            { "f16_cospi", &s600_kernel_vpu_f16_cospi, f16_in_cospi, f16_ref_cospi },
            { "f16_sqrt",  &s600_kernel_vpu_f16_sqrt,  f16_in_sqrt,  f16_ref_sqrt },
            { "f16_rec",   &s600_kernel_vpu_f16_rec,   f16_in_rec,   f16_ref_rec },
        };
        size_t j;
        for (j = 0; j < sizeof(ops) / sizeof(ops[0]); ++j) {
            memset(in0, 0, 256);
            memcpy(in0, ops[j].in, 64 * sizeof(uint16_t));
            if (run2(ctx, ops[j].k, in0, NULL, out, &us) != 0) {
                fprintf(stderr, "%s failed\n", ops[j].name);
                return 1;
            }
            report(ops[j].name, ops[j].ref, out, 64, us);
        }
    }

    /* sanity check of the f16 conversion helpers */
    {
        struct { float f; uint16_t h; } v[] = {
            { 1.0f, 0x3c00 }, { -2.0f, 0xc000 }, { 0.5f, 0x3800 },
            { 0.0f, 0x0000 }, { 65504.0f, 0x7bff }, { 0.25f, 0x3400 },
        };
        size_t j;
        for (j = 0; j < sizeof(v) / sizeof(v[0]); ++j) {
            if (float_to_half(v[j].f) != v[j].h ||
                half_to_float(v[j].h) != v[j].f) {
                fprintf(stderr, "f16 helper self-check failed at %zu\n", j);
                return 1;
            }
        }
    }

    free(in0); free(in1); free(out);
    s600_close(ctx);
    return 0;
}
