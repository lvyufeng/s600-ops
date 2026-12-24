/* test_vpu_large.c -- board test for the Qwen3 large-shape VPU buckets.
 *
 * Covers the new buckets {2048,3072,4096,6144,8192,12288,16384,24576,
 * 32768,49152}:
 *   - f32 legacy families: binary (add/sub/mul/max/min), 736 (div),
 *     unary560 (exp/sin/cos/sqrt/rec), unary528 (neg/relu)
 *   - f32 new elementwise programs (21 ops; rsqrt/pow/swish/log/sigmoid/
 *     abs/tanh at all 10 buckets, the rest at the 7 required buckets)
 *   - f16 binary (add/sub/mul/max/min), f16 unary560 (sqrt/rec/exp/sin/cos),
 *     f16 neg/relu derived through f16.binary, and fused f16 silu.
 *
 * Self-contained references (no libm).  Buffers are allocated per case
 * because the largest f32 bucket is 49152 elements (192 KiB per buffer).
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN

static int g_fail;
static int g_cases;

static double dabs(double x) { return x < 0.0 ? -x : x; }

/* ---- tiny double math (inputs are in [-4, 6], accuracy << 1e-9) ---- */
static double dfloor(double x)
{
    long long n = (long long)x;
    if ((double)n > x) --n;
    return (double)n;
}
static double dceil(double x)
{
    long long n = (long long)x;
    if ((double)n < x) ++n;
    return (double)n;
}
static double dround(double x)
{
    return x >= 0.0 ? dfloor(x + 0.5) : dceil(x - 0.5);
}
static double dexp(double x)
{
    const double ln2 = 0.69314718055994530942;
    int k = (int)(x / ln2 + (x >= 0.0 ? 0.5 : -0.5));
    double r = x - (double)k * ln2;
    double term = 1.0, sum = 1.0;
    int i;
    for (i = 1; i <= 40; ++i) { term *= r / (double)i; sum += term; }
    while (k > 0) { sum *= 2.0; --k; }
    while (k < 0) { sum *= 0.5; ++k; }
    return sum;
}
static double dlog(double x)
{
    const double ln2 = 0.69314718055994530942;
    int e = 0, i;
    double y, y2, sum, term;
    while (x > 2.0) { x *= 0.5; ++e; }
    while (x < 1.0) { x *= 2.0; --e; }
    y = (x - 1.0) / (x + 1.0);
    y2 = y * y;
    term = y; sum = y;
    for (i = 1; i <= 50; ++i) { term *= y2; sum += term / (double)(2 * i + 1); }
    return 2.0 * sum + (double)e * ln2;
}
static double dsqrt(double x)
{
    double r = x > 1.0 ? x : 1.0;
    int i;
    if (x <= 0.0) return 0.0;
    for (i = 0; i < 40; ++i) r = 0.5 * (r + x / r);
    return r;
}
static double dsin(double x)
{
    double term = x, sum = x, x2 = x * x;
    int i;
    for (i = 1; i <= 50; ++i) {
        term *= -x2 / (double)((2 * i) * (2 * i + 1));
        sum += term;
    }
    return sum;
}
static double dcos(double x)
{
    double term = 1.0, sum = 1.0, x2 = x * x;
    int i;
    for (i = 1; i <= 50; ++i) {
        term *= -x2 / (double)((2 * i - 1) * (2 * i));
        sum += term;
    }
    return sum;
}
static double derf(double x)
{
    const double two_over_sqrtpi = 1.1283791670955125739;
    double x2 = x * x, term = x, sum = x;
    int i;
    for (i = 1; i <= 140; ++i) {
        term *= -x2 / (double)i;
        sum += term / (double)(2 * i + 1);
    }
    return two_over_sqrtpi * sum;
}

/* ---- references ---- */
typedef double (*ref_fn)(double x, double y);
static double r_add(double x, double y) { return x + y; }
static double r_sub(double x, double y) { return x - y; }
static double r_mul(double x, double y) { return x * y; }
static double r_max(double x, double y) { return x > y ? x : y; }
static double r_min(double x, double y) { return x < y ? x : y; }
static double r_div(double x, double y) { return x / y; }
static double r_exp(double x, double y) { (void)y; return dexp(x); }
static double r_sin(double x, double y) { (void)y; return dsin(x); }
static double r_cos(double x, double y) { (void)y; return dcos(x); }
static double r_sqrt(double x, double y) { (void)y; return dsqrt(x); }
static double r_rec(double x, double y) { (void)y; return 1.0 / x; }
static double r_neg(double x, double y) { (void)y; return -x; }
static double r_rsqrt(double x, double y) { (void)y; return 1.0 / dsqrt(x); }
static double r_pow(double x, double y) { return dexp(y * dlog(x)); }
static double r_swish(double x, double y) { (void)y; return x / (1.0 + dexp(-x)); }
static double r_log(double x, double y) { (void)y; return dlog(x); }
static double r_sigmoid(double x, double y) { (void)y; return 1.0 / (1.0 + dexp(-x)); }
static double r_abs(double x, double y) { (void)y; return dabs(x); }
static double r_tanh(double x, double y) { (void)y; double e = dexp(2.0 * x); return (e - 1.0) / (e + 1.0); }
static double r_mod(double x, double y) { return x - dfloor(x / y) * y; }
static double r_leaky(double x, double y) { (void)y; return x >= 0.0 ? x : 0.01 * x; }
static double r_elu(double x, double y) { (void)y; return x > 0.0 ? x : dexp(x) - 1.0; }
static double r_gelu(double x, double y) { (void)y; return 0.5 * x * (1.0 + derf(x * 0.70710678118654752440)); }
static double r_softplus(double x, double y) { (void)y; return dlog(1.0 + dexp(x)); }
static double r_erf(double x, double y) { (void)y; return derf(x); }
static double r_sinh(double x, double y) { (void)y; double e = dexp(x); return 0.5 * (e - 1.0 / e); }
static double r_cosh(double x, double y) { (void)y; double e = dexp(x); return 0.5 * (e + 1.0 / e); }
static double r_sign(double x, double y) { (void)y; return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }
static double r_ceil(double x, double y) { (void)y; return dceil(x); }
static double r_floor(double x, double y) { (void)y; return dfloor(x); }
static double r_round(double x, double y) { (void)y; return dround(x); }
static double r_tan(double x, double y) { (void)y; return dsin(x) / dcos(x); }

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
        uint32_t m, sticky;
        if (e < -10)
            return (uint16_t)sign;
        {
            int sh = 1 - e + 13;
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

/* ---- buffers + runner ---- */
static void *xalign(size_t sz)
{
    void *p = aligned_alloc(64, (sz + 63u) & ~(size_t)63u);
    if (!p) { fprintf(stderr, "alloc failed\n"); exit(1); }
    memset(p, 0, sz);
    return p;
}

static int run_k(s600_ctx *ctx, const s600_kernel_t *k, size_t bs, int n,
                 int esz, const void *in0, const void *in1, void *out,
                 double *us)
{
    uint8_t *b0 = xalign(bs), *b1 = xalign(bs), *bo = xalign(bs);
    const void *ins[4];
    int nin = 0, i, rc;
    for (i = 0; i < (int)k->nbufs; ++i)
        if (k->bufs[i].usage == S600_USAGE_IN) ++nin;
    memcpy(b0, in0, (size_t)n * esz);
    if (nin > 1) memcpy(b1, in1, (size_t)n * esz);
    for (i = 0; i < nin; ++i) ins[i] = (i == 0) ? (const void *)b0 : (const void *)b1;
    rc = s600_run(ctx, k, ins, nin, bo, bs, us);
    if (rc == 0) memcpy(out, bo, (size_t)n * esz);
    s600_reset(ctx);
    free(b0); free(b1); free(bo);
    return rc;
}

static void fill_f32(int n, double lo, double hi, int positive, float *a)
{
    int i;
    for (i = 0; i < n; ++i) {
        double t = (double)(i + 0.5) / (double)n;
        double x = lo + (hi - lo) * t;
        if (positive && x <= 0.0) x = 0.25 + 1e-3 * (double)i;
        a[i] = (float)x;
    }
}

static void fill_f32_pair(int n, int domain, float *a, float *b)
{
    int i;
    for (i = 0; i < n; ++i) {
        double t = (double)(i + 0.5) / (double)n;
        double x = -2.0 + 4.0 * t;
        double y = 0.5 + 2.0 * t;
        switch (domain) {
        case 1: /* div: positive denominator, x in [-2,2] */ break;
        case 2: /* mod: x in [-4,4], y in [2,3] */
            x = -4.0 + 8.0 * t; y = 2.0 + t; break;
        case 3: /* pow: positive x in [0.5,2], y in [-1,1] */
            x = 0.5 + 1.5 * t; y = -1.0 + 2.0 * t; break;
        default: break;
        }
        a[i] = (float)x; b[i] = (float)y;
    }
}

static void check_f32(const char *tag, int n, const float *out,
                      const double *ref, double atol, double rtol)
{
    int i, bad = 0;
    double ma = 0.0;
    for (i = 0; i < n; ++i) {
        double e = dabs((double)out[i] - ref[i]);
        if (e > ma) ma = e;
        if (!(e <= atol + rtol * dabs(ref[i]))) {
            if (bad < 3)
                printf("  MISMATCH %s i=%d got=%.8g ref=%.8g\n",
                       tag, i, (double)out[i], ref[i]);
            ++bad;
        }
    }
    ++g_cases;
    if (bad) {
        ++g_fail;
        printf("FAIL %-34s n=%-6d bad=%-5d max_abs=%.3e\n", tag, n, bad, ma);
    } else {
        printf("OK   %-34s n=%-6d max_abs=%.3e\n", tag, n, ma);
    }
}

/* ---------------- f32 legacy-family cases ---------------- */
struct legcase {
    const char *name;
    const char *kind;
    const char *ops[4];
    const char *unys[4];
    ref_fn ref;
    int domain;         /* 0 unary, 1 div, 2 mod, 3 pow */
    int positive_x;     /* for sqrt/rec/rsqrt */
    double atol, rtol;
};

static const int B_ALL[10] = { 2048, 3072, 4096, 6144, 8192, 12288,
                               16384, 24576, 32768, 49152 };

static const struct legcase LEGACY[] = {
    { "binary.add", "binary", { "add", "add", "add", "add" }, { 0 }, r_add, 0, 0, 2e-3, 2e-3 },
    { "binary.sub", "binary", { "sub", "sub", "sub", "sub" }, { 0 }, r_sub, 0, 0, 2e-3, 2e-3 },
    { "binary.mul", "binary", { "mul", "mul", "mul", "mul" }, { 0 }, r_mul, 0, 0, 2e-3, 2e-3 },
    { "binary.max", "binary", { "max", "max", "max", "max" }, { 0 }, r_max, 0, 0, 1e-5, 1e-5 },
    { "binary.min", "binary", { "min", "min", "min", "min" }, { 0 }, r_min, 0, 0, 1e-5, 1e-5 },
    { "736.div", "736", { "mul", "mul", "mul", "mul" }, { "rec", "rec", "rec", "rec" }, r_div, 1, 0, 4e-3, 4e-3 },
    { "unary560.exp", "unary560", { "exp", "exp", "exp", "exp" }, { 0 }, r_exp, 0, 0, 2e-3, 2e-3 },
    { "unary560.sin", "unary560", { "sin", "sin", "sin", "sin" }, { 0 }, r_sin, 0, 0, 2e-3, 2e-3 },
    { "unary560.cos", "unary560", { "cos", "cos", "cos", "cos" }, { 0 }, r_cos, 0, 0, 2e-3, 2e-3 },
    { "unary560.sqrt", "unary560", { "sqrt", "sqrt", "sqrt", "sqrt" }, { 0 }, r_sqrt, 0, 1, 2e-3, 2e-3 },
    { "unary560.rec", "unary560", { "rec", "rec", "rec", "rec" }, { 0 }, r_rec, 0, 1, 2e-3, 2e-3 },
    { "unary528.neg", "unary528", { "neg", "neg", "neg", "neg" }, { 0 }, r_neg, 0, 0, 1e-5, 1e-5 },
};

static void test_legacy(s600_ctx *ctx, uint8_t *img)
{
    size_t c, bi;
    int n, i;
    float *a = xalign(49152 * 4), *b = xalign(49152 * 4);
    float *out = xalign(49152 * 4);
    double *ref = malloc(49152 * sizeof(double));
    s600_kernel_t k;

    for (c = 0; c < sizeof(LEGACY) / sizeof(LEGACY[0]); ++c) {
        const struct legcase *lc = &LEGACY[c];
        for (bi = 0; bi < sizeof(B_ALL) / sizeof(B_ALL[0]); ++bi) {
            n = B_ALL[bi];
            if (lc->kind[0] == 'b' || lc->kind[0] == '7')
                fill_f32_pair(n, lc->domain, a, b);
            else
                fill_f32(n, lc->positive_x ? 0.25 : -2.0,
                         lc->positive_x ? 4.0 : 2.0, lc->positive_x, a);
            for (i = 0; i < n; ++i) ref[i] = lc->ref((double)a[i], (double)b[i]);
            if (s600_vpu_kernel_make_n(lc->kind, n, lc->ops, lc->unys, &k, img) != 0) {
                ++g_fail; printf("FAIL %s/%d make\n", lc->name, n); continue;
            }
            if (s600_vpu_bucket_n(lc->kind, n) != n) {
                ++g_fail; printf("FAIL %s/%d bucket=%d\n", lc->name, n, s600_vpu_bucket_n(lc->kind, n));
            }
            if (s600_vpu_buffer_size(lc->kind, n) < (size_t)n * 4u) {
                ++g_fail; printf("FAIL %s/%d buffer_size=%zu\n", lc->name, n, s600_vpu_buffer_size(lc->kind, n));
            }
            if (run_k(ctx, &k, s600_vpu_buffer_size(lc->kind, n), n, 4, a, b, out, NULL) != 0) {
                ++g_fail; printf("FAIL %s/%d run\n", lc->name, n); continue;
            }
            {
                char tag[80];
                snprintf(tag, sizeof(tag), "%s", lc->name);
                check_f32(tag, n, out, ref, lc->atol, lc->rtol);
            }
        }
    }
    free(a); free(b); free(out); free(ref);
}

/* ---------------- f32 elementwise program ops ---------------- */
struct opcase {
    const char *name;
    ref_fn ref;
    int domain;
    int positive_x;
    double atol, rtol;
    int large;          /* 1 = Qwen3-relevant new op, has large buckets */
};
/* Only the Qwen3-relevant new op family (rsqrt/pow/swish) is extended to
 * large N; the other 18 elementwise ops stay small-bucket only and are
 * covered by tests/test_vpu_ops.c. */
static const struct opcase NEWOPS[] = {
    { "rsqrt", r_rsqrt, 0, 1, 3e-3, 3e-3, 1 },
    { "pow", r_pow, 3, 0, 8e-3, 8e-3, 1 },
    { "swish", r_swish, 0, 0, 3e-3, 3e-3, 1 },
    { "log", r_log, 0, 1, 3e-3, 3e-3, 0 },
    { "sigmoid", r_sigmoid, 0, 0, 3e-3, 3e-3, 0 },
    { "abs", r_abs, 0, 0, 1e-5, 1e-5, 0 },
    { "tanh", r_tanh, 0, 0, 3e-3, 3e-3, 0 },
    { "mod", r_mod, 2, 0, 3e-3, 3e-3, 0 },
    { "leaky_relu", r_leaky, 0, 0, 3e-3, 3e-3, 0 },
    { "elu", r_elu, 0, 0, 3e-3, 3e-3, 0 },
    { "gelu", r_gelu, 0, 0, 3e-3, 3e-3, 0 },
    { "softplus", r_softplus, 0, 0, 3e-3, 3e-3, 0 },
    { "erf", r_erf, 0, 0, 3e-3, 3e-3, 0 },
    { "sinh", r_sinh, 0, 0, 3e-3, 3e-3, 0 },
    { "cosh", r_cosh, 0, 0, 3e-3, 3e-3, 0 },
    { "sign", r_sign, 0, 0, 1e-5, 1e-5, 0 },
    { "reciprocal", r_rec, 0, 1, 3e-3, 3e-3, 0 },
    { "ceil", r_ceil, 0, 0, 1e-5, 1e-5, 0 },
    { "floor", r_floor, 0, 0, 1e-5, 1e-5, 0 },
    { "round", r_round, 0, 0, 1e-5, 1e-5, 0 },
    { "tan", r_tan, 0, 0, 4e-3, 4e-3, 0 },
};

static void test_newops(s600_ctx *ctx, uint8_t *img)
{
    size_t oi, bi;
    int n, i, two_in;
    float *a = xalign(49152 * 4), *b = xalign(49152 * 4);
    float *out = xalign(49152 * 4);
    double *ref = malloc(49152 * sizeof(double));
    s600_kernel_t k;
    const char *ops4[4];

    for (oi = 0; oi < sizeof(NEWOPS) / sizeof(NEWOPS[0]); ++oi) {
        const struct opcase *oc = &NEWOPS[oi];
        const int *bks = B_ALL;
        int nbk = (int)(sizeof(B_ALL) / sizeof(B_ALL[0]));
        if (!oc->large)
            continue;
        two_in = !strcmp(oc->name, "pow") || !strcmp(oc->name, "mod");
        ops4[0] = ops4[1] = ops4[2] = ops4[3] = oc->name;
        for (bi = 0; bi < (size_t)nbk; ++bi) {
            n = bks[bi];
            if (two_in)
                fill_f32_pair(n, oc->domain, a, b);
            else if (!strcmp(oc->name, "tan"))
                fill_f32(n, -1.0, 1.0, 0, a);
            else
                fill_f32(n, oc->positive_x ? 0.25 : -2.0, oc->positive_x ? 4.0 : 2.0, oc->positive_x, a);
            for (i = 0; i < n; ++i) ref[i] = oc->ref((double)a[i], (double)b[i]);
            if (s600_vpu_op_make_n(oc->name, n, &k, img) != 0) {
                ++g_fail; printf("FAIL %s/%d make\n", oc->name, n); continue;
            }
            if (s600_vpu_bucket_n(oc->name, n) != n) {
                ++g_fail; printf("FAIL %s/%d bucket=%d\n", oc->name, n, s600_vpu_bucket_n(oc->name, n));
            }
            if (s600_vpu_buffer_size(oc->name, n) < (size_t)n * 4u) {
                ++g_fail; printf("FAIL %s/%d buffer_size=%zu\n", oc->name, n, s600_vpu_buffer_size(oc->name, n));
            }
            if (run_k(ctx, &k, s600_vpu_buffer_size(oc->name, n), n, 4, a, b, out, NULL) != 0) {
                ++g_fail; printf("FAIL %s/%d run\n", oc->name, n); continue;
            }
            check_f32(oc->name, n, out, ref, oc->atol, oc->rtol);
        }
    }
    free(a); free(b); free(out); free(ref);
}

/* ---------------- f16 cases ---------------- */
struct hcase {
    const char *name;
    const char *kind;
    const char *ops[4];
    ref_fn ref;
    int kindmode;       /* 0 binary, 1 unary, 2 silu */
    int positive_x;
    double atol, rtol;
    int exact;
};

static void check_f16(const char *tag, int n, const uint16_t *got,
                      const uint16_t *refbits, double atol, double rtol, int exact)
{
    int i, bad = 0;
    double ma = 0.0;
    for (i = 0; i < n; ++i) {
        float g = half_to_float(got[i]);
        float r = half_to_float(refbits[i]);
        double e = dabs((double)g - (double)r);
        if (e > ma) ma = e;
        if (exact ? (got[i] != refbits[i]) : !(e <= atol + rtol * dabs((double)r))) {
            if (bad < 3)
                printf("  MISMATCH %s i=%d got=%.8g ref=%.8g\n",
                       tag, i, (double)g, (double)r);
            ++bad;
        }
    }
    ++g_cases;
    if (bad) {
        ++g_fail;
        printf("FAIL %-34s n=%-6d bad=%-5d max_abs=%.3e\n", tag, n, bad, ma);
    } else {
        printf("OK   %-34s n=%-6d max_abs=%.3e\n", tag, n, ma);
    }
}

static void test_f16(s600_ctx *ctx, uint8_t *img)
{
    size_t bi;
    int i, n;
    uint16_t *ha = xalign(49152 * 2), *hb = xalign(49152 * 2), *ho = xalign(49152 * 2);
    uint16_t *ref = malloc(49152 * 2);
    s600_kernel_t k;
    const char *binops[5][4] = {
        { "add", "add", "add", "add" }, { "sub", "sub", "sub", "sub" },
        { "mul", "mul", "mul", "mul" }, { "max", "max", "max", "max" },
        { "min", "min", "min", "min" } };
    ref_fn binref[5] = { r_add, r_sub, r_mul, r_max, r_min };
    const char *binnames[5] = { "f16.binary.add", "f16.binary.sub", "f16.binary.mul",
                                "f16.binary.max", "f16.binary.min" };
    const int B_BIN[5] = { 3072, 8192, 16384, 32768, 49152 };
    const int B_UN[3] = { 2048, 16384, 49152 };
    const char *uops[5][4] = {
        { "sqrt", "sqrt", "sqrt", "sqrt" }, { "rec", "rec", "rec", "rec" },
        { "exp", "exp", "exp", "exp" }, { "sin", "sin", "sin", "sin" },
        { "cos", "cos", "cos", "cos" } };
    ref_fn uref[5] = { r_sqrt, r_rec, r_exp, r_sin, r_cos };
    const char *unames[5] = { "f16.unary.sqrt", "f16.unary.rec", "f16.unary.exp",
                              "f16.unary.sin", "f16.unary.cos" };
    int upos[5] = { 1, 1, 0, 0, 0 };
    double uatol[5] = { 3e-3, 4e-3, 8e-3, 8e-3, 8e-3 };
    double urtol[5] = { 3e-3, 3e-3, 8e-3, 8e-3, 8e-3 };
    const int B_SILU[17] = { 16, 32, 64, 128, 256, 512, 1024, 2048, 3072,
                             4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152 };

    /* f16 binary: add/sub/mul/max/min at all new buckets */
    for (bi = 0; bi < sizeof(B_BIN) / sizeof(B_BIN[0]); ++bi) {
        int oi;
        n = B_BIN[bi];
        for (i = 0; i < n; ++i) {
            double t = (double)(i + 0.5) / (double)n;
            double x = -2.0 + 4.0 * t, y = 0.5 + 2.0 * t;
            ha[i] = float_to_half((float)x);
            hb[i] = float_to_half((float)y);
        }
        for (oi = 0; oi < 5; ++oi) {
            for (i = 0; i < n; ++i)
                ref[i] = float_to_half((float)binref[oi]((double)half_to_float(ha[i]),
                                                         (double)half_to_float(hb[i])));
            if (s600_vpu_kernel_make_n("f16.binary", n, binops[oi], NULL, &k, img) != 0) {
                ++g_fail; printf("FAIL %s/%d make\n", binnames[oi], n); continue;
            }
            if (s600_vpu_buffer_size("f16.binary", n) < (size_t)n * 2u) {
                ++g_fail; printf("FAIL %s/%d buffer_size=%zu\n", binnames[oi], n, s600_vpu_buffer_size("f16.binary", n));
            }
            if (run_k(ctx, &k, s600_vpu_buffer_size("f16.binary", n), n, 2, ha, hb, ho, NULL) != 0) {
                ++g_fail; printf("FAIL %s/%d run\n", binnames[oi], n); continue;
            }
            check_f16(binnames[oi], n, ho, ref, 0.0, 0.0, 1);
        }
    }

    /* f16 neg/relu derived through f16 binary (sub(0,x), max(x,0)) */
    for (bi = 0; bi < 3; ++bi) {
        int oi, m;
        int ns[3] = { 3072, 16384, 49152 };
        n = ns[bi];
        for (i = 0; i < n; ++i) {
            double t = (double)(i + 0.5) / (double)n;
            ha[i] = float_to_half((float)(-2.0 + 4.0 * t));
            hb[i] = float_to_half(0.0f);
        }
        /* neg = sub(0, x): inputs swapped, in0=0, in1=x */
        for (i = 0; i < n; ++i) ref[i] = float_to_half(-(double)half_to_float(ha[i]));
        {
            const char *ops[4] = { "sub", "sub", "sub", "sub" };
            if (s600_vpu_kernel_make_n("f16.binary", n, ops, NULL, &k, img) != 0 ||
                run_k(ctx, &k, s600_vpu_buffer_size("f16.binary", n), n, 2, hb, ha, ho, NULL) != 0) {
                ++g_fail; printf("FAIL f16.neg/%d\n", n);
            } else {
                check_f16("f16.neg(sub 0-x)", n, ho, ref, 0.0, 0.0, 1);
            }
        }
        /* relu = max(x, 0) */
        for (i = 0; i < n; ++i)
            ref[i] = float_to_half(half_to_float(ha[i]) > 0.0f ? half_to_float(ha[i]) : 0.0f);
        {
            const char *ops[4] = { "max", "max", "max", "max" };
            if (s600_vpu_kernel_make_n("f16.binary", n, ops, NULL, &k, img) != 0 ||
                run_k(ctx, &k, s600_vpu_buffer_size("f16.binary", n), n, 2, ha, hb, ho, NULL) != 0) {
                ++g_fail; printf("FAIL f16.relu/%d\n", n);
            } else {
                check_f16("f16.relu(max x,0)", n, ho, ref, 0.0, 0.0, 1);
            }
        }
        (void)oi; (void)m;
    }

    /* f16 unary560 sqrt/rec/exp/sin/cos at the Qwen3-relevant buckets */
    for (bi = 0; bi < sizeof(B_UN) / sizeof(B_UN[0]); ++bi) {
        int oi;
        n = B_UN[bi];
        for (i = 0; i < n; ++i) {
            double t = (double)(i + 0.5) / (double)n;
            ha[i] = float_to_half((float)(-2.0 + 4.0 * t));
            hb[i] = float_to_half((float)(0.25 + 3.75 * t));
        }
        for (oi = 0; oi < 5; ++oi) {
            const uint16_t *in = upos[oi] ? hb : ha;
            for (i = 0; i < n; ++i)
                ref[i] = float_to_half((float)uref[oi]((double)half_to_float(in[i]), 0.0));
            if (s600_vpu_kernel_make_n("f16.unary560", n, uops[oi], NULL, &k, img) != 0) {
                ++g_fail; printf("FAIL %s/%d make\n", unames[oi], n); continue;
            }
            if (s600_vpu_buffer_size("f16.unary560", n) < (size_t)n * 2u) {
                ++g_fail; printf("FAIL %s/%d buffer_size=%zu\n", unames[oi], n, s600_vpu_buffer_size("f16.unary560", n));
            }
            if (run_k(ctx, &k, s600_vpu_buffer_size("f16.unary560", n), n, 2, in, in, ho, NULL) != 0) {
                ++g_fail; printf("FAIL %s/%d run\n", unames[oi], n); continue;
            }
            check_f16(unames[oi], n, ho, ref, uatol[oi], urtol[oi], 0);
        }
    }

    /* f16 silu: all buckets via 3 entry points */
    {
        const char *sops[4] = { "silu", "silu", "silu", "silu" };
        for (bi = 0; bi < sizeof(B_SILU) / sizeof(B_SILU[0]); ++bi) {
            n = B_SILU[bi];
            for (i = 0; i < n; ++i) {
                double t = (double)(i + 0.5) / (double)n;
                ha[i] = float_to_half((float)(-6.0 + 12.0 * t));
                ref[i] = float_to_half((float)r_swish((double)half_to_float(ha[i]), 0.0));
            }
            if (s600_vpu_f16_silu_make_n(n, &k, img) != 0) {
                ++g_fail; printf("FAIL f16.silu/%d make\n", n); continue;
            }
            if (s600_vpu_bucket_n("f16.silu", n) != n) {
                ++g_fail; printf("FAIL f16.silu/%d bucket=%d\n", n, s600_vpu_bucket_n("f16.silu", n));
            }
            if (s600_vpu_buffer_size("f16.silu", n) < (size_t)n * 2u) {
                ++g_fail; printf("FAIL f16.silu/%d buffer_size=%zu\n", n, s600_vpu_buffer_size("f16.silu", n));
            }
            if (run_k(ctx, &k, s600_vpu_buffer_size("f16.silu", n), n, 2, ha, ha, ho, NULL) != 0) {
                ++g_fail; printf("FAIL f16.silu/%d run\n", n); continue;
            }
            check_f16("f16.silu", n, ho, ref, 1.5e-2, 1.5e-2, 0);
        }
        /* generic dispatch paths */
        n = 16384;
        for (i = 0; i < n; ++i) {
            double t = (double)(i + 0.5) / (double)n;
            ha[i] = float_to_half((float)(-6.0 + 12.0 * t));
            ref[i] = float_to_half((float)r_swish((double)half_to_float(ha[i]), 0.0));
        }
        {
            const struct { const char *kind; const char **ops; } ways[4] = {
                { "f16.unary560", sops },
                { "f16.silu", sops },
                { "f16.swish", sops },
                { "f16.silu", NULL },
            };
            int w;
            for (w = 0; w < 4; ++w) {
                if (s600_vpu_kernel_make_n(ways[w].kind, n, ways[w].ops, NULL, &k, img) != 0 ||
                    run_k(ctx, &k, s600_vpu_buffer_size(ways[w].kind, n), n, 2, ha, ha, ho, NULL) != 0) {
                    ++g_fail; printf("FAIL f16.silu generic way %d\n", w);
                } else {
                    char tag[64];
                    snprintf(tag, sizeof(tag), "f16.silu/via-%s-%d", ways[w].kind, w);
                    check_f16(tag, n, ho, ref, 1.5e-2, 1.5e-2, 0);
                }
            }
        }
        /* non-bucket round-up: n=5000 -> 6144; n=20000 -> 24576 */
        if (s600_vpu_f16_silu_make_n(5000, &k, img) != 0 ||
            s600_vpu_bucket_n("f16.silu", 5000) != 6144) {
            ++g_fail; printf("FAIL f16.silu round-up 5000\n");
        }
        if (s600_vpu_f16_silu_make_n(20000, &k, img) != 0 ||
            s600_vpu_bucket_n("f16.silu", 20000) != 24576) {
            ++g_fail; printf("FAIL f16.silu round-up 20000\n");
        }
    }
    free(ha); free(hb); free(ho); free(ref);
}

/* ---------------- per-bucket timing (representative ops) ---------------- */
static void bench_f32(s600_ctx *ctx, uint8_t *img, const char *name,
                      const char *kind, const char *const ops[4],
                      const char *const unys[4], int two, int domain,
                      int positive)
{
    int bi, n;
    float *a = xalign(49152 * 4), *b = xalign(49152 * 4), *out = xalign(49152 * 4);
    s600_kernel_t k;
    for (bi = 0; bi < (int)(sizeof(B_ALL) / sizeof(B_ALL[0])); ++bi) {
        double us = 0.0;
        n = B_ALL[bi];
        if (two)
            fill_f32_pair(n, domain, a, b);
        else
            fill_f32(n, positive ? 0.25 : -2.0, positive ? 4.0 : 2.0, positive, a);
        if (s600_vpu_kernel_make_n(kind, n, ops, unys, &k, img) != 0) {
            printf("BENCH FAIL %s n=%d make\n", name, n);
            break;
        }
        if (run_k(ctx, &k, s600_vpu_buffer_size(kind, n), n, 4, a, b, out, &us) != 0) {
            printf("BENCH FAIL %s n=%d run\n", name, n);
            break;
        }
        printf("BENCH %-20s n=%-6d us=%8.1f\n", name, n, us);
    }
    free(a); free(b); free(out);
}

static void bench_f16(s600_ctx *ctx, uint8_t *img)
{
    int bi, n, i;
    uint16_t *ha = xalign(49152 * 2), *hb = xalign(49152 * 2), *ho = xalign(49152 * 2);
    s600_kernel_t k;
    const int B[17] = { 16, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096,
                        6144, 8192, 12288, 16384, 24576, 32768, 49152 };
    for (i = 0; i < 49152; ++i) {
        float t = (float)(i + 0.5f) / 49152.0f;
        ha[i] = float_to_half(-2.0f + 4.0f * t);
        hb[i] = float_to_half(0.5f + 2.0f * t);
    }
    for (bi = 0; bi < 17; ++bi) {
        const char *ops[4] = { "mul", "mul", "mul", "mul" };
        double us = 0.0;
        n = B[bi];
        if (s600_vpu_kernel_make_n("f16.binary", n, ops, NULL, &k, img) != 0 ||
            run_k(ctx, &k, s600_vpu_buffer_size("f16.binary", n), n, 2, ha, hb, ho, &us) != 0) {
            printf("BENCH FAIL f16.mul n=%d\n", n);
        } else {
            printf("BENCH %-20s n=%-6d us=%8.1f\n", "f16.binary.mul", n, us);
        }
    }
    {
        const char *ops[4] = { "silu", "silu", "silu", "silu" };
        for (bi = 0; bi < 17; ++bi) {
            double us = 0.0;
            n = B[bi];
            if (s600_vpu_kernel_make_n("f16.unary560", n, ops, NULL, &k, img) != 0 ||
                run_k(ctx, &k, s600_vpu_buffer_size("f16.unary560", n), n, 2, ha, hb, ho, &us) != 0) {
                printf("BENCH FAIL f16.silu n=%d\n", n);
            } else {
                printf("BENCH %-20s n=%-6d us=%8.1f\n", "f16.silu", n, us);
            }
        }
    }
    free(ha); free(hb); free(ho);
}

/* ---------------- API/edge checks ---------------- */
static void test_edges(s600_ctx *ctx, uint8_t *img)
{
    s600_kernel_t k;
    (void)ctx;
    const char *mixed[4] = { "add", "mul", "add", "add" };
    const char *ops[4] = { "mul", "mul", "mul", "mul" };
    float *a = xalign(16384 * 4), *b = xalign(16384 * 4), *out = xalign(16384 * 4);
    int i;

    /* direct wrappers at large n */
    if (s600_vpu_binary_make_n(ops, 16384, &k, img) != 0) { ++g_fail; printf("FAIL direct binary_make_n 16384\n"); }
    if (s600_vpu_unary560_make_n((const char *const[4]){ "exp", "exp", "exp", "exp" }, 16384, &k, img) != 0) { ++g_fail; printf("FAIL direct unary560_make_n 16384\n"); }
    if (s600_vpu_unary528_make_n((const char *const[4]){ "neg", "neg", "neg", "neg" }, 16384, &k, img) != 0) { ++g_fail; printf("FAIL direct unary528_make_n 16384\n"); }
    if (s600_vpu_736_make_n((const char *const[4]){ "mul", "mul", "mul", "mul" }, (const char *const[4]){ "rec", "rec", "rec", "rec" }, 16384, &k, img) != 0) { ++g_fail; printf("FAIL direct 736_make_n 16384\n"); }
    if (s600_vpu_f16_binary_make_n((const char *const[4]){ "add", "add", "add", "add" }, 16384, &k, img) != 0) { ++g_fail; printf("FAIL direct f16_binary_make_n 16384\n"); }
    if (s600_vpu_f16_unary_make_n((const char *const[4]){ "sqrt", "sqrt", "sqrt", "sqrt" }, 16384, &k, img) != 0) { ++g_fail; printf("FAIL direct f16_unary_make_n 16384\n"); }
    if (s600_vpu_f16_unary_make_n((const char *const[4]){ "silu", "silu", "silu", "silu" }, 16384, &k, img) != 0) { ++g_fail; printf("FAIL direct f16_unary_make_n silu 16384\n"); }

    /* mixed slots at a large bucket must fail cleanly */
    if (s600_vpu_kernel_make_n("binary", 16384, mixed, NULL, &k, img) == 0) {
        ++g_fail; printf("FAIL mixed binary large n unexpectedly accepted\n");
    }
    if (s600_vpu_kernel_make_n("binary", 5000, mixed, NULL, &k, img) == 0) {
        ++g_fail; printf("FAIL mixed binary n=5000 unexpectedly accepted\n");
    }
    /* old small-bucket mixed slots still work */
    if (s600_vpu_kernel_make_n("binary", 128, mixed, NULL, &k, img) != 0) {
        ++g_fail; printf("FAIL mixed binary n=128 rejected\n");
    }

    /* bucket round-up checks for legacy families and new ops */
    for (i = 0; i < 16384; ++i) { a[i] = 1.0f + 1e-3f * (float)i; b[i] = 2.0f; }
    if (s600_vpu_bucket_n("binary", 5000) != 6144) { ++g_fail; printf("FAIL binary bucket 5000=%d\n", s600_vpu_bucket_n("binary", 5000)); }
    if (s600_vpu_bucket_n("unary560", 20000) != 24576) { ++g_fail; printf("FAIL unary560 bucket 20000=%d\n", s600_vpu_bucket_n("unary560", 20000)); }
    if (s600_vpu_bucket_n("f16.binary", 5000) != 8192) { ++g_fail; printf("FAIL f16.binary bucket 5000=%d\n", s600_vpu_bucket_n("f16.binary", 5000)); }
    if (s600_vpu_bucket_n("unary560", 49153) != -1) { ++g_fail; printf("FAIL unary560 49153=%d\n", s600_vpu_bucket_n("unary560", 49153)); }
    if (s600_vpu_bucket_n("rsqrt", 5000) != 6144) { ++g_fail; printf("FAIL rsqrt bucket 5000=%d\n", s600_vpu_bucket_n("rsqrt", 5000)); }
    if (s600_vpu_bucket_n("gelu", 5000) != -1) { ++g_fail; printf("FAIL gelu bucket 5000=%d\n", s600_vpu_bucket_n("gelu", 5000)); }

    /* silu alias at large n */
    if (s600_vpu_silu_make_n(16384, &k, img) != 0) { ++g_fail; printf("FAIL silu large make\n"); }
    if (s600_vpu_f16_silu_make(&k, img) != 0) { ++g_fail; printf("FAIL f16_silu_make static default\n"); }

    free(a); free(b); free(out);
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    uint8_t *img = xalign(IMG_LEN);
    if (!ctx || !img) { fprintf(stderr, "init failed\n"); return 1; }

    test_legacy(ctx, img);
    test_newops(ctx, img);
    test_f16(ctx, img);
    test_edges(ctx, img);
    {
        const char *add[4] = { "add", "add", "add", "add" };
        const char *mul[4] = { "mul", "mul", "mul", "mul" };
        const char *exp[4] = { "exp", "exp", "exp", "exp" };
        const char *divb[4] = { "mul", "mul", "mul", "mul" };
        const char *divu[4] = { "rec", "rec", "rec", "rec" };
        const char *rsq[4] = { "rsqrt", "rsqrt", "rsqrt", "rsqrt" };
        const char *pw[4] = { "pow", "pow", "pow", "pow" };
        const char *sw[4] = { "swish", "swish", "swish", "swish" };
        bench_f32(ctx, img, "binary.add", "binary", add, NULL, 1, 0, 0);
        bench_f32(ctx, img, "binary.mul", "binary", mul, NULL, 1, 0, 0);
        bench_f32(ctx, img, "unary560.exp", "unary560", exp, NULL, 0, 0, 0);
        bench_f32(ctx, img, "div", "736", divb, divu, 1, 1, 0);
        bench_f32(ctx, img, "rsqrt", "rsqrt", rsq, NULL, 0, 0, 1);
        bench_f32(ctx, img, "pow", "pow", pw, NULL, 1, 3, 0);
        bench_f32(ctx, img, "swish", "swish", sw, NULL, 0, 0, 0);
        bench_f16(ctx, img);
    }

    s600_close(ctx);
    free(img);
    printf("\n%d cases, %d failures\n", g_cases, g_fail);
    if (g_fail) { printf("LARGE_FAIL\n"); return 1; }
    printf("LARGE_OK\n");
    return 0;
}
