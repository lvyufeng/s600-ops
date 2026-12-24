/* test_vpu_ops.c -- board test for the elementwise op kernels.
 *
 * Covers all captured ops and all 8 shape buckets (8..1024 f32):
 *   log sigmoid rsqrt abs tanh pow mod swish/silu leaky_relu elu gelu
 *   softplus erf sinh cosh sign reciprocal ceil floor round tan
 * Self-contained math references (no libm / no embedded tables).
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN
#define MAXBUF  4096u
#define MAXN    1024

static int g_fail;
static double g_maxerr;

static double dabs(double x) { return x < 0.0 ? -x : x; }

/* ---- tiny double math (inputs are in [-4, 21], accuracy << 1e-9) ---- */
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
    for (i = 1; i <= 30; ++i) { term *= r / (double)i; sum += term; }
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
    for (i = 1; i <= 40; ++i) { term *= y2; sum += term / (double)(2 * i + 1); }
    return 2.0 * sum + (double)e * ln2;
}
static double dsqrt(double x)
{
    double r = x > 1.0 ? x : 1.0;
    int i;
    for (i = 0; i < 30; ++i) r = 0.5 * (r + x / r);
    return r;
}
static double dsin(double x)
{
    double term = x, sum = x, x2 = x * x;
    int i;
    for (i = 1; i <= 40; ++i) {
        term *= -x2 / (double)((2 * i) * (2 * i + 1));
        sum += term;
    }
    return sum;
}
static double dcos(double x)
{
    double term = 1.0, sum = 1.0, x2 = x * x;
    int i;
    for (i = 1; i <= 40; ++i) {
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
    for (i = 1; i <= 120; ++i) {
        term *= -x2 / (double)i;
        sum += term / (double)(2 * i + 1);
    }
    return two_over_sqrtpi * sum;
}

/* ---- references (x,y are actual float values widened to double) ---- */
static double r_log(double x, double y) { (void)y; return dlog(x); }
static double r_sigmoid(double x, double y) { (void)y; return 1.0 / (1.0 + dexp(-x)); }
static double r_rsqrt(double x, double y) { (void)y; return 1.0 / dsqrt(x); }
static double r_abs(double x, double y) { (void)y; return dabs(x); }
static double r_tanh(double x, double y) { (void)y; double e = dexp(2.0 * x); return (e - 1.0) / (e + 1.0); }
static double r_pow(double x, double y) { return dexp(y * dlog(x)); }
static double r_mod(double x, double y) { return x - dfloor(x / y) * y; }
static double r_swish(double x, double y) { (void)y; return x / (1.0 + dexp(-x)); }
static double r_leaky(double x, double y) { (void)y; return x >= 0.0 ? x : 0.01 * x; }
static double r_elu(double x, double y) { (void)y; return x > 0.0 ? x : dexp(x) - 1.0; }
static double r_gelu(double x, double y) { (void)y; return 0.5 * x * (1.0 + derf(x * 0.70710678118654752440)); }
static double r_softplus(double x, double y) { (void)y; return dlog(1.0 + dexp(x)); }
static double r_erf(double x, double y) { (void)y; return derf(x); }
static double r_sinh(double x, double y) { (void)y; double e = dexp(x); return 0.5 * (e - 1.0 / e); }
static double r_cosh(double x, double y) { (void)y; double e = dexp(x); return 0.5 * (e + 1.0 / e); }
static double r_sign(double x, double y) { (void)y; return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }
static double r_recip(double x, double y) { (void)y; return 1.0 / x; }
static double r_ceil(double x, double y) { (void)y; return dceil(x); }
static double r_floor(double x, double y) { (void)y; return dfloor(x); }
static double r_round(double x, double y) { (void)y; return dround(x); }
static double r_tan(double x, double y) { (void)y; return dsin(x) / dcos(x); }

typedef enum { IN_XM, IN_POS, IN_AB, IN_MOD } intype_t;

typedef struct {
    const char *name;
    const s600_kernel_t *kernel;
    intype_t intype;
    double (*ref)(double, double);
} opdef_t;

#define OP(nm, it, fn) { #nm, &s600_kernel_vpu_##nm, it, fn }
static const opdef_t OPS[] = {
    OP(log, IN_POS, r_log),
    OP(sigmoid, IN_XM, r_sigmoid),
    OP(rsqrt, IN_POS, r_rsqrt),
    OP(abs, IN_XM, r_abs),
    OP(tanh, IN_XM, r_tanh),
    OP(pow, IN_AB, r_pow),
    OP(mod, IN_MOD, r_mod),
    OP(swish, IN_XM, r_swish),
    OP(leaky_relu, IN_XM, r_leaky),
    OP(elu, IN_XM, r_elu),
    OP(gelu, IN_XM, r_gelu),
    OP(softplus, IN_XM, r_softplus),
    OP(erf, IN_XM, r_erf),
    OP(sinh, IN_XM, r_sinh),
    OP(cosh, IN_XM, r_cosh),
    OP(sign, IN_XM, r_sign),
    OP(reciprocal, IN_XM, r_recip),
    OP(ceil, IN_XM, r_ceil),
    OP(floor, IN_XM, r_floor),
    OP(round, IN_XM, r_round),
    OP(tan, IN_XM, r_tan),
};
#define NOPS ((int)(sizeof(OPS) / sizeof(OPS[0])))
static const int BUCKETS[] = { 8, 16, 32, 64, 128, 256, 512, 1024 };
#define NB ((int)(sizeof(BUCKETS) / sizeof(BUCKETS[0])))

static uint8_t *new_img(void)
{
    void *p = aligned_alloc(64, IMG_LEN);
    if (!p) { fprintf(stderr, "alloc img failed\n"); exit(1); }
    memset(p, 0, IMG_LEN);
    return (uint8_t *)p;
}
static float *new_buf(size_t bytes)
{
    size_t sz = bytes < MAXBUF ? MAXBUF : bytes;
    void *p = aligned_alloc(64, (sz + 63u) & ~(size_t)63u);
    if (!p) { fprintf(stderr, "alloc buf failed\n"); exit(1); }
    memset(p, 0, sz);
    return (float *)p;
}

/* Run a kernel; pass `nin` inputs (usage==1 buffers), output is last buffer. */
static int run_k(s600_ctx *ctx, const s600_kernel_t *k, size_t buf_size, int n,
                 const float *a, const float *b, float *out, double *us)
{
    float *ba = new_buf(buf_size), *bb = new_buf(buf_size), *bo = new_buf(buf_size);
    const void *ins[4];
    int nin = 0, i, rc;
    for (i = 0; i < (int)k->nbufs; ++i)
        if (k->bufs[i].usage == S600_USAGE_IN) ++nin;
    memcpy(ba, a, (size_t)n * sizeof(float));
    if (nin > 1) memcpy(bb, b, (size_t)n * sizeof(float));
    for (i = 0; i < nin; ++i) ins[i] = (i == 0) ? (const void *)ba : (const void *)bb;
    rc = s600_run(ctx, k, ins, nin, bo, buf_size, us);
    if (rc == 0) memcpy(out, bo, (size_t)n * sizeof(float));
    s600_reset(ctx);
    free(ba); free(bb); free(bo);
    return rc;
}

static int check_ref(const char *tag, int n, const float *out, const double *ref,
                     double *maxabs, double *maxrel)
{
    int i, bad = 0;
    double ma = 0.0, mr = 0.0;
    for (i = 0; i < n; ++i) {
        double e = dabs((double)out[i] - ref[i]);
        double r = dabs(ref[i]) > 1e-6 ? e / dabs(ref[i]) : 0.0;
        double tol = 1e-3 + 2e-3 * dabs(ref[i]);
        if (e > ma) ma = e;
        if (r > mr) mr = r;
        if (!(e <= tol)) ++bad;
    }
    if (ma > g_maxerr) g_maxerr = ma;
    if (maxabs) *maxabs = ma;
    if (maxrel) *maxrel = mr;
    if (bad) {
        ++g_fail;
        printf("FAIL %-28s n=%-4d bad=%-4d max_abs=%.3e max_rel=%.3e\n",
               tag, n, bad, ma, mr);
    }
    return bad;
}

static void fill_inputs(const opdef_t *op, float *a, float *b)
{
    int i;
    for (i = 0; i < MAXN; ++i) {
        switch (op->intype) {
        case IN_POS: a[i] = 0.5f + 0.02f * (float)i; b[i] = 0.0f; break;
        case IN_AB:
            a[i] = 7.3f + 0.01f * (float)i;
            b[i] = 2.1f + 0.001f * (float)i;
            break;
        case IN_MOD:
            a[i] = -4.0f + 8.0f * ((float)i + 0.5f) / 1024.0f;
            b[i] = 2.1f + 0.001f * (float)i;
            break;
        default:
            a[i] = -4.0f + 8.0f * ((float)i + 0.5f) / 1024.0f;
            b[i] = 0.0f;
            break;
        }
    }
}

static void test_buckets(s600_ctx *ctx)
{
    float *a = new_buf(MAXBUF), *b = new_buf(MAXBUF), *out = new_buf(MAXBUF);
    double ref[MAXN];
    int oi, bi, i, n;
    uint8_t *img = new_img();
    s600_kernel_t k;

    for (oi = 0; oi < NOPS; ++oi) {
        const opdef_t *op = &OPS[oi];
        fill_inputs(op, a, b);
        for (bi = 0; bi < NB; ++bi) {
            n = BUCKETS[bi];
            for (i = 0; i < n; ++i)
                ref[i] = op->ref((double)a[i], (double)b[i]);
            /* static default kernel (1024) */
            if (n == 1024) {
                double us = 0.0, ma, mr;
                char tag[64];
                if (run_k(ctx, op->kernel, s600_vpu_buffer_size(op->name, n), n,
                          a, b, out, &us) != 0) {
                    ++g_fail; printf("FAIL %s static: run failed\n", op->name);
                } else {
                    snprintf(tag, sizeof(tag), "%s/static", op->name);
                    check_ref(tag, n, out, ref, &ma, &mr);
                    printf("OK   %-12s static n=%-4d max_abs=%.3e max_rel=%.3e us=%.1f\n",
                           op->name, n, ma, mr, us);
                }
            }
            /* parameterised builder through generic dispatch */
            memset(img, 0, IMG_LEN);
            if (s600_vpu_op_make_n(op->name, n, &k, img) != 0) {
                ++g_fail; printf("FAIL %s n=%d: make_n failed\n", op->name, n);
                continue;
            }
            if (s600_vpu_bucket_n(op->name, n) != n) {
                ++g_fail; printf("FAIL %s n=%d: bucket %d\n", op->name, n,
                                 s600_vpu_bucket_n(op->name, n));
            }
            if (s600_vpu_buffer_size(op->name, n) < (size_t)n * 4u) {
                ++g_fail; printf("FAIL %s n=%d: buffer_size %zu\n", op->name, n,
                                 s600_vpu_buffer_size(op->name, n));
            }
            {
                double us = 0.0, ma, mr;
                char tag[64];
                if (run_k(ctx, &k, s600_vpu_buffer_size(op->name, n), n,
                          a, b, out, &us) != 0) {
                    ++g_fail; printf("FAIL %s n=%d: run failed\n", op->name, n);
                } else {
                    snprintf(tag, sizeof(tag), "%s/n%d", op->name, n);
                    check_ref(tag, n, out, ref, &ma, &mr);
                }
            }
        }
    }
    free(a); free(b); free(out); free(img);
}

static void test_special(s600_ctx *ctx)
{
    float *a = new_buf(MAXBUF), *b = new_buf(MAXBUF), *out = new_buf(MAXBUF);
    double ref[MAXN];
    uint8_t *img = new_img();
    s600_kernel_t k;
    int i, n;
    double us, ma, mr;

    /* silu alias == swish */
    for (i = 0; i < 128; ++i) a[i] = -4.0f + 8.0f * ((float)i + 0.5f) / 128.0f;
    for (i = 0; i < 128; ++i) ref[i] = r_swish((double)a[i], 0.0);
    if (s600_vpu_silu_make_n(100, &k, img) != 0) { ++g_fail; printf("FAIL silu make\n"); }
    else if (run_k(ctx, &k, s600_vpu_buffer_size("silu", 100), 100, a, NULL, out, &us) != 0) {
        ++g_fail; printf("FAIL silu run\n");
    } else {
        check_ref("silu/n100", 100, out, ref, &ma, &mr);
        printf("OK   %-12s n=%-4d max_abs=%.3e max_rel=%.3e us=%.1f\n", "silu", 100, ma, mr, us);
    }
    if (s600_vpu_bucket_n("silu", 100) != 128) { ++g_fail; printf("FAIL silu bucket\n"); }

    /* leaky_relu runtime slope (0.2) at n=100 (bucket 128) */
    for (i = 0; i < 1024; ++i) a[i] = -4.0f + 8.0f * ((float)i + 0.5f) / 1024.0f;
    n = 100;
    for (i = 0; i < n; ++i) ref[i] = a[i] >= 0.0f ? (double)a[i] : 0.2 * (double)a[i];
    if (s600_vpu_leaky_relu_make_n_slope(0.2f, n, &k, img) != 0) {
        ++g_fail; printf("FAIL leaky slope make\n");
    } else if (run_k(ctx, &k, s600_vpu_buffer_size("leaky_relu", n), n, a, NULL, out, &us) != 0) {
        ++g_fail; printf("FAIL leaky slope run\n");
    } else {
        check_ref("leaky_relu/slope0.2", n, out, ref, &ma, &mr);
        printf("OK   %-12s n=%-4d slope=0.2 max_abs=%.3e max_rel=%.3e us=%.1f\n",
               "leaky_relu", n, ma, mr, us);
    }

    /* generic kernel_make_n dispatch + non-bucket round-up */
    for (i = 0; i < 1024; ++i) a[i] = 0.5f + 0.02f * (float)i;
    n = 65;
    for (i = 0; i < n; ++i) ref[i] = r_log((double)a[i], 0.0);
    if (s600_vpu_kernel_make_n("log", n, NULL, NULL, &k, img) != 0) {
        ++g_fail; printf("FAIL generic log make_n\n");
    } else if (run_k(ctx, &k, s600_vpu_buffer_size("log", n), n, a, NULL, out, &us) != 0) {
        ++g_fail; printf("FAIL generic log run\n");
    } else {
        check_ref("log/generic-n65", n, out, ref, &ma, &mr);
        printf("OK   %-12s n=%-4d bucket=%d max_abs=%.3e max_rel=%.3e us=%.1f\n",
               "log/generic", n, s600_vpu_bucket_n("log", n), ma, mr, us);
    }
    free(a); free(b); free(out); free(img);
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) { fprintf(stderr, "s600_open failed\n"); return 1; }
    test_buckets(ctx);
    test_special(ctx);
    s600_close(ctx);
    printf("\nvpu ops: %s (failures=%d, max_abs=%.3e)\n",
           g_fail ? "FAIL" : "PASS", g_fail, g_maxerr);
    return g_fail ? 1 : 0;
}
