/* test_vpu_shapes.c -- board test for all VPU shape buckets.
 *
 * Verifies that the generated per-shape ACU scheduler text / cmd / rodata
 * and blobs execute correctly for every shape class and bucket:
 *   binary     f32, n in {8,16,32,64,128,256,512,1024}
 *   unary560   f32, n in {8..1024}
 *   unary528   f32, n in {8..1024}
 *   736        f32, n in {8..1024}
 *   f16.binary f16, n in {16,32,...,2048}
 *   f16.unary  f16, n in {8,16,...,1024}
 * It also checks non-bucket requests (e.g. n=10 -> bucket 16) and reports
 * per-bucket execution times.  No libm dependency.
 */
#include "s600ops.h"
#include "s600vpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_LEN S600_VPU_IMAGE_LEN
#define MAXBUF  4096u

static int g_fail;
static double g_maxerr;

static double dabs(double x) { return x < 0.0 ? -x : x; }

static uint8_t *new_img(void)
{
    void *p = aligned_alloc(64, IMG_LEN);
    if (!p) {
        fprintf(stderr, "alloc img failed\n");
        exit(1);
    }
    memset(p, 0, IMG_LEN);
    return (uint8_t *)p;
}

static float *new_buf(size_t bytes)
{
    void *p = aligned_alloc(64, bytes < MAXBUF ? MAXBUF : bytes);
    if (!p) {
        fprintf(stderr, "alloc buf failed\n");
        exit(1);
    }
    memset(p, 0, bytes < MAXBUF ? MAXBUF : bytes);
    return (float *)p;
}

static int check_ref(const char *tag, int n, const float *out, const float *ref,
                     double tol)
{
    int i, bad = 0;
    double mx = 0.0;
    for (i = 0; i < n; ++i) {
        double e = dabs((double)out[i] - (double)ref[i]);
        if (e > mx) mx = e;
        if (!(e <= tol)) ++bad;
    }
    if (mx > g_maxerr) g_maxerr = mx;
    if (bad) {
        ++g_fail;
        printf("FAIL %-28s n=%-4d bad=%-4d max_abs=%.3e tol=%.1e\n",
               tag, n, bad, mx, tol);
    }
    return bad;
}

static float h2f(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    float f;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    memcpy(&f, &bits, 4);
    return f;
}

/* run a kernel on padded f32 buffers, copy n floats of the output */
static int run_f32(s600_ctx *ctx, const s600_kernel_t *k, size_t buf_size,
                   int n, const float *a, const float *b, float *out,
                   double *us)
{
    float *ba = new_buf(buf_size), *bb = new_buf(buf_size), *bo = new_buf(buf_size);
    const void *ins[2] = { ba, bb };
    size_t elem = (k->nbufs == 3) ? 4 : 4;
    int rc;
    memcpy(ba, a, (size_t)n * elem);
    if (k->nbufs == 3 && b)
        memcpy(bb, b, (size_t)n * elem);
    rc = s600_run(ctx, k, ins, k->nbufs == 3 ? 2 : 1, bo, buf_size, us);
    if (rc == 0)
        memcpy(out, bo, (size_t)n * elem);
    s600_reset(ctx);   /* kernel bytes may have been rebuilt in a reused img */
    free(ba); free(bb); free(bo);
    return rc;
}

static int run_f16(s600_ctx *ctx, const s600_kernel_t *k, size_t buf_size,
                   int n16, const uint16_t *a, const uint16_t *b, uint16_t *out,
                   double *us)
{
    uint8_t *ba = (uint8_t *)new_buf(buf_size), *bb = (uint8_t *)new_buf(buf_size);
    uint8_t *bo = (uint8_t *)new_buf(buf_size);
    const void *ins[2] = { ba, bb };
    int rc;
    memcpy(ba, a, (size_t)n16 * 2);
    if (k->nbufs == 3 && b)
        memcpy(bb, b, (size_t)n16 * 2);
    rc = s600_run(ctx, k, ins, k->nbufs == 3 ? 2 : 1, bo, buf_size, us);
    if (rc == 0)
        memcpy(out, bo, (size_t)n16 * 2);
    s600_reset(ctx);
    free(ba); free(bb); free(bo);
    return rc;
}

static const int BUCKETS[] = { 8, 16, 32, 64, 128, 256, 512, 1024 };
#define NB (int)(sizeof(BUCKETS) / sizeof(BUCKETS[0]))

static void fill_ramp(float *a, float *b, int n)
{
    int i;
    for (i = 0; i < n; ++i) {
        a[i] = 0.25f + 0.003f * (float)i;
        if (b)
            b[i] = 0.5f + 0.002f * (float)i;
    }
}

/* chunk -> slot mapping observed on the board for f32 binary/unary/736:
 *   n in {8,32,64}    : one chunk, slot 0
 *   n == 16           : two chunks of 8 elements (slots 0,1)
 *   n >= 128          : 64-element chunks, slot = (i/64) % 4
 * (n=128 -> 2 chunks; n=256 -> 4 chunks; n=512/1024 wrap around). */
static int slot_for(int i, int n)
{
    if (n == 16)
        return (i / 8) % 4;
    if (n >= 128)
        return (i / 64) % 4;
    return 0;
}

static void test_binary(s600_ctx *ctx)
{
    static const char *opsets[3][4] = {
        { "add", "add", "add", "add" },
        { "mul", "mul", "mul", "mul" },
        { "add", "mul", "sub", "max" },
    };
    static const char *names[3] = { "add", "mul", "mix" };
    float *a = new_buf(MAXBUF), *b = new_buf(MAXBUF), *out = new_buf(MAXBUF);
    float *ref = new_buf(MAXBUF);
    int s, bi, i;
    fill_ramp(a, b, 1024);
    for (bi = 0; bi < NB; ++bi) {
        int n = BUCKETS[bi];
        size_t bs = s600_vpu_buffer_size("binary", n);
        for (s = 0; s < 3; ++s) {
            uint8_t *img = new_img();
            s600_kernel_t k;
            double us;
            if (s600_vpu_binary_make_n(opsets[s], n, &k, img) != 0) {
                printf("FAIL binary make n=%d %s\n", n, names[s]);
                ++g_fail; free(img); continue;
            }
            for (i = 0; i < n; ++i) {
                int slot = slot_for(i, n);
                if (s == 0) ref[i] = a[i] + b[i];
                else if (s == 1) ref[i] = a[i] * b[i];
                else if (slot == 0) ref[i] = a[i] + b[i];
                else if (slot == 1) ref[i] = a[i] * b[i];
                else if (slot == 2) ref[i] = a[i] - b[i];
                else ref[i] = a[i] > b[i] ? a[i] : b[i];
            }
            if (run_f32(ctx, &k, bs, n, a, b, out, &us) != 0)
                ++g_fail;
            else if (check_ref(names[s], n, out, ref, 0.0))
                printf("  (binary %s n=%d)\n", names[s], n);
            free(img);
        }
    }
    /* non-bucket requests: n=10 -> 16, n=65 -> 128, n=1000 -> 1024 */
    {
        static const int req[] = { 10, 65, 1000 };
        int r;
        for (r = 0; r < 3; ++r) {
            int n = req[r];
            int bn = s600_vpu_bucket_n("binary", n);
            size_t bs = s600_vpu_buffer_size("binary", n);
            uint8_t *img = new_img();
            s600_kernel_t k;
            double us;
            const char *add[4] = { "add", "add", "add", "add" };
            if (bn < n || bs < (size_t)n * 4 ||
                s600_vpu_binary_make_n(add, n, &k, img) != 0) {
                printf("FAIL binary non-bucket n=%d bucket=%d buf=%zu\n", n, bn, bs);
                ++g_fail; free(img); continue;
            }
            for (i = 0; i < n; ++i) ref[i] = a[i] + b[i];
            if (run_f32(ctx, &k, bs, n, a, b, out, &us) != 0 ||
                check_ref("add(nonbucket)", n, out, ref, 0.0))
                ++g_fail;
            free(img);
        }
    }
    free(a); free(b); free(out); free(ref);
}

static void test_unary560(s600_ctx *ctx)
{
    static const char *opnames[] = { "exp", "sin", "cos", "sqrt", "rec", "exp2", "sinpi", "cospi" };
    static const struct { const char *name; const s600_kernel_t *k; } defs[] = {
        { "exp", &s600_kernel_vpu_exp }, { "sin", &s600_kernel_vpu_sin },
        { "cos", &s600_kernel_vpu_cos }, { "sqrt", &s600_kernel_vpu_sqrt },
        { "rec", &s600_kernel_vpu_rec }, { "exp2", &s600_kernel_vpu_exp2 },
        { "sinpi", &s600_kernel_vpu_sinpi }, { "cospi", &s600_kernel_vpu_cospi },
    };
    float *a = new_buf(MAXBUF), *out = new_buf(MAXBUF), *ref = new_buf(MAXBUF);
    int oi, bi;
    fill_ramp(a, NULL, 1024);
    for (oi = 0; oi < 8; ++oi) {
        double us;
        if (run_f32(ctx, defs[oi].k, 4096, 1024, a, NULL, ref, &us) != 0) {
            printf("FAIL default 560 %s\n", opnames[oi]); ++g_fail; continue;
        }
        for (bi = 0; bi < NB; ++bi) {
            int n = BUCKETS[bi];
            size_t bs = s600_vpu_buffer_size("unary560", n);
            uint8_t *img = new_img();
            s600_kernel_t k;
            const char *ops[4] = { NULL, NULL, NULL, NULL };
            ops[0] = ops[1] = ops[2] = ops[3] = opnames[oi];
            if (s600_vpu_unary560_make_n(ops, n, &k, img) != 0 ||
                run_f32(ctx, &k, bs, n, a, NULL, out, &us) != 0) {
                printf("FAIL unary560 %s n=%d\n", opnames[oi], n); ++g_fail;
            } else {
                check_ref(opnames[oi], n, out, ref, 1e-6);
            }
            free(img);
        }
    }
    free(a); free(out); free(ref);
}

static void test_unary528(s600_ctx *ctx)
{
    static const char *opnames[] = { "id", "relu", "min0", "zero", "neg" };
    static const struct { const char *name; const s600_kernel_t *k; } defs[] = {
        { "id", &s600_kernel_vpu_id }, { "relu", &s600_kernel_vpu_relu },
        { "min0", &s600_kernel_vpu_min0 }, { "zero", &s600_kernel_vpu_zero },
        { "neg", &s600_kernel_vpu_neg },
    };
    float *a = new_buf(MAXBUF), *out = new_buf(MAXBUF), *ref = new_buf(MAXBUF);
    int oi, bi, i;
    fill_ramp(a, NULL, 1024);
    for (i = 0; i < 1024; i += 2) a[i] = -a[i];
    for (oi = 0; oi < 5; ++oi) {
        double us;
        if (run_f32(ctx, defs[oi].k, 4096, 1024, a, NULL, ref, &us) != 0) {
            printf("FAIL default 528 %s\n", opnames[oi]); ++g_fail; continue;
        }
        for (bi = 0; bi < NB; ++bi) {
            int n = BUCKETS[bi];
            size_t bs = s600_vpu_buffer_size("unary528", n);
            uint8_t *img = new_img();
            s600_kernel_t k;
            const char *ops[4] = { opnames[oi], opnames[oi], opnames[oi], opnames[oi] };
            if (s600_vpu_unary528_make_n(ops, n, &k, img) != 0 ||
                run_f32(ctx, &k, bs, n, a, NULL, out, &us) != 0) {
                printf("FAIL unary528 %s n=%d\n", opnames[oi], n); ++g_fail;
            } else {
                check_ref(opnames[oi], n, out, ref, 0.0);
            }
            free(img);
        }
    }
    free(a); free(out); free(ref);
}

static void test_736(s600_ctx *ctx)
{
    float *a = new_buf(MAXBUF), *b = new_buf(MAXBUF), *out = new_buf(MAXBUF);
    float *ref = new_buf(MAXBUF), *ref2 = new_buf(MAXBUF);
    int bi, i;
    fill_ramp(a, b, 1024);
    for (i = 0; i < 1024; ++i) b[i] = 0.5f + 0.001f * (float)i;
    /* reference: default exp2(b) and default div */
    {
        double us;
        const void *in2[2] = { a, b };
        const void *inb[1] = { b };
        if (s600_run(ctx, &s600_kernel_vpu_exp2, inb, 1, ref2, 4096, &us) != 0) {
            printf("FAIL default exp2\n"); ++g_fail; return;
        }
        s600_reset(ctx);
        if (s600_run(ctx, &s600_kernel_vpu_div, in2, 2, ref, 4096, &us) != 0) {
            printf("FAIL default div\n"); ++g_fail; return;
        }
        s600_reset(ctx);
    }
    for (bi = 0; bi < NB; ++bi) {
        int n = BUCKETS[bi];
        size_t bs = s600_vpu_buffer_size("736", n);
        double us;
        uint8_t *img;
        s600_kernel_t k;
        const char *bins[4] = { "mul", "mul", "mul", "mul" };
        const char *unys[4] = { "rec", "rec", "rec", "rec" };
        /* div = a * rec(b): compare to default div output */
        img = new_img();
        if (s600_vpu_736_make_n(bins, unys, n, &k, img) != 0 ||
            run_f32(ctx, &k, bs, n, a, b, out, &us) != 0) {
            printf("FAIL 736 div n=%d\n", n); ++g_fail;
        } else {
            check_ref("736_div", n, out, ref, 1e-6);
        }
        free(img);
        /* add + exp2(b) (first n elements; ref = a+exp2(b) from default exp2) */
        img = new_img();
        {
            const char *b2[4] = { "add", "add", "add", "add" };
            const char *u2[4] = { "exp2", "exp2", "exp2", "exp2" };
            /* note: first input buffer must be a, second is b; kernel computes
             * a (bin) u(b); ensure default exp2 was run on the same b buffer */
            static float refx[1024];
            for (i = 0; i < 1024; ++i) refx[i] = a[i] + ref2[i];
            if (s600_vpu_736_make_n(b2, u2, n, &k, img) != 0 ||
                run_f32(ctx, &k, bs, n, a, b, out, &us) != 0) {
                printf("FAIL 736 add+exp2 n=%d\n", n); ++g_fail;
            } else {
                check_ref("736_add_exp2", n, out, refx, 1e-6);
            }
        }
        free(img);
    }
    free(a); free(b); free(out); free(ref); free(ref2);
}

static void test_f16_binary(s600_ctx *ctx)
{
    static const uint16_t pat[8] = { 0x0000, 0x3800, 0xb800, 0x3c00,
                                     0xbc00, 0x3e00, 0xbe00, 0x4000 };
    static const int b16[] = { 16, 32, 64, 128, 256, 512, 1024, 2048 };
    static const char *opsets[2][4] = {
        { "add", "add", "add", "add" },
        { "mul", "mul", "mul", "mul" },
    };
    static const char *names[2] = { "f16_add", "f16_mul" };
    uint16_t *a = (uint16_t *)new_buf(4096), *b = (uint16_t *)new_buf(4096);
    uint16_t *out = (uint16_t *)new_buf(4096), *ref = (uint16_t *)new_buf(4096);
    int bi, s, i;
    for (i = 0; i < 2048; ++i) {
        a[i] = pat[i % 8];
        b[i] = pat[(i + 3) % 8];
    }
    for (s = 0; s < 2; ++s) {
        double us;
        const s600_kernel_t *dk = s == 0 ? &s600_kernel_vpu_f16_add
                                         : &s600_kernel_vpu_f16_mul;
        if (run_f16(ctx, dk, 4096, 2048, a, b, ref, &us) != 0) {
            printf("FAIL default %s\n", names[s]); ++g_fail; continue;
        }
        for (bi = 0; bi < 8; ++bi) {
            int n16 = b16[bi];
            int bucket = s600_vpu_bucket_n("f16.binary", n16);
            size_t bs = s600_vpu_buffer_size("f16.binary", n16);
            uint8_t *img = new_img();
            s600_kernel_t k;
            if (bucket != n16 || bs < (size_t)n16 * 2 ||
                s600_vpu_f16_binary_make_n(opsets[s], n16, &k, img) != 0 ||
                run_f16(ctx, &k, bs, n16, a, b, out, &us) != 0) {
                printf("FAIL f16 binary n=%d bucket=%d bs=%zu\n", n16, bucket, bs);
                ++g_fail;
            } else if (memcmp(out, ref, (size_t)n16 * 2) != 0) {
                int bad = 0;
                for (i = 0; i < n16; ++i) bad += (out[i] != ref[i]);
                printf("FAIL f16 binary %s n=%d bad=%d\n", names[s], n16, bad);
                ++g_fail;
            }
            free(img);
        }
    }
    free(a); free(b); free(out); free(ref);
}

static void test_f16_unary(s600_ctx *ctx)
{
    static const uint16_t pat[8] = { 0x0000, 0x3800, 0xb800, 0x3c00,
                                     0xbc00, 0x3e00, 0xbe00, 0x4000 };
    static const int b16[] = { 8, 16, 32, 64, 128, 256, 512, 1024 };
    uint16_t *a = (uint16_t *)new_buf(4096), *out = (uint16_t *)new_buf(4096);
    uint16_t *ref16 = (uint16_t *)new_buf(4096);
    float *af = new_buf(MAXBUF), *reff = new_buf(MAXBUF);
    int bi, i;
    for (i = 0; i < 2048; ++i) a[i] = pat[i % 8];
    for (i = 0; i < 1024; ++i) af[i] = h2f(pat[i % 8]);
    {
        double us;
        if (run_f16(ctx, &s600_kernel_vpu_f16_exp, 256, 64, a, NULL, ref16, &us) != 0 ||
            run_f32(ctx, &s600_kernel_vpu_exp, 4096, 1024, af, NULL, reff, &us) != 0) {
            printf("FAIL f16 unary defaults\n"); ++g_fail; return;
        }
    }
    for (bi = 0; bi < 8; ++bi) {
        int n16 = b16[bi];
        int bucket = s600_vpu_bucket_n("f16.unary560", n16);
        size_t bs = s600_vpu_buffer_size("f16.unary560", n16);
        uint8_t *img = new_img();
        s600_kernel_t k;
        double us;
        const char *ops[4] = { "exp", "exp", "exp", "exp" };
        if (bucket != n16 || bs < (size_t)n16 * 2 ||
            s600_vpu_f16_unary_make_n(ops, n16, &k, img) != 0 ||
            run_f16(ctx, &k, bs, n16, a, NULL, out, &us) != 0) {
            printf("FAIL f16 unary n=%d bucket=%d bs=%zu\n", n16, bucket, bs);
            ++g_fail; free(img); continue;
        }
        /* prefix <= 64: exact match with the validated default f16 exp */
        {
            int m = n16 < 64 ? n16 : 64;
            for (i = 0; i < m; ++i)
                if (out[i] != ref16[i]) {
                    printf("FAIL f16 unary prefix n=%d at %d: %04x vs %04x\n",
                           n16, i, out[i], ref16[i]);
                    ++g_fail; break;
                }
        }
        /* all elements: float(f16 out) ~ f32 exp within f16 tolerance */
        {
            int bad = 0;
            double mx = 0.0;
            for (i = 0; i < n16; ++i) {
                double e = dabs((double)h2f(out[i]) - (double)reff[i]);
                if (e > mx) mx = e;
                if (e > 0.02) ++bad;
            }
            if (mx > g_maxerr) g_maxerr = mx;
            if (bad) {
                printf("FAIL f16 unary exp n=%d bad=%d max_abs=%.3e\n", n16, bad, mx);
                ++g_fail;
            }
        }
        free(img);
    }
    free(a); free(out); free(ref16); free(af); free(reff);
}

static void bench_shapes(s600_ctx *ctx)
{
    float *a = new_buf(MAXBUF), *b = new_buf(MAXBUF), *out = new_buf(MAXBUF);
    int bi;
    fill_ramp(a, b, 1024);
    printf("\n-- per-bucket timing (s600_bench, 20 iters, us/iter) --\n");
    printf("%-10s %8s %8s %8s %10s %10s\n", "bucket", "bin_mul", "un_exp", "div", "f16_bin_mul", "f16_un_exp");
    {
        static const int b16[] = { 16, 32, 64, 128, 256, 512, 1024, 2048 };
        static const int bu[] = { 8, 16, 32, 64, 128, 256, 512, 1024 };
        for (bi = 0; bi < 8; ++bi) {
            int n = BUCKETS[bi];
            double t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
            uint8_t *img;
            s600_kernel_t k;
            const void *in2[2] = { a, b };
            const void *in1[1] = { a };
            const char *mul[4] = { "mul", "mul", "mul", "mul" };
            const char *exp_ops[4] = { "exp", "exp", "exp", "exp" };
            const char *f16entries[4] = { "mul", "mul", "mul", "mul" };
            img = new_img();
            if (s600_vpu_binary_make_n(mul, n, &k, img) == 0)
                s600_bench(ctx, &k, in2, 2, out, s600_vpu_buffer_size("binary", n), 20, &t1);
            free(img);
            img = new_img();
            if (s600_vpu_unary560_make_n(exp_ops, n, &k, img) == 0)
                s600_bench(ctx, &k, in1, 1, out, s600_vpu_buffer_size("unary560", n), 20, &t2);
            free(img);
            img = new_img();
            {
                const char *bins[4] = { "mul", "mul", "mul", "mul" };
                const char *unys[4] = { "rec", "rec", "rec", "rec" };
                if (s600_vpu_736_make_n(bins, unys, n, &k, img) == 0)
                    s600_bench(ctx, &k, in2, 2, out, s600_vpu_buffer_size("736", n), 20, &t3);
            }
            free(img);
            img = new_img();
            if (s600_vpu_f16_binary_make_n(f16entries, b16[bi], &k, img) == 0)
                s600_bench(ctx, &k, in2, 2, out, s600_vpu_buffer_size("f16.binary", b16[bi]), 20, &t4);
            free(img);
            img = new_img();
            if (s600_vpu_f16_unary_make_n(exp_ops, bu[bi], &k, img) == 0)
                s600_bench(ctx, &k, in1, 1, out, s600_vpu_buffer_size("f16.unary560", bu[bi]), 20, &t5);
            free(img);
            printf("%-10d %8.1f %8.1f %8.1f %10.1f %10.1f\n", n, t1, t2, t3, t4, t5);
        }
    }
    free(a); free(b); free(out);
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    test_binary(ctx);
    test_unary560(ctx);
    test_unary528(ctx);
    test_736(ctx);
    test_f16_binary(ctx);
    test_f16_unary(ctx);
    bench_shapes(ctx);
    s600_close(ctx);
    printf("\nvpu shapes: %s (failures=%d, max_abs=%.3e)\n",
           g_fail ? "FAIL" : "PASS", g_fail, g_maxerr);
    return g_fail ? 1 : 0;
}
