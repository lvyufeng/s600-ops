/* tests/test_runtime.c
 *
 * Board-side test for the s600 runtime.
 *
 * Uses the mul_1x1024 capture already on the board:
 *   /tmp/cap_before.bin  (task blob, 1288 B)
 *   /tmp/cap_img.bin     (image, 1376256 B)
 *   /tmp/cap_spec.txt    (patch spec derived by tools/derive_spec.py)
 *
 * Test code is allowed to read files and to invoke /tmp/mk_run for a
 * reference result; the library itself (libs600ops) never reads files.
 *
 * Build:  make bin/tests/test_runtime
 * Run:    ./bin/tests/test_runtime [blob img spec]
 */
#define _POSIX_C_SOURCE 200809L

#include "s600ops.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* spec file parsing (same grammar as tools/mk_run.cpp)               */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t img_size;
    uint64_t n;
    int nbuf_decl;
    s600_buf_desc_t *bufs;
    size_t nbufs, cap_bufs;
    s600_patch_t *patches;
    size_t npatches, cap_patches;
} spec_t;

static int spec_push_buf(spec_t *s, s600_buf_desc_t b)
{
    if (s->nbufs == s->cap_bufs) {
        size_t nc = s->cap_bufs ? s->cap_bufs * 2 : 8;
        s600_buf_desc_t *p = realloc(s->bufs, nc * sizeof(*p));
        if (!p)
            return -1;
        s->bufs = p;
        s->cap_bufs = nc;
    }
    s->bufs[s->nbufs++] = b;
    return 0;
}

static int spec_push_patch(spec_t *s, s600_patch_t p)
{
    if (s->npatches == s->cap_patches) {
        size_t nc = s->cap_patches ? s->cap_patches * 2 : 16;
        s600_patch_t *q = realloc(s->patches, nc * sizeof(*q));
        if (!q)
            return -1;
        s->patches = q;
        s->cap_patches = nc;
    }
    s->patches[s->npatches++] = p;
    return 0;
}

static int parse_spec(const char *path, spec_t *s)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open spec %s\n", path);
        return -1;
    }
    char kind[32], a1[32], a2[32];
    int ok = 0;
    while (fscanf(f, "%31s", kind) == 1) {
        if (!strcmp(kind, "img_size")) {
            unsigned long long v;
            if (fscanf(f, "%llu", &v) != 1)
                goto out;
            s->img_size = (uint64_t)v;
        } else if (!strcmp(kind, "n")) {
            unsigned long long v;
            if (fscanf(f, "%llu", &v) != 1)
                goto out;
            s->n = (uint64_t)v;
        } else if (!strcmp(kind, "nbuf")) {
            int v;
            if (fscanf(f, "%d", &v) != 1)
                goto out;
            s->nbuf_decl = v;
        } else if (!strcmp(kind, "buf")) {
            unsigned idx;
            unsigned long long sz;
            int usg;
            s600_buf_desc_t b;
            if (fscanf(f, "%u %llu %d", &idx, &sz, &usg) != 3)
                goto out;
            b.idx = (uint32_t)idx;
            b.size = (uint64_t)sz;
            b.usage = usg;
            if (spec_push_buf(s, b))
                goto out;
        } else if (!strcmp(kind, "core")) {
            unsigned off;
            s600_patch_t p = {0};
            if (fscanf(f, "%u", &off) != 1)
                goto out;
            p.kind = S600_PATCH_CORE;
            p.off = (uint32_t)off;
            if (spec_push_patch(s, p))
                goto out;
        } else if (!strcmp(kind, "addr") || !strcmp(kind, "dev") ||
                   !strcmp(kind, "host")) {
            unsigned off;
            int buf;
            s600_patch_t p = {0};
            if (fscanf(f, "%u %d", &off, &buf) != 2)
                goto out;
            p.kind = !strcmp(kind, "addr") ? S600_PATCH_ADDR
                   : !strcmp(kind, "dev")  ? S600_PATCH_DEV
                                           : S600_PATCH_HOST;
            p.off = (uint32_t)off;
            p.buf = buf;
            if (spec_push_patch(s, p))
                goto out;
        } else if (!strcmp(kind, "imgdev") || !strcmp(kind, "imghost")) {
            unsigned off;
            unsigned long long d;
            s600_patch_t p = {0};
            if (fscanf(f, "%u %llu", &off, &d) != 2)
                goto out;
            p.kind = !strcmp(kind, "imgdev") ? S600_PATCH_IMGDEV
                                             : S600_PATCH_IMGHOST;
            p.off = (uint32_t)off;
            p.delta = (uint64_t)d;
            if (spec_push_patch(s, p))
                goto out;
        } else {
            /* unknown keyword: skip two tokens, like mk_run.cpp */
            if (fscanf(f, "%31s", a1) != 1)
                break;
            if (fscanf(f, "%31s", a2) != 1)
                break;
        }
    }
    ok = 1;
out:
    fclose(f);
    if (!ok)
        fprintf(stderr, "failed to parse spec %s\n", path);
    return ok ? 0 : -1;
}

static void free_spec(spec_t *s)
{
    free(s->bufs);
    free(s->patches);
    memset(s, 0, sizeof(*s));
}

/* ------------------------------------------------------------------ */
/* small file helpers                                                  */
/* ------------------------------------------------------------------ */

static uint8_t *read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long n = ftell(f);
    if (n < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = malloc(n ? (size_t)n : 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        return NULL;
    }
    *out_len = (size_t)n;
    return buf;
}

static int write_file(const char *path, const void *data, size_t len)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    size_t w = fwrite(data, 1, len, f);
    fclose(f);
    return w == len ? 0 : -1;
}

static float local_fabs(float x)
{
    return x < 0.0f ? -x : x;
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    const char *blob_path = argc > 1 ? argv[1] : "/tmp/cap_before.bin";
    const char *img_path = argc > 2 ? argv[2] : "/tmp/cap_img.bin";
    const char *spec_path = argc > 3 ? argv[3] : "/tmp/cap_spec.txt";

    const char *in0_path = "/tmp/s600_runtime_in0.bin";
    const char *in1_path = "/tmp/s600_runtime_in1.bin";
    const char *ref_path = "/tmp/s600_runtime_ref.bin";
    const char *mk_log = "/tmp/s600_runtime_mk_run.log";

    int failures = 0;
#define CHECK(cond, ...)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            fprintf(stderr, "FAIL: ");                          \
            fprintf(stderr, __VA_ARGS__);                       \
            fprintf(stderr, "\n");                              \
            ++failures;                                         \
        }                                                       \
    } while (0)

    /* ---- load capture + parse spec ---- */
    size_t blob_len = 0, img_len = 0;
    uint8_t *blob = read_file(blob_path, &blob_len);
    uint8_t *img = read_file(img_path, &img_len);
    if (!blob || !img) {
        fprintf(stderr, "cannot read capture files\n");
        return 2;
    }
    spec_t spec;
    memset(&spec, 0, sizeof(spec));
    if (parse_spec(spec_path, &spec) != 0)
        return 2;

    printf("capture: blob=%zu B image=%zu B spec: nbuf=%d n=%llu img_size=%llu "
           "patches=%zu\n",
           blob_len, img_len, spec.nbuf_decl,
           (unsigned long long)spec.n, (unsigned long long)spec.img_size,
           spec.npatches);
    CHECK(spec.img_size == img_len, "spec img_size %llu != image file %zu",
          (unsigned long long)spec.img_size, img_len);

    /* ---- buffer table: collect IN indices ascending + first OUT ---- */
    uint32_t max_idx = 0;
    for (size_t i = 0; i < spec.nbufs; ++i) {
        if (spec.bufs[i].idx > max_idx)
            max_idx = spec.bufs[i].idx;
    }
    size_t nb = (size_t)max_idx + 1;
    int *usage = calloc(nb, sizeof(*usage));
    uint64_t *bsz = calloc(nb, sizeof(*bsz));
    if (!usage || !bsz) {
        fprintf(stderr, "oom\n");
        return 2;
    }
    for (size_t i = 0; i < spec.nbufs; ++i) {
        usage[spec.bufs[i].idx] = spec.bufs[i].usage;
        bsz[spec.bufs[i].idx] = spec.bufs[i].size;
    }
    size_t in_idx[8];
    size_t nin = 0;
    int out_idx = -1;
    for (size_t j = 0; j < nb; ++j) {
        if (usage[j] == S600_USAGE_IN && nin < 8)
            in_idx[nin++] = j;
        if (usage[j] == S600_USAGE_OUT && out_idx < 0)
            out_idx = (int)j;
    }
    if (nin != 2 || out_idx < 0) {
        fprintf(stderr, "test expects 2 inputs + 1 output, got nin=%zu "
                        "out_idx=%d\n", nin, out_idx);
        return 2;
    }

    size_t n0 = (size_t)bsz[in_idx[0]] / sizeof(float);
    size_t n1 = (size_t)bsz[in_idx[1]] / sizeof(float);
    size_t out_sz = (size_t)bsz[out_idx];
    size_t nout = out_sz / sizeof(float);
    printf("buffers: in0=idx%zu/%lluB in1=idx%zu/%lluB out=idx%d/%zuB "
           "(floats %zu,%zu -> %zu)\n",
           in_idx[0], (unsigned long long)bsz[in_idx[0]],
           in_idx[1], (unsigned long long)bsz[in_idx[1]],
           out_idx, out_sz, n0, n1, nout);

    float *a = calloc(n0, sizeof(float));
    float *b = calloc(n1, sizeof(float));
    float *out = calloc(nout, sizeof(float));
    float *out2 = calloc(nout, sizeof(float));
    if (!a || !b || !out || !out2) {
        fprintf(stderr, "oom\n");
        return 2;
    }
    for (size_t i = 0; i < n0; ++i)
        a[i] = ((float)((i * 37) % 101) - 50.0f) * 0.073f;
    for (size_t i = 0; i < n1; ++i)
        b[i] = ((float)((i * 53) % 97) - 48.0f) * 0.041f;

    /* ---- run the library once ---- */
    s600_kernel_t k;
    memset(&k, 0, sizeof(k));
    k.name = "mul_1x1024";
    k.blob = blob;
    k.blob_len = blob_len;
    k.image = img;
    k.image_len = img_len;
    k.bufs = spec.bufs;
    k.nbufs = spec.nbufs;
    k.patches = spec.patches;
    k.npatches = spec.npatches;

    const void *inputs[2] = { a, b };
    s600_ctx *ctx = s600_open();
    CHECK(ctx != NULL, "s600_open returned NULL");
    if (!ctx)
        return 2;

    double t_us = 0.0;
    int rc = s600_run(ctx, &k, inputs, 2, out, out_sz, &t_us);
    printf("[run] rc=%d time=%.1f us\n", rc, t_us);
    CHECK(rc == 0, "s600_run failed rc=%d", rc);

    /* ---- reference: /tmp/mk_run on the same inputs ---- */
    if (write_file(in0_path, a, n0 * sizeof(float)) != 0 ||
        write_file(in1_path, b, n1 * sizeof(float)) != 0) {
        fprintf(stderr, "cannot write input files\n");
        return 2;
    }
    char cmd[2048];
    int cn = snprintf(cmd, sizeof(cmd),
                      "/tmp/mk_run %s %s %s %s %s %s > %s 2>&1",
                      blob_path, img_path, spec_path, ref_path,
                      in0_path, in1_path, mk_log);
    if (cn <= 0 || (size_t)cn >= sizeof(cmd)) {
        fprintf(stderr, "command too long\n");
        return 2;
    }
    int sysrc = system(cmd);
    if (sysrc != 0) {
        fprintf(stderr, "mk_run failed (system rc=%d), log:\n", sysrc);
        FILE *lf = fopen(mk_log, "r");
        if (lf) {
            char line[256];
            while (fgets(line, sizeof(line), lf))
                fputs(line, stderr);
            fclose(lf);
        }
        ++failures;
    } else {
        size_t ref_len = 0;
        uint8_t *ref = read_file(ref_path, &ref_len);
        CHECK(ref != NULL, "cannot read mk_run output %s", ref_path);
        if (ref) {
            CHECK(ref_len == out_sz, "mk_run output %zu != out %zu",
                  ref_len, out_sz);
            if (ref_len == out_sz) {
                if (memcmp(ref, out, out_sz) == 0) {
                    printf("[verify] libs600ops vs mk_run: IDENTICAL (%zu bytes)\n",
                           out_sz);
                } else {
                    size_t bad = 0;
                    while (bad < nout &&
                           memcmp((uint8_t *)ref + bad * 4,
                                  (uint8_t *)out + bad * 4, 4) == 0)
                        ++bad;
                    printf("[verify] libs600ops vs mk_run: DIFFER at float %zu "
                           "(ref=%g lib=%g)\n", bad,
                           ((float *)ref)[bad], out[bad]);
                    ++failures;
                }
            }
            free(ref);
        }
    }

    /* ---- numerical check against CPU a*b ---- */
    {
        float max_abs = 0.0f;
        size_t bad = 0;
        for (size_t i = 0; i < nout; ++i) {
            float ref = (i < n0 ? a[i] : 0.0f) * (i < n1 ? b[i] : 0.0f);
            float err = local_fabs(out[i] - ref);
            if (err > max_abs)
                max_abs = err;
            if (err > 1e-4f)
                ++bad;
        }
        printf("[verify] vs CPU a*b: max_abs_err=%g, outliers(>1e-4)=%zu/%zu\n",
               (double)max_abs, bad, nout);
        printf("[sample] out[0..3] = %g %g %g %g  (lib)\n",
               out[0], out[1], out[2], out[3]);
        CHECK(bad == 0, "CPU comparison: %zu outliers, max_abs=%g", bad, max_abs);
    }

    /* ---- bench ---- */
    {
        double avg_us = 0.0;
        int iters = 200;
        rc = s600_bench(ctx, &k, inputs, 2, out2, out_sz, iters, &avg_us);
        printf("[bench] rc=%d iters=%d avg=%.1f us\n", rc, iters, avg_us);
        CHECK(rc == 0, "s600_bench failed rc=%d", rc);
        CHECK(avg_us > 0.0, "s600_bench avg_us=%g not positive", avg_us);
        CHECK(memcmp(out, out2, out_sz) == 0,
              "bench output differs from single run output");
    }

    /* ---- repeated runs: no leak / stable output ---- */
    {
        const int reps = 32;
        int bad = 0;
        double tmax = 0.0;
        for (int r = 0; r < reps; ++r) {
            double t = 0.0;
            int rrc = s600_run(ctx, &k, inputs, 2, out2, out_sz, &t);
            if (rrc != 0) {
                ++bad;
                continue;
            }
            if (t > tmax)
                tmax = t;
            if (memcmp(out, out2, out_sz) != 0)
                ++bad;
        }
        printf("[repeat] %d runs: failures/diffs=%d, max_time=%.1f us\n",
               reps, bad, tmax);
        CHECK(bad == 0, "repeated runs had %d failures/diffs", bad);
    }

    /* ---- negative paths: must fail cleanly without BPU calls ---- */
    {
        int nrc;
        nrc = s600_run(ctx, &k, inputs, 1, out, out_sz, NULL);
        CHECK(nrc != 0, "missing input should fail, rc=%d", nrc);
        nrc = s600_run(ctx, &k, inputs, 2, out, out_sz - 1, NULL);
        CHECK(nrc != 0, "small output buffer should fail, rc=%d", nrc);
        nrc = s600_run(NULL, &k, inputs, 2, out, out_sz, NULL);
        CHECK(nrc != 0, "NULL ctx should fail, rc=%d", nrc);
        nrc = s600_run(ctx, &k, inputs, 2, NULL, out_sz, NULL);
        CHECK(nrc != 0, "NULL output should fail, rc=%d", nrc);

        s600_patch_t *badp = malloc(spec.npatches * sizeof(*badp));
        if (badp && spec.npatches) {
            memcpy(badp, spec.patches, spec.npatches * sizeof(*badp));
            badp[spec.npatches - 1].off = (uint32_t)blob_len; /* out of range */
            s600_kernel_t kb = k;
            kb.patches = badp;
            nrc = s600_run(ctx, &kb, inputs, 2, out, out_sz, NULL);
            CHECK(nrc != 0, "bad patch offset should fail, rc=%d", nrc);
        }
        free(badp);
    }

    s600_close(ctx);
    free(a);
    free(b);
    free(out);
    free(out2);
    free(blob);
    free(img);
    free(usage);
    free(bsz);
    free_spec(&spec);

    if (failures) {
        printf("RESULT: FAIL (%d failure(s))\n", failures);
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
