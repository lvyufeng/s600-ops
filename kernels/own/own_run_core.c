/* own_run: board runner for kernels/own packs (s600_kernel_t).
 * usage:
 *   own_run <pack> <out.bin> <in0.bin> [in1.bin ...] [--bench N]
 *   own_run --batch <listfile>     # each line: <pack> <out> <in0> [in1 ...]
 */
#define _POSIX_C_SOURCE 200809L
#include "s600ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

static double now_us(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static unsigned char *readfile(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) { *n = 0; return NULL; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t)sz + 1);
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(b); return NULL; }
    fclose(f); *n = (size_t)sz; return b;
}

static int wrfile(const char *p, const void *b, size_t n)
{
    FILE *f = fopen(p, "wb");
    if (!f) return -1;
    fwrite(b, 1, n, f); fclose(f); return 0;
}

static unsigned char *rp; static size_t rn, ro;
static unsigned rdu32(void) { unsigned v; memcpy(&v, rp + ro, 4); ro += 4; return v; }
static unsigned long long rdu64(void) { unsigned long long v; memcpy(&v, rp + ro, 8); ro += 8; return v; }
static int rdi32(void) { int v; memcpy(&v, rp + ro, 4); ro += 4; return v; }

static int run_one(s600_ctx *ctx, const char *pack, const char *outpath,
                   char **infiles, int nin_files, int bench)
{
    size_t pn; unsigned char *p = readfile(pack, &pn);
    if (!p || pn < 16 || memcmp(p, "OWNK", 4)) { fprintf(stderr, "bad pack %s\n", pack); return 2; }
    rp = p; rn = pn; ro = 4;
    unsigned nbuf = rdu32();
    s600_buf_desc_t *bufs = calloc(nbuf, sizeof(*bufs));
    for (unsigned i = 0; i < nbuf; i++) {
        bufs[i].size = rdu64(); bufs[i].usage = (int)rdu32(); bufs[i].idx = rdu32();
    }
    unsigned np = rdu32();
    s600_patch_t *patches = calloc(np ? np : 1, sizeof(*patches));
    for (unsigned i = 0; i < np; i++) {
        patches[i].kind = (uint8_t)rdu32(); patches[i].off = rdu32();
        patches[i].buf = rdi32(); patches[i].delta = rdu64();
    }
    unsigned nr = rdu32();
    s600_reloc_t *reloc = calloc(nr ? nr : 1, sizeof(*reloc));
    for (unsigned i = 0; i < nr; i++) { reloc[i].off = rdu32(); reloc[i].kind = rdu32(); }
    unsigned ilen = rdu32(), blen = rdu32();
    if (ro + ilen + blen > rn) { fprintf(stderr, "truncated pack\n"); return 2; }
    unsigned char *img = malloc(ilen); memcpy(img, rp + ro, ilen); ro += ilen;
    unsigned char *blob = malloc(blen); memcpy(blob, rp + ro, blen); ro += blen;

    s600_kernel_t k;
    memset(&k, 0, sizeof(k));
    k.name = "own";
    k.blob = blob; k.blob_len = blen;
    k.image = img; k.image_len = ilen;
    k.bufs = bufs; k.nbufs = nbuf;
    k.patches = patches; k.npatches = np;
    k.reloc = nr ? reloc : NULL; k.nreloc = nr;

    unsigned ni = 0;
    for (unsigned i = 0; i < nbuf; i++) if (bufs[i].usage == S600_USAGE_IN) ni++;
    unsigned char **host = calloc(nbuf, sizeof(*host));
    unsigned *inidx = calloc(ni ? ni : 1, sizeof(*inidx));
    unsigned *outidx = calloc(nbuf ? nbuf : 1, sizeof(*outidx));
    unsigned nout = 0, c = 0;
    for (unsigned i = 0; i < nbuf; i++) {
        host[i] = calloc(1, bufs[i].size);
        if (bufs[i].usage == S600_USAGE_IN) inidx[c++] = i;
        if (bufs[i].usage == S600_USAGE_OUT) outidx[nout++] = i;
    }
    int ai = 0;
    for (unsigned i = 0; i < ni && ai < nin_files; i++, ai++) {
        size_t fn; unsigned char *fb = readfile(infiles[ai], &fn);
        if (fb) {
            size_t cp = fn < bufs[inidx[i]].size ? fn : bufs[inidx[i]].size;
            if (cp > 0) memcpy(host[inidx[i]], fb, cp);
            free(fb);
        }
    }
    const void **ins = calloc(ni ? ni : 1, sizeof(*ins));
    for (unsigned i = 0; i < ni; i++) ins[i] = host[inidx[i]];
    unsigned oi = nout ? outidx[0] : 0;
    void *out = nout ? host[oi] : NULL;
    size_t outsz = nout ? bufs[oi].size : 0;

    double us = 0, t0 = now_us();
    int rc;
    if (bench > 0) {
        double avg = 0;
        rc = s600_bench(ctx, &k, ins, ni, out, outsz, bench, &avg);
        printf("%s bench avg_us=%.2f rc=%d\n", pack, avg, rc);
    } else {
        rc = s600_run(ctx, &k, ins, ni, out, outsz, &us);
        printf("%s run rc=%d task_us=%.2f wall_us=%.2f\n", pack, rc, us, now_us() - t0);
    }
    if (rc == 0 && nout) wrfile(outpath, host[oi], bufs[oi].size);
    for (unsigned i = 0; i < nbuf; i++) free(host[i]);
    free(host); free(inidx); free(outidx); free(ins);
    free(bufs); free(patches); free(reloc); free(img); free(blob); free(p);
    return rc ? 1 : 0;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *core_env = getenv("BPU_CORE");
    int core = core_env ? atoi(core_env) : 0;
    s600_ctx *ctx = core ? s600_open_on_core((uint32_t)core) : s600_open();
    if (!ctx) { fprintf(stderr, "s600_open failed\n"); return 1; }
    int rc = 0;
    if (argc >= 3 && !strcmp(argv[1], "--batch")) {
        FILE *f = fopen(argv[2], "r");
        if (!f) { fprintf(stderr, "no listfile\n"); return 2; }
        char line[4096];
        while (fgets(line, sizeof(line), f)) {
            char *tok[16]; int nt = 0;
            for (char *s = strtok(line, " \t\r\n"); s && nt < 16; s = strtok(NULL, " \t\r\n"))
                tok[nt++] = s;
            if (nt < 2) continue;
            rc |= run_one(ctx, tok[0], tok[1], tok + 2, nt - 2, 0);
        }
        fclose(f);
    } else {
        int bench = 0;
        for (int i = 1; i < argc; i++)
            if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[i + 1]);
        if (argc < 3) { fprintf(stderr, "usage: %s pack out in0 [in1..] [--bench N]\n", argv[0]); return 2; }
        rc = run_one(ctx, argv[1], argv[2], argv + 3, argc - 3, bench);
    }
    s600_close(ctx);
    return rc;
}
