/* tests/test_fusion_task.c
 *
 * Generic board runner for the fusion-pass super-tasks.
 *
 *   test_fusion_task <model_dir> <iters> <out_dir> [--ov NAME=FILE]...
 *
 * model_dir must contain: meta.txt, image.bin, blob.bin, bufroles.txt
 *   bufroles.txt: "<idx> <name> <size> <usage>" per line (usage 1=in, 2=out)
 * Inputs (usage==1) are filled deterministically by buffer NAME, so the same
 * name gets the same bytes in every model (needed to compare a fused task
 * against its split parts).  `--ov NAME=FILE` overrides an input buffer with
 * bytes from FILE (used to feed part outputs into the next part).
 * All buffers are dumped to out_dir/b_<idx>_<name>.bin for host analysis.
 *
 * Build: gcc -O2 -Iinclude -o ~/test_fusion_task tests/test_fusion_task.c \
 *          ~/s600-ops/libs600ops.a -L/usr/hobot/lib -lbpu \
 *          -Wl,-rpath,/usr/hobot/lib -lm -pthread
 */
#include "s600ops.h"

#include <hb_bpu_mem.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_BUFS 32
#define MAX_PATCH 256
#define MAX_RELOC 64

typedef struct {
    char name[128];
    size_t image_len, blob_len;
    s600_buf_desc_t bufs[MAX_BUFS];
    size_t nbufs;
    s600_patch_t patches[MAX_PATCH];
    size_t npatches;
    s600_reloc_t relocs[MAX_RELOC];
    size_t nrelocs;
} meta_t;

typedef struct {
    int idx;
    char name[64];
    size_t size;
    int usage;
} role_t;

static int parse_meta(const char *path, meta_t *m)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[256];
    memset(m, 0, sizeof(*m));
    while (fgets(line, sizeof(line), f)) {
        char k[32];
        if (sscanf(line, "%31s", k) != 1)
            continue;
        if (!strcmp(k, "name"))
            sscanf(line, "%*s %127s", m->name);
        else if (!strcmp(k, "image_len"))
            sscanf(line, "%*s %zu", &m->image_len);
        else if (!strcmp(k, "blob_len"))
            sscanf(line, "%*s %zu", &m->blob_len);
        else if (!strcmp(k, "buf")) {
            unsigned idx, usage;
            unsigned long long sz;
            if (sscanf(line, "%*s %u %llu %u", &idx, &sz, &usage) == 3 &&
                m->nbufs < MAX_BUFS) {
                s600_buf_desc_t *b = &m->bufs[m->nbufs++];
                b->idx = idx;
                b->size = sz;
                b->usage = (int)usage;
            }
        } else if (!strcmp(k, "patch")) {
            unsigned kind, off, buf;
            long long delta;
            if (sscanf(line, "%*s %u %u %u %lld", &kind, &off, &buf,
                       &delta) == 4 && m->npatches < MAX_PATCH) {
                s600_patch_t *p = &m->patches[m->npatches++];
                p->kind = kind;
                p->off = off;
                p->buf = (int)buf;
                p->delta = (uint64_t)delta;
            }
        } else if (!strcmp(k, "reloc")) {
            unsigned off, kind;
            if (sscanf(line, "%*s %u %u", &off, &kind) == 2 &&
                m->nrelocs < MAX_RELOC) {
                s600_reloc_t *r = &m->relocs[m->nrelocs++];
                r->off = off;
                r->kind = kind;
            }
        }
    }
    fclose(f);
    return 0;
}

static int parse_roles(const char *path, role_t *roles, int *n)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[256];
    *n = 0;
    while (fgets(line, sizeof(line), f) && *n < MAX_BUFS) {
        int idx, usage;
        char nm[64];
        unsigned long long sz;
        if (sscanf(line, "%d %63s %llu %d", &idx, nm, &sz, &usage) == 4) {
            role_t *r = &roles[(*n)++];
            r->idx = idx;
            strncpy(r->name, nm, sizeof(r->name) - 1);
            r->size = (size_t)sz;
            r->usage = usage;
        }
    }
    fclose(f);
    return *n > 0 ? 0 : -1;
}

static uint8_t *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = (uint8_t *)malloc((size_t)n ? (size_t)n : 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(p);
        return NULL;
    }
    fclose(f);
    *len = (size_t)n;
    return p;
}

static uint32_t g_lcg;
static uint32_t lcg_next(void)
{
    g_lcg = g_lcg * 1103515245u + 12345u;
    return g_lcg;
}
static float u01(void)
{
    return (float)((lcg_next() >> 8) & 0xFFFFu) / 65535.0f;
}
static float urand(float lo, float hi)
{
    return lo + (hi - lo) * u01();
}
static void seed_name(const char *nm)
{
    uint32_t h = 2166136261u;
    for (const char *p = nm; *p; ++p)
        h = (h ^ (uint8_t)*p) * 16777619u;
    g_lcg = h;
}
static uint16_t f32_to_f16(float f)
{
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t x = v.u;
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    x &= 0x7fffffffu;
    if (x >= 0x47800000u)
        return sign | 0x7c00;
    if (x < 0x38800000u)             /* |v| < 2^-14: flush to +-0 */
        return sign;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3ffu;
    uint32_t rem = x & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u)))
        mant++;
    if (mant >= 0x400u) {
        mant = 0;
        exp++;
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_buffer(const char *nm, uint8_t *p, size_t size)
{
    seed_name(nm);
    if (!strcmp(nm, "x")) {
        uint16_t *h = (uint16_t *)p;
        size_t n = size / 2;
        for (size_t i = 0; i < n; ++i)
            h[i] = f32_to_f16(urand(-1.0f, 1.0f));
    } else if (!strcmp(nm, "Wq") || !strcmp(nm, "Wk") ||
               !strcmp(nm, "Wv")) {
        int8_t *q = (int8_t *)p;
        for (size_t i = 0; i < size; ++i)
            q[i] = (int8_t)((int)(lcg_next() >> 16) % 255 - 127);
    } else if (!strncmp(nm, "ro_", 3)) {
        float *f = (float *)p;
        size_t n = size / 16;
        float sc = 0.015625f;
        /* Task-P 2-term ro: combine constants 65536/256 need C ~ 2^-16 * y */
        if (!strcmp(nm, "ro_q2_0") || !strcmp(nm, "ro_q2_1") ||
            !strcmp(nm, "ro_k2") || !strcmp(nm, "ro_v2"))
            sc = 0.015625f;              /* sB = 2^-6 (static ro) */
        for (size_t i = 0; i < n; ++i) {
            f[4 * i + 0] = 0.0f;
            f[4 * i + 1] = sc;            /* per-channel scale */
            f[4 * i + 2] = 1.0f;
            f[4 * i + 3] = 0.0f;
        }
    } else if (!strcmp(nm, "qk_table")) {
        uint16_t *h = (uint16_t *)p;
        size_t n = size / 2;
        for (size_t i = 0; i < n; ++i)
            h[i] = 0;
        for (size_t i = 0; i < 128 && i < n; ++i)
            h[i] = f32_to_f16(urand(-1.0f, 1.0f));        /* cos */
        for (size_t i = 128; i < 256 && i < n; ++i)
            h[i] = f32_to_f16(urand(-1.0f, 1.0f));        /* sin */
        for (size_t i = 256; i < 384 && i < n; ++i)
            h[i] = f32_to_f16(urand(0.5f, 1.5f));         /* wq  */
        for (size_t i = 384; i < 512 && i < n; ++i)
            h[i] = f32_to_f16(urand(0.5f, 1.5f));         /* wk  */
    } else if (!strcmp(nm, "q_f32") || !strcmp(nm, "k_f32") ||
               !strcmp(nm, "v_f32")) {
        float *f = (float *)p;
        size_t n = size / 4;
        for (size_t i = 0; i < n; ++i)
            f[i] = urand(-2.0f, 2.0f);
    } else if (!strcmp(nm, "q") || !strcmp(nm, "k") || !strcmp(nm, "v")) {
        uint16_t *h = (uint16_t *)p;
        size_t n = size / 2;
        for (size_t i = 0; i < n; ++i)
            h[i] = f32_to_f16(urand(-1.0f, 1.0f));
    } else if (!strcmp(nm, "Aq")) {
        uint8_t *b = (uint8_t *)p;
        memset(b, 0, size);
        if (size >= 1028) {
            float sc = 0.0078125f;                   /* 1/128 */
            memcpy(b + 1024, &sc, 4);
        }
    } else if (!strcmp(nm, "Aq2")) {
        /* 2-term rowstack A: row0 = a_hi (int8 init at p[0]);
           row1 = a_lo at p[1024]; rows 2..15 zero. */
        int8_t *q = (int8_t *)p;
        for (size_t i = 0; i < 1024 && i < size; ++i)
            q[i] = (int8_t)((int)(lcg_next() >> 16) % 255 - 127);
        for (size_t i = 1024; i < 2048 && i < size; ++i)
            q[i] = (int8_t)((int)(lcg_next() >> 16) % 61 - 30);
        for (size_t i = 2048; i < size; ++i)
            q[i] = 0;
    } else if (!strcmp(nm, "Wq2") || !strcmp(nm, "Wk2") ||
               !strcmp(nm, "Wv2") || !strcmp(nm, "Wq2_0") ||
               !strcmp(nm, "Wq2_1")) {
        int8_t *q = (int8_t *)p;
        for (size_t i = 0; i < size; ++i)
            q[i] = (int8_t)((int)(lcg_next() >> 16) % 15 - 7);
    } else if (!strcmp(nm, "ro_q2") || !strcmp(nm, "ro_k2") ||
               !strcmp(nm, "ro_v2")) {
        float *f = (float *)p;
        size_t n = size / 16;
        for (size_t i = 0; i < n; ++i) {
            f[4 * i + 0] = 0.0f;
            f[4 * i + 1] = 1.0f;                     /* scale = 1 */
            f[4 * i + 2] = 1.0f;
            f[4 * i + 3] = 0.0f;
        }
    } else if (!strcmp(nm, "qtab") || !strcmp(nm, "ktab")) {
        /* per 1024 B block (4 rows): [w(128 f16) | cos(128) | sin(128) | pad] */
        uint16_t *h = (uint16_t *)p;
        size_t nblocks = size / 1024;
        for (size_t b = 0; b < nblocks; ++b) {
            uint16_t *blk = h + b * 512;
            for (size_t i = 0; i < 128; ++i)
                blk[i] = f32_to_f16(urand(0.5f, 1.5f));      /* w */
            for (size_t i = 128; i < 256; ++i)
                blk[i] = f32_to_f16(urand(-1.0f, 1.0f));     /* cos */
            for (size_t i = 256; i < 384; ++i)
                blk[i] = f32_to_f16(urand(-1.0f, 1.0f));     /* sin */
            for (size_t i = 384; i < 512; ++i)
                blk[i] = 0;
        }
    } else if (!strcmp(nm, "qn") || !strcmp(nm, "kn") ||
               !strcmp(nm, "Cq") || !strcmp(nm, "Ck") ||
               !strcmp(nm, "Cv") || !strcmp(nm, "qkC") ||
               !strcmp(nm, "qkC2") || !strcmp(nm, "pvC") ||
               !strcmp(nm, "Cq0") || !strcmp(nm, "Cq1")) {
        memset(p, 0, size);
    } else if (!strcmp(nm, "const")) {
        /* combine constants: per 1KB block: words 0..63 = 65536.0f,
           words 64..127 = 256.0f */
        float *f = (float *)p;
        size_t nb = size / 1024;
        for (size_t b = 0; b < nb; ++b) {
            float *w = f + b * 256;
            for (size_t i = 0; i < 64; ++i) {
                w[i] = 65536.0f;
                w[64 + i] = 256.0f;
            }
            for (size_t i = 128; i < 192; ++i)
                w[i] = 6.103515625e-05f;      /* sA = 2^-14 */
            for (size_t i = 192; i < 256; ++i)
                w[i] = 0.0f;
        }
    } else if (!strcmp(nm, "qkA") || !strcmp(nm, "qkB") ||
               !strcmp(nm, "B2") || !strcmp(nm, "Y")) {
        /* bmm-i8 test inputs: int8 in [-127,127] (random-ish) */
        int8_t *q = (int8_t *)p;
        for (size_t i = 0; i < size; ++i)
            q[i] = (int8_t)((int)(lcg_next() >> 16) % 255 - 127);
    } else if (!strcmp(nm, "tab")) {
        /* 1024 B / 4-row blocks: [w(128 f16)|cos(128)|sin(128)|pad] */
        uint16_t *h = (uint16_t *)p;
        size_t nblocks = size / 1024;
        for (size_t b = 0; b < nblocks; ++b) {
            uint16_t *blk = h + b * 512;
            for (size_t i = 0; i < 128; ++i)
                blk[i] = f32_to_f16(urand(0.5f, 1.5f));
            for (size_t i = 128; i < 256; ++i)
                blk[i] = f32_to_f16(urand(-1.0f, 1.0f));
            for (size_t i = 256; i < 384; ++i)
                blk[i] = f32_to_f16(urand(-1.0f, 1.0f));
            for (size_t i = 384; i < 512; ++i)
                blk[i] = 0;
        }
    } else {
        memset(p, 0, size);
    }
}

/* ---- generic alias.txt support: "alias idx base off size" ---- */
static int parse_alias(const char *path, int *ai, int *ab, long *ao, int *an)
{
    FILE *f = fopen(path, "r");
    char line[256];
    *an = 0;
    if (!f)
        return 0;
    while (fgets(line, sizeof(line), f) && *an < MAX_BUFS) {
        unsigned idx, base, off;
        if (sscanf(line, "alias %u %u %u", &idx, &base, &off) == 3) {
            ai[*an] = (int)idx;
            ab[*an] = (int)base;
            ao[*an] = (long)off;
            (*an)++;
        }
    }
    fclose(f);
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model_dir> <iters> <out_dir> "
                        "[--ov NAME=FILE]...\n", argv[0]);
        return 2;
    }
    const char *mdir = argv[1];
    int iters = atoi(argv[2]);
    if (iters < 1)
        iters = 1;
    const char *odir = argv[3];
    char path[512], cmd[600];
    meta_t m;
    snprintf(path, sizeof(path), "%s/meta.txt", mdir);
    if (parse_meta(path, &m) != 0 || m.nbufs < 1) {
        fprintf(stderr, "cannot parse %s\n", path);
        return 2;
    }
    role_t roles[MAX_BUFS];
    int nroles = 0;
    snprintf(path, sizeof(path), "%s/bufroles.txt", mdir);
    int al_idx[MAX_BUFS], al_base[MAX_BUFS], al_n = 0;
    long al_off[MAX_BUFS];
    {
        char apath[512];
        snprintf(apath, sizeof(apath), "%s/alias.txt", mdir);
        parse_alias(apath, al_idx, al_base, al_off, &al_n);
    }
    if (parse_roles(path, roles, &nroles) != 0) {
        fprintf(stderr, "cannot parse %s\n", path);
        return 2;
    }
    size_t ilen, blen;
    snprintf(path, sizeof(path), "%s/image.bin", mdir);
    uint8_t *image = read_file(path, &ilen);
    snprintf(path, sizeof(path), "%s/blob.bin", mdir);
    uint8_t *blob = read_file(path, &blen);
    if (!image || !blob || ilen != m.image_len || blen != m.blob_len) {
        fprintf(stderr, "image/blob mismatch\n");
        return 2;
    }
    void *devs[MAX_BUFS];
    memset(devs, 0, sizeof(devs));
    for (size_t i = 0; i < m.nbufs; ++i) {
        int _isal = 0;
        for (int _a = 0; _a < al_n; ++_a)
            if (al_idx[_a] == (int)m.bufs[i].idx)
                _isal = 1;
        if (_isal)
            continue;
        devs[m.bufs[i].idx] = (void *)(uintptr_t)hb_bpu_mem_alloc(
            m.bufs[i].size, BPU_CACHEABLE);
        if (!devs[m.bufs[i].idx]) {
            fprintf(stderr, "bpu alloc failed\n");
            return 2;
        }
        memset(devs[m.bufs[i].idx], 0, m.bufs[i].size);
        if (getenv("S600_DBG_ALLOC"))
            fprintf(stderr, "alloc idx=%d size=%zu ptr=%p\n", m.bufs[i].idx,
                    m.bufs[i].size, devs[m.bufs[i].idx]);
    }
    for (int _a = 0; _a < al_n; ++_a)
        devs[al_idx[_a]] = (uint8_t *)devs[al_base[_a]] + al_off[_a];
    for (int i = 0; i < nroles; ++i) {
        if (roles[i].usage != 1)
            continue;
        fill_buffer(roles[i].name, (uint8_t *)devs[roles[i].idx],
                    roles[i].size);
    }
    for (int a = 4; a < argc; ++a) {
        const char *spec = NULL;
        if (!strcmp(argv[a], "--ov")) {
            if (a + 1 < argc)
                spec = argv[++a];
        } else if (strncmp(argv[a], "--ov", 4) == 0) {
            spec = argv[a] + 4;
        }
        if (!spec)
            continue;
        char *eq = strchr(spec, '=');
        if (!eq)
            continue;
        char nm[64];
        size_t l = (size_t)(eq - spec);
        if (l >= sizeof(nm))
            l = sizeof(nm) - 1;
        memcpy(nm, spec, l);
        nm[l] = 0;
        int found = 0;
        for (int i = 0; i < nroles; ++i) {
            if (strcmp(roles[i].name, nm))
                continue;
            size_t flen;
            uint8_t *fb = read_file(eq + 1, &flen);
            if (!fb) {
                fprintf(stderr, "overlay read %s failed\n", eq + 1);
                return 2;
            }
            size_t cp = flen < roles[i].size ? flen : roles[i].size;
            memcpy(devs[roles[i].idx], fb, cp);
            if (getenv("S600_DBG_ALLOC"))
                fprintf(stderr, "overlay %s <- %s (%zu of %zu)\n", nm, eq + 1,
                        cp, roles[i].size);
            free(fb);
            found = 1;
        }
        if (!found) {
            fprintf(stderr, "overlay: no input buffer named %s\n", nm);
            return 2;
        }
    }
    s600_kernel_t kern;
    memset(&kern, 0, sizeof(kern));
    kern.name = m.name;
    kern.blob = blob;
    kern.blob_len = blen;
    kern.image = image;
    kern.image_len = ilen;
    kern.bufs = m.bufs;
    kern.nbufs = m.nbufs;
    kern.patches = m.patches;
    kern.npatches = m.npatches;
    kern.reloc = m.relocs;
    kern.nreloc = m.nrelocs;
    uint64_t clean = 0, inval = 0;
    for (size_t i = 0; i < m.nbufs; ++i)
        clean |= 1ull << m.bufs[i].idx;
    for (int i = 0; i < nroles; ++i)
        if (roles[i].usage == 2)
            inval |= 1ull << roles[i].idx;
    for (int _a = 0; _a < al_n; ++_a) {
        clean &= ~(1ull << al_idx[_a]);
        inval &= ~(1ull << al_idx[_a]);
    }
    size_t nbufs_run = 0;
    for (size_t i = 0; i < m.nbufs; ++i)
        if (m.bufs[i].idx + 1 > nbufs_run)
            nbufs_run = m.bufs[i].idx + 1;
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 2;
    }
    int warm = iters > 4 ? 3 : 1;
    double t_min = 1e30, t_max = 0.0, t_sum = 0.0;
    int rc = 0;
    for (int it = 0; it < warm + iters; ++it) {
        double t_us = 0.0;
        rc = s600_run_ext_ex(ctx, &kern, devs, nbufs_run, clean, inval,
                             &t_us);
        if (rc != 0) {
            fprintf(stderr, "run failed rc=%d at iter %d\n", rc, it);
            break;
        }
        if (it >= warm) {
            t_sum += t_us;
            if (t_us < t_min)
                t_min = t_us;
            if (t_us > t_max)
                t_max = t_us;
        }
    }
    printf("model %-10s nbufs=%zu iters=%d rc=%d avg=%.4fms min=%.4fms "
           "max=%.4fms\n",
           m.name, nbufs_run, iters, rc, t_sum / (1000.0 * iters),
           t_min / 1000.0, t_max / 1000.0);
    if (rc == 0) {
        snprintf(cmd, sizeof(cmd), "mkdir -p %s", odir);
        if (system(cmd) != 0) {
            fprintf(stderr, "mkdir failed\n");
            return 2;
        }
        for (int i = 0; i < nroles; ++i) {
            snprintf(path, sizeof(path), "%s/b_%d_%s.bin", odir,
                     roles[i].idx, roles[i].name);
            FILE *f = fopen(path, "wb");
            if (!f)
                continue;
            fwrite(devs[roles[i].idx], 1, roles[i].size, f);
            fclose(f);
        }
    }
    s600_close(ctx);
    for (size_t i = 0; i < m.nbufs; ++i) {
        int _isal = 0;
        for (int _a = 0; _a < al_n; ++_a)
            if (al_idx[_a] == (int)m.bufs[i].idx)
                _isal = 1;
        if (!_isal && devs[m.bufs[i].idx])
            hb_bpu_mem_free((bpu_addr_t)(uintptr_t)devs[m.bufs[i].idx]);
    }
    return rc == 0 ? 0 : 1;
}
