/*
 * tests/test_tae_reloc.c
 *
 * Completeness test for the TAE image relocation tables.
 *
 * For every generated TAE kernel (3 base mm32/64/128, 12 Qwen3 mm shapes,
 * 4 Qwen3 bmm shapes) this test:
 *   0. runs a forced base-0 reference (reloc == NULL, original blob deltas);
 *   1. runs the original kernel descriptor through the runtime arena path
 *      (reloc[] applied by the runtime at a non-zero arena slot), and checks
 *      it matches the base-0 reference;
 *   2. copies its image into a larger host arena at offset S (0x100000 and
 *      0x180000), applies the kernel's reloc[] entries exactly as the
 *      runtime arena does, and shifts every IMG* patch delta by +S;
 *   3. submits the shifted wrapper kernel through s600_run_ext_ex() and
 *      checks that the output bytes are identical to the base-0 reference.
 *
 * The shifted wrapper has reloc = NULL so a reloc-aware runtime uses its
 * legacy base-0 copy path for the whole arena; the in-arena relocation has
 * already been baked into the copied image.  A missing reloc entry shows up
 * as a byte difference (or a GPU/ACU exception).
 *
 * Build: make bin/tests/test_tae_reloc
 */
#include "s600ops.h"
#include "s600tae.h"
#include "../src/tae/tae_bmm_internal.h"
#include "../src/tae/tae_mm_f16_internal.h"

#include <hb_bpu_mem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *alloc_cacheable(size_t bytes)
{
    return (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)bytes, BPU_CACHEABLE);
}

static void free_bpu(void *p)
{
    if (p)
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)p);
}

static void apply_reloc_word(uint8_t *arena, size_t shift, uint32_t off,
                             uint32_t kind)
{
    uint32_t w;
    memcpy(&w, arena + shift + off, sizeof(w));
    if (kind == 0) {
        uint32_t addr = (w & 0x0fffffffu) << 4;
        w = (w & 0xf0000000u) | ((addr + (uint32_t)shift) >> 4);
    } else if (kind == 1) {
        uint32_t addr = (w & 0x00ffffffu) << 8;
        w = (w & 0xff000000u) | ((addr + (uint32_t)shift) >> 8);
    } else if (kind == 2) {
        w += (uint32_t)shift;
    } else {
        fprintf(stderr, "unknown reloc kind %u at 0x%x\n", kind, off);
        exit(1);
    }
    memcpy(arena + shift + off, &w, sizeof(w));
}

struct arena_keep {
    uint8_t *p;
    struct arena_keep *next;
};
static struct arena_keep *g_keep;

static void keep_arena(uint8_t *p)
{
    struct arena_keep *k = (struct arena_keep *)malloc(sizeof(*k));
    k->p = p;
    k->next = g_keep;
    g_keep = k;
}

static int run_kernel(s600_ctx *ctx, const s600_kernel_t *k, void **devs,
                      uint8_t *out, size_t out_bytes)
{
    void *bufs[3];
    for (int i = 0; i < 3; ++i)
        bufs[i] = devs[i];
    if (s600_run_ext_ex(ctx, k, bufs, 3, 0, 1ull << 2, NULL) != 0)
        return -1;
    memcpy(out, devs[2], out_bytes);
    return 0;
}

static int test_kernel(s600_ctx *ctx, const s600_kernel_t *k)
{
    const int nbuf = 3;
    size_t sizes[3];
    void *devs[3] = { 0, 0, 0 };
    uint8_t *base_out = NULL, *normal_out = NULL, *shifted_out = NULL;
    uint8_t *sentinel = NULL;
    int rc = 1;
    int as_f32 = (strncmp(k->name, "tae_mm", 6) == 0);
    static const size_t shifts[] = { 0x100000u, 0x180000u };

    if (k->nbufs != (size_t)nbuf) {
        fprintf(stderr, "%s: expected 3 buffers, got %zu\n", k->name,
                k->nbufs);
        return 1;
    }
    if (!k->reloc) {
        fprintf(stderr, "%s: reloc pointer is NULL (must be non-NULL)\n",
                k->name);
        return 1;
    }
    for (int i = 0; i < nbuf; ++i) {
        sizes[i] = (size_t)k->bufs[i].size;
        devs[i] = alloc_cacheable(sizes[i]);
        if (!devs[i]) {
            fprintf(stderr, "%s: alloc failed\n", k->name);
            goto done;
        }
    }
    base_out = (uint8_t *)malloc(sizes[2]);
    normal_out = (uint8_t *)malloc(sizes[2]);
    shifted_out = (uint8_t *)malloc(sizes[2]);
    sentinel = (uint8_t *)malloc(sizes[2]);
    if (!base_out || !normal_out || !shifted_out || !sentinel)
        goto done;
    memset(sentinel, 0xa5, sizes[2]);

    /* Fill inputs once; both runs consume them read-only. */
    for (int i = 0; i < nbuf; ++i) {
        if (k->bufs[i].usage == S600_USAGE_IN) {
            /* Inputs are temporary host staging buffers: fill device memory
             * directly is fine here (cacheable BPU memory). */
            if (as_f32) {
                float *p = (float *)devs[i];
                size_t cnt = sizes[i] / sizeof(float);
                for (size_t j = 0; j < cnt; ++j)
                    p[j] = (float)((int)(j % 17) - 8) * 0.0625f;
            } else {
                uint8_t *p = (uint8_t *)devs[i];
                for (size_t j = 0; j < sizes[i]; ++j)
                    p[j] = (uint8_t)((j * 37u + 11u) & 0xffu);
            }
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[i], sizes[i],
                                   BPU_MEM_CLEAN);
        }
    }

    /* Reference: force the legacy base-0 path (reloc == NULL), i.e. the
     * original unrelocated image at offset 0. */
    s600_kernel_t k_base = *k;
    k_base.reloc = NULL;
    k_base.nreloc = 0;
    memcpy(devs[2], sentinel, sizes[2]);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[2], sizes[2],
                           BPU_MEM_CLEAN);
    if (run_kernel(ctx, &k_base, devs, base_out, sizes[2]) != 0) {
        fprintf(stderr, "%s: base-0 run failed\n", k->name);
        goto done;
    }

    /* Normal run: original kernel descriptor with reloc[] -> runtime arena
     * path (kernel placed at a non-zero arena slot and relocated by runtime). */
    memcpy(devs[2], sentinel, sizes[2]);
    hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[2], sizes[2],
                           BPU_MEM_CLEAN);
    if (run_kernel(ctx, k, devs, normal_out, sizes[2]) != 0) {
        fprintf(stderr, "%s: arena run failed\n", k->name);
        goto done;
    }

    int all_ok = 1;
    if (memcmp(base_out, normal_out, sizes[2]) != 0) {
        fprintf(stderr, "%s: runtime-arena output differs from base-0\n",
                k->name);
        all_ok = 0;
    }
    for (size_t si = 0; si < sizeof(shifts) / sizeof(shifts[0]); ++si) {
        size_t shift = shifts[si];
        size_t arena_len = shift + k->image_len;
        uint8_t *arena = (uint8_t *)calloc(1, arena_len);
        if (!arena) {
            fprintf(stderr, "%s: arena calloc failed\n", k->name);
            goto done;
        }
        keep_arena(arena);
        memcpy(arena + shift, k->image, k->image_len);
        for (size_t i = 0; i < k->nreloc; ++i) {
            uint32_t off = k->reloc[i].off;
            if ((size_t)off + 4 > k->image_len) {
                fprintf(stderr, "%s: bad reloc offset 0x%x\n", k->name, off);
                goto done;
            }
            apply_reloc_word(arena, shift, off, k->reloc[i].kind);
        }
        s600_patch_t *patches =
            (s600_patch_t *)malloc(k->npatches * sizeof(*patches));
        if (!patches)
            goto done;
        for (size_t i = 0; i < k->npatches; ++i) {
            patches[i] = k->patches[i];
            if (patches[i].kind >= S600_PATCH_IMGDEV &&
                patches[i].kind <= S600_PATCH_IMGADDR)
                patches[i].delta += (uint64_t)shift;
        }
        s600_kernel_t k2 = *k;
        k2.image = arena;
        k2.image_len = arena_len;
        k2.patches = patches;
        k2.reloc = NULL; /* relocation already baked into arena */
        k2.nreloc = 0;

        memcpy(devs[2], sentinel, sizes[2]);
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)devs[2], sizes[2],
                               BPU_MEM_CLEAN);
        int rr = run_kernel(ctx, &k2, devs, shifted_out, sizes[2]);
        free(patches);
        if (rr != 0) {
            fprintf(stderr, "%s: shifted run (S=0x%zx) failed\n", k->name,
                    shift);
            goto done;
        }
        if (memcmp(base_out, shifted_out, sizes[2]) != 0) {
            size_t bad = 0;
            while (bad < sizes[2] && base_out[bad] == shifted_out[bad])
                ++bad;
            fprintf(stderr,
                    "%s: shifted image mismatch at S=0x%zx (first byte %zu: "
                    "%02x vs %02x)\n",
                    k->name, shift, bad, base_out[bad], shifted_out[bad]);
            all_ok = 0;
        }
    }
    printf("%-24s image=%7zu nreloc=%2zu  S=0x100000/0x180000: %s\n",
           k->name, k->image_len, k->nreloc, all_ok ? "PASS" : "FAIL");
    rc = all_ok ? 0 : 1;

done:
    for (int i = 0; i < nbuf; ++i)
        free_bpu(devs[i]);
    free(base_out);
    free(normal_out);
    free(shifted_out);
    free(sentinel);
    return rc;
}

int main(void)
{
    s600_ctx *ctx = s600_open();
    if (!ctx) {
        fprintf(stderr, "s600_open failed\n");
        return 1;
    }
    int rc = 0;
    rc |= test_kernel(ctx, &s600_kernel_tae_mm32_si8);
    rc |= test_kernel(ctx, &s600_kernel_tae_mm64_si8);
    rc |= test_kernel(ctx, &s600_kernel_tae_mm128_si8);
    for (int i = 0; i < s600__tae_i8_nshapes; ++i)
        rc |= test_kernel(ctx, s600__tae_i8_shapes[i].kernel);
    for (int i = 0; i < s600__tae_bmm_nshapes; ++i)
        rc |= test_kernel(ctx, s600__tae_bmm_shapes[i].kernel);
    while (g_keep) {
        struct arena_keep *n = g_keep->next;
        free(g_keep->p);
        free(g_keep);
        g_keep = n;
    }
    s600_close(ctx);
    printf(rc ? "FAIL\n" : "PASS\n");
    return rc;
}
