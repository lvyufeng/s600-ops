/* test_own_embed.c -- board test: device embedding lookup (own_embed).
 *
 * Build (on board, in ~/isa_work):
 *   gcc -O2 -I. -o test_embed test_own_embed.c own_embed.c \
 *       ~/s600-ops/libs600ops.a -L/usr/hobot/lib -lbpu \
 *       -Wl,-rpath,/usr/hobot/lib -lm -pthread
 */
#include "s600own_embed.h"
#include <hb_bpu_mem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static uint16_t *g_w;        /* host copy of the same table (for checking) */
static int g_vocab = 1024, g_hidden = 1024;
static size_t g_rowb = 2048;
static uint8_t *g_tab_dev, *g_out_dev;

static void fill_table(void)
{
    int r, i;
    uint32_t st = 0x1234567u;
    for (r = 0; r < g_vocab; ++r) {
        uint16_t *row = (uint16_t *)(g_w + (size_t)r * g_hidden);
        for (i = 0; i < g_hidden; ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            row[i] = (uint16_t)((st >> 8) & 0xFFFF);
        }
    }
}
static void flush_dev(void *p, size_t n)
{
    if (hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)p))
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)p, (uint64_t)n, BPU_MEM_CLEAN);
}
static void check_row(int tok, int id, const char *tag)
{
    uint16_t *got = (uint16_t *)(g_out_dev + (size_t)tok * g_rowb);
    if (memcmp(got, g_w + (size_t)id * g_hidden, g_rowb) != 0) {
        int i, bad = 0;
        for (i = 0; i < (int)g_hidden; ++i)
            if (got[i] != g_w[(size_t)id * g_hidden + i]) ++bad;
        printf("FAIL %s: row for id=%d differs in %d elements (first got %04x want %04x)\n",
               tag, id, bad, got[0], g_w[(size_t)id * g_hidden]);
        g_fail++;
    }
}

int main(void)
{
    s600_ctx *ctx;
    s600_embed *e;
    uint8_t *ids32_dev, *ids32_cache, *ids64_dev;
    int ids[16], i, rc, iters;
    double us, t0, tot;

    setvbuf(stdout, NULL, _IONBF, 0);
    ctx = s600_open();
    if (!ctx) { printf("FAIL s600_open\n"); return 1; }

    /* use hb_bpu_mem_alloc directly (works with any runtime build) */
    g_tab_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)g_vocab * g_rowb, 0);
    g_out_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)16 * g_rowb, 0);
    if (!g_tab_dev || !g_out_dev) { printf("FAIL alloc\n"); return 1; }
    g_w = (uint16_t *)malloc((size_t)g_vocab * g_rowb);
    if (!g_w) return 1;
    fill_table();
    memcpy(g_tab_dev, g_w, (size_t)g_vocab * g_rowb);
    flush_dev(g_tab_dev, (size_t)g_vocab * g_rowb);
    flush_dev(g_out_dev, (size_t)16 * g_rowb);

    CHECK(s600_own_embed_bufsize() == 2048, "bufsize %zu", s600_own_embed_bufsize());
    rc = s600_own_embed_create(ctx, &e);
    CHECK(rc == 0, "create rc=%d", rc);
    if (rc != 0) return 1;
    printf("INFO embed kernel: 2048 B rows, hidden=%d vocab=%d, 1 task/row (bin512)\n",
           g_hidden, g_vocab);

    /* 1) host ids, single row (decode) -- boundary ids included */
    {
        int ids1[] = { 0, 1, 7, 511, g_vocab - 2, g_vocab - 1 };
        for (i = 0; i < 6; ++i) {
            memset(g_out_dev, 0xAA, g_rowb);
            flush_dev(g_out_dev, g_rowb);
            rc = s600_own_embedding_lookup_host(e, g_tab_dev, &ids1[i], 1,
                                                g_out_dev, g_hidden, g_vocab, &us);
            CHECK(rc == 0, "lookup1 id=%d rc=%d", ids1[i], rc);
            flush_dev(g_out_dev, g_rowb);
            check_row(0, ids1[i], "host-1row");
            if (i == 0) printf("INFO decode lookup id=0 task_us=%.2f\n", us);
        }
    }
    /* 2) host ids, 16 rows (prefill prompt) */
    {
        for (i = 0; i < 16; ++i) ids[i] = (i * 37 + 3) % g_vocab;
        ids[0] = 0; ids[15] = g_vocab - 1;
        memset(g_out_dev, 0x55, 16 * g_rowb);
        flush_dev(g_out_dev, 16 * g_rowb);
        rc = s600_own_embedding_lookup_host(e, g_tab_dev, ids, 16, g_out_dev,
                                            g_hidden, g_vocab, &us);
        CHECK(rc == 0, "lookup16 rc=%d", rc);
        flush_dev(g_out_dev, 16 * g_rowb);
        for (i = 0; i < 16; ++i) check_row(i, ids[i], "host-16row");
        printf("INFO prefill 16-token lookup task_us=%.2f (%.2f us/token)\n", us, us / 16.0);
        /* repeat for steady state */
        tot = 0;
        for (i = 0; i < 8; ++i) {
            rc = s600_own_embedding_lookup_host(e, g_tab_dev, ids, 16, g_out_dev,
                                                g_hidden, g_vocab, &us);
            tot += us;
        }
        printf("INFO prefill 16-token lookup avg_us=%.2f (%.2f us/token)\n", tot / 8.0, tot / 128.0);
    }
    /* 3) ids in device memory: int32 & int64 */
    ids32_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc(16 * 4, 0);
    ids64_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc(16 * 8, 0);
    if (!ids32_dev || !ids64_dev) { printf("FAIL ids alloc\n"); return 1; }
    for (i = 0; i < 16; ++i) ids[i] = (i * 53 + 5) % g_vocab;
    ids[0] = g_vocab - 1; ids[15] = 0;
    memcpy(ids32_dev, ids, 16 * 4);
    for (i = 0; i < 16; ++i) ((int64_t *)(void *)ids64_dev)[i] = (int64_t)ids[i];
    flush_dev(ids32_dev, 16 * 4);
    flush_dev(ids64_dev, 16 * 8);
    {
        /* single device id */
        int one = 123;
        memcpy(ids32_dev, &one, 4); flush_dev(ids32_dev, 4);
        memset(g_out_dev, 0, g_rowb); flush_dev(g_out_dev, g_rowb);
        rc = s600_own_embedding_lookup(e, g_tab_dev, ids32_dev, 1, 0, 1,
                                       g_out_dev, g_hidden, g_vocab, &us);
        CHECK(rc == 0, "lookup-dev1 rc=%d", rc);
        flush_dev(g_out_dev, g_rowb);
        check_row(0, one, "dev-1row-i32");
        printf("INFO decode lookup (id from device int32) task_us=%.2f\n", us);
        /* 16 device ids int32 */
        memcpy(ids32_dev, ids, 16 * 4); flush_dev(ids32_dev, 16 * 4);
        memset(g_out_dev, 0, 16 * g_rowb); flush_dev(g_out_dev, 16 * g_rowb);
        rc = s600_own_embedding_lookup(e, g_tab_dev, ids32_dev, 1, 0, 16,
                                       g_out_dev, g_hidden, g_vocab, &us);
        CHECK(rc == 0, "lookup-dev16-32 rc=%d", rc);
        flush_dev(g_out_dev, 16 * g_rowb);
        for (i = 0; i < 16; ++i) check_row(i, ids[i], "dev-16row-i32");
        printf("INFO prefill 16-token lookup (ids device int32) task_us=%.2f\n", us);
        /* 16 device ids int64 */
        memset(g_out_dev, 0, 16 * g_rowb); flush_dev(g_out_dev, 16 * g_rowb);
        rc = s600_own_embedding_lookup(e, g_tab_dev, ids64_dev, 1, 1, 16,
                                       g_out_dev, g_hidden, g_vocab, &us);
        CHECK(rc == 0, "lookup-dev16-64 rc=%d", rc);
        flush_dev(g_out_dev, 16 * g_rowb);
        for (i = 0; i < 16; ++i) check_row(i, ids[i], "dev-16row-i64");
    }
    /* 4) cacheable id buffer (invalidate path) */
    ids32_cache = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc(16 * 4, BPU_CACHEABLE);
    if (ids32_cache) {
        memcpy(ids32_cache, ids, 16 * 4);
        flush_dev(ids32_cache, 16 * 4);
        memset(g_out_dev, 0, 16 * g_rowb); flush_dev(g_out_dev, 16 * g_rowb);
        rc = s600_own_embedding_lookup(e, g_tab_dev, ids32_cache, 1, 0, 16,
                                       g_out_dev, g_hidden, g_vocab, &us);
        CHECK(rc == 0, "lookup-dev16-cacheable rc=%d", rc);
        flush_dev(g_out_dev, 16 * g_rowb);
        for (i = 0; i < 16; ++i) check_row(i, ids[i], "dev-16row-cacheable");
        printf("INFO cacheable id buffer path ok\n");
    }
    /* 5) out-of-range ids rejected */
    {
        int bad = -1;
        rc = s600_own_embedding_lookup_host(e, g_tab_dev, &bad, 1, g_out_dev,
                                            g_hidden, g_vocab, &us);
        CHECK(rc != 0, "negative id accepted");
        bad = g_vocab;
        rc = s600_own_embedding_lookup_host(e, g_tab_dev, &bad, 1, g_out_dev,
                                            g_hidden, g_vocab, &us);
        CHECK(rc != 0, "id >= vocab accepted");
    }
    /* 6) timing: decode (steady, new id each call) & prefill 16 */
    {
        int k;
        tot = 0.0;
        for (k = 0; k < 12; ++k) {
            int one = (k * 71 + 9) % g_vocab;
            t0 = now_us();
            rc = s600_own_embedding_lookup_host(e, g_tab_dev, &one, 1,
                                                g_out_dev, g_hidden, g_vocab, &us);
            tot += now_us() - t0;
            CHECK(rc == 0, "timed decode rc=%d", rc);
        }
        printf("INFO decode single-row wall avg=%.2f us (warm)\n", tot / 12.0);
        for (i = 0; i < 16; ++i) ids[i] = (i * 37 + 3) % g_vocab;
        tot = 0.0;
        for (k = 0; k < 8; ++k) {
            t0 = now_us();
            rc = s600_own_embedding_lookup_host(e, g_tab_dev, ids, 16, g_out_dev,
                                                g_hidden, g_vocab, &us);
            tot += now_us() - t0;
            CHECK(rc == 0, "timed prefill rc=%d", rc);
        }
        printf("INFO prefill 16-row wall avg=%.2f us (%.2f us/token)\n", tot / 8.0, tot / 128.0);
    }

    s600_own_embed_destroy(e);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_tab_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_out_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ids32_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ids64_dev);
    if (ids32_cache) hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ids32_cache);
    free(g_w);
    s600_close(ctx);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
