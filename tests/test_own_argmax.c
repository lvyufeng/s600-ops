/* test_own_argmax.c -- board test: device argmax (own_argmax).
 *
 * Build (on board, e.g. ~/argmax_work):
 *   gcc -O2 -I<s600-ops>/include -o test_own_argmax test_own_argmax.c \
 *       own_argmax.c <s600-ops>/libs600ops.a -L/usr/hobot/lib -lbpu \
 *       -Wl,-rpath,/usr/hobot/lib -lm -pthread
 * Run: timeout 300 ~/bpu_lock.sh timeout 180 ./test_own_argmax
 */
#include "s600own_argmax.h"
#include <hb_bpu_mem.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static float f16_to_f32(uint16_t h)
{
    int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = (float)m / 1024.0f * (1.0f / 16384.0f);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = (1.0f + (float)m / 1024.0f) * (float)ldexp(1.0, e - 15);
    return s ? -v : v;
}
static uint16_t f32_to_f16(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    {
        uint32_t s = (u >> 16) & 0x8000u;
        int e = (int)((u >> 23) & 0xFF) - 127 + 15;
        uint32_t m = u & 0x7FFFFFu;
        if (((u >> 23) & 0xFF) == 255) return (uint16_t)(s | 0x7C00u | (m ? 0x200u : 0));
        if (e <= 0) {
            if (e < -10) return (uint16_t)s;
            m |= 0x800000u;
            m >>= (1 - e + 13);
            return (uint16_t)(s | ((m + 1) >> 1));
        }
        if (e >= 31) return (uint16_t)(s | 0x7C00u);
        return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
    }
}

/* reference: torch.argmax semantics (NaN > +inf; ties -> smallest index;
 * -0 == +0; -inf minimum) */
static int ref_argmax(const uint16_t *h, int n)
{
    int i, best_i = 0;
    float best = -INFINITY;
    for (i = 0; i < n; ++i) {
        float v = f16_to_f32(h[i]);
        if (isnan(v)) return i;
        if (v > best) { best = v; best_i = i; }
    }
    return best_i;
}

static uint16_t *g_logits_host;
static uint16_t *g_logits_dev;
static int32_t *g_token_dev;
static s600_ctx *g_ctx;

static void upload(const uint16_t *h, int n)
{
    uint8_t *d = (uint8_t *)g_logits_dev;
    size_t nb = (size_t)n * 2u, off;
    memcpy(g_logits_host, h, nb);
    for (off = 0; off < nb; off += 256) {
        size_t chunk = nb - off < 256 ? nb - off : 256;
        memcpy(d + off, (const uint8_t *)h + off, chunk);
    }
    if (hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)g_logits_dev))
        hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)g_logits_dev,
                               (uint64_t)n * 2u, BPU_MEM_CLEAN);
}

static int run(s600_argmax *am, int n, const uint16_t *h, const char *tag,
               double *us)
{
    int32_t tok = -1;
    int rc, expect = ref_argmax(h, n);
    upload(h, n);
    *g_token_dev = -12345;
    rc = s600_own_argmax_f16(am, g_logits_dev, n, g_token_dev, &tok, us);
    if (rc != 0) { printf("FAIL %s: rc=%d\n", tag, rc); g_fail++; return -1; }
    if (tok != expect) {
        printf("FAIL %s: got %d want %d\n", tag, tok, expect);
        g_fail++;
        return -1;
    }
    if (*g_token_dev != tok) {
        printf("FAIL %s: token_out device buffer = %d want %d\n", tag, *g_token_dev, tok);
        g_fail++;
        return -1;
    }
    return 0;
}

static uint32_t rng = 0xC0FFEEu;
static uint32_t rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}

static void test_vocab(int vocab)
{
    int i, t;
    double us = 0.0, tot = 0.0, best = 1e9;
    char tag[64];
    s600_argmax *am = NULL;
    uint16_t *h = (uint16_t *)malloc((size_t)vocab * 2u);
    int rc;

    rc = s600_own_argmax_create(g_ctx, vocab, &am);
    CHECK(rc == 0, "create vocab=%d rc=%d", vocab, rc);
    if (rc != 0) { free(h); return; }

    /* random logits */
    for (t = 0; t < 5; ++t) {
        for (i = 0; i < vocab; ++i) {
            float x = ((float)(int)(rnd() % 2001) - 1000.0f) / 100.0f;
            h[i] = f32_to_f16(x);
        }
        snprintf(tag, sizeof(tag), "random v=%d t=%d", vocab, t);
        run(am, vocab, h, tag, &us);
    }
    /* ties: max at several positions -> smallest index */
    for (t = 0; t < 4; ++t) {
        int p1 = (int)(rnd() % (uint32_t)vocab);
        int p2 = (int)(rnd() % (uint32_t)vocab);
        int p3 = (int)(rnd() % (uint32_t)vocab);
        uint16_t mv = f32_to_f16(1.5f + (float)t);
        for (i = 0; i < vocab; ++i) h[i] = f32_to_f16(((float)(int)(rnd() % 201) - 100.0f) / 64.0f);
        h[p1] = mv; h[p2] = mv; h[p3] = mv;
        snprintf(tag, sizeof(tag), "tie v=%d t=%d", vocab, t);
        run(am, vocab, h, tag, &us);
    }
    /* all equal */
    for (i = 0; i < vocab; ++i) h[i] = f32_to_f16(-3.25f);
    snprintf(tag, sizeof(tag), "all-equal v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* all -inf -> first */
    for (i = 0; i < vocab; ++i) h[i] = 0xFC00;
    snprintf(tag, sizeof(tag), "all-neginf v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* +inf at last */
    for (i = 0; i < vocab; ++i) h[i] = 0x7BFF;
    h[vocab - 1] = 0x7C00;
    snprintf(tag, sizeof(tag), "inf-last v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* +inf tie */
    for (i = 0; i < vocab; ++i) h[i] = 0x7BFF;
    h[vocab / 3] = 0x7C00;
    h[vocab / 2] = 0x7C00;
    snprintf(tag, sizeof(tag), "inf-tie v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* +NaN */
    for (i = 0; i < vocab; ++i) h[i] = f32_to_f16((float)(i % 7) - 3.0f);
    h[vocab - 5] = 0x7E00;
    snprintf(tag, sizeof(tag), "pnan v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* -NaN at vocab/4, then +NaN at vocab/2 -> first NaN wins */
    for (i = 0; i < vocab; ++i) h[i] = 0x7BFF;
    h[vocab / 4] = 0xFE00;
    snprintf(tag, sizeof(tag), "nnan v=%d", vocab);
    run(am, vocab, h, tag, &us);
    h[vocab / 2] = 0x7E00;
    snprintf(tag, sizeof(tag), "nan-first v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* -NaN vs +NaN other bit patterns */
    for (i = 0; i < vocab; ++i) h[i] = 0x7C00;   /* +inf */
    h[vocab - 3] = 0xFFFF;                        /* -NaN other pattern */
    h[vocab - 2] = 0x7E01;                        /* +NaN other pattern */
    snprintf(tag, sizeof(tag), "nan-pattern v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* -0 == +0: -0 at index 0, +0 at index 1, rest -1 -> index 0 */
    for (i = 0; i < vocab; ++i) h[i] = f32_to_f16(-1.0f);
    h[0] = 0x8000;
    h[1] = 0x0000;
    snprintf(tag, sizeof(tag), "negzero v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* +0 at index 0, -0 at index 1 -> index 0 */
    for (i = 0; i < vocab; ++i) h[i] = f32_to_f16(-1.0f);
    h[0] = 0x0000;
    h[1] = 0x8000;
    snprintf(tag, sizeof(tag), "poszero v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* -0 vs -inf: -0 is larger */
    for (i = 0; i < vocab; ++i) h[i] = 0xFC00;
    h[vocab - 1] = 0x8000;
    snprintf(tag, sizeof(tag), "negzero-vs-neginf v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* boundary positions */
    for (i = 0; i < vocab; ++i) h[i] = f32_to_f16(-2.0f);
    h[0] = f32_to_f16(7.0f);
    snprintf(tag, sizeof(tag), "first v=%d", vocab);
    run(am, vocab, h, tag, &us);
    for (i = 0; i < vocab; ++i) h[i] = f32_to_f16(-2.0f);
    h[vocab - 1] = f32_to_f16(7.0f);
    snprintf(tag, sizeof(tag), "last v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* max right before/at chunk boundaries */
    for (i = 0; i < vocab; ++i) h[i] = f32_to_f16(-2.0f);
    h[511 < vocab - 1 ? 511 : vocab - 1] = f32_to_f16(7.0f);
    if (vocab > 513) h[512] = f32_to_f16(7.0f);
    snprintf(tag, sizeof(tag), "chunk-boundary v=%d", vocab);
    run(am, vocab, h, tag, &us);
    /* last valid element == -inf while next element would be padding */
    for (i = 0; i < vocab; ++i) h[i] = 0xFC00;
    if (vocab > 1) h[vocab - 1] = 0xFF80;   /* -NaN at very last valid */
    snprintf(tag, sizeof(tag), "last-nan v=%d", vocab);
    run(am, vocab, h, tag, &us);

    /* timing on random vectors */
    for (t = 0; t < 6; ++t) {
        double t0;
        int32_t tok = -1;
        int expect;
        for (i = 0; i < vocab; ++i) {
            float x = ((float)(int)(rnd() % 2001) - 1000.0f) / 100.0f;
            h[i] = f32_to_f16(x);
        }
        expect = ref_argmax(h, vocab);
        upload(h, vocab);
        *g_token_dev = -12345;
        t0 = now_us();
        rc = s600_own_argmax_f16(am, g_logits_dev, vocab, g_token_dev, &tok, &us);
        us = now_us() - t0;
        tot += us;
        if (us < best) best = us;
        CHECK(rc == 0 && tok == expect, "timing run rc=%d tok=%d want=%d", rc, tok, expect);
        CHECK(*g_token_dev == tok, "timing token_dev=%d tok=%d", *g_token_dev, tok);
    }
    printf("INFO vocab=%d: argmax wall avg=%.1f us/call, best=%.1f us "
           "(tasks<=%d, copies=%d, scratch=%zu KB)\n",
           vocab, tot / 6.0, best, s600_own_argmax_num_tasks(),
           s600_own_argmax_num_copies(),
           s600_own_argmax_scratch_bytes() / 1024u);
    {
        double tt[8];
        int q;
        s600_own_argmax_last_timings(am, tt, 8);
        printf("INFO last phases: scan");
        for (q = 0; q < 4; ++q) printf(" %.1f", tt[q]);
        printf(" copy %.1f combine %.1f\n", tt[4], tt[5]);
    }
    if (g_fail) {
        const uint32_t *b0 = (const uint32_t *)s600_own_argmax_debug_buf(am, 0);
        const uint32_t *b2 = (const uint32_t *)s600_own_argmax_debug_buf(am, 2);
        const uint32_t *b3 = (const uint32_t *)s600_own_argmax_debug_buf(am, 3);
        int q, nch = (vocab + 511) / 512;
        {
            int mm = 0;
            for (q = 0; q < nch; ++q) {
                int e, end = (q + 1) * 512 < vocab ? (q + 1) * 512 : vocab;
                uint32_t best = 0;
                for (e = q * 512; e < end; ++e) {
                    uint16_t hv = h[e];
                    uint32_t key;
                    if ((hv & 0x7fff) > 0x7c00) key = 0xffff;
                    else if (hv & 0x8000) key = ((~hv) & 0xffff) + 1;
                    else key = hv | 0x8000;
                    {
                        uint32_t sc = (key << 9) | (511u - (uint32_t)(e - q * 512));
                        if (sc > best) best = sc;
                    }
                }
                if (best != b2[q] && mm < 12) {
                    printf("DBG chunk %d: got %08x want %08x\n", q, b2[q], best);
                    mm++;
                }
            }
            if (!mm) printf("DBG all %d chunk scores match ref\n", nch);
        }
        printf("DBG dense chunk scores (first 8 / last 4 of %d):\n  ", nch);
        for (q = 0; q < 8 && q < nch; ++q) printf("%08x ", b2[q]);
        for (q = nch - 4 > 8 ? nch - 4 : 8; q < nch; ++q) printf("%08x ", b2[q]);
        printf("\nDBG out1[0] chunk words0: ");
        for (q = 0; q < 4; ++q) printf("%08x ", b0[q * 256]);
        printf("\nDBG combine out: %08x\n", b3[0]);
        {
            const uint32_t *b4 = (const uint32_t *)s600_own_argmax_debug_buf(am, 4);
            const uint32_t *b5 = (const uint32_t *)s600_own_argmax_debug_buf(am, 5);
            if (b4) { printf("DBG out1[1] chunk words0: ");
                for (q = 0; q < 4; ++q) printf("%08x ", b4[q * 256]); printf("\n"); }
            if (b5) { printf("DBG out1[2] chunk words0: ");
                for (q = 0; q < 4; ++q) printf("%08x ", b5[q * 256]); printf("\n"); }
        }
    }
    (void)us;
    s600_own_argmax_destroy(am);
    free(h);
}

int main(int argc, char **argv)
{
    uint8_t *logits_dev;
    setvbuf(stdout, NULL, _IONBF, 0);
    g_ctx = s600_open();
    if (!g_ctx) { printf("FAIL s600_open\n"); return 1; }
    printf("INFO own argmax: <=%d VPU tasks/call, <=%d copy jobs, scratch=%zu KB\n",
           s600_own_argmax_num_tasks(), s600_own_argmax_num_copies(),
           s600_own_argmax_scratch_bytes() / 1024u);
    g_token_dev = (int32_t *)(uintptr_t)hb_bpu_mem_alloc(4u, 0);
    if (!g_token_dev) { printf("FAIL alloc token\n"); return 1; }
    logits_dev = (uint8_t *)(uintptr_t)hb_bpu_mem_alloc(262144u * 2u, 0);
    g_logits_host = (uint16_t *)malloc(262144u * 2u);
    if (!logits_dev || !g_logits_host) { printf("FAIL alloc\n"); return 1; }
    g_logits_dev = (uint16_t *)(void *)logits_dev;

    if (argc > 1) {
        int a;
        for (a = 1; a < argc; ++a) test_vocab(atoi(argv[a]));
    } else {
        test_vocab(17);
        test_vocab(1000);
        test_vocab(151936);
    }

    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)logits_dev);
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)g_token_dev);
    free(g_logits_host);
    s600_close(g_ctx);
    printf("%s\n", g_fail ? "SOME FAILED" : "ALL OK");
    return g_fail ? 1 : 0;
}
