#!/usr/bin/env python3
"""Device argmax (f16 logits, any vocab) -- own VPU kernels.

Pipeline (1-2 scan VPU tasks + ONE multi-segment device copy job + 1 combine
VPU task; no host reduction, no logits D2H, host reads only the final 4-byte
token id):

  1. scan   (packed binary.mul bucket kernel, one ACU call = one 1 KB chunk =
            512 f16 logits = 4 x 64-word vectors).  Every element is converted
            to a 16-bit monotonic integer key and packed with its local index
            (inv = 511 - local) into a positive 32-bit score
            `(key << 9) | inv`.  A lane-wise IMAX over the 4 vectors + a
            64-lane SH+IMAX tree fold give the chunk best, stored at the
            chunk's out word0 (1 KB stride).  Tail elements beyond n are
            masked to f16 -inf, so they lose to any real value and tie with
            real -inf only at larger indices (first real -inf still wins).
            No cross-call state, no L1 scratch.
  2. copy   (s600_copy_segs_async, ONE job): nchunks x 4 B from the 1 KB
            strided chunk results into a dense word array (padding = 0).
  3. combine (bin512, 2 calls): call0 reads all 512 dense words (8 x 64-word
            vectors at absolute L1 offsets) -> global max key -> smallest
            token index among chunks with that key (both calls compute the
            same result; out word0 = token id).

Monotonic f16 key (16-bit, torch.argmax semantics):
  positives: key = h | 0x8000           (+0 -> 0x8000)
  negatives: key = (~h & 0xFFFF) + 1    (-0 -> 0x8000, -inf -> 0x0400)
  any NaN:   key = 0xFFFF               (above +inf = 0xFC00)
so -0 == +0, -inf is the minimum, +inf is above all finite values, every NaN
is above +inf and all NaNs compare equal (first NaN wins).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A  # noqa: E402
import own_multiadd as M  # noqa: E402
from own_multiadd import (B, I, IC, LD, ST, SH, IADD, IMAX, IMIN, ISUB, IAND,
                          IOR, IXOR, IASHR, ISHL, ISHR, U_S7, U_S2, U_M1,
                          U_S80)  # noqa: E402

# Uniform register mappings.  The packed binary.mul bucket 32768 was captured
# with a different uniform assignment than the other simple buckets.
UMAP_STD = dict(S7=1, S3F=2, S2=3, S1=7, S80=12, S10=10, M1=11)
UMAP_ALT = dict(S7=0, S3F=9, S2=10, S1=2, S80=6, S10=12, M1=11)
BUCKET_UMAP = {32768: UMAP_ALT}

U_S1 = 7
U_S3F = 2
U_S10 = 10

# packed binary.mul buckets: (bucket, buffer bytes, f16 capacity, calls)
ALL_BUCKETS = [
    (2048, 8192, 4096, 8),
    (3072, 12288, 6144, 12),
    (4096, 16384, 8192, 16),
    (6144, 24576, 12288, 24),
    (8192, 32768, 16384, 32),
    (12288, 49152, 24576, 48),
    (16384, 65536, 32768, 64),
    (24576, 98304, 49152, 96),
]
MAX_VOCAB = 4 * ALL_BUCKETS[-1][2]  # up to 4 scan tasks
CHUNK = 512                 # f16 per 1 KB ACU chunk / per out word
MAX_CHUNKS = MAX_VOCAB // CHUNK

# L1 scratch slot (call-relative words; byte address 0xC000 + call_base).
SCRW = 0x3000


def gen_body_scan(gap=2, umap=None):
    """Scan body: one 1 KB chunk (512 f16) per ACU call -> out word0 score."""
    m = UMAP_STD if umap is None else umap
    U_S1, U_S3F, U_S2 = m['S1'], m['S3F'], m['S2']
    U_S7, U_S80, U_S10, U_M1 = m['S7'], m['S80'], m['S10'], m['M1']
    e = B()
    G = gap

    def E(instr, g=G):
        e.em(instr, g)

    # issue 4 A + 4 mask loads first (latency hidden by constants below)
    for i in range(4):
        e.em(LD(0, 8 + i, 1, 0x40 * i), 4)
    for i in range(4):
        e.em(LD(0, 12 + i, 5, 0x40 * i), 4 + (4 if i == 3 else 0))

    # constants v20..v30
    E(I(ISUB, 20, 2, 2))                    # v20 = 0 (v2 is not a zero reg)
    E(IC(IADD, 21, 20, U_S10))             # 0x4000
    E(IC(ISHL, 21, 21, U_S1))              # v21 = 0x8000
    E(IC(ISUB, 22, 21, U_S1))              # v22 = 0x7FFF
    E(IC(IADD, 23, 20, U_S10))             # 0x4000
    E(IC(ISHR, 23, 23, U_S2))              # 0x1000
    E(IC(ISHR, 23, 23, U_S2))              # 0x400
    E(I(ISUB, 23, 21, 23))                 # v23 = 0x7C00
    E(I(IADD, 24, 21, 22))                 # v24 = 0xFFFF
    E(IC(IADD, 25, 20, U_S80))             # v25 = 0x80
    E(I(IADD, 26, 25, 25))                 # v26 = 0x100
    E(I(IADD, 27, 26, 25))                 # v27 = 0x180
    e.em(IC(ISHR, 28, 22, U_S2), G)        # 0x1FFF
    e.em(IC(ISHR, 28, 28, U_S2), G)        # 0x7FF
    e.em(IC(ISHR, 28, 28, U_S2), G)        # v28 = 0x1FF
    E(I(IADD, 29, 21, 23))                 # 0xFC00
    e.em(IC(ISHL, 30, 29, U_S7), G)
    e.em(IC(ISHL, 30, 30, U_S7), G)
    e.em(IC(ISHL, 30, 30, U_S2), G)
    E(I(IOR, 29, 29, 30))                  # v29 = 0xFC00FC00
    # lane ramp R = (511 - (v1>>1)) & 511 = 511 - 2*lane
    E(IC(ISHR, 30, 1, U_S1))               # v1>>1
    E(I(ISUB, 31, 28, 30))
    E(I(IAND, 31, 31, 28))                 # v31 = R
    E(I(ISUB, 19, 20, 20))                 # v19 = best score = 0

    # masked logits: invalid -> f16 -inf (0xFC00)
    for i in range(4):
        E(IC(IXOR, 16, 12 + i, U_M1))      # ~mask
        E(I(IAND, 16, 16, 29))             # & 0xFC00FC00
        E(I(IAND, 8 + i, 8 + i, 12 + i))
        E(I(IOR, 8 + i, 8 + i, 16))

    invc = [20, 25, 26, 27]                 # 2*woff = 0,128,256,384
    for i in range(4):
        w = 8 + i
        E(I(ISUB, 12, 31, invc[i]))        # IE = R - 2*woff
        E(IC(ISUB, 13, 12, U_S1))          # IO = IE - 1
        # ---------------- low half (even element) ----------------
        E(I(IAND, 14, w, 22))              # abs = w & 0x7FFF
        E(I(ISUB, 14, 23, 14))             # 0x7C00 - abs
        E(IC(IASHR, 14, 14, U_S3F))        # nanmask
        E(IC(ISHL, 15, w, U_S7))           # sm = (w << 16) >> 31
        E(IC(ISHL, 15, 15, U_S7))
        E(IC(ISHL, 15, 15, U_S2))
        E(IC(IASHR, 15, 15, U_S3F))
        E(I(IXOR, 16, w, 21))              # h ^ 0x8000
        E(I(IAND, 16, 16, 24))             # & 0xFFFF
        E(IC(IAND, 17, 15, U_S1))          # add1 = sm & 1
        E(I(IAND, 15, 15, 22))             # m = sm & 0x7FFF
        E(I(IXOR, 16, 16, 15))             # key = h8 ^ m
        E(I(IADD, 16, 16, 17))             # key += add1
        E(I(IXOR, 17, 16, 24))             # override NaN -> 0xFFFF
        E(I(IAND, 17, 17, 14))
        E(I(IXOR, 16, 16, 17))
        e.em(IC(ISHL, 16, 16, U_S7), G)    # key << 9
        e.em(IC(ISHL, 16, 16, U_S2), G)
        E(I(IOR, 16, 16, 12))              # | inv_even
        E(I(IMAX, 19, 19, 16))
        # ---------------- high half (odd element) ----------------
        e.em(IC(ISHR, 14, w, U_S7), G)     # h = w >> 16
        e.em(IC(ISHR, 14, 14, U_S7), G)
        e.em(IC(ISHR, 14, 14, U_S2), G)
        E(I(IAND, 15, 14, 22))             # abs
        E(I(ISUB, 15, 23, 15))
        E(IC(IASHR, 15, 15, U_S3F))        # nanmask
        E(IC(IASHR, 17, w, U_S3F))         # sm from w bit31
        E(IC(IAND, 30, 17, U_S1))          # add1
        E(I(IAND, 17, 17, 22))             # m
        E(I(IXOR, 14, 14, 21))             # h8
        E(I(IXOR, 14, 14, 17))             # key
        E(I(IADD, 14, 14, 30))             # + add1
        E(I(IXOR, 16, 14, 24))             # override NaN
        E(I(IAND, 16, 16, 15))
        E(I(IXOR, 14, 14, 16))
        e.em(IC(ISHL, 14, 14, U_S7), G)    # key << 9
        e.em(IC(ISHL, 14, 14, U_S2), G)
        E(I(IOR, 14, 14, 13))              # | inv_odd
        E(I(IMAX, 19, 19, 14))

    # 64-lane max fold
    for b1, half in ((0x80, 0), (0x40, 0), (0x20, 0), (0x10, 0),
                     (0x08, 0), (0x00, 1)):
        e.em(SH(16, 19, b1, half), 6)
        e.em(I(IMAX, 19, 19, 16), 2)
    e.em(ST(0, 1, 19, 0), 8)
    return e.b


def gen_body_combine(gap=2):
    """Combine body: dense chunk scores [0..511] -> global token index."""
    e = B()
    G = gap

    def E(instr, g=G):
        e.em(instr, g)

    # normalize v1 (call_base + 4j) -> 4j via scratch broadcast of v1[0]
    e.em(ST(0, 1, 1, SCRW + 63), 16)
    e.em(LD(0, 16, 1, SCRW), 8)
    e.em(SH(16, 16, 0x80, 1), 6)
    e.em(SH(16, 16, 0x80, 1), 6)
    E(I(ISUB, 17, 1, 16))                  # v17 = 4*j
    e.em(IC(ISHR, 18, 17, U_S2), G)        # v18 = lane j

    # load 8 dense vectors (512 words = 2 KB) into v8..v15
    for v in range(8):
        e.em(LD(0, 8 + v, 17, 0x40 * v), 4)

    # constants
    E(I(ISUB, 20, 2, 2))                   # v20 = 0
    E(IC(IADD, 29, 20, U_S10))             # 0x4000
    E(IC(ISHR, 29, 29, U_S2))              # 0x1000
    E(IC(ISHR, 29, 29, U_S2))              # 0x400
    E(IC(ISUB, 21, 29, U_S1))              # 0x3FF
    E(IC(ISHR, 21, 21, U_S1))              # v21 = 0x1FF = 511
    E(IC(IADD, 23, 20, U_S10))             # 0x4000
    e.em(IC(ISHL, 23, 23, U_S7), G)
    e.em(IC(ISHL, 23, 23, U_S7), G)
    e.em(IC(ISHL, 23, 23, U_S2), G)        # v23 = 0x40000000
    E(IC(IADD, 24, 20, U_S80))             # 0x80
    E(IC(ISHR, 24, 24, U_S1))              # v24 = 64

    # phase 1: global max key
    E(I(ISUB, 25, 20, 20))                 # v25 = best key = 0
    for v in range(8):
        e.em(IC(ISHR, 26, 8 + v, U_S7), G)   # key = score >> 9
        e.em(IC(ISHR, 26, 26, U_S2), G)
        E(I(IMAX, 25, 25, 26))
    for b1, half in ((0x80, 0), (0x40, 0), (0x20, 0), (0x10, 0),
                     (0x08, 0), (0x00, 1)):
        e.em(SH(26, 25, b1, half), 6)
        e.em(I(IMAX, 25, 25, 26), 2)
    # broadcast max key lane0 -> all lanes (v27)
    e.em(ST(0, 1, 25, SCRW + 63), 16)
    e.em(LD(0, 26, 1, SCRW), 8)
    e.em(SH(27, 26, 0x80, 1), 6)
    e.em(SH(27, 27, 0x80, 1), 6)

    # phase 2: min global index among chunks with key == maxkey
    E(IC(IADD, 28, 20, U_S10))             # v28 = sentinel 0x40000000
    e.em(IC(ISHL, 28, 28, U_S7), G)
    e.em(IC(ISHL, 28, 28, U_S7), G)
    e.em(IC(ISHL, 28, 28, U_S2), G)
    E(I(IADD, 29, 18, 20))                 # v29 = cbase = lane j
    for v in range(8):
        s = 8 + v
        e.em(IC(ISHR, 26, s, U_S7), G)     # key = score >> 9
        e.em(IC(ISHR, 26, 26, U_S2), G)
        E(I(IAND, 31, s, 21))              # score & 511
        E(I(ISUB, 31, 21, 31))             # local = 511 - (score & 511)
        E(I(IXOR, 30, 26, 27))             # t = key ^ maxkey
        E(IC(ISUB, 30, 30, U_S1))          # t - 1
        E(IC(IASHR, 30, 30, U_S3F))        # eq = -1 iff t == 0
        e.em(IC(ISHL, 26, 29, U_S7), G)    # idx = (cbase << 9) | local
        e.em(IC(ISHL, 26, 26, U_S2), G)
        E(I(IOR, 26, 26, 31))
        E(IC(IXOR, 30, 30, U_M1))          # nonmatch mask
        E(I(IAND, 30, 30, 23))             # & 0x40000000
        E(I(IOR, 26, 26, 30))              # cand
        E(I(IMIN, 28, 28, 26))
        E(I(IADD, 29, 29, 24))             # cbase += 64
    # 64-lane min fold
    for b1, half in ((0x80, 0), (0x40, 0), (0x20, 0), (0x10, 0),
                     (0x08, 0), (0x00, 1)):
        e.em(SH(26, 28, b1, half), 6)
        e.em(I(IMIN, 28, 28, 26), 2)
    e.em(ST(0, 1, 28, 0), 8)
    return e.b


def build_kernels(gap=2):
    ks = {}
    tpls = {}
    for um, name in ((UMAP_STD, 'std'), (UMAP_ALT, 'alt')):
        sk = A.Skeleton('bin')
        tpls[name] = sk.words(sk.assemble(gen_body_scan(gap, um)))
    scan_tpl = tpls['std']
    for (bk, buf, cap, calls) in ALL_BUCKETS:
        tn = 'alt' if bk in BUCKET_UMAP else 'std'
        k = M.build_packed_kernel_ext(bk, tpls[tn])
        k['tag'] = 'scan_b%d' % bk
        k['bucket'] = bk
        ks[k['tag']] = k
    sk2 = A.Skeleton('bin')
    comb_tpl = sk2.words(sk2.assemble(gen_body_combine(gap)))
    kc = M.build_kernel_big('bin512', comb_tpl)
    kc['tag'] = 'combine'
    ks[kc['tag']] = kc
    return ks, scan_tpl, comb_tpl


HELPER_C = r"""
/* ------------------------------------------------------------------------ *
 * Device argmax: scan (1-2 packed tasks) + 1 copy job + combine (bin512).
 * ------------------------------------------------------------------------ */
#include <time.h>
#ifdef __has_include
# if __has_include(<hb_bpu_mem.h>)
#  include <hb_bpu_mem.h>
#  define S600_OWN_ARGMAX_HAVE_BPU 1
# endif
#endif

#define AM_MAX_CHUNKS 512
#define AM_MAX_VOCAB 262144

typedef struct {
    int bucket, buf, cap, calls;
} own_am_bk_t;

static const own_am_bk_t own_am_buckets[] = {
    { 2048,  8192,   4096,   8 },
    { 3072,  12288,  6144,  12 },
    { 4096,  16384,  8192,  16 },
    { 6144,  24576, 12288,  24 },
    { 8192,  32768, 16384,  32 },
    { 12288, 49152, 24576,  48 },
    { 16384, 65536, 32768,  64 },
    { 24576, 98304, 49152,  96 },
};
#define AM_NB ((int)(sizeof(own_am_buckets) / sizeof(own_am_buckets[0])))

struct s600_argmax {
    s600_ctx *ctx;
    int vocab;
    int nscan;
    int elem_off[6];
    int nchunks_t[6];
    int prog_idx[6];
    s600_kernel_t kscan[6];
    uint8_t *img[6];
    uint8_t *mask[6];
    uint8_t *out1[6];
    int tail_off;
    int tail_bytes;
    uint8_t *tail_buf;
    s600_kernel_t kcomb;
    uint8_t *imgc;
    uint8_t *dense;
    uint8_t *out2;
    s600_copy_seg_t segs[AM_MAX_CHUNKS];
    double last_t[8];
};

static double own_am_now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void *own_am_buf(size_t n)
{
#ifdef S600_OWN_ARGMAX_HAVE_BPU
    return (void *)(uintptr_t)hb_bpu_mem_alloc((uint64_t)n, 0);
#else
    return calloc(1, n);
#endif
}

static void own_am_free(void *p)
{
    if (!p) return;
#ifdef S600_OWN_ARGMAX_HAVE_BPU
    hb_bpu_mem_free((bpu_addr_t)(uintptr_t)p);
#else
    free(p);
#endif
}

/* Partition vocab into 1..6 scan tasks over the verified buckets (up to
 * 49152 f16 per window; larger packed buckets use different ACU program
 * layouts and are not used).  Windows are filled with the largest bucket
 * that leaves room for the remainder; the final window's partial tail is
 * copied host-side into a padded scratch buffer by s600_own_argmax_f16. */
static int own_am_plan(int vocab, int *prog_idx, int *elem_off, int *nchunks_t)
{
    int rem = vocab, pos = 0, n = 0, i;
    while (rem > 0) {
        int pick = -1;
        if (n >= 6) return -1;
        if (rem <= own_am_buckets[AM_NB - 1].cap) {
            for (i = 0; i < AM_NB; ++i)
                if (own_am_buckets[i].cap >= rem) { pick = i; break; }
        } else {
            int last = (n == 5);
            for (i = AM_NB - 1; i >= 0; --i)
                if (last || own_am_buckets[i].cap < rem) { pick = i; break; }
        }
        if (pick < 0) return -1;
        prog_idx[n] = pick;
        elem_off[n] = pos;
        pos += own_am_buckets[pick].cap;
        rem -= own_am_buckets[pick].cap;
        ++n;
    }
    for (i = 0; i < n; ++i) {
        int lo = elem_off[i];
        int hi = lo + own_am_buckets[prog_idx[i]].cap;
        int valid_hi = hi < vocab ? hi : vocab;
        int full = (i == n - 1) &&
                   (own_am_buckets[prog_idx[i]].cap > vocab - lo ||
                    own_am_buckets[prog_idx[i]].bucket >= 24576);
        /* the kernel always reads 512 f16 chunks; with the padded tail copy
         * the last window covers its full bucket (mask zeroes padding) */
        nchunks_t[i] = (full ? own_am_buckets[prog_idx[i]].cap
                             : valid_hi - lo) / 512;
        if ((full ? own_am_buckets[prog_idx[i]].cap
                  : valid_hi - lo) % 512) nchunks_t[i] += 1;
    }
    return n;
}

int s600_own_argmax_create(s600_ctx *ctx, int vocab, s600_argmax **out)
{
    s600_argmax *a;
    int i, t, ret = -1;
    uint16_t *m16;
    if (!ctx || !out || vocab <= 0 || vocab > AM_MAX_VOCAB) return -1;
    a = (s600_argmax *)calloc(1, sizeof(*a));
    if (!a) return -1;
    a->ctx = ctx;
    a->vocab = vocab;
    a->nscan = own_am_plan(vocab, a->prog_idx, a->elem_off, a->nchunks_t);
    if (a->nscan < 0) goto fail;
    {
        int lt = a->nscan - 1;
        int cap = own_am_buckets[a->prog_idx[lt]].cap;
        int rem = vocab - a->elem_off[lt];
        int need_copy = (cap > rem) ||
                        own_am_buckets[a->prog_idx[lt]].bucket >= 24576;
        if (need_copy) {
            a->tail_off = a->elem_off[lt];
            a->tail_bytes = rem * 2;
            a->tail_buf = (uint8_t *)own_am_buf((size_t)cap * 2u);
            if (!a->tail_buf) goto fail;
        }
    }
    for (t = 0; t < a->nscan; ++t) {
        size_t ilen;
        int pi = a->prog_idx[t];
        int buf = own_am_buckets[pi].buf;
        ilen = own_am_img_len(pi);
        a->img[t] = (uint8_t *)malloc(ilen);
        if (!a->img[t]) goto fail;
        if (own_am_make_kernel(pi, a->img[t], &a->kscan[t]) != 0) goto fail;
        a->mask[t] = (uint8_t *)own_am_buf((size_t)buf);
        a->out1[t] = (uint8_t *)own_am_buf((size_t)buf);
        if (!a->mask[t] || !a->out1[t]) goto fail;
        m16 = (uint16_t *)(void *)a->mask[t];
        for (i = 0; i < own_am_buckets[pi].cap; ++i)
            m16[i] = (a->elem_off[t] + i < vocab) ? 0xFFFFu : 0u;
    }
    {
        size_t ilen = own_am_img_len(AM_SCAN_PROGS);
        a->imgc = (uint8_t *)malloc(ilen);
        if (!a->imgc) goto fail;
        if (own_am_make_kernel(AM_SCAN_PROGS, a->imgc, &a->kcomb) != 0) goto fail;
    }
    a->dense = (uint8_t *)own_am_buf((size_t)AM_MAX_CHUNKS * 4u);
    a->out2 = (uint8_t *)own_am_buf(2048u);
    if (!a->dense || !a->out2) goto fail;
    memset(a->dense, 0, (size_t)AM_MAX_CHUNKS * 4u);
    memset(a->out2, 0, 2048u);
    *out = a;
    return 0;
fail:
    for (t = 0; t < 6; ++t) {
        if (a->img[t]) free(a->img[t]);
        own_am_free(a->mask[t]);
        own_am_free(a->out1[t]);
    }
    if (a->imgc) free(a->imgc);
    own_am_free(a->dense);
    own_am_free(a->out2);
    own_am_free(a->tail_buf);
    free(a);
    return ret;
}

void s600_own_argmax_destroy(s600_argmax *a)
{
    int t;
    if (!a) return;
    for (t = 0; t < 6; ++t) {
        if (a->img[t]) free(a->img[t]);
        own_am_free(a->mask[t]);
        own_am_free(a->out1[t]);
    }
    if (a->imgc) free(a->imgc);
    own_am_free(a->dense);
    own_am_free(a->out2);
    own_am_free(a->tail_buf);
    free(a);
}

int s600_own_argmax_f16(s600_argmax *a, const void *logits, int n,
                        int32_t *token_out_dev, int32_t *token_host, double *us)
{
    void *b[3];
    double t0 = own_am_now_us();
    uint32_t tok;
    int t, c, ns = 0, rc = 0;
    s600_stream *st;
    if (!a || !logits || n != a->vocab) return -1;
    st = s600_stream_create(a->ctx);
    if (!st) return -1;
    memset(a->last_t, 0, sizeof(a->last_t));
    if (a->tail_bytes > 0) {
        /* copy the partial tail into a padded scratch window so the kernel
         * never reads past logits + n*2 */
        s600_copy_seg_t tsg;
        tsg.dst = a->tail_buf;
        tsg.src = (const uint8_t *)(const void *)logits +
                  (size_t)a->tail_off * 2u;
        tsg.bytes = (size_t)a->tail_bytes;
        if (s600_copy_segs_async(st, &tsg, 1u) != 0) { rc = -2; goto out; }
        if (s600_stream_sync(st) != 0) { rc = -2; goto out; }
    }
    for (t = 0; t < a->nscan; ++t) {
        double ts = own_am_now_us();
        if (a->tail_bytes > 0 && t == a->nscan - 1)
            b[0] = a->tail_buf;
        else
            b[0] = (uint8_t *)(uintptr_t)logits +
                   (size_t)a->elem_off[t] * 2u;
        b[1] = a->mask[t];
        b[2] = a->out1[t];
        if (s600_run_ext(a->ctx, &a->kscan[t], b, 3, NULL) != 0) { rc = -3; goto out; }
        a->last_t[t] = own_am_now_us() - ts;
    }
    for (t = 0; t < a->nscan; ++t) {
        int g0 = a->elem_off[t] / 512;
        for (c = 0; c < a->nchunks_t[t]; ++c) {
            a->segs[ns].dst = a->dense + (size_t)(g0 + c) * 4u;
            a->segs[ns].src = a->out1[t] + (size_t)c * 1024u;
            a->segs[ns].bytes = 4u;
            ++ns;
        }
    }
    {
        double ts = own_am_now_us();
        if (s600_copy_segs_async(st, a->segs, (size_t)ns) != 0) { rc = -4; goto out; }
        if (s600_stream_sync(st) != 0) { rc = -4; goto out; }
        a->last_t[4] = own_am_now_us() - ts;
    }
    b[0] = a->dense;
    b[1] = a->dense;
    b[2] = a->out2;
    {
        double ts = own_am_now_us();
        if (s600_run_ext(a->ctx, &a->kcomb, b, 3, NULL) != 0) { rc = -5; goto out; }
        a->last_t[5] = own_am_now_us() - ts;
    }

out:
    s600_stream_destroy(st);
    if (rc != 0) return rc;

    tok = *(const uint32_t *)(const void *)a->out2;
    if (tok >= (uint32_t)n) return -8;
    if (token_out_dev) {
        int32_t v = (int32_t)tok;
        memcpy(token_out_dev, &v, 4);
#ifdef S600_OWN_ARGMAX_HAVE_BPU
        if (hb_bpu_mem_is_cacheable((bpu_addr_t)(uintptr_t)token_out_dev))
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)token_out_dev, 4u,
                                   BPU_MEM_CLEAN);
#endif
    }
    if (token_host) *token_host = (int32_t)tok;
    if (us) *us = own_am_now_us() - t0;
    return 0;
}

void *s600_own_argmax_debug_buf(s600_argmax *a, int which)
{
    if (!a) return NULL;
    switch (which) {
    case 0: return a->out1[0];
    case 1: return a->mask[0];
    case 2: return a->dense;
    case 3: return a->out2;
    case 4: return a->nscan > 1 ? a->out1[1] : NULL;
    case 5: return a->nscan > 2 ? a->out1[2] : NULL;
    case 6: return a->nscan > 3 ? a->out1[3] : NULL;
    case 7: return a->tail_buf;
    default: return NULL;
    }
}

int s600_own_argmax_last_timings(s600_argmax *a, double *t, int n)
{
    int i;
    if (!a || !t) return -1;
    for (i = 0; i < n && i < 8; ++i) t[i] = a->last_t[i];
    return 0;
}

int s600_own_argmax_num_tasks(void) { return 7; }
int s600_own_argmax_num_copies(void) { return 2; }
size_t s600_own_argmax_scratch_bytes(void)
{
    size_t s = (size_t)AM_MAX_CHUNKS * 4u + 2048u;
    int i;
    for (i = 0; i < AM_NB; ++i)
        s += 2u * (size_t)own_am_buckets[i].buf;
    return s;
}
"""


def emit_c(path):
    ks, scan_tpl, comb_tpl = build_kernels()
    tags = [('scan_b%d' % bk) for (bk, _, _, _) in ALL_BUCKETS] + ['combine']
    L = ["/* Generated by kernels/own/own_argmax.py -- do not edit by hand.",
         " * Device argmax (f16, any vocab): 1-2 scan VPU tasks + one multi-",
         " * segment device copy job + 1 combine task.  See",
         " * kernels/own/REPORT_EMBED_ARGMAX.md. */",
         '#include "s600own_argmax.h"',
         '#include "s600ops.h"',
         '#include "s600vpu.h"',
         '#include <stdio.h>',
         '#include <stdlib.h>',
         '#include <string.h>',
         ""]

    def carr(ctype, name, items, fmt):
        L.append("static const %s %s[%d] = {" % (ctype, name, len(items)))
        line = "    "
        for it in items:
            s = fmt(it) + ", "
            if len(line) + len(s) > 84:
                L.append(line.rstrip())
                line = "    "
            line += s
        if line.strip():
            L.append(line.rstrip())
        L.append("};")

    for tag in tags:
        k = ks[tag]
        carr("uint8_t", "own_am_img_%s" % tag, list(k['image']), lambda x: "0x%02x" % x)
        carr("uint8_t", "own_am_blob_%s" % tag, list(k['blob']), lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t own_am_bufs_%s[%d] = {" % (tag, len(k['bufs'])))
        for (idx, size, usage) in k['bufs']:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        L.append("static const s600_patch_t own_am_patches_%s[%d] = {" % (tag, len(k['patches'])))
        for (kind, off, buf, delta) in k['patches']:
            L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
        L.append("};")
        L.append("static const s600_reloc_t own_am_reloc_%s[%d] = {" % (tag, len(k['reloc'])))
        for (off, kind) in k['reloc']:
            L.append("    { %du, %du }," % (off, kind))
        L.append("};")
        L.append("")

    L.append("typedef struct {")
    L.append("    const char *name;")
    L.append("    const uint8_t *image;")
    L.append("    size_t image_len;")
    L.append("    const uint8_t *blob;")
    L.append("    size_t blob_len;")
    L.append("    const s600_buf_desc_t *bufs;")
    L.append("    size_t nbufs;")
    L.append("    const s600_patch_t *patches;")
    L.append("    size_t npatches;")
    L.append("    const s600_reloc_t *reloc;")
    L.append("    size_t nreloc;")
    L.append("} own_am_prog_t;")
    L.append("")
    L.append("static const own_am_prog_t own_am_progs[%d] = {" % len(tags))
    for tag in tags:
        k = ks[tag]
        L.append('    { "own.argmax.%s", own_am_img_%s, %du, own_am_blob_%s, %du,'
                 % (tag, tag, len(k['image']), tag, len(k['blob'])))
        L.append("      own_am_bufs_%s, %du, own_am_patches_%s, %du, own_am_reloc_%s, %du },"
                 % (tag, len(k['bufs']), tag, len(k['patches']), tag, len(k['reloc'])))
    L.append("};")
    L.append("#define AM_SCAN_PROGS %d" % (len(tags) - 1))
    L.append("")
    L.append("static size_t own_am_img_len(int which)")
    L.append("{")
    L.append("    return own_am_progs[which].image_len;")
    L.append("}")
    L.append("")
    L.append("static int own_am_make_kernel(int which, uint8_t *img, s600_kernel_t *out)")
    L.append("{")
    L.append("    const own_am_prog_t *p = &own_am_progs[which];")
    L.append("    if (!img || !out) return -1;")
    L.append("    memcpy(img, p->image, p->image_len);")
    L.append("    memset(out, 0, sizeof(*out));")
    L.append("    out->name = p->name;")
    L.append("    out->blob = p->blob;")
    L.append("    out->blob_len = p->blob_len;")
    L.append("    out->image = img;")
    L.append("    out->image_len = p->image_len;")
    L.append("    out->bufs = p->bufs;")
    L.append("    out->nbufs = p->nbufs;")
    L.append("    out->patches = p->patches;")
    L.append("    out->npatches = p->npatches;")
    L.append("    out->reloc = p->reloc;")
    L.append("    out->nreloc = p->nreloc;")
    L.append("    return 0;")
    L.append("}")
    L.append("")
    L.append(HELPER_C)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        f.write("\n".join(L) + "\n")
    return len(tags), len(scan_tpl), len(comb_tpl)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--emit-c', default=os.path.join(HERE, '..', '..', 'src', 'own', 'own_argmax.c'))
    args = ap.parse_args()
    n, sl, cl = emit_c(args.emit_c)
    print("emitted %d argmax kernels (scan tpl %d B, combine tpl %d B) -> %s"
          % (n, sl, cl, args.emit_c))
