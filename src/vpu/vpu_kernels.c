/* S600 VPU static kernel templates.
 *
 * Images are captured at 1x1024 f32 and rebuilt in memory from compressed
 * fragments embedded in the library; operator selection is a handful of
 * instruction-word patches (same fields as research tools/s600asm.py).
 * No file I/O, no hbdk/hbm at run time.
 */
#include "vpu_internal.h"
#include "vpu_offsets.h"
#include "vpu_kernels_gen.h"

#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------------ base */
static uint8_t g_low[S600_VPU_IMG_LOW_LEN];
static uint8_t g_high[S600_VPU_NIMG][S600_VPU_IMG_HIGH_LEN];
static int g_bases_loaded;

static int load_bases(void)
{
    int i;
    if (g_bases_loaded)
        return 0;
    if (s600__vpu_lz4_decompress(s600__vpu_low.data, s600__vpu_low.comp_len,
                                 g_low, S600_VPU_IMG_LOW_LEN) != 0) {
        fprintf(stderr, "s600vpu: low image decompress failed\n");
        return -1;
    }
    for (i = 0; i < S600_VPU_NIMG; ++i) {
        const vpu_img_chunk_t *c = &s600__vpu_high[i];
        if (s600__vpu_lz4_decompress(c->data, c->comp_len,
                                     g_high[i], S600_VPU_IMG_HIGH_LEN) != 0) {
            fprintf(stderr, "s600vpu: high image (%s) decompress failed\n",
                    c->name);
            return -1;
        }
    }
    g_bases_loaded = 1;
    return 0;
}

static uint32_t rd32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void wr32(uint8_t *p, uint32_t v)
{
    memcpy(p, &v, sizeof(v));
}

/* ------------------------------------------------------------- op tables */
static int find_nibble(const vpu_nibble_op_t *t, size_t n, const char *name,
                       uint32_t *out)
{
    size_t i;
    for (i = 0; i < n; ++i) {
        if (!strcmp(t[i].name, name)) {
            *out = t[i].nibble;
            return 0;
        }
    }
    return -1;
}

static const vpu_u560_op_t *find_u560(const char *name)
{
    size_t i, n = sizeof(s600__u560_ops) / sizeof(s600__u560_ops[0]);
    for (i = 0; i < n; ++i)
        if (!strcmp(s600__u560_ops[i].name, name))
            return &s600__u560_ops[i];
    return NULL;
}

static const vpu_f16u_op_t *find_f16u(const char *name)
{
    size_t i, n = sizeof(s600__f16u_ops) / sizeof(s600__f16u_ops[0]);
    for (i = 0; i < n; ++i)
        if (!strcmp(s600__f16u_ops[i].name, name))
            return &s600__f16u_ops[i];
    return NULL;
}

static int find_736_u(const char *name, uint32_t *out)
{
    size_t i, n = sizeof(s600__736_u_ops) / sizeof(s600__736_u_ops[0]);
    for (i = 0; i < n; ++i) {
        if (!strcmp(s600__736_u_ops[i].name, name)) {
            *out = s600__736_u_ops[i].sel;
            return 0;
        }
    }
    return -1;
}

/* --------------------------------------------------------------- patches */
enum {
    KIND_BIN = 0,
    KIND_U560 = 1,
    KIND_U528 = 2,
    KIND_736 = 3,
    KIND_F16_BIN = 4,
    KIND_F16_U560 = 5
};

static const uint32_t g_bin_ops[4] = {
    S600_VPU_OFF_BIN_OP0, S600_VPU_OFF_BIN_OP1,
    S600_VPU_OFF_BIN_OP2, S600_VPU_OFF_BIN_OP3
};
static const uint32_t g_u528_ops[4] = {
    S600_VPU_OFF_U528_OP0, S600_VPU_OFF_U528_OP1,
    S600_VPU_OFF_U528_OP2, S600_VPU_OFF_U528_OP3
};
static const uint32_t g_736_pair[4] = {
    S600_VPU_OFF_736_PAIR0, S600_VPU_OFF_736_PAIR1,
    S600_VPU_OFF_736_PAIR2, S600_VPU_OFF_736_PAIR3
};
static const uint32_t g_736_bin[4] = {
    S600_VPU_OFF_736_BIN0, S600_VPU_OFF_736_BIN1,
    S600_VPU_OFF_736_BIN2, S600_VPU_OFF_736_BIN3
};

static int patch_binary(const char *const ops[4], uint8_t *img, int f16)
{
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "mul";
        uint32_t nib, off = g_bin_ops[k];
        uint32_t w;
        if (find_nibble(s600__bin_ops, sizeof(s600__bin_ops) / sizeof(s600__bin_ops[0]),
                        nm, &nib) != 0) {
            fprintf(stderr, "s600vpu: unknown binary op '%s'\n", nm);
            return -1;
        }
        if (f16) {
            /* half2: set imm bit29 (type = f16x2) on all 4 ALU ops */
            uint32_t imm = rd32(img + off - 4);
            wr32(img + off - 4, imm | 0x20000000u);
        }
        w = rd32(img + off);
        wr32(img + off, (w & ~0xF00u) | (nib << 8));
    }
    return 0;
}

static int patch_u528(const char *const ops[4], uint8_t *img)
{
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "neg";
        uint32_t nib, off = g_u528_ops[k];
        uint32_t w;
        if (find_nibble(s600__t528_ops,
                        sizeof(s600__t528_ops) / sizeof(s600__t528_ops[0]),
                        nm, &nib) != 0) {
            fprintf(stderr, "s600vpu: unknown 528 op '%s'\n", nm);
            return -1;
        }
        w = rd32(img + off);
        wr32(img + off, (w & ~0xF00u) | (nib << 8));
    }
    return 0;
}

static int patch_u560(const char *const ops[4], uint8_t *img)
{
    static const uint32_t rel[8] = S600_VPU_U560_REL;
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "exp";
        const vpu_u560_op_t *op = find_u560(nm);
        if (!op) {
            fprintf(stderr, "s600vpu: unknown 560 unary op '%s'\n", nm);
            return -1;
        }
        wr32(img + S600_VPU_OFF_U560_BPOS + rel[2 * k], op->w[2 * k]);
        wr32(img + S600_VPU_OFF_U560_BPOS + rel[2 * k + 1], op->w[2 * k + 1]);
    }
    return 0;
}

static int patch_736(const char *const bins[4], const char *const unys[4],
                     uint8_t *img)
{
    int k;
    for (k = 0; k < 4; ++k) {
        const char *bn = (bins && bins[k]) ? bins[k] : "mul";
        const char *un = (unys && unys[k]) ? unys[k] : "rec";
        uint32_t nib, sel, w;
        if (find_nibble(s600__736_bin_ops,
                        sizeof(s600__736_bin_ops) / sizeof(s600__736_bin_ops[0]),
                        bn, &nib) != 0) {
            fprintf(stderr, "s600vpu: unknown 736 bin op '%s'\n", bn);
            return -1;
        }
        if (find_736_u(un, &sel) != 0) {
            fprintf(stderr, "s600vpu: unknown 736 unary op '%s'\n", un);
            return -1;
        }
        /* unary enum lives in bits [27:24] of the op word after the pair */
        w = rd32(img + g_736_pair[k] + 4);
        wr32(img + g_736_pair[k] + 4, (w & ~0x0F000000u) | (sel << 24));
        /* binary op nibble lives in bits [11:8] of the bin word */
        w = rd32(img + g_736_bin[k]);
        wr32(img + g_736_bin[k], (w & ~0xF00u) | (nib << 8));
    }
    return 0;
}

static int patch_f16_u560(const char *const ops[4], uint8_t *img)
{
    static const uint32_t rel[8] = S600_VPU_U560_REL;
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "exp";
        const vpu_f16u_op_t *op = find_f16u(nm);
        uint32_t off_i, off_o, wi, wo;
        if (!op) {
            fprintf(stderr, "s600vpu: unknown f16 unary op '%s'\n", nm);
            return -1;
        }
        /* imm word: byte1 = param, byte2 = family (0x11), byte3 = 0xa0 */
        off_i = S600_VPU_OFF_F16_U560_BPOS + rel[2 * k];
        wi = rd32(img + off_i);
        wr32(img + off_i, (wi & 0xFFFF00FFu) | ((uint32_t)op->param << 8));
        /* op word: byte1 = 0x88 (param mode) / 0x80 (direct mode), byte3 = fn */
        off_o = S600_VPU_OFF_F16_U560_BPOS + rel[2 * k + 1];
        wo = rd32(img + off_o);
        wr32(img + off_o, (wo & 0x00FF00FFu) | ((uint32_t)op->op_b1 << 8)
                          | ((uint32_t)op->op_b3 << 24));
    }
    return 0;
}

/* -------------------------------------------------------- image assembly */
static int family_of_kind(int kind)
{
    switch (kind) {
    case KIND_BIN:   return S600_VPU_FAM_BINARY672;
    case KIND_U560:  return S600_VPU_FAM_UNARY560;
    case KIND_U528:  return S600_VPU_FAM_UNARY528;
    case KIND_736:   return S600_VPU_FAM_MISC736;
    case KIND_F16_BIN:  return S600_VPU_FAM_BINARY672;
    case KIND_F16_U560: return S600_VPU_FAM_F16_UNARY560;
    default: return -1;
    }
}

static int build_image(int kind, const char *const ops[4],
                       const char *const unys[4], uint8_t *img)
{
    int fam = family_of_kind(kind);
    if (fam < 0)
        return -1;
    if (load_bases() != 0)
        return -1;
    memcpy(img, g_low, S600_VPU_IMG_LOW_LEN);
    memcpy(img + S600_VPU_IMG_LOW_LEN,
           g_high[s600__vpu_families[fam].img_base], S600_VPU_IMG_HIGH_LEN);

    switch (kind) {
    case KIND_BIN:      return patch_binary(ops, img, 0);
    case KIND_F16_BIN:  return patch_binary(ops, img, 1);
    case KIND_U560:     return patch_u560(ops, img);
    case KIND_U528:     return patch_u528(ops, img);
    case KIND_736:      return patch_736(ops, unys, img);
    case KIND_F16_U560: return patch_f16_u560(ops, img);
    default:            return -1;
    }
}

static int kind_from_name(const char *kind)
{
    if (!strcmp(kind, "binary")) return KIND_BIN;
    if (!strcmp(kind, "unary560")) return KIND_U560;
    if (!strcmp(kind, "unary528")) return KIND_U528;
    if (!strcmp(kind, "736")) return KIND_736;
    if (!strcmp(kind, "f16.binary")) return KIND_F16_BIN;
    if (!strcmp(kind, "f16.unary560")) return KIND_F16_U560;
    return -1;
}

int s600_vpu_kernel_make(const char *kind,
                         const char *const ops[4],
                         const char *const unys[4],
                         s600_kernel_t *out, uint8_t *img)
{
    int k = kind_from_name(kind);
    int fam;
    const vpu_family_t *f;
    if (k < 0 || !out || !img) {
        fprintf(stderr, "s600vpu: bad kind/arguments\n");
        return -1;
    }
    if (build_image(k, ops, unys, img) != 0)
        return -1;
    fam = family_of_kind(k);
    f = &s600__vpu_families[fam];
    memset(out, 0, sizeof(*out));
    out->name = f->name;
    out->blob = f->blob;
    out->blob_len = f->blob_len;
    out->image = img;
    out->image_len = S600_VPU_IMG_LEN;
    out->bufs = f->bufs;
    out->nbufs = f->nbufs;
    out->patches = f->patches;
    out->npatches = f->npatches;
    return 0;
}

int s600_vpu_binary_make(const char *const ops[4],
                         s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make("binary", ops, NULL, out, img);
}

int s600_vpu_unary560_make(const char *const ops[4],
                           s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make("unary560", ops, NULL, out, img);
}

int s600_vpu_unary528_make(const char *const ops[4],
                           s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make("unary528", ops, NULL, out, img);
}

int s600_vpu_736_make(const char *const bins[4], const char *const unys[4],
                      s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make("736", bins, unys, out, img);
}

int s600_vpu_f16_binary_make(const char *const ops[4],
                             s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make("f16.binary", ops, NULL, out, img);
}

int s600_vpu_f16_unary_make(const char *const ops[4],
                            s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make("f16.unary560", ops, NULL, out, img);
}

/* ----------------------------------------------------- static instances */
/* Called from a constructor in vpu_data.c so that referencing any exported
 * kernel pulls this object in and fills all per-op images once. */
void s600__vpu_init_static(void)
{
    static int done;
    size_t i, n = sizeof(s600__vpu_inits) / sizeof(s600__vpu_inits[0]);
    if (done)
        return;
    done = 1;
    for (i = 0; i < n; ++i) {
        const s600__vpu_init_t *s = &s600__vpu_inits[i];
        if (build_image(s->kind, s->ops, s->unys, s->img) != 0)
            fprintf(stderr, "s600vpu: failed to build static kernel #%zu\n", i);
    }
}
