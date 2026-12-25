/* S600 VPU static kernel templates (generated from our own tables).
 *
 * Legacy family images are built at run time from the reverse-engineered
 * component tables (ACU scheduler text per shape class, VPU task_command,
 * VPU template, ACU rodata fill) emitted by kernels/vpu/gen_vpu_self.py.
 * Elementwise op kernels are fixed multi-call programs packed by
 * kernels/vpu/build_progs.py into LZ4-compressed image streams plus
 * blob/patch/buffer tables (vpu_progs.py -> vpu_data.c).  No hbdk/hbm/capture
 * file is read at build or run time.
 */
#include "vpu_internal.h"
#include "vpu_kernels_gen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
static int patch_binary(const char *const ops[4], uint8_t *img, int f16)
{
    static const unsigned slot[4] = { 55, 58, 60, 62 };
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "mul";
        uint32_t nib, off = S600_VPU_IMG_TPL_OFF + slot[k] * 8;
        if (find_nibble(s600__bin_ops, sizeof(s600__bin_ops) / sizeof(s600__bin_ops[0]),
                        nm, &nib) != 0) {
            fprintf(stderr, "s600vpu: unknown binary op '%s'\n", nm);
            return -1;
        }
        if (f16)
            wr32(img + off, rd32(img + off) | 0x20000000u);
        wr32(img + off + 4, (rd32(img + off + 4) & ~0xF00u) | (nib << 8));
    }
    return 0;
}

static int patch_u528(const char *const ops[4], uint8_t *img)
{
    static const uint32_t offs[4] = { 0x12c, 0x144, 0x154, 0x164 };
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "neg";
        uint32_t nib, off = S600_VPU_IMG_TPL_OFF + offs[k];
        if (find_nibble(s600__t528_ops,
                        sizeof(s600__t528_ops) / sizeof(s600__t528_ops[0]),
                        nm, &nib) != 0) {
            fprintf(stderr, "s600vpu: unknown 528 op '%s'\n", nm);
            return -1;
        }
        wr32(img + off, (rd32(img + off) & ~0xF00u) | (nib << 8));
    }
    return 0;
}

static int patch_u560(const char *const ops[4], uint8_t *img)
{
    static const uint32_t sel[8] = { 0x118, 0x11c, 0x128, 0x12c,
                                     0x138, 0x13c, 0x158, 0x15c };
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "exp";
        const vpu_u560_op_t *op = find_u560(nm);
        if (!op) {
            fprintf(stderr, "s600vpu: unknown 560 unary op '%s'\n", nm);
            return -1;
        }
        wr32(img + S600_VPU_IMG_TPL_OFF + sel[2 * k], op->w[2 * k]);
        wr32(img + S600_VPU_IMG_TPL_OFF + sel[2 * k + 1], op->w[2 * k + 1]);
    }
    return 0;
}

static int patch_736(const char *const bins[4], const char *const unys[4],
                     uint8_t *img)
{
    static const uint32_t pair[4] = { 0x198, 0x1b0, 0x1d8, 0x200 };
    static const uint32_t bin[4] = { 0x1cc, 0x1fc, 0x21c, 0x234 };
    int k;
    for (k = 0; k < 4; ++k) {
        const char *bn = (bins && bins[k]) ? bins[k] : "mul";
        const char *un = (unys && unys[k]) ? unys[k] : "rec";
        uint32_t nib, s, off;
        if (find_nibble(s600__736_bin_ops,
                        sizeof(s600__736_bin_ops) / sizeof(s600__736_bin_ops[0]),
                        bn, &nib) != 0) {
            fprintf(stderr, "s600vpu: unknown 736 bin op '%s'\n", bn);
            return -1;
        }
        if (find_736_u(un, &s) != 0) {
            fprintf(stderr, "s600vpu: unknown 736 unary op '%s'\n", un);
            return -1;
        }
        off = S600_VPU_IMG_TPL_OFF + pair[k] + 4;
        wr32(img + off, (rd32(img + off) & ~0x0F000000u) | (s << 24));
        off = S600_VPU_IMG_TPL_OFF + bin[k];
        wr32(img + off, (rd32(img + off) & ~0xF00u) | (nib << 8));
    }
    return 0;
}

static int patch_f16_u560(const char *const ops[4], uint8_t *img)
{
    static const uint32_t sel[8] = { 0x118, 0x11c, 0x128, 0x12c,
                                     0x138, 0x13c, 0x158, 0x15c };
    int k;
    for (k = 0; k < 4; ++k) {
        const char *nm = (ops && ops[k]) ? ops[k] : "exp";
        const vpu_f16u_op_t *op = find_f16u(nm);
        uint32_t off, w;
        if (!op) {
            fprintf(stderr, "s600vpu: unknown f16 unary op '%s'\n", nm);
            return -1;
        }
        off = S600_VPU_IMG_TPL_OFF + sel[2 * k];
        wr32(img + off, (rd32(img + off) & 0xFFFF00FFu) | ((uint32_t)op->param << 8));
        off = S600_VPU_IMG_TPL_OFF + sel[2 * k + 1];
        w = rd32(img + off);
        wr32(img + off, (w & 0x00FF00FFu) | ((uint32_t)op->op_b1 << 8)
                          | ((uint32_t)op->op_b3 << 24));
    }
    return 0;
}

/* -------------------------------------------------------- image assembly */
static int kind_cls(int kind, int *mul)
{
    switch (kind) {
    case VPU_KIND_BINARY:
    case VPU_KIND_736:
        *mul = 1;
        return VPU_CLS_BIN;
    case VPU_KIND_F16_BINARY:
        *mul = 2;
        return VPU_CLS_BIN;
    case VPU_KIND_UNARY560:
    case VPU_KIND_UNARY528:
        *mul = 1;
        return VPU_CLS_UN;
    case VPU_KIND_F16_UNARY560:
        *mul = 1;
        return VPU_CLS_F16UN;
    default:
        return -1;
    }
}

int s600__vpu_shape_index(int kind, int n)
{
    int mul, cls, best = -1, best_n = 0;
    uint32_t i;
    if (n <= 0)
        return -1;
    cls = kind_cls(kind, &mul);
    if (cls < 0)
        return -1;
    for (i = 0; i < s600__vpu_nshapes; ++i) {
        const vpu_shape_t *s = &s600__vpu_shapes[i];
        long need = ((long)n + mul - 1) / mul;
        if (s->cls != cls || (long)s->n < need)
            continue;
        if (best < 0 || s->n < best_n) {
            best = (int)i;
            best_n = s->n;
        }
    }
    return best;
}

static int build_image(int kind, const vpu_shape_t *shape,
                       const char *const ops[4], const char *const unys[4],
                       uint8_t *img)
{
    const uint8_t *base = NULL;
    uint32_t base_len = 0, i;
    int found = 0;

    if (shape->text_len > S600_VPU_IMG_CMD_OFF - S600_VPU_IMG_TEXT_OFF)
        return -1;
    memset(img, 0, S600_VPU_IMAGE_LEN);

    /* ACU text: relocate the VPU task_command address immediate */
    memcpy(img + S600_VPU_IMG_TEXT_OFF, shape->text, shape->text_len);
    for (i = 0; i + 8 <= shape->text_len; i += 8) {
        uint8_t *p = img + S600_VPU_IMG_TEXT_OFF + i;
        uint32_t opw = rd32(p + 4);
        uint32_t imm = rd32(p);
        if (opw == 0xF8C10001u && (imm & 0xF0000000u) == 0x10000000u) {
            wr32(p, 0x10000000u | (S600_VPU_IMG_CMD_OFF >> 4));
            ++found;
        }
    }
    if (found != 1)
        return -1;

    /* VPU cmd: relocate the two VPU-PC registers */
    memcpy(img + S600_VPU_IMG_CMD_OFF, shape->cmd, S600_VPU_IMG_CMD_LEN);
    for (i = 0; i < S600_VPU_IMG_CMD_LEN; i += 8) {
        uint8_t *p = img + S600_VPU_IMG_CMD_OFF + i;
        uint32_t reg = rd32(p);
        if (reg == 0xF0003048u)
            wr32(p + 4, 0x10000000u | (S600_VPU_IMG_TPL_OFF >> 4));
        else if (reg == 0xF000401Cu)
            wr32(p + 4, 0x01000000u | (S600_VPU_IMG_TPL_OFF >> 8));
    }

    /* base template + per-slot op patch */
    switch (kind) {
    case VPU_KIND_BINARY:    base = s600__vpu_tpl_672; base_len = 672; break;
    case VPU_KIND_UNARY560:  base = s600__vpu_tpl_560; base_len = 560; break;
    case VPU_KIND_UNARY528:  base = s600__vpu_tpl_528; base_len = 528; break;
    case VPU_KIND_736:       base = s600__vpu_tpl_736; base_len = 736; break;
    case VPU_KIND_F16_BINARY:    base = s600__vpu_tpl_672; base_len = 672; break;
    case VPU_KIND_F16_UNARY560:  base = s600__vpu_tpl_f16_560; base_len = 560; break;
    default: return -1;
    }
    memcpy(img + S600_VPU_IMG_TPL_OFF, base, base_len);
    switch (kind) {
    case VPU_KIND_BINARY:    if (patch_binary(ops, img, 0) != 0) return -1; break;
    case VPU_KIND_F16_BINARY: if (patch_binary(ops, img, 1) != 0) return -1; break;
    case VPU_KIND_UNARY560:  if (patch_u560(ops, img) != 0) return -1; break;
    case VPU_KIND_UNARY528:  if (patch_u528(ops, img) != 0) return -1; break;
    case VPU_KIND_736:       if (patch_736(ops, unys, img) != 0) return -1; break;
    case VPU_KIND_F16_UNARY560: if (patch_f16_u560(ops, img) != 0) return -1; break;
    default: return -1;
    }

    /* ACU rodata: fill + optional zero groups at the tail */
    if (shape->ro_words > S600_VPU_IMG_RODATA_MAX / 4)
        return -1;
    for (i = 0; i < shape->ro_words; ++i)
        wr32(img + S600_VPU_IMG_RODATA_OFF + 4 * i, shape->ro_fill);
    for (i = 0; i < shape->ro_zero_groups; ++i) {
        uint32_t p = shape->ro_words - 32 * i - 4, j;
        for (j = 0; j < 4; ++j)
            wr32(img + S600_VPU_IMG_RODATA_OFF + 4 * (p + j), 0);
    }
    return 0;
}

static int kind_from_name(const char *kind)
{
    if (!strcmp(kind, "binary")) return VPU_KIND_BINARY;
    if (!strcmp(kind, "unary560")) return VPU_KIND_UNARY560;
    if (!strcmp(kind, "unary528")) return VPU_KIND_UNARY528;
    if (!strcmp(kind, "736")) return VPU_KIND_736;
    if (!strcmp(kind, "f16.binary")) return VPU_KIND_F16_BINARY;
    if (!strcmp(kind, "f16.unary560")) return VPU_KIND_F16_UNARY560;
    return -1;
}

static const char *kind_name(int k)
{
    switch (k) {
    case VPU_KIND_BINARY: return "vpu_binary";
    case VPU_KIND_UNARY560: return "vpu_unary560";
    case VPU_KIND_UNARY528: return "vpu_unary528";
    case VPU_KIND_736: return "vpu_736";
    case VPU_KIND_F16_BINARY: return "vpu_f16_binary";
    case VPU_KIND_F16_UNARY560: return "vpu_f16_unary560";
    default: return "vpu";
    }
}

/* Forward declarations for the packed-program path (defined below). */
static const vpu_prog_op_t *prog_op_find(const char *name);
static int op_make_n_ex(const char *name, int n,
                        const float *params, int nparams,
                        s600_kernel_t *out, uint8_t *img);

/* All four slots must request the same op for a large-N packed program. */
static const char *uniform4(const char *const a[4], const char *def)
{
    const char *nm = (a && a[0]) ? a[0] : def;
    int k;
    for (k = 1; k < 4; ++k) {
        const char *x = (a && a[k]) ? a[k] : def;
        if (strcmp(x, nm) != 0)
            return NULL;
    }
    return nm;
}

/* Map a uniform legacy-family call to a packed program op name.  Large-N
 * captures are op-independent in text/cmd/blob/patches; only the template
 * differs, so each op has its own packed program. */
static const char *big_prog_name(int kind, const char *const ops[4],
                                 const char *const unys[4])
{
    const char *n, *bn, *un;
    switch (kind) {
    case VPU_KIND_BINARY:
        n = uniform4(ops, "mul");
        if (!n) return NULL;
        if (!strcmp(n, "add")) return "binary.add";
        if (!strcmp(n, "sub")) return "binary.sub";
        if (!strcmp(n, "mul")) return "binary.mul";
        if (!strcmp(n, "max")) return "binary.max";
        if (!strcmp(n, "min")) return "binary.min";
        return NULL;
    case VPU_KIND_736:
        bn = uniform4(ops, "mul");
        un = uniform4(unys, "rec");
        if (bn && un && !strcmp(bn, "mul") && !strcmp(un, "rec"))
            return "736.div";
        return NULL;
    case VPU_KIND_UNARY560:
        n = uniform4(ops, "exp");
        if (!n) return NULL;
        if (!strcmp(n, "exp")) return "unary560.exp";
        if (!strcmp(n, "sin")) return "unary560.sin";
        if (!strcmp(n, "cos")) return "unary560.cos";
        if (!strcmp(n, "sqrt")) return "unary560.sqrt";
        if (!strcmp(n, "rec")) return "unary560.rec";
        return NULL;
    case VPU_KIND_UNARY528:
        n = uniform4(ops, "neg");
        if (!n) return NULL;
        if (!strcmp(n, "neg")) return "unary528.neg";
        if (!strcmp(n, "relu")) return "unary528.relu";
        return NULL;
    case VPU_KIND_F16_BINARY:
        n = uniform4(ops, "mul");
        if (!n) return NULL;
        if (!strcmp(n, "add")) return "f16.binary.add";
        if (!strcmp(n, "sub")) return "f16.binary.sub";
        if (!strcmp(n, "mul")) return "f16.binary.mul";
        if (!strcmp(n, "max")) return "f16.binary.max";
        if (!strcmp(n, "min")) return "f16.binary.min";
        return NULL;
    case VPU_KIND_F16_UNARY560:
        n = uniform4(ops, "exp");
        if (!n) return NULL;
        if (!strcmp(n, "silu") || !strcmp(n, "swish")) return "f16.silu";
        if (!strcmp(n, "exp")) return "f16.unary560.exp";
        if (!strcmp(n, "sin")) return "f16.unary560.sin";
        if (!strcmp(n, "cos")) return "f16.unary560.cos";
        if (!strcmp(n, "sqrt")) return "f16.unary560.sqrt";
        if (!strcmp(n, "rec")) return "f16.unary560.rec";
        return NULL;
    default:
        return NULL;
    }
}

/* Representative packed program per legacy kind, used for bucket/size
 * queries where only (kind, n) is known, not the op. */
static const char *big_prog_rep(int kind)
{
    switch (kind) {
    case VPU_KIND_BINARY: return "binary.mul";
    case VPU_KIND_736: return "736.div";
    case VPU_KIND_UNARY560: return "unary560.exp";
    case VPU_KIND_UNARY528: return "unary528.neg";
    case VPU_KIND_F16_BINARY: return "f16.binary.mul";
    case VPU_KIND_F16_UNARY560: return "f16.unary560.sqrt";
    default: return NULL;
    }
}

int s600_vpu_kernel_make_n(const char *kind, int n,
                           const char *const ops[4],
                           const char *const unys[4],
                           s600_kernel_t *out, uint8_t *img)
{
    int k = kind_from_name(kind);
    int si;
    const vpu_shape_t *s;
    if (k < 0 && out && img)
        return s600_vpu_op_make_n(kind, n, out, img);
    if (k < 0 || !out || !img) {
        fprintf(stderr, "s600vpu: bad kind/arguments\n");
        return -1;
    }
    /* f16 silu has no legacy single-template family: always use the
     * fused f16.silu packed program, even at small n. */
    if (k == VPU_KIND_F16_UNARY560) {
        const char *nm = uniform4(ops, "exp");
        if (nm && (!strcmp(nm, "silu") || !strcmp(nm, "swish")) &&
            prog_op_find("f16.silu"))
            return op_make_n_ex("f16.silu", n, NULL, 0, out, img);
    }
    si = s600__vpu_shape_index(k, n);
    if (si < 0) {
        const char *pn = big_prog_name(k, ops, unys);
        if (pn && prog_op_find(pn))
            return op_make_n_ex(pn, n, NULL, 0, out, img);
        fprintf(stderr, "s600vpu: no shape for kind '%s' n=%d\n", kind, n);
        return -1;
    }
    s = &s600__vpu_shapes[si];
    if (build_image(k, s, ops, unys, img) != 0) {
        fprintf(stderr, "s600vpu: failed to build image (%s %s)\n", kind, s->name);
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->name = kind_name(k);
    out->blob = s->blob;
    out->blob_len = s->blob_len;
    out->image = img;
    out->image_len = S600_VPU_BASE_IMAGE_LEN;
    out->bufs = s->bufs;
    out->nbufs = s->nbuf;
    out->patches = s600__vpu_kind_patches[k][s->nbuf - 2];
    out->npatches = s->npatches;
    out->reloc = s->reloc;
    out->nreloc = s->nreloc;
    return 0;
}

int s600_vpu_kernel_make(const char *kind,
                         const char *const ops[4],
                         const char *const unys[4],
                         s600_kernel_t *out, uint8_t *img)
{
    int def = 1024;
    if (kind_from_name(kind) < 0 && out && img)
        return s600_vpu_op_make(kind, out, img);
    if (kind && !strcmp(kind, "f16.binary")) def = 2048;
    else if (kind && !strcmp(kind, "f16.unary560")) {
        const char *nm = uniform4(ops, "exp");
        def = (nm && (!strcmp(nm, "silu") || !strcmp(nm, "swish"))) ? 1024 : 64;
    }
    return s600_vpu_kernel_make_n(kind, def, ops, unys, out, img);
}

int s600_vpu_bucket_n(const char *kind, int n)
{
    int k = kind_from_name(kind), si, mul;
    const vpu_shape_t *s;
    if (k < 0)
        return s600__vpu_prog_bucket_n(kind, n);
    if (kind_cls(k, &mul) < 0)
        return -1;
    si = s600__vpu_shape_index(k, n);
    if (si < 0) {
        const char *rep = big_prog_rep(k);
        return rep ? s600__vpu_prog_bucket_n(rep, n) : -1;
    }
    s = &s600__vpu_shapes[si];
    return (int)s->n * mul;
}

size_t s600_vpu_buffer_size(const char *kind, int n)
{
    int k = kind_from_name(kind), si;
    if (k < 0)
        return s600__vpu_prog_buffer_size(kind, n);
    si = s600__vpu_shape_index(k, n);
    if (si < 0) {
        const char *rep = big_prog_rep(k);
        return rep ? s600__vpu_prog_buffer_size(rep, n) : 0;
    }
    return s600__vpu_shapes[si].buf_size;
}

int s600_vpu_binary_make_n(const char *const ops[4], int n,
                           s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make_n("binary", n, ops, NULL, out, img);
}

int s600_vpu_unary560_make_n(const char *const ops[4], int n,
                             s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make_n("unary560", n, ops, NULL, out, img);
}

int s600_vpu_unary528_make_n(const char *const ops[4], int n,
                             s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make_n("unary528", n, ops, NULL, out, img);
}

int s600_vpu_736_make_n(const char *const bins[4], const char *const unys[4],
                        int n, s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make_n("736", n, bins, unys, out, img);
}

int s600_vpu_f16_binary_make_n(const char *const ops[4], int n,
                               s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make_n("f16.binary", n, ops, NULL, out, img);
}

int s600_vpu_f16_unary_make_n(const char *const ops[4], int n,
                              s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_kernel_make_n("f16.unary560", n, ops, NULL, out, img);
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

/* ------------------------------------------- elementwise program kernels */
static const vpu_prog_op_t *prog_op_find(const char *name)
{
    uint32_t i;
    if (!name)
        return NULL;
    for (i = 0; i < s600__vpu_prog_nops; ++i) {
        if (!strcmp(s600__vpu_prog_ops[i].name, name))
            return &s600__vpu_prog_ops[i];
    }
    return NULL;
}

static const vpu_prog_t *prog_find(const vpu_prog_op_t *op, int n)
{
    uint8_t i;
    if (!op || n <= 0)
        return NULL;
    for (i = 0; i < op->nbuckets; ++i) {
        if (op->buckets[i].n >= n)
            return &op->buckets[i];
    }
    return NULL;
}

int s600__vpu_prog_bucket_n(const char *name, int n)
{
    const vpu_prog_op_t *op = prog_op_find(name);
    const vpu_prog_t *pr = prog_find(op, n);
    return pr ? (int)pr->n : -1;
}

size_t s600__vpu_prog_buffer_size(const char *name, int n)
{
    const vpu_prog_op_t *op = prog_op_find(name);
    const vpu_prog_t *pr = prog_find(op, n);
    size_t sz = 0;
    uint8_t i;
    if (!pr)
        return 0;
    for (i = 0; i < pr->nbuf; ++i) {
        if (pr->bufs[i].usage != 4 && pr->bufs[i].size > sz)  /* skip workspace */
            sz = (size_t)pr->bufs[i].size;
    }
    return sz;
}

static int op_make_n_ex(const char *name, int n,
                        const float *params, int nparams,
                        s600_kernel_t *out, uint8_t *img)
{
    const vpu_prog_op_t *op = prog_op_find(name);
    const vpu_prog_t *pr;
    uint8_t *tmp;
    int i;
    if (!op || !out || !img) {
        fprintf(stderr, "s600vpu: unknown elementwise op '%s'\n", name ? name : "(null)");
        return -1;
    }
    pr = prog_find(op, n);
    if (!pr) {
        fprintf(stderr, "s600vpu: no bucket for op '%s' n=%d\n", name, n);
        return -1;
    }
    if (pr->img_len > S600_VPU_IMAGE_LEN)
        return -1;
    tmp = (uint8_t *)malloc(op->img_total);
    if (!tmp)
        return -1;
    if (s600__vpu_lz4_decompress(op->img_lz4, op->img_lz4_len,
                                 tmp, op->img_total) != 0) {
        free(tmp);
        return -1;
    }
    memset(img, 0, S600_VPU_IMAGE_LEN);
    memcpy(img, tmp + pr->img_off, pr->img_len);
    free(tmp);
    if (params && nparams > 0) {
        int k = nparams < (int)pr->nparams ? nparams : (int)pr->nparams;
        for (i = 0; i < k; ++i)
            memcpy(img + pr->params[i], &params[i], sizeof(float));
    }
    memset(out, 0, sizeof(*out));
    out->name = op->kernel ? op->kernel->name : "vpu_op";
    out->blob = pr->blob;
    out->blob_len = pr->blob_len;
    out->image = img;
    out->image_len = pr->img_len;
    out->bufs = pr->bufs;
    out->nbufs = pr->nbuf;
    out->patches = pr->patches;
    out->npatches = pr->npatches;
    out->reloc = pr->reloc;
    out->nreloc = pr->nreloc;
    return 0;
}

int s600_vpu_op_make_n(const char *op, int n, s600_kernel_t *out, uint8_t *img)
{
    return op_make_n_ex(op, n, NULL, 0, out, img);
}

int s600_vpu_op_make(const char *op, s600_kernel_t *out, uint8_t *img)
{
    return op_make_n_ex(op, 1024, NULL, 0, out, img);
}

int s600_vpu_leaky_relu_make_n_slope(float slope, int n,
                                     s600_kernel_t *out, uint8_t *img)
{
    return op_make_n_ex("leaky_relu", n, &slope, 1, out, img);
}

#define VPU_OP_IMPL(op) \
    int s600_vpu_##op##_make_n(int n, s600_kernel_t *out, uint8_t *img) \
    { return s600_vpu_op_make_n(#op, n, out, img); } \
    int s600_vpu_##op##_make(s600_kernel_t *out, uint8_t *img) \
    { return s600_vpu_op_make(#op, out, img); }

VPU_OP_IMPL(log)
VPU_OP_IMPL(sigmoid)
VPU_OP_IMPL(rsqrt)
VPU_OP_IMPL(abs)
VPU_OP_IMPL(tanh)
VPU_OP_IMPL(pow)
VPU_OP_IMPL(mod)
VPU_OP_IMPL(swish)
VPU_OP_IMPL(silu)
VPU_OP_IMPL(leaky_relu)
VPU_OP_IMPL(elu)
VPU_OP_IMPL(gelu)
VPU_OP_IMPL(softplus)
VPU_OP_IMPL(erf)
VPU_OP_IMPL(sinh)
VPU_OP_IMPL(cosh)
VPU_OP_IMPL(sign)
VPU_OP_IMPL(reciprocal)
VPU_OP_IMPL(ceil)
VPU_OP_IMPL(floor)
VPU_OP_IMPL(round)
VPU_OP_IMPL(tan)
#undef VPU_OP_IMPL

int s600_vpu_f16_silu_make_n(int n, s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_op_make_n("f16.silu", n, out, img);
}

int s600_vpu_f16_silu_make(s600_kernel_t *out, uint8_t *img)
{
    return s600_vpu_op_make("f16.silu", out, img);
}

/* Fill each public op's static default image (default_idx bucket) from its stream. */
void s600__vpu_init_progs(void)
{
    uint32_t i;
    uint8_t *tmp = NULL;
    uint32_t tmp_cap = 0;
    for (i = 0; i < s600__vpu_prog_nops; ++i) {
        const vpu_prog_op_t *op = &s600__vpu_prog_ops[i];
        const vpu_prog_t *pr;
        if (!op->static_img || op->nbuckets == 0 || op->img_total == 0)
            continue;
        pr = &op->buckets[op->default_idx < op->nbuckets
                          ? op->default_idx : op->nbuckets - 1];
        if (pr->img_len > S600_VPU_IMAGE_LEN)
            continue;
        if (tmp_cap < op->img_total) {
            uint8_t *nt = (uint8_t *)realloc(tmp, op->img_total);
            if (!nt)
                continue;
            tmp = nt;
            tmp_cap = op->img_total;
        }
        if (s600__vpu_lz4_decompress(op->img_lz4, op->img_lz4_len,
                                     tmp, op->img_total) != 0)
            continue;
        memset(op->static_img, 0, S600_VPU_IMAGE_LEN);
        memcpy(op->static_img, tmp + pr->img_off, pr->img_len);
    }
    free(tmp);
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
        if (build_image(s->kind, &s600__vpu_shapes[s->shape],
                        s->ops, s->unys, s->img) != 0)
            fprintf(stderr, "s600vpu: failed to build static kernel #%zu\n", i);
    }
}
