#ifndef S600_VPU_INTERNAL_H
#define S600_VPU_INTERNAL_H

#include "s600ops.h"
#include "s600vpu.h"

#include <stdint.h>
#include <stddef.h>

/* Legacy family image layout emitted by kernels/vpu/gen_vpu_self.py (see
 * docs/vpu_image_layout.md).  Elementwise program ops use the packed layout
 * in section 8 of that document (image_len up to S600_VPU_IMAGE_LEN). */
#define S600_VPU_IMG_TEXT_OFF   0x1000u
#define S600_VPU_IMG_CMD_OFF    0x3000u
#define S600_VPU_IMG_CMD_LEN    0x0100u
#define S600_VPU_IMG_TPL_OFF    0x3100u
#define S600_VPU_IMG_TPL_MAX    0x0400u
#define S600_VPU_IMG_RODATA_OFF 0x4000u
#define S600_VPU_IMG_RODATA_MAX 0x8000u
#define S600_VPU_IMG_LEN        S600_VPU_IMAGE_LEN
/* Actual extent of a legacy base image (text/cmd/template/rodata); the
 * generated BSS buffer is still S600_VPU_IMAGE_LEN bytes, but kernels only
 * need this prefix copied/mapped (avoids wasting shared-arena slots). */
#define S600_VPU_BASE_IMAGE_LEN 0xC000u

/* kernel kinds (must match gen_vpu_self.py KIND_ID) */
enum {
    VPU_KIND_BINARY = 0,
    VPU_KIND_UNARY560 = 1,
    VPU_KIND_UNARY528 = 2,
    VPU_KIND_736 = 3,
    VPU_KIND_F16_BINARY = 4,
    VPU_KIND_F16_UNARY560 = 5
};

/* shape classes */
enum {
    VPU_CLS_BIN = 0,    /* 3 buffers, n f32 slots (binary/736/f16.binary) */
    VPU_CLS_UN = 1,     /* 2 buffers, n f32 elements (560/528 unary) */
    VPU_CLS_F16UN = 2   /* 2 buffers, n f16 elements (f16 unary 560) */
};

typedef struct {
    const char           *name;
    uint8_t               cls;       /* VPU_CLS_* */
    uint16_t              n;         /* shape elements (f32 slots / f32 / f16) */
    uint8_t               nbuf;
    uint16_t              buf_size;  /* bytes per buffer */
    const uint8_t        *text;      /* ACU scheduler text */
    uint32_t              text_len;
    const uint8_t        *cmd;       /* VPU task_command (256 B) */
    const uint8_t        *blob;      /* task blob */
    uint32_t              blob_len;
    const s600_buf_desc_t *bufs;
    const s600_patch_t   *patches;
    uint32_t              npatches;
    uint32_t              ro_words;      /* ACU rodata length in 32-bit words */
    uint32_t              ro_fill;       /* fill word */
    uint8_t               ro_zero_groups;/* 4-word groups zeroed at the tail */
    const s600_reloc_t   *reloc;         /* image relocation entries */
    uint32_t              nreloc;
} vpu_shape_t;

extern const vpu_shape_t s600__vpu_shapes[];
extern const uint32_t    s600__vpu_nshapes;

/* reverse-engineered base templates */
extern const uint8_t s600__vpu_tpl_672[672];
extern const uint8_t s600__vpu_tpl_560[560];
extern const uint8_t s600__vpu_tpl_528[528];
extern const uint8_t s600__vpu_tpl_736[736];
extern const uint8_t s600__vpu_tpl_f16_560[560];

/* selected shape index for kind/n, or -1 (n in the kind's element unit) */
int s600__vpu_shape_index(int kind, int n);

/* ---- packed elementwise programs (generated in vpu_data.c) ---------- */
typedef struct {
    uint32_t               n;        /* bucket element count (may exceed 65535) */
    uint32_t               img_off;  /* offset into decompressed op stream */
    uint32_t               img_len;  /* unpadded logical image length */
    const uint8_t         *blob;
    uint32_t               blob_len;
    const s600_buf_desc_t *bufs;
    uint8_t                nbuf;
    const s600_patch_t    *patches;
    uint32_t               npatches;
    const uint32_t        *params;   /* image offsets of patched float slots */
    uint8_t                nparams;
    const s600_reloc_t    *reloc;    /* image relocation entries */
    uint32_t               nreloc;
} vpu_prog_t;

typedef struct {
    const char            *name;
    const uint8_t         *img_lz4;   /* compressed concatenated bucket images */
    uint32_t               img_lz4_len;
    uint32_t               img_total; /* decompressed stream length */
    const vpu_prog_t      *buckets;   /* sorted by n */
    uint8_t                nbuckets;
    uint8_t                default_idx;/* index of the static/default bucket */
    uint8_t               *static_img;/* default bucket image (BSS) */
    const s600_kernel_t   *kernel;    /* static default kernel */
} vpu_prog_op_t;

extern const vpu_prog_op_t s600__vpu_prog_ops[];
extern const uint32_t      s600__vpu_prog_nops;

int s600__vpu_lz4_decompress(const uint8_t *src, size_t src_len,
                             uint8_t *dst, size_t dst_len);
int s600__vpu_prog_bucket_n(const char *name, int n);
size_t s600__vpu_prog_buffer_size(const char *name, int n);

#endif /* S600_VPU_INTERNAL_H */
