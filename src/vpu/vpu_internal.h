#ifndef S600_VPU_INTERNAL_H
#define S600_VPU_INTERNAL_H

#include "s600ops.h"
#include "s600vpu.h"

#include <stdint.h>
#include <stddef.h>

/* Image layout of every captured S600 VPU image:
 *   [0x000000 .. 0x0a0000)  data region (shared by all captures)
 *   [0x0a0000 .. 0x0b0000)  wrapper ELF: vpu_task_command + 560/528/672/736
 *                           template + constant tables
 * The tail beyond 0x0b0000 is unused (and in some captures uninitialized
 * device memory), and the image allocation may be shortened accordingly;
 * both were verified on the board with mk_run.
 */
#define S600_VPU_IMG_LOW_LEN  0x0a0000u
#define S600_VPU_IMG_HIGH_LEN 0x00010000u
#define S600_VPU_IMG_LEN      (S600_VPU_IMG_LOW_LEN + S600_VPU_IMG_HIGH_LEN)

/* image base indices */
enum {
    S600_VPU_IMG_MUL = 0,
    S600_VPU_IMG_EXP = 1,
    S600_VPU_IMG_NEG = 2,
    S600_VPU_IMG_DIV = 3,
    S600_VPU_IMG_F16 = 4,
    S600_VPU_NIMG
};

/* kernel families (blob + buffer table + patch table) */
enum {
    S600_VPU_FAM_BINARY672 = 0,
    S600_VPU_FAM_UNARY560 = 1,
    S600_VPU_FAM_UNARY528 = 2,
    S600_VPU_FAM_MISC736 = 3,
    S600_VPU_FAM_F16_UNARY560 = 4,
    S600_VPU_NFAM
};

typedef struct {
    const char    *name;
    const uint8_t *data;      /* LZ4 block */
    uint32_t       comp_len;
    uint32_t       raw_len;
} vpu_img_chunk_t;

typedef struct {
    const char           *name;
    int                   img_base;   /* S600_VPU_IMG_* */
    const uint8_t        *blob;
    uint32_t              blob_len;
    const s600_buf_desc_t *bufs;
    uint32_t              nbufs;
    const s600_patch_t   *patches;
    uint32_t              npatches;
} vpu_family_t;

extern const vpu_img_chunk_t s600__vpu_low;
extern const vpu_img_chunk_t s600__vpu_high[S600_VPU_NIMG];
extern const vpu_family_t    s600__vpu_families[S600_VPU_NFAM];

/* raw LZ4 block decoder (no frame header); returns 0 on success. */
int s600__vpu_lz4_decompress(const uint8_t *src, size_t src_len,
                             uint8_t *dst, size_t dst_len);

#endif /* S600_VPU_INTERNAL_H */
