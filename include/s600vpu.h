#ifndef S600VPU_H
#define S600VPU_H

#include "s600ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * S600 VPU static kernels (aarch64-native, no hbdk/hbm runtime).
 *
 * Every exported kernel is a `const s600_kernel_t` ready to be passed to
 * s600_run()/s600_bench(); its blob, image and patch table live in the
 * library (built once when the library is loaded).  All kernels are
 * 1xN=1024-element f32 templates (4KB buffers, 64-element chunks distributed
 * round-robin over slots 2,4,6,8), except the f16 ones:
 *
 *   f32 binary (672B) : s600_kernel_vpu_{add,max,min,mul,sub}   1x1024 f32
 *   f32 unary  (560B) : s600_kernel_vpu_{exp,sin,cos,sqrt,rec,
 *                                      exp2,sinpi,cospi}        1x1024 f32
 *   f32 unary  (528B) : s600_kernel_vpu_{id,relu,min0,zero,neg} 1x1024 f32
 *   f32 binary+unary  : s600_kernel_vpu_div                     a / b, 1x1024 f32
 *   f16x2 binary (672): s600_kernel_vpu_f16_{add,max,min,mul,sub} 2048 f16 (4KB)
 *   f16x2 unary  (560): s600_kernel_vpu_f16_{exp,sin,cos,sqrt,rec,
 *                                           exp2,sinpi,cospi}  64 f16 (128B used)
 *
 * Buffer sizes (must match the capture specs):
 *   binary/unary/div f32 : 3 or 2 x 4096 B (inputs then output)
 *   f16 binary           : 2 inputs + 1 output x 4096 B = 2048 f16 each
 *   f16 unary            : 1 input + 1 output x 256 B (first 128 B = 64 f16)
 */

/* Image size (bytes) needed for the parameterised builders below.
 * Layout: 0xa0000 shared data region + 0x10000 wrapper ELF/templates. */
#define S600_VPU_IMAGE_LEN 0xb0000u

/* ---- exported static kernels ---------------------------------------- */
#include "s600vpu_kernels.inc"

/* ---- parameterised builders -----------------------------------------
 *
 * The 4 entries of ops[] correspond to VPU slots 2,4,6,8 (chunk index
 * mod 4).  NULL keeps the base template op of that slot.  `img` must
 * point to S600_VPU_IMAGE_LEN writable bytes that outlive `out`.
 * On success `out` is filled with a kernel whose `image` points at `img`.
 *
 *   binary       : "add" "max" "min" "mul" "sub"
 *   unary560     : "exp" "sin" "cos" "sqrt" "rec" "exp2" "sinpi" "cospi"
 *   unary528     : "id" "relu" "min0" "zero" "neg"
 *   736          : bins[] from {"add","max","min","mul","sub"},
 *                  unys[] from {"rec","sqrt","exp2","sinpi","cospi"}
 *                  (result = a (bin) u(b); div is bins=mul, unys=rec)
 *   f16_binary   : "add" "max" "min" "mul" "sub"
 *   f16_unary    : "exp" "sin" "cos" "exp2" "sinpi" "cospi" "sqrt" "rec"
 */
int s600_vpu_binary_make(const char *const ops[4],
                         s600_kernel_t *out, uint8_t *img);
int s600_vpu_unary560_make(const char *const ops[4],
                           s600_kernel_t *out, uint8_t *img);
int s600_vpu_unary528_make(const char *const ops[4],
                           s600_kernel_t *out, uint8_t *img);
int s600_vpu_736_make(const char *const bins[4], const char *const unys[4],
                      s600_kernel_t *out, uint8_t *img);
int s600_vpu_f16_binary_make(const char *const ops[4],
                             s600_kernel_t *out, uint8_t *img);
int s600_vpu_f16_unary_make(const char *const ops[4],
                            s600_kernel_t *out, uint8_t *img);

/* Generic form.  kind is one of:
 * "binary" | "unary560" | "unary528" | "736" | "f16.binary" | "f16.unary560".
 * Returns 0 on success, -1 on unknown kind/op or bad arguments. */
int s600_vpu_kernel_make(const char *kind,
                         const char *const ops[4],
                         const char *const unys[4],
                         s600_kernel_t *out, uint8_t *img);

#ifdef __cplusplus
}
#endif
#endif /* S600VPU_H */
