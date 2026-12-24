#ifndef S600_TAE_INTERNAL_H
#define S600_TAE_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#define S600_TAE_LOW_LEN 0x0a0000u

/* Decompress the shared graph-independent VPU constant region into a
 * permanent buffer (allocated by tae_lz4.c).  Called from the constructor in
 * tae_data.c. */
uint8_t *s600__tae_low_buf(void);

/* Raw LZ4 block decoder (no frame header), used for the embedded image
 * chunks.  Returns 0 on success. */
int s600__tae_lz4_decompress(const uint8_t *src, size_t src_len,
                             uint8_t *dst, size_t dst_len);

/* Defined in generated tae_data.c; also called by its constructor. */
void s600__tae_init_static(void);

#endif /* S600_TAE_INTERNAL_H */
