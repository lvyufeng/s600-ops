/* Minimal LZ4 block decoder + shared low image buffer for TAE kernels.
 * Format: raw LZ4 block (no frame header), same as kernels/tae/gen_tae.py. */
#include "tae_internal.h"

#include <stdlib.h>

int s600__tae_lz4_decompress(const uint8_t *src, size_t src_len,
                             uint8_t *dst, size_t dst_len)
{
    size_t ip = 0, op = 0;
    if (!src || !dst)
        return -1;
    while (ip < src_len) {
        uint32_t token = src[ip++];
        size_t lit_len = token >> 4;
        size_t match_len, offset, i;
        if (lit_len == 15) {
            uint32_t b;
            do {
                if (ip >= src_len)
                    return -1;
                b = src[ip++];
                lit_len += b;
            } while (b == 255);
        }
        if (lit_len > src_len - ip || lit_len > dst_len - op)
            return -1;
        for (i = 0; i < lit_len; ++i)
            dst[op + i] = src[ip + i];
        ip += lit_len;
        op += lit_len;
        if (ip >= src_len)
            break;
        if (ip + 2 > src_len)
            return -1;
        offset = (size_t)src[ip] | ((size_t)src[ip + 1] << 8);
        ip += 2;
        if (offset == 0 || offset > op)
            return -1;
        match_len = (token & 0x0f) + 4;
        if ((token & 0x0f) == 15) {
            uint32_t b;
            do {
                if (ip >= src_len)
                    return -1;
                b = src[ip++];
                match_len += b;
            } while (b == 255);
        }
        if (match_len > dst_len - op)
            return -1;
        for (i = 0; i < match_len; ++i)
            dst[op + i] = dst[op - offset + i];
        op += match_len;
    }
    return op == dst_len ? 0 : -1;
}

uint8_t *s600__tae_low_buf(void)
{
    static uint8_t *buf;
    if (!buf)
        buf = (uint8_t *)malloc(S600_TAE_LOW_LEN);
    return buf;
}
