// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// Flatten the table so narrow embeddings share one pair across rows.
// A uint64 header points to the mask array in bytes, including the header.
static __host__ __device__ inline uint64_t split_lane(const uint8_t* data, uint64_t idx) {
    const auto* p = reinterpret_cast<const uint32_t*>(data+8) + (idx/1024)*100;
    unsigned t = (idx/512)%2, lane = (idx/16)%32;
    unsigned flags = p[96+2*t], bit = 1u<<lane;
    uint64_t hi = 0;
    if (flags & bit) {
        const auto* masks = reinterpret_cast<const uint16_t*>(data+*reinterpret_cast<const uint64_t*>(data));
#ifdef __CUDA_ARCH__
        unsigned rank = __popc(flags & (bit-1));
#else
        unsigned rank = __builtin_popcount(flags & (bit-1));
#endif
        hi = masks[p[97+2*t]+rank];
    }
    uint64_t mid = p[32+lane];
    uint64_t low = t ? (mid>>16) | (uint64_t(p[64+lane])<<16)
                     : p[lane] | ((mid&65535)<<32);
    return low | (hi<<48);
}

static __host__ __device__ inline unsigned split_code(uint64_t bits, unsigned i) {
    return ((bits>>(3*i))&7) | (((bits>>(48+i))&1)<<3);
}

// Build PRMT selectors in registers only. No expanded code buffer.
__device__ __forceinline__ uint32_t split_selectors(uint64_t bits, int g) {
    unsigned v = (bits>>(12*g)) & 4095;
    unsigned h = (bits>>(48+4*g)) & 15;
    return (v&7) | ((v&56)<<1) | ((v&448)<<2) | ((v&3584)<<3)
         | ((h&1)<<3) | ((h&2)<<6) | ((h&4)<<9) | ((h&8)<<12);
}

__device__ __forceinline__ uint2 split_load16(const uint8_t* data, size_t q) {
    const uint64_t bits = split_lane(data, q*16);
    return make_uint2(split_selectors(bits, 0) | (split_selectors(bits, 1)<<16),
                      split_selectors(bits, 2) | (split_selectors(bits, 3)<<16));
}

__device__ __forceinline__ uint32_t split_load4(const uint8_t* data, size_t q) {
    return split_selectors(split_lane(data, q*4), q%4);
}
