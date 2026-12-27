// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ---- Streaming 1-use weight loads (weights never evict hot activations/KV from L2 on sm_90+) ----
__device__ __forceinline__ uint4 p11b_ld_stream_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 r;
  asm(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
#else
  return __ldcs(ptr);
#endif
}

__device__ __forceinline__ uint32_t p11b_ld_stream_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], p;\n\t"
      "}"
      : "=r"(r)
      : "l"(ptr));
  return r;
#else
  return __ldcs(ptr);
#endif
}

__device__ __forceinline__ uint4 p11b_ld_ca_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 r;
  asm("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
#else
  return __ldg(ptr);
#endif
}

struct P11BLut4 {
  uint32_t w0;  // exp_lut[0..3]
  uint32_t w1;  // exp_lut[4..7]
  uint32_t w2;  // exp_lut[8..11]
  uint32_t w3;  // exp_lut[12..15] (byte 15 == 0)
};

__device__ __host__ __forceinline__ P11BLut4 p11b_make_lut4(uint64_t lo, uint64_t hi) {
  return P11BLut4{
      static_cast<uint32_t>(lo & 0xFFFFFFFFu),
      static_cast<uint32_t>(lo >> 32),
      static_cast<uint32_t>(hi & 0xFFFFFFFFu),
      static_cast<uint32_t>(hi >> 32),
  };
}

__device__ __forceinline__ uint32_t p11b_u12_to_sel(uint32_t u12) {
  const uint32_t x = (u12 & 0x03Fu) | ((u12 & 0xFC0u) << 2);
  return (x & 0x0707u) | ((x & 0x3838u) << 1);
}

__device__ __forceinline__ uint32_t p11b_exp4(uint32_t u12, uint32_t b3_4, P11BLut4 lut) {
  const uint32_t sel = p11b_u12_to_sel(u12);
  const uint32_t e_lo = __byte_perm(lut.w0, lut.w1, sel);
  const uint32_t e_hi = __byte_perm(lut.w2, lut.w3, sel);
  const uint32_t m = ((b3_4 * 0x00204081u) & 0x01010101u) * 0xFFu;
  return (e_lo & ~m) | (e_hi & m);
}

__device__ __forceinline__ void p11b_decode4_bf16x2_nob3(
    uint32_t sm4, uint32_t u12, P11BLut4 lut,
    uint32_t& bf01, uint32_t& bf23) {
  const uint32_t sel = p11b_u12_to_sel(u12);
  const uint32_t exp4 = __byte_perm(lut.w0, lut.w1, sel);
  const uint32_t lo = (sm4 & 0x7f7f7f7fu) | ((exp4 << 7) & 0x80808080u);
  const uint32_t hi = (sm4 & 0x80808080u) | ((exp4 >> 1) & 0x7f7f7f7fu);
  bf01 = __byte_perm(lo, hi, 0x5140u);
  bf23 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ void p11b_decode4_bf16x2(
    uint32_t sm4, uint32_t u12, uint32_t b3_4, P11BLut4 lut,
    uint32_t& bf01, uint32_t& bf23) {
  const uint32_t exp4 = p11b_exp4(u12, b3_4, lut);
  // Form all four low/high bytes in parallel, then interleave.
  const uint32_t lo = (sm4 & 0x7f7f7f7fu) | ((exp4 << 7) & 0x80808080u);
  const uint32_t hi = (sm4 & 0x80808080u) | ((exp4 >> 1) & 0x7f7f7f7fu);
  bf01 = __byte_perm(lo, hi, 0x5140u);
  bf23 = __byte_perm(lo, hi, 0x7362u);
}

// ---- Programmatic Dependent Launch (PDL / griddepcontrol) ----
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void p11b_pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void p11b_pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#else
__device__ __forceinline__ void p11b_pdl_wait() {}
__device__ __forceinline__ void p11b_pdl_trigger() {}
#endif

template <typename... KArgs, typename... Args>
inline void p11b_launch_pdl(
    void (*kern)(KArgs...),
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t st,
    Args... args) {
  static int8_t dev_ok[64] = {0};  // 0=unknown, 1=enabled, -1=disabled
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    int8_t ok = dev_ok[dev];
    if (ok == 0) {
      int maj = 0;
      cudaFuncAttributes attr{};
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
          maj >= 9 &&
          cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(kern)) == cudaSuccess &&
          attr.binaryVersion >= 90) {
        ok = 1;
      } else {
        ok = -1;
      }
      dev_ok[dev] = ok;
    }
    if (ok > 0) {
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = grid;
      cfg.blockDim = block;
      cfg.dynamicSmemBytes = smem;
      cfg.stream = st;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      cudaLaunchKernelEx(&cfg, kern, args...);
      return;
    }
  }
  kern<<<grid, block, smem, st>>>(args...);
}


// Matrix rows share a single mask arena. Tile offsets are global across slots.
struct P11BPlanes {
  const uint32_t* words;
  const uint2* meta;
  const uint16_t* masks;

  __device__ __forceinline__ uint64_t lane16(size_t row, int cols, int q) const {
    const int tiles = (cols + 511) / 512;
    const int t = q >> 5, lane = q & 31;
    const uint2 m = __ldg(meta + row * tiles + t);
    const uint32_t bit = 1u << lane;
    const uint32_t high = (m.x & bit) ? __ldg(masks + m.y + __popc(m.x & (bit-1))) : 0;
    const uint32_t* p = words + (row*((tiles+1)/2) + t/2)*96 + lane;
    const uint64_t mid = __ldg(p+32);
    const uint64_t low = (t&1) ? (mid>>16) | (uint64_t(__ldg(p+64))<<16)
                               : __ldg(p) | ((mid&65535)<<32);
    return low | (uint64_t(high)<<48);
  }
};

__device__ __forceinline__ void p11b_decode4_f32(
    uint32_t sm, uint64_t codes, int group, P11BLut4 lut,
    float& a, float& b, float& c, float& d) {
  uint32_t x, y;
  p11b_decode4_bf16x2(sm, (codes>>(group*12))&4095, (codes>>(48+group*4))&15, lut, x, y);
  a = __uint_as_float(x<<16);
  b = __uint_as_float(x&0xffff0000u);
  c = __uint_as_float(y<<16);
  d = __uint_as_float(y&0xffff0000u);
}
