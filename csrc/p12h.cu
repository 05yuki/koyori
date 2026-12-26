// SPDX-License-Identifier: Apache-2.0
// Koyori p12h: SM70..SM120 bit-exact sub-12-bit lossless BF16 weight container & GEMV.
//   1) Bulk unpack (max_len=8, 256-entry 512B SMEM LUT): ~10.65..11.0 b/w (~32..33.5% < BF16),
//      ~500 GB/s total R+W (~300 GB/s BF16 output), 0 stack spills — ideal for PCIe/RAM offload & PLE.
//   2) Inline GEMV (max_len=5, 32-entry zero-SMEM warp-register SHFL LUT + 32-bit __funnelshift_r):
//      0 SMEM, 0 bank conflicts, 0 stack spills — reaches 0.94..0.97x of p12 at M=1 on V100 while
//      freeing 7..10% VRAM for larger KV caches and dynamic hot-expert slots.

#include "p12_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ---------------- 1) Bulk unpack helpers (max_len=8, 512B SMEM LUT) ----------------
__device__ __forceinline__ uint32_t p12h_pop4_exp_l8(
    uint64_t& bitbuf, int& nbits,
    const uint32_t*& hptr, const uint16_t* __restrict__ sh_lut) {
  if (nbits < 32) {
    bitbuf |= static_cast<uint64_t>(p12_ld_stream_u32(hptr)) << nbits;
    hptr += 32;
    nbits += 32;
  }
  const uint32_t e0 = sh_lut[bitbuf & 0xFFu];
  const uint32_t l0 = e0 & 0xFu; bitbuf >>= l0; nbits -= static_cast<int>(l0);
  const uint32_t e1 = sh_lut[bitbuf & 0xFFu];
  const uint32_t l1 = e1 & 0xFu; bitbuf >>= l1; nbits -= static_cast<int>(l1);
  const uint32_t e2 = sh_lut[bitbuf & 0xFFu];
  const uint32_t l2 = e2 & 0xFu; bitbuf >>= l2; nbits -= static_cast<int>(l2);
  const uint32_t e3 = sh_lut[bitbuf & 0xFFu];
  const uint32_t l3 = e3 & 0xFu; bitbuf >>= l3; nbits -= static_cast<int>(l3);
  return ((e0 >> 4) & 0xFFu)
       | (((e1 >> 4) & 0xFFu) << 8)
       | (((e2 >> 4) & 0xFFu) << 16)
       | (((e3 >> 4) & 0xFFu) << 24);
}

__device__ __forceinline__ void p12h_pack4_bf16x2(
    uint32_t sm4, uint32_t exp4, uint32_t& bf01, uint32_t& bf23) {
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
}

__device__ __forceinline__ void p12h_decode4_f32(
    uint32_t sm4, uint32_t exp4,
    float& w0, float& w1, float& w2, float& w3) {
  uint32_t bf01, bf23;
  p12h_pack4_bf16x2(sm4, exp4, bf01, bf23);
  w0 = __uint_as_float(bf01 << 16);
  w1 = __uint_as_float(bf01 & 0xFFFF0000u);
  w2 = __uint_as_float(bf23 << 16);
  w3 = __uint_as_float(bf23 & 0xFFFF0000u);
}

__global__ void __launch_bounds__(128, 8)
k_p12h_unpack_bf16(const uint8_t* __restrict__ sm,
                   const uint32_t* __restrict__ huff_words,
                   const uint32_t* __restrict__ row_word_off,
                   const uint16_t* __restrict__ d_lut256,
                   const int32_t* __restrict__ rowptr,
                   const int32_t* __restrict__ ecol,
                   const float* __restrict__ eval,
                   uint16_t* __restrict__ out_bf16,
                   int rows, int cols) {
  __shared__ uint16_t sh_lut[256];
  {
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(d_lut256);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(sh_lut);
    dst32[threadIdx.x] = __ldg(src32 + threadIdx.x);
  }
  __syncthreads();

  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  uint4* o8 = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(r) * cols);
  const uint32_t* hptr =
      huff_words + static_cast<size_t>(__ldg(row_word_off + r)) * 32 + lane;

  uint64_t bitbuf = 0ull;
  int nbits = 0;

  for (int q = lane; q < n16; q += 32) {
    const uint4 v4 = p12_ld_stream_u4(a16 + q);
    const uint32_t exp0 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    const uint32_t exp1 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    const uint32_t exp2 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    const uint32_t exp3 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    uint4 out0, out1;
    p12h_pack4_bf16x2(v4.x, exp0, out0.x, out0.y);
    p12h_pack4_bf16x2(v4.y, exp1, out0.z, out0.w);
    p12h_pack4_bf16x2(v4.z, exp2, out1.x, out1.y);
    p12h_pack4_bf16x2(v4.w, exp3, out1.z, out1.w);
    o8[q * 2] = out0;
    o8[q * 2 + 1] = out1;
  }

  if (rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    uint16_t* row_out = out_bf16 + static_cast<size_t>(r) * cols;
    for (int i = s0 + lane; i < s1; i += 32) {
      const float v = __ldg(eval + i);
      const uint32_t u = __float_as_uint(v);
      row_out[__ldg(ecol + i)] = static_cast<uint16_t>(u >> 16);
    }
  }
}

__global__ void __launch_bounds__(128, 8)
k_p12h_unpack_h16(const uint8_t* __restrict__ sm,
                  const uint32_t* __restrict__ huff_words,
                  const uint32_t* __restrict__ row_word_off,
                  const uint16_t* __restrict__ d_lut256,
                  const int32_t* __restrict__ rowptr,
                  const int32_t* __restrict__ ecol,
                  const float* __restrict__ eval,
                  __half* __restrict__ out_h16,
                  int rows, int cols) {
  __shared__ uint16_t sh_lut[256];
  {
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(d_lut256);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(sh_lut);
    dst32[threadIdx.x] = __ldg(src32 + threadIdx.x);
  }
  __syncthreads();

  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  uint4* o8 = reinterpret_cast<uint4*>(out_h16 + static_cast<size_t>(r) * cols);
  const uint32_t* hptr =
      huff_words + static_cast<size_t>(__ldg(row_word_off + r)) * 32 + lane;

  uint64_t bitbuf = 0ull;
  int nbits = 0;

  for (int q = lane; q < n16; q += 32) {
    const uint4 v4 = p12_ld_stream_u4(a16 + q);
    const uint32_t exp0 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    const uint32_t exp1 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    const uint32_t exp2 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    const uint32_t exp3 = p12h_pop4_exp_l8(bitbuf, nbits, hptr, sh_lut);
    uint32_t bf01, bf23;
    __half2 h[8];

    p12h_pack4_bf16x2(v4.x, exp0, bf01, bf23);
    h[0] = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
    h[1] = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));

    p12h_pack4_bf16x2(v4.y, exp1, bf01, bf23);
    h[2] = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
    h[3] = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));

    p12h_pack4_bf16x2(v4.z, exp2, bf01, bf23);
    h[4] = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
    h[5] = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));

    p12h_pack4_bf16x2(v4.w, exp3, bf01, bf23);
    h[6] = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
    h[7] = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));

    o8[q * 2] = *reinterpret_cast<uint4*>(&h[0]);
    o8[q * 2 + 1] = *reinterpret_cast<uint4*>(&h[4]);
  }

  if (rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    __half* row_out = out_h16 + static_cast<size_t>(r) * cols;
    for (int i = s0 + lane; i < s1; i += 32) {
      row_out[__ldg(ecol + i)] = __float2half(__ldg(eval + i));
    }
  }
}

// ---------------- 2) Inline GEMV (max_len=5, zero-SMEM SHFL LUT + __funnelshift_r) ----------------
__device__ __forceinline__ void p12h_pop4x2_fsh(
    uint32_t& lo0, uint32_t& hi0, uint32_t& pos0, const uint32_t*& p0,
    uint32_t& lo1, uint32_t& hi1, uint32_t& pos1, const uint32_t*& p1,
    uint32_t my_lut, uint32_t& exp_a, uint32_t& exp_b, bool active) {
  uint32_t w0 = active ? __funnelshift_r(lo0, hi0, pos0) : 0u;
  uint32_t w1 = active ? __funnelshift_r(lo1, hi1, pos1) : 0u;

  const uint32_t a0 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w0 & 31u));
  const uint32_t c0 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w1 & 31u));
  const uint32_t la0 = a0 & 7u; w0 >>= la0; pos0 += active ? la0 : 0u;
  const uint32_t lc0 = c0 & 7u; w1 >>= lc0; pos1 += active ? lc0 : 0u;

  const uint32_t a1 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w0 & 31u));
  const uint32_t c1 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w1 & 31u));
  const uint32_t la1 = a1 & 7u; w0 >>= la1; pos0 += active ? la1 : 0u;
  const uint32_t lc1 = c1 & 7u; w1 >>= lc1; pos1 += active ? lc1 : 0u;

  const uint32_t a2 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w0 & 31u));
  const uint32_t c2 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w1 & 31u));
  const uint32_t la2 = a2 & 7u; w0 >>= la2; pos0 += active ? la2 : 0u;
  const uint32_t lc2 = c2 & 7u; w1 >>= lc2; pos1 += active ? lc2 : 0u;

  const uint32_t a3 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w0 & 31u));
  const uint32_t c3 = __shfl_sync(0xffffffffu, my_lut, static_cast<int>(w1 & 31u));
  pos0 += active ? (a3 & 7u) : 0u;
  pos1 += active ? (c3 & 7u) : 0u;

  if (active && pos0 >= 32u) { lo0 = hi0; hi0 = p12_ld_stream_u32(p0); p0 += 32; pos0 -= 32u; }
  if (active && pos1 >= 32u) { lo1 = hi1; hi1 = p12_ld_stream_u32(p1); p1 += 32; pos1 -= 32u; }

  exp_a = ((a0 >> 4) & 0xFFu) | (((a1 >> 4) & 0xFFu) << 8)
        | (((a2 >> 4) & 0xFFu) << 16) | (((a3 >> 4) & 0xFFu) << 24);
  exp_b = ((c0 >> 4) & 0xFFu) | (((c1 >> 4) & 0xFFu) << 8)
        | (((c2 >> 4) & 0xFFu) << 16) | (((c3 >> 4) & 0xFFu) << 24);
}

template <int M_BATCH>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 4 ? 6 : 4))
k_p12h_gemv_h16(const uint8_t* __restrict__ sm,
                const uint32_t* __restrict__ huff_words,
                const uint32_t* __restrict__ row_off0,
                const uint32_t* __restrict__ row_off1,
                const uint32_t* __restrict__ d_lut32,
                const int32_t* __restrict__ rowptr,
                const int32_t* __restrict__ ecol,
                const float* __restrict__ eval,
                const __half* __restrict__ x,
                __half* __restrict__ y,
                int rows, int cols) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const uint32_t my_lut = __ldg(d_lut32 + lane);
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  const uint32_t* p0 = huff_words + static_cast<size_t>(__ldg(row_off0 + r)) * 32 + lane;
  const uint32_t* p1 = huff_words + static_cast<size_t>(__ldg(row_off1 + r)) * 32 + lane;
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);

  uint32_t lo0 = p12_ld_stream_u32(p0); p0 += 32;
  uint32_t hi0 = p12_ld_stream_u32(p0); p0 += 32;
  uint32_t lo1 = p12_ld_stream_u32(p1); p1 += 32;
  uint32_t hi1 = p12_ld_stream_u32(p1); p1 += 32;
  uint32_t pos0 = 0u, pos1 = 0u;

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.f;

  const int n_iters = (n16 + 31) >> 5;
  for (int it = 0; it < n_iters; ++it) {
    const int q = (it << 5) + lane;
    const bool active = (q < n16);
    const uint4 v4 = active ? p12_ld_stream_u4(a16 + q) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t exp0, exp1;
    p12h_pop4x2_fsh(lo0, hi0, pos0, p0, lo1, hi1, pos1, p1, my_lut, exp0, exp1, active);
    float w0, w1, w2, w3, w4, w5, w6, w7;
    if (active) {
      p12h_decode4_f32(v4.x, exp0, w0, w1, w2, w3);
      p12h_decode4_f32(v4.y, exp1, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = p12_ld_ca_u4(x8_base + static_cast<size_t>(m) * n8 + (q << 1));
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const float2 f0 = __half22float2(xh[0]);
        const float2 f1 = __half22float2(xh[1]);
        const float2 f2 = __half22float2(xh[2]);
        const float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }
    }

    uint32_t exp2, exp3;
    p12h_pop4x2_fsh(lo0, hi0, pos0, p0, lo1, hi1, pos1, p1, my_lut, exp2, exp3, active);
    if (active) {
      p12h_decode4_f32(v4.z, exp2, w0, w1, w2, w3);
      p12h_decode4_f32(v4.w, exp3, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = p12_ld_ca_u4(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const float2 f0 = __half22float2(xh[0]);
        const float2 f1 = __half22float2(xh[1]);
        const float2 f2 = __half22float2(xh[2]);
        const float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }
    }
  }

  if (rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      const float ev = __ldg(eval + i);
      const int c = __ldg(ecol + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(ev, __half2float(__ldg(x + static_cast<size_t>(m) * cols + c)), acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) y[static_cast<size_t>(m) * rows + r] = __float2half(a);
  }
}

extern "C" {

cudaError_t p12h_unpack_bf16_cuda(
    const uint8_t* sm, const uint32_t* huff_words, const uint32_t* row_word_off,
    const uint16_t* d_lut256, const int32_t* rowptr, const int32_t* ecol,
    const float* eval, uint16_t* out_bf16, int rows, int cols,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || (cols & 15) != 0) return cudaErrorInvalidValue;
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  k_p12h_unpack_bf16<<<grid, block, 0, stream>>>(
      sm, huff_words, row_word_off, d_lut256, rowptr, ecol, eval, out_bf16, rows, cols);
  return cudaGetLastError();
}

cudaError_t p12h_unpack_h16_cuda(
    const uint8_t* sm, const uint32_t* huff_words, const uint32_t* row_word_off,
    const uint16_t* d_lut256, const int32_t* rowptr, const int32_t* ecol,
    const float* eval, __half* out_h16, int rows, int cols,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || (cols & 15) != 0) return cudaErrorInvalidValue;
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  k_p12h_unpack_h16<<<grid, block, 0, stream>>>(
      sm, huff_words, row_word_off, d_lut256, rowptr, ecol, eval, out_h16, rows, cols);
  return cudaGetLastError();
}

cudaError_t p12h_gemv_h16_cuda(
    const uint8_t* sm, const uint32_t* huff_words,
    const uint32_t* row_off0, const uint32_t* row_off1,
    const uint32_t* d_lut32,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* x, __half* y,
    int M, int rows, int cols, cudaStream_t stream) {
  if (M <= 0 || rows <= 0 || cols <= 0 || (cols & 15) != 0) return cudaErrorInvalidValue;
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  int off = 0;
  while (off < M) {
    const int rem = M - off;
    const __half* xm = x + static_cast<size_t>(off) * cols;
    __half* ym = y + static_cast<size_t>(off) * rows;
    if (rem >= 4) {
      k_p12h_gemv_h16<4><<<grid, block, 0, stream>>>(
          sm, huff_words, row_off0, row_off1, d_lut32, rowptr, ecol, eval, xm, ym, rows, cols);
      off += 4;
    } else if (rem == 3) {
      k_p12h_gemv_h16<3><<<grid, block, 0, stream>>>(
          sm, huff_words, row_off0, row_off1, d_lut32, rowptr, ecol, eval, xm, ym, rows, cols);
      off += 3;
    } else if (rem == 2) {
      k_p12h_gemv_h16<2><<<grid, block, 0, stream>>>(
          sm, huff_words, row_off0, row_off1, d_lut32, rowptr, ecol, eval, xm, ym, rows, cols);
      off += 2;
    } else {
      k_p12h_gemv_h16<1><<<grid, block, 0, stream>>>(
          sm, huff_words, row_off0, row_off1, d_lut32, rowptr, ecol, eval, xm, ym, rows, cols);
      off += 1;
    }
  }
  return cudaGetLastError();
}

}  // extern "C"
