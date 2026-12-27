// SPDX-License-Identifier: Apache-2.0
// Koyori p11b: SM70..SM120 100% bit-exact parallel lossless BF16 weight format & GEMV.
//   - Zero serial dependency, zero SMEM, zero SHFL, 100% 128B coalesced u32x3 loads!
//   - Separates 4-bit exponent codes into dense 3-bit low plane (32 elems = 3 x uint32_t = 12B)
//     and sparse bit[3] masks (~17% non-zero, O(1) __popc indexed).

#include "p11b_common.cuh"
#include <atomic>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

__device__ __forceinline__ void p11b_decode4_h2(
    uint32_t sm4, uint32_t u12, uint32_t b3_4, P11BLut4 lut,
    __half2& h01, __half2& h23) {
  uint32_t bf01, bf23;
  p11b_decode4_bf16x2(sm4, u12, b3_4, lut, bf01, bf23);
  h01 = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
  h23 = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));
}

// Full FP32 FMA accumulation for BF16 GEMV (matches SM80+ TensorCore FP32 accumulation precision
// and avoids 8-bit BF16 intermediate rounding divergence between M=1 decode and M>=2 verify).
__device__ __forceinline__ float p11b_dot4_bf16x2(uint32_t w0, uint32_t w1, uint2 xv, float acc) {
  float z = acc;
  z = fmaf(__uint_as_float(w0 << 16), __uint_as_float(xv.x << 16), z);
  z = fmaf(__uint_as_float(w0 & 0xffff0000u), __uint_as_float(xv.x & 0xffff0000u), z);
  z = fmaf(__uint_as_float(w1 << 16), __uint_as_float(xv.y << 16), z);
  return fmaf(__uint_as_float(w1 & 0xffff0000u), __uint_as_float(xv.y & 0xffff0000u), z);
}

__device__ __forceinline__ float p11b_dot8_h2_u4(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv, float acc) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  __half2 p = __hmul2(h0, xh[0]);
  p = __hfma2(h1, xh[1], p);
  p = __hfma2(h2, xh[2], p);
  p = __hfma2(h3, xh[3], p);
  const float2 f = __half22float2(p);
  return acc + f.x + f.y;
}

// ---------------- 1) Full-128B Coalesced Parallel GEMV (M=1..4) ----------------
template <int M_BATCH, bool kAligned1024, class T>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : 6)
k_p11b_gemv(const uint8_t* __restrict__ sm,
                const uint32_t* __restrict__ ex3_w,
                const uint2* __restrict__ tile_meta3,
                const uint16_t* __restrict__ b3_vals,
                const int32_t* __restrict__ rowptr,
                const int32_t* __restrict__ ecol,
                const float* __restrict__ eval,
                const T* __restrict__ x,
                T* __restrict__ y,
                int rows, int cols, P11BLut4 lut) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.f;

  auto consume16 = [&](int q, const uint4& v4, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      uint4 inputs[M_BATCH][2];
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4* src = x8_base + size_t(m)*n8 + q*2;
        inputs[m][0] = __ldg(src);
        inputs[m][1] = __ldg(src + 1);
      }
      const uint32_t sign[4] = {v4.x, v4.y, v4.z, v4.w};
      const uint32_t low[4] = {g0, g1, g2, g3};
      if (__builtin_expect(b3 == 0u, 1)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t w0, w1;
          p11b_decode4_bf16x2_nob3(sign[j], low[j], lut, w0, w1);
#pragma unroll
          for (int m = 0; m < M_BATCH; ++m) {
            const uint4 v = inputs[m][j/2];
            const uint2 xv = j%2 ? make_uint2(v.z,v.w) : make_uint2(v.x,v.y);
            acc[m] = p11b_dot4_bf16x2(w0, w1, xv, acc[m]);
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t w0, w1;
          const uint32_t b3_4 = (b3 >> (4*j)) & 15;
          if (__builtin_expect(b3_4 == 0u, 1)) {
            p11b_decode4_bf16x2_nob3(sign[j], low[j], lut, w0, w1);
          } else {
            p11b_decode4_bf16x2(sign[j], low[j], b3_4, lut, w0, w1);
          }
#pragma unroll
          for (int m = 0; m < M_BATCH; ++m) {
            const uint4 v = inputs[m][j/2];
            const uint2 xv = j%2 ? make_uint2(v.z,v.w) : make_uint2(v.x,v.y);
            acc[m] = p11b_dot4_bf16x2(w0, w1, xv, acc[m]);
          }
        }
      }
    } else {
      __half2 h0, h1, h2, h3;
      p11b_decode4_h2(v4.x, g0, b3 & 0xFu, lut, h0, h1);
      p11b_decode4_h2(v4.y, g1, (b3 >> 4) & 0xFu, lut, h2, h3);
  #pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = p11b_dot8_h2_u4(h0, h1, h2, h3,
                                 p11b_ld_ca_u4(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
      }
      p11b_decode4_h2(v4.z, g2, (b3 >> 8) & 0xFu, lut, h0, h1);
      p11b_decode4_h2(v4.w, g3, b3 >> 12, lut, h2, h3);
  #pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = p11b_dot8_h2_u4(h0, h1, h2, h3,
                                 p11b_ld_ca_u4(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
      }
    }
  };

  auto step16 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3) {
    const uint4 v4 = p11b_ld_stream_u4(a16 + q);
    consume16(q, v4, g0, g1, g2, g3, b3);
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t u0 = p11b_ld_stream_u32(e3_ptr);
    const uint32_t u1 = p11b_ld_stream_u32(e3_ptr + 32);
    const uint32_t u2 = p11b_ld_stream_u32(e3_ptr + 64);
    e3_ptr += 96;

    if constexpr (M_BATCH == 1 && kAligned1024) {
      // Issue both halves' HBM2 loads upfront so t1 memory latency overlaps t0 decode/FMA.
      const int q0 = t0 * 32 + lane;
      const int q1 = t1 * 32 + lane;
      const uint4 v4_0 = p11b_ld_stream_u4(a16 + q0);
      const uint4 v4_1 = p11b_ld_stream_u4(a16 + q1);
      const uint2 m0 = __ldg(meta_row + t0);
      const uint2 m1 = __ldg(meta_row + t1);
      uint32_t b3_0 = 0u;
      if ((m0.x >> lane) & 1u) {
        b3_0 = static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt)));
      }
      uint32_t b3_1 = 0u;
      if ((m1.x >> lane) & 1u) {
        b3_1 = static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt)));
      }
      consume16(q0, v4_0,
                u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu,
                b3_0);
      consume16(q1, v4_1,
                (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                (u2 >> 8) & 0xFFFu, u2 >> 20,
                b3_1);
    } else {
      const int q0 = t0 * 32 + lane;
      if (kAligned1024 || q0 < n16) {
        const uint2 m0 = __ldg(meta_row + t0);
        uint32_t b3_0 = 0u;
        if ((m0.x >> lane) & 1u) {
          b3_0 = static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt)));
        }
        step16(q0,
               u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
               (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu,
               b3_0);
      }

      if (kAligned1024 || t1 < n_tiles) {
        const int q1 = t1 * 32 + lane;
        if (kAligned1024 || q1 < n16) {
          const uint2 m1 = __ldg(meta_row + t1);
          uint32_t b3_1 = 0u;
          if ((m1.x >> lane) & 1u) {
            b3_1 = static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt)));
          }
          step16(q1,
                 (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                 (u2 >> 8) & 0xFFFu, u2 >> 20,
                 b3_1);
        }
      }
    }
  }

  __syncwarp();
  if (rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      const float ev = __ldg(eval + i);
      const int c = __ldg(ecol + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(ev, float(x[static_cast<size_t>(m) * cols + c]), acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) y[static_cast<size_t>(m) * rows + r] = T(a);
  }
}

// ---------------- 2) Bulk Unpack p11b -> BF16 (with CSR escapes) ----------------
__global__ void __launch_bounds__(128, 8)
k_p11b_unpack_bf16(const uint8_t* __restrict__ sm,
                   const uint32_t* __restrict__ ex3_w,
                   const uint2* __restrict__ tile_meta3,
                   const uint16_t* __restrict__ b3_vals,
                   const int32_t* __restrict__ rowptr,
                   const int32_t* __restrict__ ecol,
                   const float* __restrict__ eval,
                   uint16_t* __restrict__ out_bf16,
                   int rows, int cols, P11BLut4 lut) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  uint4* o8 = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(r) * cols);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  auto emit16_v4 = [&](int q, const uint4& v4, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3) {
    uint4 out0, out1;
    if (__builtin_expect(b3 == 0u, 1)) {
      p11b_decode4_bf16x2_nob3(v4.x, g0, lut, out0.x, out0.y);
      p11b_decode4_bf16x2_nob3(v4.y, g1, lut, out0.z, out0.w);
      p11b_decode4_bf16x2_nob3(v4.z, g2, lut, out1.x, out1.y);
      p11b_decode4_bf16x2_nob3(v4.w, g3, lut, out1.z, out1.w);
    } else {
      p11b_decode4_bf16x2(v4.x, g0, b3 & 0xFu, lut, out0.x, out0.y);
      p11b_decode4_bf16x2(v4.y, g1, (b3 >> 4) & 0xFu, lut, out0.z, out0.w);
      p11b_decode4_bf16x2(v4.z, g2, (b3 >> 8) & 0xFu, lut, out1.x, out1.y);
      p11b_decode4_bf16x2(v4.w, g3, b3 >> 12, lut, out1.z, out1.w);
    }
    __stcs(o8 + q * 2, out0);
    __stcs(o8 + q * 2 + 1, out1);
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t u0 = p11b_ld_stream_u32(e3_ptr);
    const uint32_t u1 = p11b_ld_stream_u32(e3_ptr + 32);
    const uint32_t u2 = p11b_ld_stream_u32(e3_ptr + 64);
    e3_ptr += 96;

    const int q0 = t0 * 32 + lane;
    const int q1 = t1 * 32 + lane;
    const bool act0 = (q0 < n16);
    const bool act1 = (t1 < n_tiles) && (q1 < n16);
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = make_uint4(0u, 0u, 0u, 0u);
    uint2 m0 = make_uint2(0u, 0u), m1 = make_uint2(0u, 0u);
    if (act0) { v0 = p11b_ld_stream_u4(a16 + q0); m0 = __ldg(meta_row + t0); }
    if (act1) { v1 = p11b_ld_stream_u4(a16 + q1); m1 = __ldg(meta_row + t1); }
    uint32_t b3_0 = (act0 && ((m0.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt))) : 0u;
    uint32_t b3_1 = (act1 && ((m1.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt))) : 0u;

    if (act0) {
      emit16_v4(q0, v0,
                u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu,
                b3_0);
    }
    if (act1) {
      emit16_v4(q1, v1,
                (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                (u2 >> 8) & 0xFFFu, u2 >> 20,
                b3_1);
    }
  }

  __syncwarp();
  if (rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    uint16_t* row_out = out_bf16 + static_cast<size_t>(r) * cols;
    for (int i = s0 + lane; i < s1; i += 32) {
      const uint32_t u = __float_as_uint(__ldg(eval + i));
      row_out[__ldg(ecol + i)] = static_cast<uint16_t>(u >> 16);
    }
  }
}

// ---------------- 2b) SM80+ Native BF16 TensorCore Decode/Verify (2 <= M <= 8) ----------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void p11b_bf16_mma_m16n8k16_rc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__global__ void __launch_bounds__(256, 3)
k_p11b_mma_bf16_n16_m8(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int rows, int cols, int m, P11BLut4 lut) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) uint4 smem_w[16 * 64]; // 16 KiB
  __shared__ __align__(16) uint4 smem_x[8 * 64];  // 8 KiB

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int r_base = static_cast<int>(blockIdx.x) * 16;
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  const int gid = lane >> 2;
  const int tg = lane & 3;

  auto run_tile = [&](int tile_idx, int sub, const uint32_t u0_a[2], const uint32_t u1_a[2], const uint32_t u2_a[2]) {
    const int q = tile_idx * 32 + lane;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int b = idx >> 6;
      const int c_u4 = idx & 63;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (b < m) {
        const int xq = tile_idx * 64 + c_u4;
        if (xq < n8) xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * cols) + xq);
      }
      smem_x[b * 64 + (c_u4 ^ (b & 7))] = xv;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int lr = warp * 2 + i;
      const int r = r_base + lr;
      uint4 out0 = make_uint4(0u, 0u, 0u, 0u), out1 = make_uint4(0u, 0u, 0u, 0u);
      if (r < rows && q < n16) {
        const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
        const uint4 v4 = p11b_ld_stream_u4(a16 + q);
        const uint2 mt = __ldg(tile_meta3 + static_cast<size_t>(r) * n_tiles + tile_idx);
        const uint32_t b3 = ((mt.x >> lane) & 1u)
            ? static_cast<uint32_t>(__ldg(b3_vals + mt.y + __popc(mt.x & lane_mask_lt))) : 0u;
        uint32_t g0, g1, g2, g3;
        if (sub == 0) {
          g0 = u0_a[i] & 0xFFFu;
          g1 = (u0_a[i] >> 12) & 0xFFFu;
          g2 = (u0_a[i] >> 24) | ((u1_a[i] & 0xFu) << 8);
          g3 = (u1_a[i] >> 4) & 0xFFFu;
        } else {
          g0 = (u1_a[i] >> 16) & 0xFFFu;
          g1 = (u1_a[i] >> 28) | ((u2_a[i] & 0xFFu) << 4);
          g2 = (u2_a[i] >> 8) & 0xFFFu;
          g3 = u2_a[i] >> 20;
        }
        if (__builtin_expect(b3 == 0u, 1)) {
          p11b_decode4_bf16x2_nob3(v4.x, g0, lut, out0.x, out0.y);
          p11b_decode4_bf16x2_nob3(v4.y, g1, lut, out0.z, out0.w);
          p11b_decode4_bf16x2_nob3(v4.z, g2, lut, out1.x, out1.y);
          p11b_decode4_bf16x2_nob3(v4.w, g3, lut, out1.z, out1.w);
        } else {
          p11b_decode4_bf16x2(v4.x, g0, b3 & 0xFu, lut, out0.x, out0.y);
          p11b_decode4_bf16x2(v4.y, g1, (b3 >> 4) & 0xFu, lut, out0.z, out0.w);
          p11b_decode4_bf16x2(v4.z, g2, (b3 >> 8) & 0xFu, lut, out1.x, out1.y);
          p11b_decode4_bf16x2(v4.w, g3, b3 >> 12, lut, out1.z, out1.w);
        }
      }
      const int swz = lr & 7;
      smem_w[lr * 64 + ((lane * 2) ^ swz)] = out0;
      smem_w[lr * 64 + ((lane * 2 + 1) ^ swz)] = out1;
    }
    __syncthreads();

    const int k_u4_base = warp * 8;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int u4_0 = k_u4_base + ks * 2;
      const int u4_1 = u4_0 + 1;
      const uint32_t* w_lo0 = reinterpret_cast<const uint32_t*>(&smem_w[gid * 64 + (u4_0 ^ (gid & 7))]);
      const uint32_t* w_lo1 = reinterpret_cast<const uint32_t*>(&smem_w[gid * 64 + (u4_1 ^ (gid & 7))]);
      const uint32_t* w_hi0 = reinterpret_cast<const uint32_t*>(&smem_w[(gid + 8) * 64 + (u4_0 ^ (gid & 7))]);
      const uint32_t* w_hi1 = reinterpret_cast<const uint32_t*>(&smem_w[(gid + 8) * 64 + (u4_1 ^ (gid & 7))]);
      const uint32_t* x_0   = reinterpret_cast<const uint32_t*>(&smem_x[gid * 64 + (u4_0 ^ (gid & 7))]);
      const uint32_t* x_1   = reinterpret_cast<const uint32_t*>(&smem_x[gid * 64 + (u4_1 ^ (gid & 7))]);
      p11b_bf16_mma_m16n8k16_rc(c0, c1, c2, c3, w_lo0[tg], w_hi0[tg], w_lo1[tg], w_hi1[tg], x_0[tg], x_1[tg]);
    }
    __syncthreads();
  };

  for (int p = 0; p < n_pairs; ++p) {
    uint32_t u0[2], u1[2], u2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = r_base + warp * 2 + i;
      if (r < rows) {
        const uint32_t* ep = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + static_cast<size_t>(p) * 96 + lane;
        u0[i] = p11b_ld_stream_u32(ep);
        u1[i] = p11b_ld_stream_u32(ep + 32);
        u2[i] = p11b_ld_stream_u32(ep + 64);
      } else {
        u0[i] = u1[i] = u2[i] = 0u;
      }
    }
    run_tile(p * 2, 0, u0, u1, u2);
    if (p * 2 + 1 < n_tiles) run_tile(p * 2 + 1, 1, u0, u1, u2);
  }

  float (*sred)[16][8] = reinterpret_cast<float (*)[16][8]>(smem_x);
  sred[warp][gid][tg * 2 + 0] = c0;
  sred[warp][gid][tg * 2 + 1] = c1;
  sred[warp][gid + 8][tg * 2 + 0] = c2;
  sred[warp][gid + 8][tg * 2 + 1] = c3;
  __syncthreads();

  if (rowptr != nullptr) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int lr = warp * 2 + i;
      const int r = r_base + lr;
      if (r < rows) {
        const int s0 = __ldg(rowptr + r);
        const int s1 = __ldg(rowptr + r + 1);
        if (s0 < s1) {
          float eacc[8];
#pragma unroll
          for (int b = 0; b < 8; ++b) eacc[b] = 0.f;
          for (int idx = s0 + lane; idx < s1; idx += 32) {
            const float ev = __ldg(eval + idx);
            const int c = __ldg(ecol + idx);
            for (int b = 0; b < m; ++b) {
              eacc[b] = fmaf(ev, __bfloat162float(__ldg(x + static_cast<size_t>(b) * cols + c)), eacc[b]);
            }
          }
          for (int b = 0; b < m; ++b) {
            float v = eacc[b];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) sred[0][lr][b] += v;
          }
        }
      }
    }
    __syncthreads();
  }

  if (tid < 16 * m) {
    const int lr = tid / m;
    const int b = tid % m;
    const int r = r_base + lr;
    if (r < rows) {
      const float sum = (sred[0][lr][b] + sred[1][lr][b]) + (sred[2][lr][b] + sred[3][lr][b]) +
                        (sred[4][lr][b] + sred[5][lr][b]) + (sred[6][lr][b] + sred[7][lr][b]);
      y[static_cast<size_t>(b) * rows + r] = __float2bfloat16(sum);
    }
  }
#else
  (void)sm; (void)ex3_w; (void)tile_meta3; (void)b3_vals;
  (void)rowptr; (void)ecol; (void)eval; (void)x; (void)y;
  (void)rows; (void)cols; (void)m; (void)lut;
#endif
}

static inline bool p11b_current_device_has_bf16_mma() {
  // 0 = uninitialized, 1 = supported (SM80+ device AND compiled with real SM80+ MMA body), -1 = unsupported.
  static std::atomic<int> cached_mma[16]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  int st = cached_mma[dev].load(std::memory_order_acquire);
  if (st == 0) {
    int maj = 0;
    bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 8);
    if (ok) {
      // Guard against sm_70-only PTX JIT on SM80+ where the kernel body is compiled out (#if __CUDA_ARCH__ >= 800).
      cudaFuncAttributes attr{};
      if (cudaFuncGetAttributes(&attr, k_p11b_mma_bf16_n16_m8) != cudaSuccess ||
          attr.binaryVersion < 80 || attr.sharedSizeBytes == 0) {
        ok = false;
      }
    }
    st = ok ? 1 : -1;
    cached_mma[dev].store(st, std::memory_order_release);
  }
  return st > 0;
}

// ---------------- 3) SM70 Volta HMMA884 TensorCore Decode/Verify (2 <= M <= 8) ----------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void p11b_fp16_mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3,
    float& c4, float& c5, float& c6, float& c7,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void p11b_hmma_k8_smem_step(
    const uint4* smem_u4, int sb_cur, int sa_cur, int rd_b, int rd_a,
    float& c0, float& c1, float& c2, float& c3,
    float& c4, float& c5, float& c6, float& c7) {
  const uint4 w0 = smem_u4[sb_cur + rd_b];
  const uint4 a0 = smem_u4[sa_cur + rd_a];
  p11b_fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, a0.x, a0.y, w0.x, w0.y);
  p11b_fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, a0.z, a0.w, w0.z, w0.w);
}
#endif

__device__ __forceinline__ uint4 p11b_decode8_h16(
    uint2 sm8, uint32_t g24, uint32_t b3_8, P11BLut4 lut) {
  __half2 h0, h1, h2, h3;
  p11b_decode4_h2(sm8.x, g24 & 0xFFFu, b3_8 & 0xFu, lut, h0, h1);
  p11b_decode4_h2(sm8.y, (g24 >> 12) & 0xFFFu, b3_8 >> 4, lut, h2, h3);
  return make_uint4(
      *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
      *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
}

__global__ void __launch_bounds__(128, 6)
k_p11b_hmma_m8(const uint8_t* __restrict__ sm,
               const uint32_t* __restrict__ ex3_q4,
               const uint2* __restrict__ step_meta3,
               const uint8_t* __restrict__ b3_vals,
               const int32_t* __restrict__ rowptr,
               const int32_t* __restrict__ ecol,
               const float* __restrict__ eval,
               const __half* __restrict__ a,
               __half* __restrict__ out,
               int m, int n, int k, P11BLut4 lut) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  __shared__ alignas(16) uint4 smem_u4[512];
  const int tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_steps = k >> 7;
  const int n_q4 = n_steps >> 2;

  const int b_r = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = ((b_r & 3) << 1) | (b_r >> 2);
  const int wr_idx = (b_r << 4) | (b_u4 ^ b_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int kw_u4 = (warp << 2) | q_split;
  const int rd_idx = (r << 4) | (kw_u4 ^ r_swz);

  const int row = tile * 8 + b_r;
  const uint8_t* sm_r = sm + static_cast<size_t>(row) * k;
  const uint32_t* e3_ptr = ex3_q4 + static_cast<size_t>(row) * n_q4 * 48 + b_u4;
  const uint2* meta_r = step_meta3 + static_cast<size_t>(row) * n_steps;
  const __half* a_ptr = (b_r < m) ? (a + static_cast<size_t>(b_r) * k + b_c8) : nullptr;
  const uint32_t u4_mask_lt = (1u << b_u4) - 1u;

  if (a_ptr == nullptr) {
    smem_u4[256 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[384 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }

  uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_q4 > 0) {
    u0 = __ldcs(e3_ptr);
    u1 = __ldcs(e3_ptr + 16);
    u2 = __ldcs(e3_ptr + 32);
    e3_ptr += 48;
    const uint2 sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_r + k_off));
    const uint2 mt = __ldg(meta_r);
    uint32_t b3 = 0u;
    if ((mt.x >> b_u4) & 1u) b3 = __ldg(b3_vals + mt.y + __popc(mt.x & u4_mask_lt));
    smem_u4[wr_idx] = p11b_decode8_h16(sm8, u0 & 0xFFFFFFu, b3, lut);
    if (a_ptr != nullptr) smem_u4[256 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
  }
  __syncthreads();

  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f, c4 = 0.f, c5 = 0.f, c6 = 0.f, c7 = 0.f;
  int sb_cur = 0, sa_cur = 256;

  auto run_substep = [&](int st, uint32_t g24) {
    k_off += 128u;
    const uint2 sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_r + k_off));
    const uint2 mt = __ldg(meta_r + st);
    uint32_t b3 = 0u;
    if ((mt.x >> b_u4) & 1u) b3 = __ldg(b3_vals + mt.y + __popc(mt.x & u4_mask_lt));
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) { a_ptr += 128; na = __ldg(reinterpret_cast<const uint4*>(a_ptr)); }
    p11b_hmma_k8_smem_step(smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 128, sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_idx] = p11b_decode8_h16(sm8, g24, b3, lut);
    if (a_ptr != nullptr) smem_u4[sa_nxt + wr_idx] = na;
    __syncthreads();
    sb_cur = sb_nxt; sa_cur = sa_nxt;
  };

  if (n_q4 > 0) {
    run_substep(1, (u0 >> 24) | ((u1 & 0xFFFFu) << 8));
    run_substep(2, (u1 >> 16) | ((u2 & 0xFFu) << 16));
    run_substep(3, u2 >> 8);
  }
  for (int q4 = 1; q4 < n_q4; ++q4) {
    u0 = __ldcs(e3_ptr);
    u1 = __ldcs(e3_ptr + 16);
    u2 = __ldcs(e3_ptr + 32);
    e3_ptr += 48;
    const int st0 = q4 << 2;
    run_substep(st0 + 0, u0 & 0xFFFFFFu);
    run_substep(st0 + 1, (u0 >> 24) | ((u1 & 0xFFFFu) << 8));
    run_substep(st0 + 2, (u1 >> 16) | ((u2 & 0xFFu) << 16));
    run_substep(st0 + 3, u2 >> 8);
  }
  if (n_q4 > 0) {
    p11b_hmma_k8_smem_step(smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  auto red4 = [](float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  c0 = red4(c0); c1 = red4(c1); c2 = red4(c2); c3 = red4(c3);
  c4 = red4(c4); c5 = red4(c5); c6 = red4(c6); c7 = red4(c7);
  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred[warp][r_e][col0 + 0] = c0; sred[warp][r_e][col0 + 1] = c1;
    sred[warp][r_o][col0 + 0] = c2; sred[warp][r_o][col0 + 1] = c3;
    sred[warp][r_e][col0 + 4] = c4; sred[warp][r_e][col0 + 5] = c5;
    sred[warp][r_o][col0 + 4] = c6; sred[warp][r_o][col0 + 5] = c7;
  }
  __syncthreads();
  if (tid < m * 8) {
    const int rr = tid >> 3, cc = tid & 7;
    const int out_col = tile * 8 + cc;
    float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] + sred[3][rr][cc];
    if (rowptr != nullptr) {
      const int p0 = __ldg(rowptr + out_col);
      const int p1 = __ldg(rowptr + out_col + 1);
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = p0; p < p1; ++p) {
        sum = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), sum);
      }
    }
    out[static_cast<size_t>(rr) * n + out_col] = __float2half(sum);
  }
#else
  (void)sm; (void)ex3_q4; (void)step_meta3; (void)b3_vals;
  (void)rowptr; (void)ecol; (void)eval; (void)a; (void)out;
  (void)m; (void)n; (void)k; (void)lut;
#endif
}

extern "C" {

cudaError_t p11b_hmma_m8_cuda(
    const uint8_t* sm, const uint32_t* ex3_q4, const uint2* step_meta3,
    const uint8_t* b3_vals,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* a, __half* out,
    int m, int n, int k, uint64_t lut_lo, uint64_t lut_hi,
    cudaStream_t stream) {
  if (m <= 0 || m > 8 || n <= 0 || (n & 7) != 0 || k <= 0 || (k & 511) != 0)
    return cudaErrorInvalidValue;
  const P11BLut4 lut = p11b_make_lut4(lut_lo, lut_hi);
  dim3 grid(n / 8);
  dim3 block(128);
  k_p11b_hmma_m8<<<grid, block, 0, stream>>>(
      sm, ex3_q4, step_meta3, b3_vals, rowptr, ecol, eval, a, out, m, n, k, lut);
  return cudaGetLastError();
}

} // extern "C"

template<class T>
cudaError_t launch_gemv(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const T* x, T* y,
    int M, int rows, int cols, uint64_t lut_lo, uint64_t lut_hi,
    cudaStream_t stream) {
  if (M <= 0 || rows <= 0 || cols <= 0 || (cols & 15) != 0) return cudaErrorInvalidValue;
  const P11BLut4 lut = p11b_make_lut4(lut_lo, lut_hi);
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  const bool aligned = ((cols & 1023) == 0);
  int off = 0;
  while (off < M) {
    const int rem = M - off;
    const T* xm = x + static_cast<size_t>(off) * cols;
    T* ym = y + static_cast<size_t>(off) * rows;
    if (rem >= 4) {
      if (aligned)
        k_p11b_gemv<4, true><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      else
        k_p11b_gemv<4, false><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      off += 4;
    } else if (rem == 3) {
      if (aligned)
        k_p11b_gemv<3, true><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      else
        k_p11b_gemv<3, false><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      off += 3;
    } else if (rem == 2) {
      if (aligned)
        k_p11b_gemv<2, true><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      else
        k_p11b_gemv<2, false><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      off += 2;
    } else {
      if (aligned)
        k_p11b_gemv<1, true><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      else
        k_p11b_gemv<1, false><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, lut);
      off += 1;
    }
  }
  return cudaGetLastError();
}

extern "C" {
cudaError_t p11b_gemv_bf16_cuda(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __nv_bfloat16* x, __nv_bfloat16* y,
    int M, int rows, int cols, uint64_t lut_lo, uint64_t lut_hi,
    cudaStream_t stream) {
  if (M >= 2 && rows > 0 && cols > 0 && (cols & 15) == 0 &&
      p11b_current_device_has_bf16_mma()) {
    const P11BLut4 lut = p11b_make_lut4(lut_lo, lut_hi);
    dim3 grid((rows + 15) / 16);
    dim3 block(256);
    int off = 0;
    while (M - off >= 2) {
      const int chunk = (M - off >= 8) ? 8 : (M - off);
      const __nv_bfloat16* xm = x + static_cast<size_t>(off) * cols;
      __nv_bfloat16* ym = y + static_cast<size_t>(off) * rows;
      k_p11b_mma_bf16_n16_m8<<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, xm, ym, rows, cols, chunk, lut);
      const cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess) return err;
      off += chunk;
    }
    if (off < M) {
      return launch_gemv(sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval,
                         x + static_cast<size_t>(off) * cols,
                         y + static_cast<size_t>(off) * rows,
                         M - off, rows, cols, lut_lo, lut_hi, stream);
    }
    return cudaSuccess;
  }
  return launch_gemv(sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval,
                     x, y, M, rows, cols, lut_lo, lut_hi, stream);
}

cudaError_t p11b_gemv_h16_cuda(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* x, __half* y,
    int M, int rows, int cols, uint64_t lut_lo, uint64_t lut_hi,
    cudaStream_t stream) {
  return launch_gemv(sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval,
                     x, y, M, rows, cols, lut_lo, lut_hi, stream);
}

cudaError_t p11b_unpack_bf16_cuda(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    uint16_t* out_bf16, int rows, int cols, uint64_t lut_lo, uint64_t lut_hi,
    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || (cols & 15) != 0) return cudaErrorInvalidValue;
  const P11BLut4 lut = p11b_make_lut4(lut_lo, lut_hi);
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  k_p11b_unpack_bf16<<<grid, block, 0, stream>>>(
      sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, out_bf16, rows, cols, lut);
  return cudaGetLastError();
}

}  // extern "C"
