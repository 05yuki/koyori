"""Native Apple Silicon (Metal) p11b kernels via ``torch.mps.compile_shader``.

Zero external dependencies beyond PyTorch on macOS MPS. Provides:
  - ``mps_unpack_bf16``: bit-exact BF16 weight reconstruction (including CSR escapes)
  - ``mps_gemv_bf16``: fused p11b decode GEMV (``M = 1..8``, SIMD-group 32-wide)
"""
from __future__ import annotations

import torch

_MPS_LIB = None
_MPS_TRIED = False

_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;

inline ushort fp32_to_bf16_rne(float f) {
    uint u = as_type<uint>(f);
    uint rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)((u + rounding) >> 16);
}

inline float bf16_to_fp32(ushort h) {
    return as_type<float>(((uint)h) << 16);
}

inline ushort decode_p11b_u16(uchar sm, uchar code, thread const uchar* lut) {
    if (code == 15) return (ushort)0;
    ushort exp = (ushort)lut[code];
    ushort sign = (ushort)(sm & 0x80u) << 8;
    ushort mant = (ushort)(sm & 0x7Fu);
    return (ushort)(sign | (exp << 7) | mant);
}

inline ulong codes16(device const uint* words, device const uint2* meta,
                     device const ushort* masks, uint row, uint q, uint cols) {
    uint tiles = (cols+511u)/512u;
    uint t = q/32u, lane = q%32u;
    uint2 m = meta[row*tiles+t];
    uint mask = 1u << lane;
    uint high = (m.x & mask) ? masks[m.y + popcount(m.x & (mask-1u))] : 0u;
    uint i = (row*((tiles+1u)/2u)+t/2u)*96u+lane;
    ulong mid = words[i+32u];
    ulong low = (t&1u) ? (mid>>16) | (ulong(words[i+64u])<<16)
                       : words[i] | ((mid & 65535ul)<<32);
    return low | (ulong(high)<<48);
}

inline uchar code_at(ulong bits, uint j) {
    return uchar(((bits>>(3*j))&7ul) | (((bits>>(48+j))&1ul)<<3));
}

kernel void p11b_unpack_vec16(
    device const uchar4* sm4    [[buffer(0)]],
    device const uint* words    [[buffer(1)]],
    device const uchar*  exp_lut [[buffer(2)]],
    device ushort4*      out4   [[buffer(3)]],
    constant uint&       n16    [[buffer(4)]],
    device const uint2* meta [[buffer(5)]],
    device const ushort* masks [[buffer(6)]],
    constant uint& cols [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n16) return;
    uchar lut[16];
    for (uint i = 0; i < 16; ++i) lut[i] = exp_lut[i];

    ulong bits = codes16(words, meta, masks, tid/(cols/16), tid%(cols/16), cols);
    uint base4 = tid * 4u;
    for (uint g = 0; g < 4u; ++g) {
        uchar4 s = sm4[base4 + g];

        ushort4 o;
        o.x = decode_p11b_u16(s.x, code_at(bits, 4*g+0), lut);
        o.y = decode_p11b_u16(s.y, code_at(bits, 4*g+1),    lut);
        o.z = decode_p11b_u16(s.z, code_at(bits, 4*g+2), lut);
        o.w = decode_p11b_u16(s.w, code_at(bits, 4*g+3),    lut);
        out4[base4 + g] = o;
    }
}

// 1 thread per row applies sparse CSR escapes.
kernel void p11b_apply_escapes(
    device const int*   rowptr [[buffer(0)]],
    device const int*   ecol   [[buffer(1)]],
    device const float* eval   [[buffer(2)]],
    device ushort*      out    [[buffer(3)]],
    constant uint&      rows   [[buffer(4)]],
    constant uint&      cols   [[buffer(5)]],
    uint r [[thread_position_in_grid]])
{
    if (r >= rows) return;
    int start = rowptr[r];
    int end   = rowptr[r + 1];
    ulong row_off = (ulong)r * (ulong)cols;
    for (int i = start; i < end; ++i) {
        out[row_off + (ulong)ecol[i]] = fp32_to_bf16_rne(eval[i]);
    }
}

// Fused decode GEMV: 1 SIMD-group (32 threads) per output row, 4 rows per threadgroup (128 threads).
// Grid: threads = (rows * 32, M, 1), group_size = (128, 1, 1).
kernel void p11b_gemv_bf16(
    device const uchar4* sm4     [[buffer(0)]],
    device const uint* words     [[buffer(1)]],
    device const uchar*  exp_lut [[buffer(2)]],
    device const int*    rowptr  [[buffer(3)]],
    device const int*    ecol    [[buffer(4)]],
    device const float*  eval    [[buffer(5)]],
    device const ushort4* x4     [[buffer(6)]],
    device ushort*       y       [[buffer(7)]],
    constant uint&       rows    [[buffer(8)]],
    constant uint&       cols    [[buffer(9)]],
    constant uint&       has_esc [[buffer(10)]],
    device const uint2* meta [[buffer(11)]],
    device const ushort* masks [[buffer(12)]],
    uint2 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint r = gid.x >> 5;
    uint m = gid.y;
    if (r >= rows) return;

    uchar lut[16];
    for (uint i = 0; i < 16; ++i) lut[i] = exp_lut[i];

    uint k4 = cols >> 2;
    ulong w_base4 = (ulong)r * (ulong)k4;
    ulong x_base4 = (ulong)m * (ulong)k4;

    float acc = 0.0f;
    for (uint q=lane; q<cols/16; q+=32) {
        ulong bits = codes16(words, meta, masks, r, q, cols);
        for (uint g=0; g<4; ++g) {
            uchar4 s = sm4[w_base4+4*q+g];
            ushort4 xv = x4[x_base4+4*q+g];
            for (uint j=0; j<4; ++j) {
                ushort w = decode_p11b_u16(s[j], code_at(bits, 4*g+j), lut);
                acc = fma(bf16_to_fp32(w), bf16_to_fp32(xv[j]), acc);
            }
        }
    }
    acc = simd_sum(acc);

    if (lane == 0u) {
        if (has_esc != 0u) {
            device const ushort* x_row = (device const ushort*)(x4 + x_base4);
            int start = rowptr[r];
            int end   = rowptr[r + 1];
            for (int i = start; i < end; ++i) {
                acc = fma(eval[i], bf16_to_fp32(x_row[ecol[i]]), acc);
            }
        }
        y[(ulong)m * (ulong)rows + (ulong)r] = fp32_to_bf16_rne(acc);
    }
}
"""


def get_mps_lib():
    global _MPS_LIB, _MPS_TRIED
    if _MPS_TRIED:
        return _MPS_LIB
    _MPS_TRIED = True
    if not (hasattr(torch, "mps") and hasattr(torch.mps, "compile_shader") and torch.backends.mps.is_available()):
        return None
    try:
        _MPS_LIB = torch.mps.compile_shader(_METAL_SRC)
    except Exception:
        _MPS_LIB = None
    return _MPS_LIB


def mps_unpack_bf16(
    sm: torch.Tensor,
    words: torch.Tensor,
    meta: torch.Tensor,
    masks: torch.Tensor,
    exp_lut: torch.Tensor,
    rowptr: torch.Tensor,
    ecol: torch.Tensor,
    eval_fp32: torch.Tensor,
) -> torch.Tensor | None:
    lib = get_mps_lib()
    if lib is None:
        return None
    n, k = sm.shape
    if (n * k) % 16 != 0:
        return None
    out = torch.empty((n, k), dtype=torch.bfloat16, device=sm.device)
    n16 = (n * k) // 16
    lib.p11b_unpack_vec16(
        sm.contiguous(),
        words.contiguous(),
        exp_lut.contiguous(),
        out,
        n16,
        meta, masks, k,
        threads=n16,
    )
    if ecol.numel() > 0:
        lib.p11b_apply_escapes(
            rowptr.contiguous(),
            ecol.contiguous(),
            eval_fp32.contiguous(),
            out,
            n,
            k,
            threads=n,
        )
    return out


def mps_gemv_bf16(
    x2d: torch.Tensor,
    sm: torch.Tensor,
    words: torch.Tensor,
    meta: torch.Tensor,
    masks: torch.Tensor,
    exp_lut: torch.Tensor,
    rowptr: torch.Tensor,
    ecol: torch.Tensor,
    eval_fp32: torch.Tensor,
    has_esc: bool,
) -> torch.Tensor | None:
    lib = get_mps_lib()
    if lib is None:
        return None
    m = x2d.shape[0]
    rows, cols = sm.shape
    if cols % 16 != 0:
        return None
    out = torch.empty((m, rows), dtype=torch.bfloat16, device=x2d.device)
    x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
    # Pass dummy 1-element buffers when there are no escapes so Metal bindings stay valid.
    rp = rowptr
    ec = ecol if has_esc else rowptr
    ev = eval_fp32 if has_esc else rowptr
    threads_x = ((rows + 3) // 4) * 128
    lib.p11b_gemv_bf16(
        sm,
        words,
        exp_lut,
        rp,
        ec,
        ev,
        x_c,
        out,
        rows,
        cols,
        1 if has_esc else 0,
        meta, masks,
        threads=(threads_x, m, 1),
        group_size=(128, 1, 1),
    )
    return out
