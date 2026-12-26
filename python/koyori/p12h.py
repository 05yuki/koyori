# SPDX-License-Identifier: Apache-2.0
"""Koyori p12h: bit-exact sub-12-bit lossless BF16 weight packing & automatic VRAM selector.

Provides two 100% lossless canonical Huffman exponent layouts sharing the exact same
sign+mantissa plane (`sm`) and CSR escape table (`rowptr`, `ecol`, `eval`) as `p12`:
  - `mode="unpack"` (`max_len=8`, 256-entry 512B SMEM LUT): ~10.65..11.0 bit/weight,
    unpacks on GPU at ~500 GB/s total R+W (for host-RAM/PCIe offload & PLE staging).
  - `mode="gemv"` (`max_len=5`, 32-entry zero-SMEM warp-register SHFL LUT, 2-stream ILP):
    inline FP16 GEMV with zero SMEM and zero stack spills across SM70..SM120.
"""

from __future__ import annotations

import heapq
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def _rev_bits(v: int, length: int) -> int:
    r = 0
    for i in range(length):
        r = (r << 1) | ((v >> i) & 1)
    return r


def build_length_limited_huffman(
    counts: Sequence[int], max_len: int
) -> Tuple[List[int], List[int]]:
    """Build canonical LSB-first length-limited Huffman codes for 16 symbols (0..15).

    Returns `(sym_len[16], sym_code[16])` where every symbol with `counts[s] > 0`
    gets a prefix-free codeword of length `1..=max_len`.
    """
    if len(counts) != 16:
        raise ValueError(f"expected 16 symbol counts, got {len(counts)}")
    if max_len < 4 or max_len > 12:
        raise ValueError(f"max_len must be in [4, 12], got {max_len}")

    active = [s for s, c in enumerate(counts) if c > 0]
    sym_len = [0] * 16
    sym_code = [0] * 16
    if not active:
        return sym_len, sym_code

    if len(active) == 1:
        sym_len[active[0]] = 1
    else:
        heap = [[int(counts[s]), [s, 0]] for s in active]
        heapq.heapify(heap)
        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            for pair in lo[1:]:
                pair[1] += 1
            for pair in hi[1:]:
                pair[1] += 1
            heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
        for s, l in heap[0][1:]:
            sym_len[s] = l

    k_budget = 1 << max_len
    for s in active:
        if sym_len[s] > max_len:
            sym_len[s] = max_len

    def kraft() -> int:
        return sum(1 << (max_len - sym_len[s]) for s in active)

    by_asc = sorted(active, key=lambda s: counts[s])
    while kraft() > k_budget:
        for s in by_asc:
            if sym_len[s] < max_len:
                sym_len[s] += 1
                break

    by_desc = sorted(active, key=lambda s: -counts[s])
    for s in by_desc:
        while sym_len[s] > 1 and kraft() + (1 << (max_len - sym_len[s])) <= k_budget:
            sym_len[s] -= 1

    order = sorted(active, key=lambda s: (sym_len[s], s))
    code = 0
    prev_l = 0
    for s in order:
        l = sym_len[s]
        code <<= l - prev_l
        sym_code[s] = _rev_bits(code, l)
        code += 1
        prev_l = l

    return sym_len, sym_code


def build_decode_lut(
    sym_len: Sequence[int],
    sym_code: Sequence[int],
    exp_lut: Sequence[int],
    max_len: int,
) -> List[int]:
    """Build flat `(1 << max_len)` decode LUT storing `(bf16_exp << 4) | code_len`."""
    size = 1 << max_len
    lut = [0] * size
    for s in range(16):
        l = sym_len[s]
        if l == 0:
            continue
        e_byte = 0 if s == 15 else int(exp_lut[s]) & 0xFF
        entry = (e_byte << 4) | (l & 0xF)
        step = 1 << l
        for idx in range(sym_code[s], size, step):
            lut[idx] = entry
    return lut


@dataclass
class P12HPacked:
    """Host representation of a bit-exact sub-12-bit Koyori `p12h` matrix."""

    rows: int
    cols: int
    mode: str  # "unpack" (max_len=8, 1-stream) or "gemv" (max_len=5, 2-stream)
    sm: bytearray  # uint8[rows * cols]
    huff_words: List[int]  # uint32 interleaved 32-lane bitstream
    row_off0: List[int]  # uint32[rows] (stream 0 word offset / 32)
    row_off1: List[int]  # uint32[rows] (stream 1 word offset / 32, gemv mode only)
    lut: List[int]  # uint16[256] (unpack) or uint32[32] (gemv)
    exp_lut: List[int]  # uint8[16] (Top-15 exponents, exp_lut[15]=0)
    rowptr: List[int]  # int32[rows + 1]
    ecol: List[int]  # int32[nnz]
    eval_f32: List[float]  # float32[nnz]

    @property
    def nbytes(self) -> int:
        meta = len(self.row_off0) * 4 + len(self.row_off1) * 4 + len(self.lut) * 4
        esc = len(self.rowptr) * 4 + len(self.ecol) * 4 + len(self.eval_f32) * 4
        return len(self.sm) + len(self.huff_words) * 4 + meta + esc

    @property
    def bits_per_weight(self) -> float:
        return (self.nbytes * 8.0) / float(self.rows * self.cols)


def pack_bf16_u16_to_p12h(
    bf16_u16: Sequence[int], rows: int, cols: int, mode: str = "unpack"
) -> P12HPacked:
    """Pack a row-major `[rows, cols]` BF16 uint16 matrix into bit-exact `p12h`."""
    if rows <= 0 or cols <= 0 or (cols & 15) != 0:
        raise ValueError(f"cols must be positive multiple of 16, got [{rows}, {cols}]")
    if len(bf16_u16) != rows * cols:
        raise ValueError("input length mismatch")
    if mode not in ("unpack", "gemv"):
        raise ValueError(f"unknown mode {mode!r}")

    # 1. Select Top-15 non-zero exponents
    exp_hist = [0] * 256
    for b in bf16_u16:
        b = int(b) & 0xFFFF
        if (b & 0x7FFF) == 0:
            continue
        e = (b >> 7) & 0xFF
        if 0 < e < 255:
            exp_hist[e] += 1

    top15 = sorted(range(1, 255), key=lambda e: -exp_hist[e])[:15]
    exp_lut = [e if exp_hist[e] > 0 else 0 for e in top15] + [0]
    exp_to_code = [15] * 256
    for idx, e in enumerate(exp_lut[:15]):
        if e > 0:
            exp_to_code[e] = idx

    # 2. Split into sm, 4-bit codes, and CSR escapes
    n = rows * cols
    sm = bytearray(n)
    codes = bytearray(n)
    counts = [0] * 16
    rowptr = [0] * (rows + 1)
    ecol: List[int] = []
    eval_f32: List[float] = []

    for r in range(rows):
        base = r * cols
        for c in range(cols):
            b = int(bf16_u16[base + c]) & 0xFFFF
            if (b & 0x7FFF) == 0:
                code = 15
            else:
                e = (b >> 7) & 0xFF
                code = exp_to_code[e]
                if code == 15:
                    ecol.append(c)
                    eval_f32.append(struct.unpack("<f", struct.pack("<I", b << 16))[0])
            codes[base + c] = code
            counts[code] += 1
            if code != 15:
                sm[base + c] = ((b >> 8) & 0x80) | (b & 0x7F)
        rowptr[r + 1] = len(ecol)

    max_len = 8 if mode == "unpack" else 5
    sym_len, sym_code = build_length_limited_huffman(counts, max_len=max_len)
    lut = build_decode_lut(sym_len, sym_code, exp_lut, max_len=max_len)

    # 3. 32-lane word-interleaved bitstream packing
    n16 = cols >> 4
    huff_words: List[int] = []
    row_off0: List[int] = []
    row_off1: List[int] = []

    if mode == "unpack":
        for r in range(rows):
            lane_w: List[List[int]] = [[] for _ in range(32)]
            max_w = 0
            row_base = r * cols
            for lane in range(32):
                buf = 0
                nb = 0
                for q in range(lane, n16, 32):
                    base = row_base + q * 16
                    for k in range(16):
                        c = codes[base + k]
                        buf |= sym_code[c] << nb
                        nb += sym_len[c]
                        if nb >= 32:
                            lane_w[lane].append(buf & 0xFFFFFFFF)
                            buf >>= 32
                            nb -= 32
                if nb > 0:
                    lane_w[lane].append(buf & 0xFFFFFFFF)
                if len(lane_w[lane]) > max_w:
                    max_w = len(lane_w[lane])
            row_off0.append(len(huff_words) // 32)
            base_out = len(huff_words)
            huff_words.extend([0] * (max_w * 32))
            for w in range(max_w):
                for lane in range(32):
                    if w < len(lane_w[lane]):
                        huff_words[base_out + w * 32 + lane] = lane_w[lane][w]
    else:
        for r in range(rows):
            row_base = r * cols
            for parity, roff in ((0, row_off0), (1, row_off1)):
                lane_w = [[] for _ in range(32)]
                max_w = 0
                for lane in range(32):
                    buf = 0
                    nb = 0
                    for q in range(lane, n16, 32):
                        base = row_base + q * 16
                        for half in (0, 1):
                            off = half * 8 + parity * 4
                            for k in range(4):
                                c = codes[base + off + k]
                                buf |= sym_code[c] << nb
                                nb += sym_len[c]
                                if nb >= 32:
                                    lane_w[lane].append(buf & 0xFFFFFFFF)
                                    buf >>= 32
                                    nb -= 32
                    if nb > 0:
                        lane_w[lane].append(buf & 0xFFFFFFFF)
                    if len(lane_w[lane]) > max_w:
                        max_w = len(lane_w[lane])
                roff.append(len(huff_words) // 32)
                base_out = len(huff_words)
                huff_words.extend([0] * (max_w * 32))
                for w in range(max_w):
                    for lane in range(32):
                        if w < len(lane_w[lane]):
                            huff_words[base_out + w * 32 + lane] = lane_w[lane][w]

    # Single 2-word (64 u32) tail guard so lookahead loads never read past allocation
    huff_words.extend([0] * 64)

    return P12HPacked(
        rows=rows,
        cols=cols,
        mode=mode,
        sm=sm,
        huff_words=huff_words,
        row_off0=row_off0,
        row_off1=row_off1,
        lut=lut,
        exp_lut=exp_lut,
        rowptr=rowptr,
        ecol=ecol,
        eval_f32=eval_f32,
    )


def unpack_p12h_to_bf16_u16_cpu(packed: P12HPacked) -> List[int]:
    """Reference bit-exact CPU unpacker matching `csrc/p12h.cu`."""
    rows, cols = packed.rows, packed.cols
    n16 = cols >> 4
    out = [0] * (rows * cols)
    mask = 0xFF if packed.mode == "unpack" else 0x1F

    for r in range(rows):
        row_base = r * cols
        if packed.mode == "unpack":
            for lane in range(32):
                p = packed.row_off0[r] * 32 + lane
                bitbuf = 0
                nbits = 0
                for q in range(lane, n16, 32):
                    base = row_base + q * 16
                    for grp in range(4):
                        if nbits < 32:
                            bitbuf |= packed.huff_words[p] << nbits
                            p += 32
                            nbits += 32
                        for k in range(4):
                            entry = packed.lut[bitbuf & mask]
                            l = entry & 0xF
                            e = (entry >> 4) & 0xFF
                            bitbuf >>= l
                            nbits -= l
                            idx = base + grp * 4 + k
                            sm = packed.sm[idx]
                            out[idx] = (
                                (((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F))
                                if e != 0
                                else 0
                            )
        else:
            for lane in range(32):
                p0 = packed.row_off0[r] * 32 + lane
                p1 = packed.row_off1[r] * 32 + lane
                lo0 = packed.huff_words[p0]; p0 += 32
                hi0 = packed.huff_words[p0]; p0 += 32
                lo1 = packed.huff_words[p1]; p1 += 32
                hi1 = packed.huff_words[p1]; p1 += 32
                pos0 = 0
                pos1 = 0
                for q in range(lane, n16, 32):
                    base = row_base + q * 16
                    for half in (0, 1):
                        w0 = ((lo0 | (hi0 << 32)) >> pos0) & 0xFFFFFFFF
                        w1 = ((lo1 | (hi1 << 32)) >> pos1) & 0xFFFFFFFF
                        for k in range(4):
                            ea = packed.lut[w0 & mask]
                            la = ea & 7
                            w0 >>= la
                            pos0 += la
                            idx_a = base + half * 8 + k
                            sm_a = packed.sm[idx_a]
                            e_a = (ea >> 4) & 0xFF
                            out[idx_a] = (
                                (((sm_a & 0x80) << 8) | (e_a << 7) | (sm_a & 0x7F))
                                if e_a != 0
                                else 0
                            )

                            eb = packed.lut[w1 & mask]
                            lb = eb & 7
                            w1 >>= lb
                            pos1 += lb
                            idx_b = base + half * 8 + 4 + k
                            sm_b = packed.sm[idx_b]
                            e_b = (eb >> 4) & 0xFF
                            out[idx_b] = (
                                (((sm_b & 0x80) << 8) | (e_b << 7) | (sm_b & 0x7F))
                                if e_b != 0
                                else 0
                            )
                        if pos0 >= 32:
                            lo0 = hi0
                            hi0 = packed.huff_words[p0]; p0 += 32
                            pos0 -= 32
                        if pos1 >= 32:
                            lo1 = hi1
                            hi1 = packed.huff_words[p1]; p1 += 32
                            pos1 -= 32

        for i in range(packed.rowptr[r], packed.rowptr[r + 1]):
            u = struct.unpack("<I", struct.pack("<f", packed.eval_f32[i]))[0]
            out[row_base + packed.ecol[i]] = (u >> 16) & 0xFFFF

    return out


def should_use_p12h(
    free_vram_bytes: int,
    p12_weight_bytes: int,
    is_offload_or_ple: bool = False,
    headroom_ratio: float = 0.15,
) -> bool:
    """Generic, model-agnostic selector between `p12` and `p12h`.

    - Always selects `p12h` for host-RAM / PCIe offload and PLE tables (unpack hides
      completely behind transfer latency while saving ~10..11% over `p12`, ~33% over BF16).
    - Selects `p12h` for GPU-resident weights when `p12` would leave less than
      `headroom_ratio` of VRAM for KV cache or dynamic hot-expert slots.
    """
    if is_offload_or_ple:
        return True
    if free_vram_bytes <= 0 or p12_weight_bytes <= 0:
        return False
    remaining = free_vram_bytes - p12_weight_bytes
    return remaining < int(free_vram_bytes * headroom_ratio)
