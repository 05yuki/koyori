# SPDX-License-Identifier: Apache-2.0
"""Koyori p11b: 100% parallel bit-plane split-plane lossless BF16 weight packer & reference unpacker.

Zero serial dependency, zero SMEM, zero SHFL: separates 4-bit Top-15 exponent codes into
  - `ex3_w`: dense 3-bit low plane (32 elems = 3 x uint32_t = 12B, 100% 128B coalesced)
  - `tile_meta3`: per-tile `(flag3_u32, base_off_u32)` for O(1) `__popc` sparse lookup
  - `b3_vals`: packed `uint16_t` bit[3] masks ONLY for ~17% of 16-elem lanes with code >= 8
Matches `csrc/p11b.cu` bit-for-bit across arbitrary `[rows, cols]` with `cols % 16 == 0`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class P11BPacked:
    rows: int
    cols: int
    sm: bytearray  # uint8[rows * cols]
    ex3_w: List[int]  # uint32[rows * n_pairs * 96]
    tile_meta3: List[Tuple[int, int]]  # (flag3, base_off) per [rows * n_tiles]
    b3_vals: List[int]  # uint16[nnz_b3]
    exp_lut: List[int]  # uint8[16] (Top-15 exponents, exp_lut[15]=0)
    rowptr: List[int]  # int32[rows + 1]
    ecol: List[int]  # int32[nnz_esc]
    eval_f32: List[float]  # float32[nnz_esc]

    @property
    def nbytes(self) -> int:
        esc = len(self.rowptr) * 4 + len(self.ecol) * 4 + len(self.eval_f32) * 4
        return (
            len(self.sm)
            + len(self.ex3_w) * 4
            + len(self.tile_meta3) * 8
            + len(self.b3_vals) * 2
            + 16
            + esc
        )

    @property
    def bits_per_weight(self) -> float:
        return (self.nbytes * 8.0) / float(self.rows * self.cols)


def pack_bf16_u16_to_p11b(bf16_u16: Sequence[int], rows: int, cols: int) -> P11BPacked:
    """Pack a row-major `[rows, cols]` BF16 uint16 matrix into bit-exact `p11b`."""
    if rows <= 0 or cols <= 0 or (cols & 15) != 0:
        raise ValueError(f"cols must be positive multiple of 16, got [{rows}, {cols}]")
    if len(bf16_u16) != rows * cols:
        raise ValueError("input length mismatch")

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

    n = rows * cols
    sm = bytearray(n)
    codes = bytearray(n)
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
            if code != 15:
                sm[base + c] = ((b >> 8) & 0x80) | (b & 0x7F)
        rowptr[r + 1] = len(ecol)

    n16 = cols >> 4
    n_tiles = (n16 + 31) >> 5
    n_pairs = (n_tiles + 1) >> 1
    ex3_w = [0] * (rows * n_pairs * 96)
    tile_meta3: List[Tuple[int, int]] = [(0, 0)] * (rows * n_tiles)
    b3_vals: List[int] = []

    for r in range(rows):
        row_base = r * cols
        for p in range(n_pairs):
            t0 = p << 1
            t1 = t0 + 1
            e3_base = (r * n_pairs + p) * 96

            base0 = len(b3_vals)
            f0 = 0
            p0 = [0] * 32
            for lane in range(32):
                q0 = t0 * 32 + lane
                if q0 >= n16:
                    break
                b = row_base + q0 * 16
                pk = 0
                w3 = 0
                for k in range(16):
                    c = codes[b + k]
                    pk |= (c & 7) << (k * 3)
                    if c & 8:
                        w3 |= 1 << k
                p0[lane] = pk
                if w3 != 0:
                    f0 |= 1 << lane
                    b3_vals.append(w3)
            tile_meta3[r * n_tiles + t0] = (f0, base0)

            p1 = [0] * 32
            if t1 < n_tiles:
                base1 = len(b3_vals)
                f1 = 0
                for lane in range(32):
                    q1 = t1 * 32 + lane
                    if q1 >= n16:
                        break
                    b = row_base + q1 * 16
                    pk = 0
                    w3 = 0
                    for k in range(16):
                        c = codes[b + k]
                        pk |= (c & 7) << (k * 3)
                        if c & 8:
                            w3 |= 1 << k
                    p1[lane] = pk
                    if w3 != 0:
                        f1 |= 1 << lane
                        b3_vals.append(w3)
                tile_meta3[r * n_tiles + t1] = (f1, base1)

            for lane in range(32):
                ex3_w[e3_base + lane] = p0[lane] & 0xFFFFFFFF
                ex3_w[e3_base + 32 + lane] = ((p0[lane] >> 32) & 0xFFFF) | (
                    (p1[lane] & 0xFFFF) << 16
                )
                ex3_w[e3_base + 64 + lane] = (p1[lane] >> 16) & 0xFFFFFFFF

    if not b3_vals:
        b3_vals.append(0)

    return P11BPacked(
        rows=rows,
        cols=cols,
        sm=sm,
        ex3_w=ex3_w,
        tile_meta3=tile_meta3,
        b3_vals=b3_vals,
        exp_lut=exp_lut,
        rowptr=rowptr,
        ecol=ecol,
        eval_f32=eval_f32,
    )


def unpack_p11b_to_bf16_u16_cpu(packed: P11BPacked) -> List[int]:
    """Reference bit-exact CPU unpacker matching `csrc/p11b.cu`."""
    rows, cols = packed.rows, packed.cols
    n16 = cols >> 4
    n_tiles = (n16 + 31) >> 5
    n_pairs = (n_tiles + 1) >> 1
    out = [0] * (rows * cols)

    def decode16(row_base: int, q: int, pack48: int, b3: int) -> None:
        base = row_base + q * 16
        for k in range(16):
            c = ((pack48 >> (k * 3)) & 7) | (((b3 >> k) & 1) << 3)
            if c == 15:
                out[base + k] = 0
            else:
                sm = packed.sm[base + k]
                e = packed.exp_lut[c]
                out[base + k] = ((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F)

    for r in range(rows):
        row_base = r * cols
        for p in range(n_pairs):
            t0 = p << 1
            t1 = t0 + 1
            e3_base = (r * n_pairs + p) * 96
            f0, base0 = packed.tile_meta3[r * n_tiles + t0]
            f1, base1 = packed.tile_meta3[r * n_tiles + t1] if t1 < n_tiles else (0, 0)

            for lane in range(32):
                u0 = packed.ex3_w[e3_base + lane]
                u1 = packed.ex3_w[e3_base + 32 + lane]
                u2 = packed.ex3_w[e3_base + 64 + lane]
                q0 = t0 * 32 + lane
                if q0 < n16:
                    b3_0 = 0
                    if (f0 >> lane) & 1:
                        rank = bin(f0 & ((1 << lane) - 1)).count("1")
                        b3_0 = packed.b3_vals[base0 + rank]
                    decode16(row_base, q0, u0 | ((u1 & 0xFFFF) << 32), b3_0)
                if t1 < n_tiles:
                    q1 = t1 * 32 + lane
                    if q1 < n16:
                        b3_1 = 0
                        if (f1 >> lane) & 1:
                            rank = bin(f1 & ((1 << lane) - 1)).count("1")
                            b3_1 = packed.b3_vals[base1 + rank]
                        decode16(row_base, q1, (u1 >> 16) | (u2 << 16), b3_1)

        for i in range(packed.rowptr[r], packed.rowptr[r + 1]):
            u = struct.unpack("<I", struct.pack("<f", packed.eval_f32[i]))[0]
            out[row_base + packed.ecol[i]] = (u >> 16) & 0xFFFF

    return out
