# SPDX-License-Identifier: Apache-2.0
"""Bit-exact roundtrip & compression tests for Koyori p11b parallel bit-plane format."""

import importlib.util
import random
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("koyori_p11b", ROOT / "python" / "koyori" / "p11b.py")
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["koyori_p11b"] = _MOD
_SPEC.loader.exec_module(_MOD)

pack_bf16_u16_to_p11b = _MOD.pack_bf16_u16_to_p11b
unpack_p11b_to_bf16_u16_cpu = _MOD.unpack_p11b_to_bf16_u16_cpu


def _float_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return (u >> 16) & 0xFFFF


def _normalize_neg_zero(b: int) -> int:
    return 0 if (b & 0x7FFF) == 0 else b


class TestP11BRoundtrip(unittest.TestCase):
    def test_roundtrip_multiple_shapes_and_escapes(self):
        rng = random.Random(2026)
        # Test non-1024-aligned (512, 3072) and 1024-aligned (1024, 2048) widths
        for rows, cols in ((4, 512), (4, 1024), (3, 3072)):
            data = []
            for i in range(rows * cols):
                if i % 89 == 0:
                    data.append(_float_to_bf16_u16(rng.choice([1e-30, -1e-24, 1e19, -1e21])))
                elif i % 37 == 0:
                    data.append(rng.choice([0x0000, 0x8000]))
                elif i % 23 == 0:
                    data.append((3 << 7) | rng.randint(0, 127))
                else:
                    data.append(_float_to_bf16_u16(rng.gauss(0.0, 0.02)))
            expected = [_normalize_neg_zero(b) for b in data]
            packed = pack_bf16_u16_to_p11b(data, rows, cols)
            got = unpack_p11b_to_bf16_u16_cpu(packed)
            self.assertEqual(got, expected, f"bit-exact mismatch for [{rows}, {cols}]")
            self.assertGreater(len(packed.ecol), 0)

    def test_compression_ratio_below_p12(self):
        rng = random.Random(99)
        rows, cols = 8, 4096
        data = [_float_to_bf16_u16(rng.gauss(0.0, 0.02)) for _ in range(rows * cols)]
        packed = pack_bf16_u16_to_p11b(data, rows, cols)
        self.assertLess(packed.bits_per_weight, 11.45)


if __name__ == "__main__":
    unittest.main()
