# SPDX-License-Identifier: Apache-2.0
"""Bit-exact roundtrip & automatic VRAM selector tests for Koyori p12h."""

import importlib.util
import random
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("koyori_p12h", ROOT / "python" / "koyori" / "p12h.py")
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["koyori_p12h"] = _MOD
_SPEC.loader.exec_module(_MOD)

pack_bf16_u16_to_p12h = _MOD.pack_bf16_u16_to_p12h
should_use_p12h = _MOD.should_use_p12h
unpack_p12h_to_bf16_u16_cpu = _MOD.unpack_p12h_to_bf16_u16_cpu


def _float_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return (u >> 16) & 0xFFFF


def _normalize_neg_zero(b: int) -> int:
    return 0 if (b & 0x7FFF) == 0 else b


def test_p12h_roundtrip_unpack_and_gemv_gaussian_and_escapes():
    rng = random.Random(12345)
    rows, cols = 8, 512
    data = []
    for i in range(rows * cols):
        if i % 97 == 0:
            # Extreme outlier exponents (forces CSR escapes)
            data.append(_float_to_bf16_u16(rng.choice([1e-30, -1e-25, 1e18, -1e22])))
        elif i % 41 == 0:
            # +0.0 and -0.0
            data.append(rng.choice([0x0000, 0x8000]))
        elif i % 29 == 0:
            # Bimodal tiny exponent (like dead rows)
            data.append((3 << 7) | rng.randint(0, 127))
        else:
            data.append(_float_to_bf16_u16(rng.gauss(0.0, 0.02)))

    expected = [_normalize_neg_zero(b) for b in data]

    for mode in ("unpack", "gemv"):
        packed = pack_bf16_u16_to_p12h(data, rows, cols, mode=mode)
        got = unpack_p12h_to_bf16_u16_cpu(packed)
        assert got == expected, f"bit-exact mismatch in mode={mode}"
        assert len(packed.ecol) > 0, "expected CSR escapes to be exercised"


def test_p12h_compression_ratio_below_p12():
    rng = random.Random(7)
    rows, cols = 16, 4096
    data = [_float_to_bf16_u16(rng.gauss(0.0, 0.02)) for _ in range(rows * cols)]
    packed = pack_bf16_u16_to_p12h(data, rows, cols, mode="unpack")
    assert packed.bits_per_weight < 11.4, f"unexpectedly high bpw: {packed.bits_per_weight:.3f}"


def test_should_use_p12h_selector():
    # Offload / PLE always prefers p12h
    assert should_use_p12h(16 * 1024**3, 4 * 1024**3, is_offload_or_ple=True) is True
    # Plenty of VRAM headroom (>15% left) keeps p12
    assert should_use_p12h(16 * 1024**3, 10 * 1024**3, is_offload_or_ple=False) is False
    # Tight VRAM (<15% headroom left for KV / dynamic hot slots) switches to p12h
    assert should_use_p12h(16 * 1024**3, 14 * 1024**3, is_offload_or_ple=False) is True


class TestP12HRoundtrip(unittest.TestCase):
    def test_roundtrip_unpack_and_gemv(self):
        test_p12h_roundtrip_unpack_and_gemv_gaussian_and_escapes()

    def test_compression_ratio(self):
        test_p12h_compression_ratio_below_p12()

    def test_selector(self):
        test_should_use_p12h_selector()


if __name__ == "__main__":
    unittest.main()
