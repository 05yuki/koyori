import unittest
from unittest.mock import patch

import torch

import koyori
from koyori import mod
from koyori.p11b import pack_bf16_u16_to_p11b


class TestPlanes(unittest.TestCase):
    def test_layout(self):
        torch.manual_seed(12)
        for k in (16, 512, 528, 1024, 1040, 3072):
            w = torch.randn(5, k, dtype=torch.bfloat16)
            w[0, :16] = torch.arange(16).mul(128).to(torch.int16).view(torch.bfloat16)
            w[1, :3] = torch.tensor([-0., 1e-24, 1e20])
            packed = koyori.pack_bf16(w)
            ref = pack_bf16_u16_to_p11b(w.view(torch.uint16).flatten().tolist(), 5, k)
            self.assertEqual(packed[1].view(torch.uint32).flatten().tolist(), ref.ex3_w)
            self.assertEqual(packed[2].view(torch.uint32).reshape(-1, 2).tolist(),
                             [list(pair) for pair in ref.tile_meta3])
            self.assertEqual(packed[3].view(torch.uint16).tolist(), ref.b3_vals)
            with patch.object(mod, "_cpu", return_value=None):
                other = koyori.pack_bf16(w)
            for a, b in zip(packed, other):
                self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(koyori.unpack_bf16(*packed), w))

    def test_state_dict(self):
        w = torch.randn(4, 1024, dtype=torch.bfloat16)
        a = koyori.P11BLinear(w, None)
        b = koyori.P11BLinear(torch.ones_like(w), None)
        b.load_state_dict(a.state_dict())
        self.assertTrue(torch.equal(b.dequantize(), w))

    def check_device(self, device):
        w = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).reshape(64, 1024)
        w[32, 0] = 0
        layer = koyori.P11BLinear(w, None).to(device)
        self.assertTrue(torch.equal(layer.dequantize().cpu().view(torch.int16), w.view(torch.int16)))
        for k in (16, 528, 1024, 1040, 4096):
            w = torch.randint(-4, 5, (17, k)).bfloat16()
            w[1, 0] = 2**-20
            layer = koyori.P11BLinear(w, None).to(device)
            self.assertTrue(torch.equal(layer.dequantize().cpu(), w))
            for m in (1, 2, 3, 4, 7, 12, 13):
                x = torch.randint(-2, 3, (m, k)).bfloat16()
                torch.testing.assert_close(layer(x.to(device)).cpu(), x @ w.T, rtol=0, atol=0)

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        self.assertIsNotNone(mod._cuda())
        self.check_device("cuda")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    def test_metal(self):
        from koyori.mps_kernels import get_mps_lib
        self.assertIsNotNone(get_mps_lib())
        self.check_device("mps")
