"""LoRA slot selection and two-slice expansion through the native split planes."""
import ctypes as C
import unittest

import torch

from koyori import pack_bf16
from yuzuri_1cat._libs import find_lib


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class LoRA(unittest.TestCase):
    def test_shrink_and_expand(self):
        path = find_lib("libp11b_lora.so")
        if not path:
            self.skipTest("build libp11b_lora.so")
        lib = C.CDLL(path)
        shrink = lib.p11b_lora_shrink_bf16
        expand = lib.p11b_lora_expand_add_bf16
        shrink.argtypes = [C.c_void_p]*12 + [C.c_int]*5 + [C.c_void_p]
        expand.argtypes = [C.c_void_p]*13 + [C.c_int]*6 + [C.c_void_p]
        shrink.restype = expand.restype = None
        stream = torch.cuda.current_stream().cuda_stream
        torch.manual_seed(73)
        for k in (16, 528, 2048):
            a = torch.randint(-3, 4, (8, k), device="cuda").bfloat16()
            b = torch.randint(-3, 4, (4, k), device="cuda").bfloat16()
            x = torch.randint(-3, 4, (3, k), device="cuda").bfloat16()
            ap, bp = pack_bf16(a), pack_bf16(b)
            self.assertEqual(ap[6].numel()+bp[6].numel(), 0)
            slots = torch.tensor([0, -1, 0], device="cuda", dtype=torch.int32)
            ranks = torch.tensor([3], device="cuda", dtype=torch.int32)
            scale = torch.tensor([0.5], device="cuda")
            mid = torch.zeros(3, 8, device="cuda")
            result = torch.ones_like(x)
            shrink(x.data_ptr(), *(t.data_ptr() for t in ap), slots.data_ptr(),
                   ranks.data_ptr(), mid.data_ptr(), 3, 8, k, 4, 0, stream)
            expand(mid.data_ptr(), *(t.data_ptr() for t in bp), slots.data_ptr(),
                   ranks.data_ptr(), scale.data_ptr(), result.data_ptr(), 3, k, 8,
                   4, k//2, 0, stream)
            ref = x.float() @ a.float().T
            ref[1] = 0
            ref[:, 3::4] = 0
            self.assertTrue(torch.equal(ref, mid))
            update = torch.cat([ref[:, :4] @ b[:, :k//2].float(),
                                ref[:, 4:] @ b[:, k//2:].float()], dim=1)
            self.assertTrue(torch.equal(result, (1 + update*0.5).bfloat16()))
