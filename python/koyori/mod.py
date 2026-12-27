"""PyTorch inference with split-plane BF16 weights."""
import ctypes as C
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mps_kernels import mps_gemv_bf16, mps_unpack_bf16
from yuzuri_1cat._libs import find_lib


@lru_cache(None)
def _cpu():
    rattle = os.environ.get("KOYORI_USE_RATTLE") == "1"
    filename = "libp11b_rattle.so" if rattle else "libp11b_cpu.so"
    path = find_lib(filename, ("KOYORI_CPU_LIB",))
    if not path and os.environ.get("KOYORI_LIB_DIR"):
        candidate = os.path.join(os.environ["KOYORI_LIB_DIR"], filename)
        if os.path.isfile(candidate):
            path = candidate
    if rattle and not path:
        raise FileNotFoundError("build libp11b_rattle.so and set KOYORI_LIB_DIR")
    if not path:
        return None
    lib = C.CDLL(path)
    layout = [C.c_void_p, C.c_int, C.c_int]
    lib.p11b_layout.argtypes = layout + [C.c_void_p]*3
    lib.p11b_pack.argtypes = layout + [C.c_void_p]*9
    lib.p11b_unpack.argtypes = [C.c_void_p]*9 + [C.c_int]*2
    lib.p11b_pack.restype = lib.p11b_unpack.restype = None
    return lib


def _host_pack(bits, tiles, pairs):
    n, k = bits.shape
    lut = np.empty(16, np.uint8)
    rp = np.empty(n+1, np.int32)
    mp = np.empty_like(rp)
    lib = _cpu()
    if lib.p11b_layout(bits.ctypes.data, n, k, lut.ctypes.data, rp.ctypes.data, mp.ctypes.data):
        raise OverflowError("sparse offsets exceed int32")
    arrays = (np.empty((n,k), np.uint8), np.empty((n,pairs,3,32), np.int32),
              np.empty((n,tiles,2), np.int32), np.zeros(max(1, int(mp[-1])), np.int16),
              lut, rp, np.empty(rp[-1], np.int32), np.empty(rp[-1], np.float32))
    lib.p11b_pack(bits.ctypes.data, n, k, mp.ctypes.data, *(a.ctypes.data for a in arrays))
    return arrays


def pack_bf16(weight):
    """Pack on host in bounded row groups. Layout matches the scalar reference."""
    if weight.dtype != torch.bfloat16:
        raise TypeError("expected BF16 weights")
    if weight.ndim != 2 or not weight.numel() or weight.shape[1] % 16:
        raise ValueError("expected a nonempty matrix with K divisible by 16")
    n, k = weight.shape
    tiles = (k + 511) // 512
    pairs = (tiles + 1) // 2
    bits = weight.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    if _cpu():
        return tuple(torch.from_numpy(a).to(weight.device) for a in _host_pack(bits, tiles, pairs))
    hist = np.bincount(((bits >> 7) & 255).ravel(), minlength=256)
    lut = np.zeros(16, np.uint8)
    top = np.argsort(-hist[1:255], kind="stable")[:15] + 1
    lut[:15] = np.where(hist[top], top, 0)
    table = np.full(256, 15, np.uint8)
    table[top] = np.arange(15)
    sm = np.empty_like(bits, dtype=np.uint8)
    words = np.empty((n, pairs, 3, 32), np.int32)
    meta = np.empty((n, tiles, 2), np.int32)
    counts = np.zeros(n + 1, np.int32)
    masks, columns, values = [], [], []
    offset = 0
    for start in range(0, n, 128):
        sl = slice(start, start + 128)
        b = bits[sl]
        rows = len(b)
        codes = table[(b >> 7) & 255]
        escape = codes == 15
        sm[sl] = np.where(escape, 0, ((b >> 8) & 128) | (b & 127))
        rare = escape & ((b & 32767) != 0)
        counts[start+1:start+1+rows] = rare.sum(1)
        columns.append(np.nonzero(rare)[1].astype(np.int32))
        values.append((b[rare].astype(np.uint32) << 16).view(np.float32))
        lanes = np.pad(codes, ((0, 0), (0, pairs*1024-k))).reshape(rows, pairs*2, 32, 16)
        high = np.packbits(lanes[:, :tiles] >> 3, axis=-1, bitorder="little").view('<u2')[..., 0]
        present = high != 0
        meta[sl, :, 0] = np.packbits(present, axis=-1, bitorder="little").view('<i4')[..., 0]
        sizes = present.sum(-1)
        meta[sl, :, 1] = offset + sizes.cumsum().reshape(sizes.shape) - sizes
        masks.append(high[present])
        offset += masks[-1].size
        low = ((lanes & 7).astype(np.uint64) << (3*np.arange(16, dtype=np.uint64))).sum(-1)
        a, b1 = low[:, ::2], low[:, 1::2]
        words[sl, :, 0] = a
        words[sl, :, 1] = (a >> 32) | (b1 << 16)
        words[sl, :, 2] = b1 >> 16
    arrays = (sm, words, meta, np.concatenate(masks).view(np.int16) if offset else np.zeros(1, np.int16),
              lut, counts.cumsum(dtype=np.int32), np.concatenate(columns), np.concatenate(values))
    return tuple(torch.from_numpy(a).to(weight.device) for a in arrays)


def unpack_bf16(sm, words, meta, masks, lut, rowptr, cols, values):
    """Reconstruct BF16 from paired low planes and sparse lane masks."""
    dev = sm.device
    n, k = sm.shape
    w = words.cpu().numpy().astype(np.uint32).astype(np.uint64)
    a, mid, b = (w[:, :, i] for i in range(3))
    low = np.stack((a | ((mid & 65535) << 32), (mid >> 16) | (b << 16)), axis=2)
    low = low.reshape(n, -1)[:, :k//16]
    flags, bases = meta.cpu().numpy().view(np.uint32).transpose(2, 0, 1)
    present = np.unpackbits(flags.copy().view(np.uint8).reshape(n, -1, 4), axis=-1, bitorder="little")
    rank = bases[..., None] + present.cumsum(-1) - 1
    high = np.zeros_like(present, dtype=np.uint16)
    valid = present.astype(bool)
    high[valid] = masks.cpu().numpy().view(np.uint16)[rank[valid]]
    high = high.reshape(n, -1)[:, :k//16]
    j = np.arange(16, dtype=np.uint64)
    code = ((low[..., None] >> (3*j)) & 7) | (((high[..., None] >> j) & 1) << 3)
    exp = lut.cpu().numpy()[code.reshape(n, k)].astype(np.uint16)
    sign = sm.cpu().numpy().astype(np.uint16)
    bits = ((sign & 128) << 8) | (exp << 7) | (sign & 127)
    rows = np.repeat(np.arange(n), np.diff(rowptr.cpu().numpy()))
    bits[rows, cols.cpu().numpy()] = values.cpu().numpy().view(np.uint32) >> 16
    return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).to(dev)


@lru_cache(None)
def _cuda():
    path = find_lib("libp11b.so", ("KOYORI_LIB",))
    if not path:
        return None
    lib = C.CDLL(path)
    for name, gemv in (("p11b_gemv_bf16_cuda", 1), ("p11b_unpack_bf16_cuda", 0)):
        fn = getattr(lib, name)
        fn.argtypes = [C.c_void_p]*(8+gemv) + [C.c_int]*(2+gemv) + [C.c_uint64]*2 + [C.c_void_p]
        fn.restype = C.c_int
    return lib


class P11BLinear(nn.Module):
    _fields = ("sm", "words", "meta", "masks", "lut", "rowptr", "cols", "esc_bits")

    def __init__(self, weight, bias):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        *buffers, values = pack_bf16(weight)
        for name, tensor in zip(self._fields, [*buffers, values.view(torch.int32)]):
            self.register_buffer(name, tensor)
        self.register_buffer("bias", None if bias is None else bias.detach())
        self._lut = None

    @classmethod
    def from_linear(cls, linear):
        return cls(linear.weight, linear.bias).train(linear.training)

    @property
    def p11b_eval(self):
        return self.esc_bits.view(torch.float32)

    def bf16_bytes(self):
        return self.sm.numel()*2

    def p11b_bytes(self):
        return sum(getattr(self, name).nbytes for name in self._fields)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self._lut = None
        for name in ("masks", "cols", "esc_bits"):
            if prefix+name in state_dict:
                setattr(self, name, getattr(self, name).new_empty(state_dict[prefix+name].shape))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _native(self, x=None):
        with torch.cuda.device(self.sm.device):
            if self._lut is None:
                data = bytes(self.lut.tolist())
                self._lut = (int.from_bytes(data[:8], "little"), int.from_bytes(data[8:], "little"))
            args = [t.data_ptr() for t in (self.sm, self.words, self.meta, self.masks)]
            args += [self.rowptr.data_ptr() if self.cols.numel() else 0,
                     self.cols.data_ptr(), self.esc_bits.data_ptr()]
            if x is None:
                out = torch.empty_like(self.sm, dtype=torch.bfloat16)
                fn = _cuda().p11b_unpack_bf16_cuda
                args.append(out.data_ptr())
            else:
                out = x.new_empty((len(x), self.out_features))
                fn = _cuda().p11b_gemv_bf16_cuda
                args.extend((x.data_ptr(), out.data_ptr(), len(x)))
            err = fn(*args, self.out_features, self.in_features, *self._lut,
                     torch.cuda.current_stream().cuda_stream)
            if err:
                raise RuntimeError(f"{fn.__name__} failed with CUDA error {err}")
            return out

    def dequantize(self):
        if self.sm.is_cuda and _cuda():
            return self._native()
        if self.sm.device.type == "mps":
            result = mps_unpack_bf16(self.sm, self.words, self.meta, self.masks, self.lut,
                                     self.rowptr, self.cols, self.p11b_eval)
            if result is not None:
                return result
        if self.sm.device.type == "cpu" and _cpu():
            out = torch.empty_like(self.sm, dtype=torch.bfloat16)
            _cpu().p11b_unpack(*(getattr(self, key).data_ptr() for key in self._fields),
                               out.data_ptr(), self.out_features, self.in_features)
            return out
        return unpack_bf16(self.sm, self.words, self.meta, self.masks, self.lut,
                           self.rowptr, self.cols, self.p11b_eval)

    def forward(self, x):
        if x.shape[-1] != self.in_features or x.device != self.sm.device:
            raise ValueError("input width or device mismatch")
        bias = None if self.bias is None else self.bias.to(x.dtype)
        if (x.is_cuda and x.dtype == torch.bfloat16 and not x.requires_grad
                and 0 < x.numel() <= 12*self.in_features and _cuda()):
            flat = x.reshape(-1, self.in_features).contiguous()
            if flat.data_ptr() % 16:
                flat = flat.clone()
            out = self._native(flat).view(*x.shape[:-1], self.out_features)
            return out if bias is None else out + bias
        if (x.device.type == "mps" and x.dtype == torch.bfloat16 and not x.requires_grad
                and 0 < x.numel() <= 8*self.in_features):
            out = mps_gemv_bf16(x.reshape(-1, self.in_features), self.sm, self.words,
                                self.meta, self.masks, self.lut, self.rowptr,
                                self.cols, self.p11b_eval, bool(self.cols.numel()))
            if out is not None:
                out = out.view(*x.shape[:-1], self.out_features)
                return out if bias is None else out + bias
        return F.linear(x, self.dequantize().to(x.dtype), bias)


@dataclass(frozen=True)
class FoldSummary:
    folded: int
    skipped: int
    bf16_bytes: int
    p11b_bytes: int

    @property
    def saved_bytes(self) -> int:
        return self.bf16_bytes - self.p11b_bytes

    @property
    def compression_ratio(self) -> float:
        return (self.p11b_bytes / self.bf16_bytes) if self.bf16_bytes else 1.0

def fold_model(
    model: nn.Module,
    *,
    min_in_features: int = 16,
    min_elements: int = 0,
    exclude: Iterable[str] = (),
) -> FoldSummary:
    """Transparently replace eligible BF16 ``nn.Linear`` modules in-place with ``P11BLinear``."""
    exclude_set = tuple(exclude)
    folded = 0
    skipped = 0
    bf16_bytes = 0
    p11b_bytes = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal folded, skipped, bf16_bytes, p11b_bytes
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                eligible = (
                    child.weight.dtype == torch.bfloat16
                    and child.in_features >= min_in_features
                    and child.in_features % 16 == 0
                    and child.weight.numel() >= min_elements
                    and not any(ex in full_name for ex in exclude_set)
                )
                if eligible:
                    p11b = P11BLinear.from_linear(child)
                    setattr(parent, name, p11b)
                    folded += 1
                    bf16_bytes += p11b.bf16_bytes()
                    p11b_bytes += p11b.p11b_bytes()
                else:
                    skipped += 1
            else:
                _walk(child, full_name)

    _walk(model, "")
    return FoldSummary(
        folded=folded,
        skipped=skipped,
        bf16_bytes=bf16_bytes,
        p11b_bytes=p11b_bytes,
    )
