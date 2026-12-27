"""Streaming encoder for the flat split-plane arena shared by vLLM kernels."""


class PlaneWriter:
    def __init__(self):
        self.pairs = []
        self.masks = []
        self.pending = None
        self.offset = 0

    def append(self, codes):
        import torch

        codes = codes.reshape(-1)
        if self.pending is not None:
            codes = torch.cat((self.pending, codes))
        end = codes.numel() // 1024 * 1024
        self.pending = codes[end:].clone() if end < codes.numel() else None
        if not end:
            return
        dev = codes.device
        lanes = codes[:end].reshape(-1, 2, 32, 16)
        shifts = torch.arange(16, device=dev, dtype=torch.int32)
        high = ((lanes >> 3).int() << shifts).sum(-1, dtype=torch.int32)
        present = high != 0
        flags = (present.int() << torch.arange(32, device=dev, dtype=torch.int32)).sum(-1, dtype=torch.int32)
        counts = present.sum(-1)
        bases = self.offset + counts.flatten().cumsum(0).reshape_as(counts) - counts
        masks = high[present].short()
        self.masks.append(masks)
        self.offset += masks.numel()
        if self.offset > 0xffffffff:
            raise OverflowError("p11b sparse mask offsets exceed uint32")
        low = ((lanes.long() & 7) << (3*shifts)).sum(-1)
        a, b = low.unbind(1)
        words = torch.cat((a, (a >> 32) | (b << 16), b >> 16), dim=1).int()
        meta = torch.stack((flags, bases.int()), dim=-1).reshape(-1, 4)
        self.pairs.append(torch.cat((words, meta), dim=1).flatten())

    def finish(self):
        import torch

        if self.pending is not None:
            self.append(self.pending.new_zeros(1024 - self.pending.numel()))
        if not self.pairs:
            return torch.tensor([8], dtype=torch.int64).view(torch.uint8)
        offset = 8 + sum(p.numel()*4 for p in self.pairs)
        header = torch.tensor([offset], dtype=torch.int64, device=self.pairs[0].device)
        return torch.cat([a.view(torch.uint8) for a in (header, *self.pairs, *self.masks)])
