"""Measure BF16 decode excluding packing and graph capture."""
from statistics import median

import torch

from koyori import P11BLinear


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    for n, k in [(4096, 4096), (14336, 4096), (4096, 14336)]:
        layer = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="cuda")
        packed = P11BLinear.from_linear(layer)
        if not torch.equal(packed.dequantize(), layer.weight):
            raise RuntimeError("Weight round trip failed")
        for m in (1, 4):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(10):
                    expected = packed(x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = packed(x)
            torch.cuda.synchronize()
            timings = []
            for _ in range(14):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(100):
                    graph.replay()
                end.record()
                end.synchronize()
                timings.append(start.elapsed_time(end) * 10)
            if not torch.equal(output, expected):
                raise RuntimeError("Graph replay differs from eager execution")
            print(f"{n=} {k=} {m=} bytes={packed.p11b_bytes()} median_us={median(timings):.2f}")


if __name__ == "__main__":
    main()
