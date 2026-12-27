# Kernel measurements

A Tesla V100-SXM2-16GB ran BF16 PyTorch Linear decode in a CUDA Graph. The table reports median microseconds per replay over 14 alternating samples of 100 replays each. Each case used identical input tensors and weights for both implementations. The baseline was the native BF16 path at commit `3da9bca`.

| N × K | M | Baseline µs | p11b µs | Output mismatches |
|---|---:|---:|---:|---:|
| 4096 × 4096 | 1 | 33.82 | 31.55 | 0 |
| 4096 × 4096 | 4 | 55.14 | 44.43 | 0 |
| 14336 × 4096 | 1 | 104.38 | 98.23 | 0 |
| 14336 × 4096 | 4 | 186.99 | 141.59 | 0 |
| 4096 × 14336 | 1 | 116.14 | 107.49 | 0 |
| 4096 × 14336 | 4 | 193.41 | 142.83 | 0 |

The benchmark used seed 42, bias-free BF16 Linear initialization and normal BF16 inputs. All three matrices reconstructed with zero mismatches. The corresponding packed byte counts were 23,543,684, 82,401,004 and 82,512,742. These measurements exclude packing, graph capture, tokenization and serving.

Run `PYTHONPATH=python python3 tools/repro/bench_p11b_decode.py` for the current implementation alone.

For standalone vLLM kernel timings run `python3 tools/repro/bench_kernels.py --ctx 98304 --iters 30` after building. That script selects activation dtype by architecture and compares against cuBLAS. For serving, start the model with [the launcher](runtime.md) and run `python3 tools/bench.py --url http://127.0.0.1:8000 --chat --runs 2 --lengths 12K`. Record the checkpoint, hardware, context length, concurrency and [accuracy checks](accuracy.md) with any reported results.
