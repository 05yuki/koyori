# Koyori

Koyori packs BF16 checkpoints into **p11b** for inference. Each weight uses eight sign and mantissa bits and three dense exponent bits. Sparse masks store the fourth exponent bit where needed. A lookup table and an escape list preserve uncommon values. The total size depends on the weights and matrix dimensions.

[Format](FORMAT.md) · [Runtime](docs/runtime.md) · [Precision](docs/precision.md) · [Measurements](docs/benchmarks.md) · [Accuracy checks](docs/accuracy.md)

## Quick start

Install PyTorch for your platform, then build in the same Python environment.

```bash
python3 -m pip install numpy
PYTHON=python3 ./setup.sh
python3 -m pip install -e .
```

The build runs the unit tests. CUDA builds use the local GPU architecture or the value of `CUDA_ARCH`. Without nvcc the build produces the CPU library. Metal uses `torch.mps.compile_shader`.

```python
import torch
import koyori

model = torch.nn.Sequential(torch.nn.Linear(4096, 1024, dtype=torch.bfloat16)).eval()
summary = koyori.fold_model(model)
print(summary.bf16_bytes, summary.p11b_bytes, summary.saved_bytes)
with torch.inference_mode():
    y = model(torch.ones(1, 4096, dtype=torch.bfloat16))
```

`fold_model` replaces eligible BF16 children in place with `P11BLinear`. Use `exclude=("lm_head",)` to keep a tied output projection. Widths must be divisible by 16. Padded tiles and sparse exceptions can outweigh savings on small or unusual matrices. See the [Transformers example](examples/transformers_p11b.py).

For a matrix, use `packed = koyori.pack_bf16(weight)` and `restored = koyori.unpack_bf16(*packed)`. Finite weights round-trip exactly with signed zero normalized to positive zero. Kernel arithmetic and KV precision have [separate limits](docs/precision.md).

## Backends and integrations

| Path | Operations |
|---|---|
| PyTorch | CPU packing, CUDA and Metal decode, unpack and prefill |
| vLLM / 1Cat-vLLM | Linear, LM head, fused activations, MoE, PLE, embedding UVA, paged KV and QSA host overflow |
| [WGSL](vulkan/p11b_vulkan.py) | Vulkan and Metal unpack, GEMV and tiled GEMM via wgpu |
| [LoRA](csrc/p11b_lora.cu) | Native CUDA shrink and expand-add with per-token adapter selection |
| [Rattle](rattle_p11b) | Optional CPU library with the same pointer ABI as [the C implementation](csrc/p11b_cpu.c) |

Native symbols, environment keys, buffer layouts and serialized modules are format-specific. Rebuild downstream bindings, load the original BF16 checkpoint and populate a fresh cache. External integrations require independent updates.

### Serve one model

```bash
MODEL=/path/to/checkpoint TP=1 CTX=16384 EXTRA=--enforce-eager ./serve.sh
```

For direct launches, see [plugin installation and flags](docs/runtime.md).

### Optional Rattle build

On x86-64 Linux with a bootstrapped Rattle tree, run the following from the repository root.

```bash
cd rattle_p11b
bazel build -c opt --override_module=rattle=/path/to/rattle/rattle //:p11b //:libp11b_rattle.so
export KOYORI_USE_RATTLE=1 KOYORI_LIB_DIR="$PWD/bazel-bin"
```

The AnTT [weight specification](proofs/p11b_pack.antt) covers the mathematical model. The Rattle core has contracts for the scalar operations. The raw-pointer FFI and native kernels are tested separately.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
