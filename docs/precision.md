# Precision and test coverage

## Linear and MoE weights

The [weight format](../FORMAT.md) stores uncommon values separately from the fixed-width planes.
Finite BF16 values survive packing and unpacking. Both signed zeros decode to positive zero.
Compare zero-normalized input and output bits when checking a round trip.

The GPU round-trip tests include outliers such as `1e-20` and `1e8`.
Exact reconstruction applies to stored weights. Activation dtype, arithmetic and accumulation order can still affect [model outputs](accuracy.md).

- **Decode** (linear `M <= 12`, MoE `M <= 16`) reconstructs weights in FP32 registers and accumulates in FP32.
- **SM80+ prefill** with `--dtype bfloat16` unpacks BF16 weights into scratch space for BF16 Tensor Core operations.
- **SM70/SM75 prefill** with `--dtype half` shifts exponents into the FP16 range that represents BF16 significands exactly (biased exponents 110–142).
  The FP32 epilogue reverses the power-of-two scaling.
  Wider exponent spans use multiple windows with FP32 accumulation.
  Out-of-range escapes contribute FP32 residuals. Inter-layer activations remain FP16.

## GPU KV cache

Packed KV uses TRITON_ATTN and head dimensions 128, 256 or 512. BF16 values round-trip when exceptions fit. FP16 KV is rounded to BF16 precision during packing. Applications requiring all FP16 mantissa bits should leave packed KV disabled.

The slot holds raw exceptions in unused mask space first. The per-block pool handles larger lists. Pool exhaustion invalidates the result. Strict mode checks both drop counters on each update. CUDA Graph replay and short decode steps use an asynchronous device assertion, which can invalidate the CUDA context on overflow. Increase `YUZURI_1CAT_P11B_KV_ESC_PER_BLOCK` before restarting. For diagnostics, `YUZURI_1CAT_P11B_KV_STRICT=0` allows a warning. Do not use output from an overflowed run for accuracy comparisons. The optional Prometheus counter is `koyori_p11b_kv_escape_drops_total`.

Host overflow stores raw exceptions in the tile. A tile that cannot hold its exceptions reports an error. Disable host packing with `YUZURI_1CAT_CPU_OVERFLOW_P11B=0` when raw host KV is required.

## Verification

Run `./setup.sh` to build and exercise available backends. Device-specific tests skip when their backend is absent. The [backend tests](../tests/test_p11b_backends.py) compare native and NumPy layouts against the scalar reference and exercise all BF16 bit patterns in the PyTorch storage path.
