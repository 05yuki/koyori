# Serving engines and runtime options

[Quick start](../README.md#quick-start) uses `serve.sh` from the checkout.
See [precision and test coverage](precision.md) for other compile targets.

## Install the plugin

After building the CUDA libraries, run this in the same Python environment as the engine:

```bash
python3 -m pip install --no-build-isolation --no-deps -e .
```

Alternatively, `INSTALL_PLUGIN=1 ./setup.sh` builds and installs in one step.
The `koyori` distribution exposes `yuzuri_1cat` and the `koyori` alias.
vLLM discovers `koyori = koyori:register` through `vllm.general_plugins`.
**Upgrade note.** Installation alone leaves hooks disabled. Set `KOYORI=1` for direct launches.
The plugin and PYTHONPATH bootstrap still accept `YUZURI_1CAT=1`. The launcher enables hooks itself.
For runtime settings, `KOYORI_*` overrides the corresponding `YUZURI_1CAT_*` at startup.
For nonstandard Python headers, set `CPATH` explicitly before launching.

Direct plugin example for four V100 GPUs with 1Cat-vLLM:

```bash
KOYORI=1 KOYORI_P11B_LINEAR=1 KOYORI_P11B_MOE=1 KOYORI_P11B_KV=1 \
  vllm serve /path/to/gemma-4-26B-A4B-it --dtype half --kv-cache-dtype float16 --attention-backend TRITON_ATTN --tensor-parallel-size 4
```

## Model examples

Run one command at a time from the checkout. Replace the example paths with checkpoint directories.
The launcher defaults to one rank per GPU reported by `nvidia-smi`, up to four. Set `TP` explicitly for a subset.
`CTX` limits the request length. `MTP=3` requests three speculative tokens.
The Gemma 4 31B MTP example expects `gemma-4-31B-it-assistant` beside the checkpoint.

```bash
MODEL=/path/to/Qwen4-35B-A3B CTX=49152 MTP=3 ./serve.sh
MODEL=/path/to/Qwen4-35B-A3B CTX=524288 MTP=3 ./serve.sh
MODEL=/path/to/Qwen4-35B-A3B CTX=1048576 MTP=3 ./serve.sh
MODEL=/path/to/Qwen3.5-35B-A3B CTX=131072 ./serve.sh
MODEL=/path/to/gemma-4-26B-A4B-it CTX=131072 ./serve.sh
MODEL=/path/to/gemma-4-31B-it CTX=86016 MTP=3 ./serve.sh
MODEL=/path/to/Qwen3.8-27B CTX=131072 MTP=3 ./serve.sh
```

On SM80+, use `P11B_KV=1` to request Triton attention with packed GPU KV.
A positive `OVERFLOW_KV_GB` takes precedence and disables that path.
The overflow implementation packs host KV separately.

## Supported layers

Hooks inspect engine classes and signatures at startup. Check the `on`, `tree`, `off` and `gone` messages to see which implementations are active.

| Component | Requirements | Fallback |
|---|---|---|
| **`p11b_linear`** | Unquantized BF16 `Linear` layers; fused gate+up activations on `LlamaMLP`, `Qwen2MLP`, `Qwen3MLP`, `Qwen2MoeMLP`, `Gemma4MLP` (`bias=None`). | Non-BF16 or unmatched MLP runs native `UnquantizedLinearMethod`. |
| **`p11b_moe`** | Unquantized BF16 `FusedMoE` (`silu` or `gelu_pytorch_tanh`, `has_bias=False`, `H, N % 16 == 0`). | Unsupported activation/bias runs native `UnquantizedFusedMoEMethod`. |
| **`p11b_kv`** | `TRITON_ATTN` with `head_dim ∈ {128, 256, 512}`, FP16/BF16 KV (mutually exclusive with `OVERFLOW_KV_GB > 0`). | Other backends / head dims run native attention & KV cache. |
| **`p11b_lora`** (`csrc/p11b_lora.cu`) | Standalone bit-exact BF16 LoRA shrink & expand-add CUDA kernels (`p11b-lut`, `B^T` layout, static CSR escapes, `n_slices=1/2`, per-token `weight_indices`). | Requires a matching downstream binding. |
| `cpu_overflow_kv` (QSA) | Qwen4 `Qwen4ExpQSAAttention` with a GPU indexer and two KV tiers | The QSA hook stays inactive on unrelated layers. |

The Qwen4 path keeps a per-layer GPU cache of four-token spans.
When TP exceeds the KV head count, ranks can share host buffers through `memfd_create` and `SCM_RIGHTS`.
The QSA bridge handles GPU packing, double-buffered unpacking and index reuse across draft steps.
`qwen4_config_compat` handles Qwen4 configuration keys.

## Runtime hooks

- **Linear layers.** `p11b_linear` packs eligible BF16 projections with at least two million elements.
  An empty `Parameter` replaces the original weight. Untied `ParallelLMHead` weights pack in chunks.
  The SM70 embedding path can read untied embeddings from host memory.
  On SM80+, `p11b_l2_persist_pin` can keep GDN or Mamba recurrent state in L2.
  Set `YUZURI_1CAT_P11B_GEMMA4_FUSE=0` to disable optional Gemma 4 attention and layer fusion.
- **Experts.** `p11b_moe` handles both current and legacy locations of `UnquantizedFusedMoEMethod`.
  Decode groups experts on the GPU. SM70 prefill uses FP16 WMMA with tiles of `MT=128` and `BK=64`.
  The disk cache loader uses four readers and two pinned buffers.
- **Attention.** `p11b_kv` supports the five-dimensional 1Cat layout and the four-dimensional upstream layout.
  The decode kernel can process several queries against shared KV.
  `sm70_fp8_decode`, `triton_gemm_prefill` and `triton_decode_segments` target SM70/SM75.
- **Host overflow.** `cpu_overflow_kv` fills the GPU tier first.
  It can share 2 MiB-aligned host mappings between ranks.
  `hybrid_kv_page_scale` adjusts hybrid block sizes in powers of two.
- **Compilation.** `sm70_moe_inplace_compile` disables in-place SM70 MoE output under Inductor
  ([1Cat-vLLM issue 1664](https://github.com/1CatAI/1Cat-vLLM/issues/1664)).
  Eager execution keeps the engine default.
  `compile_cache_factors` includes hook settings and a Python source digest in the compile cache key.
