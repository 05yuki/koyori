# Koyori p11b storage

All multibyte words are little-endian. Matrix coordinates are zero-based and row-major. The scalar [reference](python/koyori/p11b.py) defines the row layout.

## Weights

The 16-byte LUT maps codes 0 through 14 to frequent nonzero BF16 exponents in descending count order. Ties use ascending exponent. Exponents 0 and 255 are excluded. Entry 15 is zero.

For BF16 word `u`, the sign and mantissa byte is `((u >> 8) & 128) | (u & 127)`. For code 15 this byte is zero. Both signed zeros map to code 15. Nonzero values outside the LUT also use code 15 and have an escape. CSR row pointers and columns are int32. Each escape stores the high 16 bits of a float32 word with the low bits cleared.

Each lane covers 16 values. For code `c[j]` at offset `j`, the dense word stores `(c[j] & 7) << (3*j)`. The high mask stores `(c[j] >> 3) << j`. A tile contains 32 lanes. Its uint32 bitmap records which lanes have a nonzero mask. A second uint32 gives the starting mask index. A present lane reads mask `base + popcount(bitmap & ((1 << lane) - 1))`. An absent lane uses zero.

Two consecutive tiles share three arrays of 32 uint32 words. Lane words A and B each have 48 bits. The stored words are the low 32 bits of A, the upper 16 bits of A with the lower 16 of B shifted left 16, and B shifted right 16.

## Buffer interfaces

- PyTorch returns `sm, words, meta, masks, lut, rowptr, cols, values`. Each row pads independently to a multiple of 1024 dense codes. Metadata covers only actual 512-value tiles. The mask array has a single dummy entry if empty. The module stores escape bits as integers to survive dtype changes.
- CUDA LoRA receives separate words, metadata and mask pointers following the sign/mantissa pointer. Mask offsets run across slots. A uses CSR escapes. Transposed B uses column-indexed escapes. The HMMA kernel in `p11b.cu` takes its own step-oriented layout.
- WGSL concatenates words, metadata and masks in one binding. An odd mask count is padded to a whole uint32. Widths divisible by eight are accepted. GEMV and GEMM pad a final half lane.
- vLLM Linear, MoE and PLE flatten their codes before pairing. The arena starts with a uint64 byte offset to the mask array. Each 400-byte pair contains 96 low words followed by two bitmap/base records. The final pair is padded. Each MoE expert has its own LUT. PLE uses a row bitmap and sorted row, column and raw BF16 escape arrays.

## GPU KV

For head width D in 128, 256 or 512, the fixed slot reserves D sign/mantissa bytes, 3D/8 low bytes, up to D/8 high-mask bytes and 16 bytes of metadata. The packing warp chooses a contiguous 15-exponent window maximizing coverage. The high bit is XORed with one before mask construction. Low codes remain in element order.

The four metadata words contain the format tag ORed with the base exponent, escape offset, escape count and high-mask bitmap. Escape records combine a 16-bit element index with a raw BF16 word. An offset of UINT32_MAX selects records at the end of the unused mask capacity. Other offsets address the per-block escape pool. See [precision limits](docs/precision.md).

## Host KV

Each vector is partitioned into tiles of at most 512 elements. A tile of n elements reserves n + n/2 + 16 bytes. The vector stride rounds up to 16 bytes. The base exponent is the maximum finite biased exponent minus 14, floored at zero. The high masks follow the low plane. Raw exceptions grow backwards from the final eight bytes containing the base and flags. For code 15, a zero sign/mantissa byte means zero. A positive byte indexes the raw exceptions from one.

## Independent FP8 path

The SM70 FP8 e5m2 decoder shifts an input byte left eight positions to place the sign, exponent and mantissa in FP16. It does not consume BF16 weight planes.
