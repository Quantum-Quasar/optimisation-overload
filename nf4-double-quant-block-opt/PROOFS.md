# Formal Proofs: NormalFloat4 Double-Quantization Block-Size & Scale Bit-Allocation

All 10 theorems below are machine-checked in pure Lean 4.36.0 core (`nf4-double-quant-block-opt/proofs.lean`, `Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms).

## 1. Rate-Distortion & Bit-Budget Identities

For first-order block size $B_1$, quantized first-order scale bit-width $b_{1q}$, second-order superblock size $B_2$, and FP32 meta-scale width $b_2 = 32$:
$$b_{\text{eff}}(B_1, B_2, b_{1q}) = 4 + \frac{b_{1q}}{B_1} + \frac{b_2}{B_1 B_2}$$

- **`nf4_codebook_levels`**: Verifies exact 4-bit NormalFloat4 cardinality ($7 + 1 + 8 = 2^4 = 16$, retaining exact `0.0`).
- **`single_quant_fp32_bits_per_block`**: At $B_1 = 64$, single-quantization FP32 scales cost $4 \cdot 64 + 32 = 288$ bits per block ($4.5$ bpw).
- **`double_quant_bits_per_superblock`**: At $B_1 = 64, B_2 = 256, b_{1q} = 8, b_2 = 32$, one superblock of $16{,}384$ weights costs exactly $67{,}616$ bits ($4.126953125$ bpw).
- **`double_quant_strictly_saves_vs_single`**: Double quantization saves exactly $6{,}112$ bits per superblock ($0.373046875$ bpw) vs single-quantization FP32 scales.
- **`double_quant_overhead_below_013_bpw`**: Proves total scale metadata overhead is strictly below $0.13$ bpw ($2080 \times 100 < 13 \times 16384$).
- **`nf4_dq_compression_exceeds_387x_fp16`**: Proves compression ratio strictly exceeds $3.87\times$ vs FP16.

## 2. Log-Domain Scale Encoding & Adaptive Pareto Allocation

- **`unsigned_scale_doubles_resolution`**: Because block absmax scales $s_i = \max_j |w_{i,j}| \ge 0$ are non-negative, dropping the wasted sign bit doubles representable scale resolution ($2^8 = 2 \cdot 2^7$). Quantizing $\log_2(s_i)$ uniformly bounds relative scale error uniformly across $> 10\times$ dynamic range spreads, unlike linear 4-bit double quantization where small scales collapse to zero.
- **`adaptive_pareto_scale_overhead_le_fixed`**: Routing the top 25% high-crest chunks to $B_1 = 32$ with 6-bit log-scales and 75% smooth Gaussian chunks to $B_1 = 128$ with 8-bit log-scales uses strictly fewer scale bits per 512 weights ($4 \cdot 6 + 3 \cdot 8 = 48 < 8 \cdot 8 = 64$) than uniform $B_1 = 64, b_{1q} = 8$.
- **`double_quant_error_decomposition`**: Exact algebraic identity $(s + \delta s)(q + \delta q) - sq = s\,\delta q + \delta s\,q + \delta s\,\delta q$ showing that scale quantization error $\delta s$ couples multiplicatively with quantized weights $q$, explaining why 4-bit linear scale quantization (`D3`) collapses SQNR.
- **`coarse_b512_outlier_dilution_8x`**: Increasing block size from $B_1 = 64$ to $B_1 = 512$ contaminates $8\times$ more weights per localized outlier spike (`D2`).
