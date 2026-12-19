# Formal Proofs: INT8 Per-Token Asymmetric KV-Cache Quantization with Outlier Sink Preservation

All 10 theorems below are machine-checked in pure Lean 4.36.0 core (`int8-kv-per-token-asymmetric/proofs.lean`, `Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms).

## 1. Asymmetric Range Efficiency & Exact Endpoint Preservation
- **`int8_unsigned_levels`**: Unsigned INT8 provides $2^8 = 256$ levels and $255$ uniform intervals.
- **`asymmetric_span_le_half_symmetric`** & **`asymmetric_strict_step_halving`**: For any non-negative asymmetric interval $[a, b]$ with $0 < a \le b$, the affine span $b - a$ satisfies $2(b - a) < 2b$, proving a strictly $> 2\times$ finer quantization step than symmetric $[-b, b]$ quantization (`D2`).
- **`affine_min_exact_zero_error`**: Affine dequantization $\hat{x} = x_{\min} + \Delta \cdot q$ represents the lower endpoint with exact zero error at $q = 0$.
- **`int8_vs_int4_17x_finer_grid`**: INT8 ($255$ intervals) provides exact $17\times$ finer resolution than INT4 ($15$ intervals, `255 = 17 * 15`), explaining `D3`'s attention-output collapse.

## 2. Attention-Sink Pinning & Memory Compression Bounds
- **`sink_fp16_overhead_below_01_pct`**: Pinning $S = 4$ FP16 sink tokens at $L = 4096$ costs strictly $< 0.1\%$ of full FP16 KV memory (`4 * 1000 < 4096`).
- **`int8_asym_sink_compression_below_52_pct`**: At $L = 4096, d = 128, S = 4$, INT8 asymmetric quantization with 4-byte per-token metadata (FP16 scale + FP16 zero-point) uses strictly $< 52\%$ of full FP16 memory ($> 1.92\times$ compression).
- **`per_token_metadata_quarter_bit`**: 32 bits of per-token metadata per $d = 128$ head costs exact $0.25$ bits/element (`32 * 4 = 128`).
- **`sink_preservation_zero_error`** & **`softmax_logit_shift_invariance`**: Keeping $S$ sink tokens in FP16 contributes exact `0` sink quantization error, and constant per-query logit shifts cancel identically in pairwise softmax differences `(z1 + c) - (z2 + c) = z1 - z2`.
