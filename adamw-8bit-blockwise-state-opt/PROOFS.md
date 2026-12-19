# Mathematical Proofs: 8-Bit Blockwise Dynamic-Exponent AdamW State Quantization & Drift Bounds

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## 1. Memory Compression Bounds
Standard FP32 AdamW stores two 4-byte states ($m_t, v_t$), requiring $8P$ bytes. Blockwise 8-bit AdamW with block size $B$ stores two 1-byte indices plus two 4-byte FP32 absmax scales per block:
$$M_{8\text{-bit}}(N_b, B) = 2 N_b B + 8 N_b = P \left(2 + \frac{8}{B}\right)$$
For any $B \ge 2$, this strictly reduces memory vs FP32 (Theorem 1: `blockwise_8bit_beats_fp32`). Concretely, $B = 256$ yields $> 3.9\times$ compression (`3.9385x`, Theorem 2), and $B = 2048$ yields $> 3.99\times$ compression (`3.9922x`, Theorem 3). The exact scale-metadata overhead over per-tensor scaling is $8(N_b - 1)$ bytes (Theorem 4).

## 2. Outlier Isolation & Denominator Safety
When a single outlier channel of magnitude $M > c_{\text{norm}}$ appears in block 1, per-tensor scaling inflates block 2's scale to $\max(M, c_{\text{norm}}) = M > c_{\text{norm}}$, whereas blockwise quantization keeps block 2's scale invariant at $c_{\text{norm}}$ (Theorem 5: `blockwise_outlier_isolation`). With a 256-level dynamic-exponent codebook ($2^8 = 256$, Theorem 6) and a strictly positive floor on quantized $v_t$ (Theorem 7: `second_moment_floor_prevents_div_zero`), the AdamW denominator $\sqrt{\hat{v}_t} + \epsilon$ never suffers catastrophic underflow blowup.

## 3. Quantization Error & Cumulative Drift Bounds
Per-block quantization error scales monotonically with the block's absmax $c_b$ (Theorem 8: `blockwise_error_le_global_error`) and is strictly tighter than global per-tensor scaling whenever an outlier exists in another block (Theorem 9: `blockwise_strictly_tighter_under_outlier`). Over $T$ optimizer steps, cumulative $\ell_1$ parameter drift is bounded linearly by $T \cdot \bar{d}$ (Theorem 10: `cumulative_drift_linear_bound`).
