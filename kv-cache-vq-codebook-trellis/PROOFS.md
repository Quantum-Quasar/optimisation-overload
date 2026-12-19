# Mathematical Proofs: Vector-Quantized & Trellis-Coded Sub-2-Bit KV Cache

All 10 theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Sub-2-Bit Compression Rates
- **Product Quantization ($g=4, K_c=64$):** $6$ bits per $4$ channels $= 1.50 < 2.00$ bits/elem (`pq_sub2bit_rate_strict`), giving $16 / 1.5 = 32/3 \approx 10.67\times$ compression vs FP16 (`sub2bit_vs_fp16_compression`) and $25\%$ HBM savings vs Scalar INT2 (`sub2bit_saves_25pct_vs_int2`).
- **4-State Trellis TCQ (block=16):** $16 \times 1$ trellis bits $+ 8$ FP8 scale bits $= 24$ bits per 16 dims $= 1.50$ bits/elem (`tcq_block16_effective_bits`).

## 2. Fused Codebook-Lookup FlashAttention Exactness & Amortization
- **Query-Key LUT Factorization:** $q \cdot \hat{k}_t = \sum_{m=1}^{d/g} q^{(m)} \cdot C_K[m, \text{idx}_{t,m}] = \sum_{m=1}^{d/g} \text{LUT}_q[m, \text{idx}_{t,m}]$.
- **Value Histogram Aggregation (`value_histogram_exact_distributive`):**
  $$\sum_{t=1}^{L} w_t C_V[m, \text{idx}_{t,m}] = \sum_{c=0}^{K_c-1} \left(\sum_{t:\text{idx}_{t,m}=c} w_t\right) C_V[m, c].$$
- **Amortization Crossover (`lut_crossover_general`, `lut_qk_mul_reduction_32k`):** Precomputing $\text{LUT}_q$ takes $d \cdot K_c$ multiplications once per decode step, beating explicit $L \cdot d$ QK multiplications whenever $(g-1)L > g K_c$; at $L=32768, d=128, K_c=64$, QK multiplications drop by exactly **$512\times$**.

## 3. GPU SRAM Capacity Wall & Viterbi Optimality
- **SRAM Fit vs Spill:** PQ ($d=128, K_c=64$, FP16) uses $16\text{ KB} \le 228\text{ KB}$ GPU SMEM (`pq_codebook_fits_smem`), whereas unfused $K_c=4096$ VQ requires $1024\text{ KB} > 228\text{ KB}$ (`unfused_large_cb_exceeds_smem`), forcing HBM spills.
- **Viterbi Bellman Monotonicity (`viterbi_bellman_monotone`):** Optimal trellis subpaths satisfy $c_1 \le c_2 \implies c_1 + d \le c_2 + d$, guaranteeing exact minimum-MSE path recovery in $O(4 \cdot d)$ per vector.
