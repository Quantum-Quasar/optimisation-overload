# Formal Proofs: `adafactor-came-sublinear-opt-mem`

All 9 core algebraic and memory-reduction theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `adafactor-came-sublinear-opt-mem/proofs.lean`.

## 1. Exact Optimizer HBM State Accounting
For a parameter matrix $W \in \mathbb{R}^{m \times n}$ with $p = m n$ parameters and FP8 block size $B = 128$:
- **FP32-AdamW:** stores dense FP32 first moment $m$ ($4p$ bytes) and FP32 second moment $v$ ($4p$ bytes), totaling $8p$ bytes (`adamw_bytes_formula`).
- **CAME-ConfFP8:** stores blockwise FP8-E4M3 first moment $m_q$ ($p + 4\lfloor p/128\rfloor$ bytes), FP32 factored second moment $(R, C)$ ($4(m+n)$ bytes), and FP32 factored confidence matrix $(R_u, C_u)$ ($4(m+n)$ bytes), totaling:
  $$\text{Bytes}_{\text{CAME-ConfFP8}}(m, n) = m n + 4 \lfloor m n / 128 \rfloor + 8(m + n).$$
- **Adafactor-BlockFP8-EMA:** omits the factored confidence matrix $(R_u, C_u)$, totaling:
  $$\text{Bytes}_{\text{Adafactor-FP8}}(m, n) = m n + 4 \lfloor m n / 128 \rfloor + 4(m + n).$$

## 2. Sublinearity & >6x Compression Guarantee
- **Theorem (`factored_strictly_sublinear`):** For all $m, n \ge 3$, $m + n < m n$.
- **Theorem (`blockwise_scale_overhead_bound`):** The FP32 block-scale metadata overhead $4\lfloor p/128\rfloor$ is strictly at most $p/32$ (3.125% of the 1-byte FP8 payload).
- **Theorem (`came_beats_6x_general`):** For any square matrix $n \times n$ with $n \ge 64$:
  $$6 \cdot \text{Bytes}_{\text{CAME-ConfFP8}}(n, n) \le 8 n^2 = \text{Bytes}_{\text{FP32-AdamW}}(n, n).$$
  At $128 \times 128$ (`came_beats_6x_at_128`), `CAME-ConfFP8` achieves **6.919x** reduction ($131{,}072 \to 18{,}944$ B) and `Adafactor-BlockFP8-EMA` achieves **7.314x** (`adafactor_fp8_beats_7x_at_128`). At $1024 \times 1024$ (`came_beats_7x_at_1024`), `CAME-ConfFP8` achieves **7.642x**.

## 3. Confidence-Guided Damping & Unbiased Stochastic FP8
- **Confidence Matrix Damping (`confidence_damping_monotone`):** Factoring the squared deviation $U_t = (u_t - m_q)^2$ into $(R_u, C_u)$ yields a non-negative variance proxy $\hat{S}_t \ge 0$; dividing by $\sqrt{\hat{S}_t + 1}$ satisfies $\sqrt{\hat{S}_t + 1} \ge 1$, attenuating outlier-driven updates without destabilizing well-conditioned directions.
- **Why Global FP8 Fails:** Under a $60\times$ row outlier channel (and $12\times$ burst spikes), the squared-gradient dynamic range spans $> 5 \times 10^5$, exceeding FP8-E4M3's representable range under a single global scale and crushing non-outlier channels to zero. Blockwise scaling ($B=128$) isolates outliers to their local block, preserving accuracy across all remaining blocks.
