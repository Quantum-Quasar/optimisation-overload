# AWQ Salient-Channel Equivalence Scaling (`frontier-opt-r6-oss-awq-salient-equiv-scale`)

OSS extraction and formal verification of **Activation-Aware Weight Quantization (AWQ) Salient-Channel Equivalence Scaling**, extracted from **`mit-han-lab/llm-awq`** (`awq/quantize/auto_scale.py`, `_search_module_scale`).

## Core Mechanism

For a linear layer preceded by RMSNorm (`X = RMSNorm(H; γ)`), AWQ inserts an exact diagonal equivalence transform `diag(s)` with `s_j > 0`:
$$(X \,\mathrm{diag}(s)^{-1})\,(\mathrm{diag}(s)\, W) = X W$$
and absorbs `diag(s)^{-1}` **offline** into the preceding RMSNorm gain $\gamma' = \gamma \odot s^{-1}$:
$$\mathrm{RMSNorm}(H;\, \gamma / s)\, Q_{\text{INT4}}(\mathrm{diag}(s)\, W) \approx \mathrm{RMSNorm}(H;\, \gamma)\, W$$
Following `mit-han-lab/llm-awq`, per-channel scales are searched over a 21-point grid $\alpha \in \{0, 0.05, \dots, 1.0\}$:
$$s_j(\alpha) = \frac{\max(\mathrm{mean}(|X_j|),\, 10^{-4})^\alpha}{\sqrt{\max_k s_k \cdot \min_k s_k}}$$
protecting the top-1% salient high-activation channels during group-wise INT4 quantization (`group_size = 128`) at **zero runtime inference overhead**.

## Empirical Results (`python3 sim.py`, `B=256, D_in=512, D_out=512, g=128`, 1% $22\times$ salient channels)

- **Pre-quantization direct equivalence max error:** `4.44e-15` (`< 1e-12`)
- **Pre-quantization RMSNorm absorption max error:** `5.33e-15` (`< 1e-12`)
- **Quantized RMSNorm fusion parity max error:** `4.88e-15` (`< 1e-12`, 0 extra runtime FLOPs)

| Method (INT4, `group_size=128`) | Output MSE | SQNR (dB) | vs Naive RTN |
| :--- | :---: | :---: | :---: |
| Naive Group-Wise INT4 RTN (`alpha=0`) | 0.093126 | 18.703 | 1.00× |
| Weight-Only Scaling (no activation) | 0.092369 | 18.738 | 1.01× |
| Over-Scaled AWQ (`alpha=2.0`) | 0.973299 | 8.511 | 10.45× worse |
| **AWQ Optimal (`alpha*=0.30`, RMSNorm-fused)** | **0.030271** | **23.583** | **3.08× MSE reduction (+4.88 dB)** |

## Formal Proofs (`proofs.lean`)

Pure Lean 4 `Init` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`s) proving **11 main theorems** (12 total including helper):
1. `diag_scale_invariance_scalar`, `dot_product_diag_scale_invariance`: exact algebraic invariance `(x / s) * (s * w) = x * w` over exact rationals (`RatQ`) for scalar and arbitrary multi-channel dot products.
2. `rmsnorm_absorption_exact`, `rmsnorm_linear_fused_zero_overhead`: exact offline absorption into preceding RMSNorm gain `γ' = γ / s`.
3. `quant_error_shrinkage_strict`, `quant_error_crossover_iff`, `mse_quadratic_reduction_ge_4x`: strict error shrinkage under `s > 1`, exact crossover boundary `Δ' < s * Δ`, and quadratic `≥ 4×` MSE reduction for `s ≥ 2`.
4. `overscaling_degrades_nonsalient`, `awq_grid_search_dominates_rtn`, `zero_inference_overhead_flops`, `scale_composition_invariance`: over-scaling degradation on non-salient channels, grid-search dominance over naive RTN, zero runtime FLOP overhead, and scale composition closure.

## Reproduction

```bash
/home/spark/.elan/bin/lean frontier-opt-r6-oss-awq-salient-equiv-scale/proofs.lean
python3 frontier-opt-r6-oss-awq-salient-equiv-scale/verify.py
python3 -m pytest frontier-opt-r6-oss-awq-salient-equiv-scale/test_awq_equiv_scale.py -v
```
