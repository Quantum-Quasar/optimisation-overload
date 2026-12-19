# Frontier Algorithmic Optimization (Round 3): RMSNorm/LayerNorm Scale-Weight Absorption & Zero-Mean Projection Folding

Eliminates redundant runtime normalization elementwise FLOPs and HBM traffic via three exact algebraic transformations:

1. **RMSNorm Scale-Weight Absorption**: Offline folding `W_fused = W diag(γ)` eliminates **100%** of runtime `γ`-multiplications and `γ` HBM reads (`W (γ ⊙ x) = (W diag(γ)) x`).
2. **LayerNorm Zero-Mean Projection & Affine Folding**: Offline folding `W_g = W diag(γ)`, `W_centered = W_g - mean_row(W_g)`, `b_fused = b + W β` eliminates runtime `x - μ` materialization, `γ`-multiplies, `β`-additions, and all `γ`/`β` HBM reads (`W_g (x - μ 1) = W_centered x`).
3. **Scalar-Postponed Normalization**: Exploiting linearity `W (s x) = s (W x)`, applies `s = 1 / rms(x)` (or `1 / std(x)`) to the smaller output vector when `d_out < d_in` — or folds `s` directly into the per-token dequantization scale of an FP8/INT8 GEMM epilogue for **100% standalone scaling FLOP elimination**.

## Verified Exact Parity (`64×512 -> 64×128`, FP64, target `< 1e-12`)

| Transformation | Rel. Frobenius Error | Max Abs Error |
| :--- | :---: | :---: |
| **RMSNorm Absorbed** (`W_fused = W diag(γ)`) | `2.459e-16` | `1.776e-15` |
| **RMSNorm Absorbed + Scalar-Postponed** | `7.572e-16` | `6.661e-15` |
| **LayerNorm Mean-Centered + Affine-Folded + Postponed** | `7.714e-16` | `6.217e-15` |

## Verified Elementwise FLOP & HBM Traffic Savings (`T = 4096`, BF16)

| Projection Shape | Norm | Standard Elem FLOPs | Optimized Elem FLOPs | FLOP Savings | HBM Traffic Saved |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GQA K/V Proj (`8192 -> 1024`)** | RMSNorm | `67,108,864` | `4,194,304` | **`93.75%`** | `33.34%` |
| **GQA K/V Proj (`8192 -> 1024`)** | LayerNorm | `134,217,728` | `4,194,304` | **`96.88%`** | `33.34%` |
| **FFN Down Proj (`28672 -> 8192`)** | RMSNorm | `234,881,024` | `33,554,432` | **`85.71%`** | `33.34%` |
| **MoE Router (`8192 -> 64`)** | RMSNorm | `67,108,864` | `262,144` | **`99.61%`** | `33.34%` |
| **FP8 Epilogue-Folded (`8192 -> 8192`)** | RMSNorm | `67,108,864` | `0` | **`100.00%`** | `33.34%` |
| **LM Head (`8192 -> 128256`)** *(graveyard)* | RMSNorm | `67,108,864` | `525,336,576` | `-682.81%` | `33.34%` |

## Lean 4 Formal Theorem Inventory (`proofs.lean` — 12 Theorems, Pure `Init`)

Zero `Mathlib`, zero `sorry`, zero custom `axiom`s:
1. `dot_scale_absorption`: `(w ⊙ γ) · x = w · (γ ⊙ x)`
2. `matvec_weight_absorption`: `((W diag(γ)) x)_i = (W (γ ⊙ x))_i`
3. `scalar_postponed_dot`: `w · (s x) = s (w · x)`
4. `scalar_postponed_matvec`: `(W (s x))_i = s (W x)_i`
5. `combined_rmsnorm_absorption_and_postpone`: `W (s (γ ⊙ x)) = s ((W diag(γ)) x)`
6. `centered_weight_sum_zero`: `∑ (d * w_j - ∑ w_k) = 0`
7. `mean_centering_projection_absorption`: `∑ (d * w_j - S_w) x_j = ∑ w_j (d * x_j - S_x)`
8. `layernorm_full_affine_folding`: Exact algebraic equivalence of folded `(γ, β, mean-centering)` LayerNorm + Linear
9. `gamma_flops_fully_eliminated`: `2 * (T * d_in) - T * d_in = T * d_in`
10. `postponed_scaling_strictly_fewer_flops`: `d_out < d_in -> T * d_out < T * d_in` with exact savings `T * (d_in - d_out)`
11. `postponed_scaling_crossover_penalty`: `d_in < d_out -> T * d_in < T * d_out`
12. `layernorm_total_elementwise_savings`: `d_out < d_in -> 4*T*d_in - T*d_out > 3*T*d_in`

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
