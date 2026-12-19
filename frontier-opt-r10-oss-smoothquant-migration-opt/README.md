# SmoothQuant: Mathematically Equivalent Activation-to-Weight Outlier Migration

Inspired by [`mit-han-lab/smoothquant`](https://github.com/mit-han-lab/smoothquant) (commit `c61476d`, `smoothquant/smooth.py::smooth_ln_fcs`).

## Algorithm & Algebraic Equivalence

LLM activations exhibit persistent per-channel outliers ($100\times$ larger than normal channels) that destroy per-tensor W8A8 INT8 quantization accuracy, while weights are comparatively smooth. SmoothQuant applies an **exact diagonal similarity transform**:
$$Y = X W = \left(X \operatorname{diag}(s)^{-1}\right)\left(\operatorname{diag}(s) W\right), \qquad s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$
with dead-channel safety clamping $s_j \ge 10^{-5}$.
- **Zero-Overhead LayerNorm / RMSNorm Fusion:** $\operatorname{diag}(s)^{-1}$ fuses offline into the preceding LayerNorm affine parameters ($\gamma' = \gamma / s$, $\beta' = \beta / s$) and $\operatorname{diag}(s)$ fuses into $W' = \operatorname{diag}(s) W$, incurring **0 extra runtime FLOPs**.
- **Minimax Dynamic-Range Balance at $\alpha = 0.5$:** Every channel satisfies $\max(|X'_j|) = \max(|W'_j|) = \sqrt{\max(|X_j|)\max(|W_j|)}$, strictly minimizing $\max(\text{range}(X'), \text{range}(W'))$ whenever $\text{range}(X) \neq \text{range}(W)$.

## Verified Headline Metrics (`python3 sim.py`)

Benchmark: LLM-like LayerNorm + Linear (`tokens=512, d_in=512, d_out=512`, 8 persistent `100×` outlier channels, per-tensor symmetric W8A8 INT8 GEMM):

| Method | $\max\|X'\|$ | $\max\|W'\|$ | W8A8 Output MSE | MSE Reduction vs Naive | Rel $L_2$ Error | FP32 Fusion Error | Runtime FLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Naive W8A8` | 368.74 | 0.207 | `0.62141` | 1.0× | 6.46% | — | 268,959,744 |
| `SmoothQuant α=0.00` | 53.55 | 1.000 | `0.62824` | 1.0× | 6.49% | `2.84e-14` | 268,959,744 |
| `SmoothQuant α=0.25` | 19.80 | 2.705 | `0.08717` | 7.1× | 2.42% | `1.78e-14` | 268,959,744 |
| **`SmoothQuant α=0.50`** | **7.32** | **7.318** | **`0.03167`** | **19.6×** | **1.46%** | **`2.13e-14`** | **268,959,744 (0 extra)** |
| `SmoothQuant α=0.60` | 4.91 | 10.896 | `0.03768` | 16.5× | 1.59% | `2.13e-14` | 268,959,744 |
| `SmoothQuant α=0.75` | 2.71 | 19.797 | `0.08580` | 7.2× | 2.40% | `2.13e-14` | 268,959,744 |
| `SmoothQuant α=1.00` | 1.00 | 53.554 | `0.62516` | 1.0× | 6.48% | `2.84e-14` | 268,959,744 |

- Per-channel minimax balance at $\alpha = 0.5$: $\max_j |r_{X,j}/s_j - r_{W,j} s_j| = \mathbf{2.66 \times 10^{-15}}$.
- Unfused online scaling would add `262,144` extra runtime divisions (`269,221,888` FLOPs); offline fusion adds **0**.

## Formal Lean 4 Proofs (`proofs.lean`)

**15 pure Lean 4 `Init` theorems** (**0 `Mathlib`**, **0 `sorry`**, **0 custom `axiom`s**) in namespace `SmoothQuantMigration`:
- **Exact Rational Diagonal Equivalence (8 theorems):** `qEq_refl`, `qEq_symm`, `qEq_trans`, `qAdd_congr`, `smoothquant_scalar_cancel`, `qSum_congr`, `smoothquant_dot_equivalence`, and **`smoothquant_matmul_equivalence`** (`(X * diag(s)^{-1}) * (diag(s) * W) = X * W`).
- **Zero-Overhead LayerNorm Fusion (3 theorems):** **`layernorm_fusion_equivalence`**, **`layernorm_fusion_zero_runtime_overhead`**, and `unfused_runtime_overhead_exact`.
- **Minimax Dynamic-Range Optimality at $\alpha = 0.5$ (4 theorems):** `range_product_invariant`, **`minimax_global_lower_bound`**, **`minimax_strict_reduction_when_imbalanced`**, and **`alpha_half_exact_range_balance`**.

## Reproduction Commands

```bash
# 1. Verify all 15 Lean 4 Init theorems
/home/spark/.elan/bin/lean proofs.lean

# 2. Run simulator benchmarks
python3 sim.py

# 3. Run standalone verification suite (exits 0)
python3 verify.py

# 4. Run pytest suite (9 tests)
python3 -m pytest -q
```
