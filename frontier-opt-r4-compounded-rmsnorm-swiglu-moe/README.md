# Compounded RMSNorm + Shared-Base/Delta + Gate-First Sparse SwiGLU MoE Super-Kernel

Compounds three pure algebraic optimizations into a single verified MoE SwiGLU Super-Kernel:
1. **RMSNorm Scale Absorption:** $W_{\text{fused}} = W\,\mathrm{diag}(\gamma)$, eliminating runtime $\gamma$ HBM reads and scale multiplies.
2. **MoE Shared-Base + Low-Rank Delta Factoring:** $W_e\,\mathrm{diag}(\gamma) = W_{\text{base}}\,\mathrm{diag}(\gamma) + U_e (V_e^\top \mathrm{diag}(\gamma))$, computing $\hat{x}\,W_{\text{base}}^{\text{fused}\top}$ **once** per token instead of $k$ times.
3. **SwiGLU Gate-First Activation-Sparsity Early-Exit:** Evaluating gated activations first and skipping both $u_j$ and row $j$ of $W_{\text{down}}$ wherever $|\mathrm{silu}(g_j)| \le \tau$.

## Verified Exact FP64 Parity (`tau = 0.0`, 25% Exact Zero-Gate Channels)
- **Max abs error:** `3.109e-15` (`< 1e-12`)
- **Relative L2 error:** `4.336e-16` (`< 1e-12`)

## Verified Compounded Ablation Table (`k=8`, `d=4096`, `d_ff=2048`, `r=64`, BF16)

| Configuration | FLOPs / Tok | FLOP Speedup | HBM / Tok | HBM Speedup | Sparsity | Rel L2 Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_dense_moe` | `402.67M` | `1.00x` | `402.68 MB` | `1.00x` | `0.0%` | `0.0000` |
| `opt1_rmsnorm_absorb_only` | `402.65M` | `1.00x` | `402.65 MB` | `1.00x` | `0.0%` | `0.0000` |
| `opt2_base_delta_only` | `69.22M` | `5.82x` | `69.23 MB` | `5.82x` | `0.0%` | `0.0000` |
| `opt3_gate_sparsity_only` (`tau=0.10`) | `365.66M` | `1.10x` | `365.67 MB` | `1.10x` | `13.8%` | `0.0180` |
| **`compounded_lossless_tau0`** | **`69.21M`** | **`5.82x`** | **`69.21 MB`** | **`5.82x`** | `0.0%` | **`0.0000`** |
| **`compounded_superkernel_tau010`** | **`66.31M`** | **`6.07x`** | **`66.31 MB`** | **`6.07x`** | `13.8%` | **`0.0180`** |

**Gate-First Sparsity Pareto Sweep (`compounded`):**
- `tau=0.00`: `0.0%` sparsity, `SQNR=274.87 dB`, `5.82x` speedup (exact lossless)
- `tau=0.05`: `6.8%` sparsity, `RelL2=0.0055`, `SQNR=45.19 dB`, `5.94x` speedup
- `tau=0.10`: `13.8%` sparsity, `RelL2=0.0180`, `SQNR=34.88 dB`, `6.07x` speedup
- `tau=0.15`: `21.1%` sparsity, `RelL2=0.0378`, `SQNR=28.44 dB`, `6.24x` speedup
- `tau=0.30`: `64.7%` sparsity, `RelL2=0.2126`, `SQNR=13.45 dB`, `8.70x` speedup
- `tau=0.70`: `77.6%` sparsity, `RelL2=0.3063`, `SQNR=10.28 dB`, `9.86x` speedup (graveyard collapse)

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
10 pure Lean 4 `Init` theorems (zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `rmsnorm_absorption_dot`: Exact dot-product invariance `(x ⊙ γ) · w = x · (w ⊙ γ)`.
2. `rmsnorm_commutes_with_base_plus_delta_vec`: Vector commutation `(w_base + w_delta) ⊙ γ = w_base ⊙ γ + w_delta ⊙ γ`.
3. `rmsnorm_commutes_with_base_plus_delta_dot`: Inner-product commutation of RMSNorm absorption and Base+Delta.
4. `rmsnorm_absorbs_into_lowrank_v`: Exact absorption of `γ` into low-rank delta right factor `V_e^T diag(γ)`.
5. `shared_base_reuse_sum_identity`: Exact equivalence of evaluating `x W_base` once vs `k` times across top-`k` experts.
6. `zero_gate_exact_skip_term`: Exact zero-gate annihilation `(0 * u_j) * d_j = 0`.
7. `zero_gate_exact_skip_dot`: Exact SwiGLU down-projection invariance under skipping all zero-gate channels.
8. `shared_base_delta_flop_dominance`: Strict FLOP reduction of Shared-Base+Delta when $k r (d + d_{\text{ff}}) < (k - 1) d d_{\text{ff}}$.
9. `gate_first_sparsity_up_down_savings`: Strict Up+Down FLOP reduction $2(d_{\text{ff}} - s)d < 2 d_{\text{ff}} d$.
10. `compounded_superkernel_strict_dominance`: Strict FLOP dominance of the 3-way compounded Super-Kernel over baseline and every standalone optimization.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean frontier-opt-r4-compounded-rmsnorm-swiglu-moe/proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r4-compounded-rmsnorm-swiglu-moe/verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache frontier-opt-r4-compounded-rmsnorm-swiglu-moe/
```
