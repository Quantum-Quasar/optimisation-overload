# `frontier-opt-r8-galore-lowrank-grad-proj`: GaLore (Gradient Low-Rank Projection)

## Technical Overview

**GaLore** (Zhao et al., ICML 2024) exploits the low-rank structure of neural-network layer gradients $G \in \mathbb{R}^{m \times n}$ to compress Adam optimizer states (`M, V`) by **`5x–10x+`** while preserving **full-rank weight updates**:
1. **Periodic SVD Subspace Projection (every $T$ steps):** Compute orthonormal $P \in \mathbb{R}^{m \times r}$ ($P^T P = I_r$) from the top-$r$ singular vectors of $G$ (choosing left $P \in \mathbb{R}^{m \times r}$ when $m > n$ and right $Q \in \mathbb{R}^{n \times r}$ when $m \le n$ to strictly minimize memory).
2. **Compact Subspace Adam:** Project $R_t = P^T G_t \in \mathbb{R}^{r \times n}$ and maintain Adam moments $(M_r, V_r) \in \mathbb{R}^{r \times n}$ in $O(rn)$ memory instead of $O(mn)$.
3. **Full-Rank Back-Projection:** Update full-rank weights via $W_{t+1} = W_t - \eta \, P \, \mathrm{Adam}(R_t)$. Because $P$ refreshes periodically every $T$ steps, the cumulative update $\Delta W = \sum_{k=1}^{K} \Delta W_k$ spans up to $\min(m, n, K r)$ rank — overcoming LoRA's permanent rank-$r$ ceiling!

## Formal Lean 4 Theorem Inventory (`proofs.lean`)

14 machine-checked theorems in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `galore_memory_strictly_less_than_adam` | `2rn + mr < 2mn` whenever `r(2n + m) < 2mn` |
| 2 | `galore_square_matrix_compression_bound` | `3rc <= 2n` guarantees `>= c`-fold optimizer memory compression |
| 3 | `galore_256x256_concrete_compression` | Verified at `256 x 256`: `r=16` gives `>10x` (`10.67x`), `r=32` gives `>5x` (`5.33x`) |
| 4 | `galore_left_vs_right_projection_memory_optimal` | `m <= n` implies right projection `2mr + nr <= 2rn + mr` (and symmetrically `n <= m`) |
| 5 | `galore_total_memory_with_weights` | Total training memory `mn + 2rn + mr < 3mn` |
| 6 | `projector_idempotent_abstract` | `P^T P = I` implies `(P P^T)(P P^T) = P P^T` |
| 7 | `orth_projection_preserves_inner_product` | `P^T P = I` implies `(P R1)^T (P R2) = R1^T R2` |
| 8 | `orth_projection_preserves_frobenius_norm` | Exact `||P R||_F^2 = ||R||_F^2` under orthonormal `P` |
| 9 | `low_rank_zero_error_reconstruction` | `G = P C` implies `P (P^T G) = G` (exact zero-error reconstruction) |
| 10 | `pythagorean_projection_energy_split` | `||G||_F^2 = ||G_proj||_F^2 + ||G_res||_F^2` and `||G_proj||_F^2 <= ||G||_F^2` |
| 11 | `galore_periodic_subspace_rank_exceeds_lora` | `r < min(min(m, n), K * r)` for `K >= 2`, `1 <= r < min(m, n)` |
| 12 | `galore_achieves_full_rank_in_ceil_steps` | Full rank `min(m, n)` recovered in `K = ceil(min(m, n) / r)` switches |
| 13 | `lora_permanent_rank_deficit` | Permanent LoRA rank deficit `0 < min(m, n) - r` |
| 14 | `periodic_svd_amortization_reduction` | Periodic `T`-step refresh eliminates `(T - 1) * S` SVDs over `T * S` steps |

## Verified Benchmarks

### 1. Exact FP64 Orthogonal Projector Algebra (`128 x 128, r = 16`)
- Idempotence `||(P P^T)^2 - P P^T||_F`: **`4.69e-15`** (`< 1e-12`)
- Norm preservation `| ||P R||_F - ||R||_F |`: **`7.11e-15`** (`< 1e-12`)
- Zero-error rank-`r` reconstruction `||G - P(P^T G)||_F`: **`7.24e-13`** (`< 1e-12`)
- Pythagorean energy split error: **`0.00e+00`**

### 2. Full-Rank `256 x 256` Optimization (`400` Steps, `T = 20`)
| Method | Final Loss | Rel. Error | Effective Rank | Optimizer State (FP32) | Compression | SVD Calls (Amort.) |
|---|---:|---:|---:|---:|---:|---:|
| `full_adam` | `0.00044` | `0.0085` | `256 / 256` | `512.0 KB` | `1.00x` | 0 |
| `fixed_lora_r16` | `2.59273` | `0.7270` | `16 / 256` | `64.0 KB` | `8.00x` | 0 |
| **`galore_r16`** | **`0.39557`** | **`0.3142`** | **`256 / 256`** | **`48.0 KB`** | **`10.67x`** | **20 (`20.0x`)** |
| `fixed_lora_r32` | `1.98823` | `0.6451` | `32 / 256` | `128.0 KB` | `4.00x` | 0 |
| **`galore_r32`** | **`0.24339`** | **`0.2198`** | **`256 / 256`** | **`96.0 KB`** | **`5.33x`** | **20 (`20.0x`)** |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/frontier-opt-r8-galore-lowrank-grad-proj
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
