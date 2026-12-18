# Ledger: Online Continual LoRA / MoE Adapter Merging (`OrthoSubspace-LoRA-Merge` & `OrthoMoE-LoRA`)
- **Directory:** `continual-lora-merging-catastrophe/`
- **Audit Section(s):** `Section 4.6, 5.4`
- **Verification Contract:** `python3 continual-lora-merging-catastrophe/verify.py` (`PASS`)
- **Last Updated:** Wave 18 / 7-Loop Extension 1/7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Alg 1: `OrthoSubspace-LoRA-Merge`** (Unsaturated $K \cdot r + r_0 \le d$) | `[PROMISING]` | **`100.00%`** AvgAcc, **`100.00%`** BaseAcc, **`+0.00%`** BWT (`0.00%` max forgetting), **`0.0000`** cosine interference, **`1.388e-15`** FP64 max drift across $K \in \{2,4,8\}$ (`+42.66 pp` over `linear_avg` at $K=8$) | Exact FP64 null-space invariance (`<1e-13`) | Zero backward forgetting and zero base drift while $K \cdot r + r_0 \le d$; hits hard pigeonhole wall once $K \cdot r + r_0 > d$ |
| **Novel Alg 2: `OrthoMoE-LoRA`** (Adaptive Capacity- & Interference-Gated MoE Fallback) | `[PROMISING]` | **`100.00%`** AvgAcc, **`100.00%`** BaseAcc, **`+0.00%`** BWT, **`0.0000`** within-bank cosine interference, **`100.0%`** task-ID-free router accuracy across all $K \in \{2,4,8,16,32,64\}$ with only **$M \in \{1,1,1,2,4,9\}$** banks (**`7.1×`** compression at $K=64$; `+46.43 pp` vs TIES, `+44.88 pp` vs DARE-TIES) | Exact within-bank FP64 invariance (`<1e-13`) | Scales cleanly past subspace saturation by spawning a new orthogonal bank whenever $r_{\text{used}} + r > \gamma d$ or $\eta_t < \tau_{\text{retain}}$ |
| **TIES-Merging & Moderate DARE-TIES (`ties`, `dare_p50`)** | `[MIXED]` | `100.00%` at $K \le 8$, `96.09%–97.81%` at $K=16$, drops to `82.50%–83.71%` at $K=32$ (`-13.67%` to `-13.91%` BWT) and **`53.57%–55.12%`** at $K=64$ (`-24.38%` to `-27.40%` BWT, `72.50%–78.75%` max forgetting) | Approximate / lossy | Strong single-matrix baseline for small $K \le 16$, but still suffers $1/K_{\text{aligned}}$ dilution and subspace interference at large $K$ |
| **Naive Uniform $1/K$ Linear Averaging (`linear_avg`)** | `[NOT PROMISING]` | Collapses from `100.00%` ($K=2$) to **`57.34%`** ($K=8$, `-31.07%` BWT), `32.42%` ($K=16$), `21.45%` ($K=32$), and **`13.81%`** at $K=64$ (`83.75%` max forgetting, `0.09×` spectral norm dilution) | Lossy ($O(1/K)$ attenuation) | Exact $1/K$ signal dilution ($1/K^2$ energy collapse) destroys task representations once $K \ge 8$ |
| **Unscaled Sum Merging (`unscaled_sum`)** | `[NOT PROMISING]` | Blows up spectral norm **`3.50×–5.46×`** (`8.92×` under 8% aligned base bleed), crushing BaseAcc to **`1.25%`** at $K=32$ and **`0.00%`** at $K=64$ (`30.00%` at $K=16$ under bleed); AvgAcc falls to `82.03%` (`-13.10%` BWT) at $K=64$ | Lossy (unbounded norm growth) | Unbounded spectral norm and base-subspace perturbation destroy pretraining capabilities |
| **Aggressive DARE ($p \ge 0.90$) on Rank-8 Adapters (`dare_p90`, `dare_p95`)** | `[NOT PROMISING]` | Injects **`8.97×`** ($p=0.90$) to **`19.22×`** ($p=0.95$) MSE variance, explodes rank-8 effective rank `7.8 -> 61.2`, slashes top-8 subspace energy to **`10.47%` / `5.60%`** and rank-1 cosine to **`0.3163` / `0.2212`**, collapsing $K=64$ AvgAcc to **`14.18%`** | Lossy ($\frac{p}{1-p}$ variance explosion) | $1/(1-p)$ rescaling amplifies random-mask noise by $9\times$–$19\times$, destroying low-rank structure |
| **Single-Matrix Orthogonal Merge Past Saturation (`ortho_single`, $K \cdot r + r_0 > d$)** | `[NOT PROMISING]` | Hits exact pigeonhole wall at $K=15$ (`null_dim == 0`, $\eta_{16} = 0.0$), collapsing AvgAcc from `100.00%` ($K \le 8$) to **`93.98%`** ($K=16$), **`53.55%`** ($K=32$), and **`34.04%`** ($K=64$) | Exact on first $d/r$ tasks; 0% on rest | Zero null-space remains once $K \cdot r + r_0 \ge d$; requires MoE bank splitting (`OrthoMoE-LoRA`) |

## Reusable Verified Primitives (For Other Problems)
- **`OrthoSubspaceLoRAMerger` (`continual-lora-merging-catastrophe/merging_algorithms.py`)**: Two-pass DGKS re-orthogonalized Gram-Schmidt + SVD incremental null-space projector (`P_perp = I - Q Q^T`) with base-subspace protection and `<1e-13` FP64 backward-invariance guarantee (`1.388e-15` verified).
- **`OrthoMoELoRAMerger` (`continual-lora-merging-catastrophe/merging_algorithms.py`)**: Capacity-gated ($r_{\text{used}} + r \le \gamma d$) and interference-gated ($\eta_t \ge \tau_{\text{retain}}$) orthogonal MoE adapter bank manager with task-ID-free subspace-projection routing (`100.0%` router accuracy, `7.1×` bank compression at $K=64$).
- **Lean 4.36.0 Machine-Checked Theorems (`continual-lora-merging-catastrophe/proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms)**: 15 formal theorems (`ortho_zero_interference_matvec`, `ortho_nullspace_factor_zero`, `ortho_sequential_invariance`, `ortho_pythagorean_norm_sq`, `subspace_capacity_ceiling`, `saturation_zero_nullspace`, `saturation_forced_overlap`, `linear_avg_signal_dilution`, `linear_avg_energy_dilution_sq`, `unscaled_sum_aligned_blowup`, `dare_variance_inflation_p90`, `dare_variance_inflation_p95`, `moe_split_threshold_necessary`, `moe_min_experts_tight`, `moe_compression_over_unmerged`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Naive uniform $1/K$ linear averaging ($\Delta W = \frac{1}{K}\sum_{t=1}^K \Delta W_t$) to keep merged weight norms bounded across $K$ continual LoRA tasks.
  - **`breaks_at`:** $K \ge 8$ on $d=128, r=8$ (`AvgAcc = 57.34%`, `BWT = -31.07%`), collapsing to `32.42%` ($K=16$), `21.45%` ($K=32$), and **`13.81%`** at $K=64$ (`83.75%` max forgetting, `0.09×` spectral norm). Exact $1/K$ norm and $1/K^2$ energy dilution proved in `linear_avg_signal_dilution` & `linear_avg_energy_dilution_sq`.
  - **`salvage`:** Still useful for averaging multiple checkpoints/seeds of the *same* task where signal vectors are positively aligned ($\cos \approx 1$) rather than orthogonal.
  - **`closeness`:** Only viable for $K \le 2$–$4$ distinct tasks or homogeneous same-task soup averaging.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Unscaled task arithmetic sum ($\Delta W = \sum_{t=1}^K \Delta W_t$) to avoid $1/K$ signal dilution.
  - **`breaks_at`:** $K \ge 16$–$32$ whenever adapters have natural or aligned overlap with the base pretraining subspace: spectral norm blows up **`3.50×–5.46×`** (`8.92×` under 8% aligned base bleed), destroying `BaseAcc` to **`1.25%`** at $K=32$ and **`0.00%`** at $K=64$ (`30.00%` at $K=16$ under bleed), while `AvgAcc` falls to `82.03%` (`-13.10%` BWT, `3.246` functional interference) at $K=64$. Proved in `unscaled_sum_aligned_blowup`.
  - **`salvage`:** Unscaled additive merging is optimal *only after* explicit null-space orthogonalization (`OrthoSubspace-LoRA-Merge`) removes both base-subspace bleed and inter-task overlap.
  - **`closeness`:** Only works without projection when $K \le 8$ and all task input subspaces are strictly disjoint from both each other and the base distribution.

- **`kind`:** `counterexample`
  - **`strategy`:** Aggressive DARE random sparsification ($p \ge 0.90$) with $1/(1-p)$ rescaling on low-rank ($r=8$) LoRA adapters prior to merging.
  - **`breaks_at`:** $p \ge 0.90$: exact variance-to-signal ratio $\frac{p}{1-p} \ge 9\times$ (empirical **`8.97×`** at $p=0.90$, **`19.22×`** at $p=0.95$), inflating rank-8 effective rank from `7.8` to `61.2`, slashing top-8 singular subspace energy to **`10.47%`** ($p=0.90$) / **`5.60%`** ($p=0.95$) and rank-1 cosine fidelity to **`0.3163`** / **`0.2212`**, and collapsing $K=64$ continual accuracy to **`14.18%`** (`50.00%` already at $K=8$). Proved in `dare_variance_inflation_p90` & `dare_variance_inflation_p95`.
  - **`salvage`:** Moderate drop rates ($p \le 0.50$, variance $\le 1\times$) paired with TIES sign election remain competitive up to $K \le 16$ (`96.09%` AvgAcc).
  - **`closeness`:** High drop rates ($p \ge 0.90$) only survive on massive full-rank fine-tunes with extreme parameter redundancy, not compact low-rank ($r=8$) LoRA adapters.

- **`kind`:** `known_barrier`
  - **`strategy`:** Forcing single-matrix orthogonal null-space merging (`OrthoSubspace-LoRA-Merge`, $M=1$) past subspace saturation $K \cdot r + r_0 > d$.
  - **`breaks_at`:** Exact pigeonhole ceiling $K > (d - r_0)/r = 15$ at $d=128, r=8, r_0=8$: `null_dim` hits **`0`** after task 15, $\eta_{16} = 0.0$ identically, and continual accuracy collapses from `100.00%` ($K \le 8$) to `93.98%` ($K=16$), **`53.55%`** ($K=32$), and **`34.04%`** ($K=64$). Proved in `subspace_capacity_ceiling`, `saturation_zero_nullspace`, & `saturation_forced_overlap`.
  - **`salvage`:** Remains the exact optimal inner-bank merge operator inside `OrthoMoE-LoRA` as long as each bank is capped at $r_{\text{used}} \le \gamma d$.
  - **`closeness`:** Only sufficient as a single matrix ($M=1$) when total continual rank budget $K \cdot r + r_0 \le d$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `OrthoMoE-LoRA` with `lora-multi-tenant-serving/` (`RankCoalesce-LoRA` + `CSF-Pin`) so $K = 1000$ continual adapters compress into $M \approx 140$ orthogonal MoE banks that fit directly inside HBM without PCIe thrashing.
- [ ] Replace exact SVD null-space updates with randomized sketching (`randomized-sketching-svd/` HMT $q=1$) for $d \ge 4096$ transformer layers to cut per-task merge cost from $O(d^2 r)$ to $O(d r^2)$.
- [ ] Extend `OrthoMoE-LoRA` to multi-layer nonlinear transformer blocks where upstream layer perturbations shift downstream input covariance $Q^{(\ell)}$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6 / 5.4:** `[Empirical Note — Promising]` `OrthoSubspace-LoRA-Merge` achieves `100.00%` continual accuracy, `0.00%` forgetting, and `1.388e-15` FP64 null-space invariance in the unsaturated regime ($K \cdot r + r_0 \le d$), while `OrthoMoE-LoRA` (capacity- & interference-gated MoE fallback + task-ID-free subspace router) sustains `100.00%` continual accuracy and `100.00%` base retention across $K \in \{2..64\}$ with only $M = 9$ banks (`7.1×` compression, `+46.43 pp` over TIES at $K=64$); 15 theorems machine-checked in Lean 4.36.0 (`proofs.lean`, 0 sorry). See `knowledge/ledgers/continual-lora-merging-catastrophe.md`.
- **Section 4.6 / 5.4:** `[Empirical Note — Not Promising / Falsified]` Four continual LoRA merging dead ends falsified with exact thresholds: uniform $1/K$ linear averaging (`13.81%` at $K=64$), unscaled sum (`0.00%` base accuracy & `5.46×–8.92×` spectral blowup at $K=64$), aggressive DARE $p \ge 0.90$ on rank-8 adapters (`8.97×–19.22×` MSE variance & `0.3163`/`0.2212` rank-1 cosine collapse), and single-matrix orthogonal merge past $K \cdot r > d$ (`null_dim=0`, `34.04%` at $K=64$). See `knowledge/ledgers/continual-lora-merging-catastrophe.md`.
