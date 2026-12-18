# Online Continual LoRA / MoE Adapter Merging: Cross-Task Interference & Catastrophic Forgetting Bounds

Prior lab `lora-multi-tenant-serving/` served hundreds of separate adapters dynamically without merging. In continual online learning, however, systems frequently merge $K$ sequential LoRA adapters ($\Delta W_1, \dots, \Delta W_K$) into base weights $W_0$ or a compact MoE pool—where naive linear averaging causes $O(1/K)$ signal dilution, unscaled summing blows up spectral norm and destroys base pretraining accuracy, aggressive DARE ($p \ge 0.9$) destroys low-rank signal, and single-matrix orthogonal projection hits a hard pigeonhole saturation wall at $K \cdot r > d$.

## Algorithms Investigated

1. **Novel Algorithm 1 — `OrthoSubspace-LoRA-Merge`** (`merging_algorithms.py::OrthoSubspaceLoRAMerger`):
   Online two-pass DGKS Gram-Schmidt / SVD null-space projection ($\Delta W_t^\perp = \Delta W_t (I - Q Q^\top)$) with explicit base-subspace protection $Q_0$. Guarantees exact zero backward forgetting (`<1e-13` FP64 drift, empirical `1.388e-15`) whenever $K \cdot r + r_0 \le d$.
2. **Novel Algorithm 2 — `OrthoMoE-LoRA`** (`merging_algorithms.py::OrthoMoELoRAMerger`):
   Adaptive capacity- and interference-gated MoE routing fallback. Packs tasks orthogonally inside each bank up to subspace utilization $\gamma d$ ($\gamma = 0.75$) and energy-retention threshold $\tau_{\text{retain}} = 0.75$, spawning a new merged bank only upon saturation or high interference, paired with a task-ID-free subspace-projection router.
3. **Strong Published Baselines:**
   - **TIES-Merging** (`ties`, Yadav et al., NeurIPS 2023): top-20% magnitude trim, sign-mass election, disjoint mean.
   - **DARE-TIES** (`dare_p50`, Yu et al., ICML 2024): random drop $p=0.5$ + $1/(1-p)$ rescale + TIES.
4. **Explicitly Falsified Dead Ends:**
   - **Dead End 1 (`linear_avg`):** Uniform $\frac{1}{K}\sum \Delta W_t$ linear averaging ($1/K$ signal dilution, $1/K^2$ energy collapse).
   - **Dead End 2 (`unscaled_sum`):** Unscaled $\sum \Delta W_t$ merging (spectral norm blowup + base pretraining destruction).
   - **Dead End 3 (`dare_p90`, `dare_p95`):** Aggressive DARE drop rate $p \ge 0.9$ on low-rank $r=8$ / rank-1 adapters ($9\times$–$19\times$ variance explosion).
   - **Dead End 4 (`ortho_single` past $K \cdot r > d$):** Single-matrix orthogonal merge past subspace saturation (pigeonhole zero-null-space wall).

## Headline Quantitative Results ($d = 128, r = 8, r_0 = 8$, seed `42`)

| $K$ | Method | AvgAcc | BaseAcc | BWT | MaxFgt | CosInt | SpecRatio | Experts $M$ | RouterAcc |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8** | `linear_avg` | 57.34% | 100.00% | -31.07% | 73.75% | 0.0000 | 0.16× | 1 | 100.0% |
| **8** | `dare_p90` | 50.00% | 100.00% | -30.54% | 76.25% | 0.0000 | 0.46× | 1 | 100.0% |
| **8** | `ties` | 100.00% | 100.00% | +0.00% | 0.00% | 0.0000 | 0.80× | 1 | 100.0% |
| **8** | `ortho_single` | **100.00%** | **100.00%** | **+0.00%** | **0.00%** | **0.0000** | 1.28× | 1 | 100.0% |
| **8** | `ortho_moe` | **100.00%** | **100.00%** | **+0.00%** | **0.00%** | **0.0000** | 1.28× | 1 | 100.0% |
| **32** | `linear_avg` | 21.45% | 100.00% | -23.47% | 80.00% | 0.0256 | 0.11× | 1 | 100.0% |
| **32** | `unscaled_sum` | 99.45% | **1.25%** | -0.52% | 6.25% | 0.0256 | **3.50×** | 1 | 100.0% |
| **32** | `ties` | 83.71% | 100.00% | -13.91% | 37.50% | 0.0256 | 0.77× | 1 | 100.0% |
| **32** | `dare_p50` | 82.50% | 100.00% | -13.67% | 56.25% | 0.0256 | 0.86× | 1 | 100.0% |
| **32** | `ortho_single` | **53.55%** | 100.00% | +0.00% | 0.00% | 0.0000 | 1.48× | 1 | 100.0% |
| **32** | `ortho_moe` | **100.00%** | **100.00%** | **+0.00%** | **0.00%** | **0.0000** | 1.39× | **4** | **100.0%** |
| **64** | `linear_avg` | **13.81%** | 100.00% | -14.78% | 83.75% | 0.0310 | 0.09× | 1 | 100.0% |
| **64** | `unscaled_sum` | 82.03% | **0.00%** | -13.10% | 45.00% | 0.0310 | **5.46×** | 1 | 100.0% |
| **64** | `ties` | 53.57% | 100.00% | -27.40% | 78.75% | 0.0310 | 0.75× | 1 | 100.0% |
| **64** | `dare_p50` | 55.12% | 100.00% | -24.38% | 72.50% | 0.0310 | 0.81× | 1 | 100.0% |
| **64** | `dare_p90` | **14.18%** | 100.00% | -14.38% | 80.00% | 0.0310 | 0.18× | 1 | 100.0% |
| **64** | `ortho_single` | **34.04%** | 100.00% | +0.00% | 0.00% | 0.0000 | 1.47× | 1 | 100.0% |
| **64** | `ortho_moe` | **100.00%** | **100.00%** | **+0.00%** | **0.00%** | **0.0000** | 1.39× | **9** | **100.0%** |

## DARE Drop-Rate Audit on Rank-8 & Rank-1 Adapters

| Drop Rate $p$ | Theory Var Ratio $\frac{p}{1-p}$ | Empirical MSE Ratio | Effective Rank | Top-8 Subspace Energy | Rank-1 Cosine Fidelity |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.00× | 0.00× | 7.8 | 100.00% | 1.0000 |
| 0.50 | 1.00× | 1.00× | 37.1 | 50.57% | 0.7047 |
| 0.80 | 4.00× | 3.96× | 58.1 | 20.25% | 0.4509 |
| **0.90** | **9.00×** | **8.97×** | **61.2** | **10.47%** | **0.3163** |
| **0.95** | **19.00×** | **19.22×** | **57.3** | **5.60%** | **0.2212** |

## Reproduction Commands

```bash
# 1. Machine-check all 15 Lean 4.36.0 core theorems (0 sorry, 0 custom axioms)
/usr/bin/lean continual-lora-merging-catastrophe/proofs.lean

# 2. Run deterministic verification contract (<25s on CPU, exits 0 on PASS)
python3 continual-lora-merging-catastrophe/verify.py

# 3. Run unit & numerical parity test suite
pytest -q continual-lora-merging-catastrophe/

# 4. Print full benchmark tables across K in {2, 4, 8, 16, 32, 64}
python3 continual-lora-merging-catastrophe/benchmark.py
```
