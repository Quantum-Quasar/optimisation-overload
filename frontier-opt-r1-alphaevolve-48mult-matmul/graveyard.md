# Falsification Graveyard — `frontier-opt-r1-alphaevolve-48mult-matmul`

Documented rejected/naive algorithmic variants with quantitative failure modes.

## 1. Naive Un-CSE'd AlphaEvolve-48 at Small Matrix Sizes (`n <= 64`)
- **Failure Mode:** Directly contracting the raw `(U, V, W)` factor matrices requires **1,544 complex additions** per 4×4 block (vs 48 for Naive and 165 for Winograd-CSE) — a **32.2× additive overhead** over Naive.
- **Quantitative Impact:** Even after greedy pairwise CSE reduces additions by **59.33%** (`1,544 → 628`), total scalar ops (mults + adds) only cross below Naive at depth `k = 9` (`n = 4^9 = 262,144`) and below Winograd-CSE at `k = 60` (`n = 4^60`).
- **Salvage:** Use AlphaEvolve-48 as the **outer recursion** on large complex block matrices (where block multiplication dominates $O(m^3)$ while block addition is $O(m^2)$) or apply isotropy-orbit basis transformations + straight-line CSE (e.g., reducing total additive complexity toward ~347 ops).

## 2. Lifting AlphaTensor's 47-Mult Mod-2 Decomposition to Characteristic 0 ($\mathbb{R}/\mathbb{C}$)
- **Failure Mode:** AlphaTensor (2022) achieved rank 47 for `<4,4,4>` over $\mathbb{F}_2$ (mod 2), where $2 \equiv 0$. Lifting a mod-2 bilinear scheme directly into $\mathbb{R}$ or $\mathbb{C}$ leaves uncancelled even-coefficient cross terms (`±2 a_ij b_jk`).
- **Quantitative Impact:** Verified in `sim.py` (`probe_mod2_lifted_failure`): even a single uncancelled parity-2 term produces **max absolute error `4.79`** ($O(1)$ catastrophic failure vs `< 4e-15` for AlphaEvolve-48).
- **Salvage:** Rank-47 over $\mathbb{F}_2$ is strictly valid only in characteristic 2; over characteristic 0 ($\mathbb{C}$), AlphaEvolve's rank-48 over $\frac{1}{2}\mathbb{Z}[i]$ is the first strict improvement over Strassen's 49 in 56 years.

## 3. Naive Real-Matrix Multiplication via Complex Embedding of AlphaEvolve-48
- **Failure Mode:** Because AlphaEvolve's factor matrices contain $\pm 0.5i$, running it naively on a single real-valued matrix product converts each real scalar multiply into a complex multiply (`4` real mults, or `3` with Karatsuba).
- **Quantitative Impact:** `48 × 4 = 192` real multiplications (or `48 × 3 = 144` with Karatsuba-3M) vs `64` for Naive and `49` for real Strassen — a **2.25×–3.0× regression** on standalone real matrices.
- **Salvage:** Apply AlphaEvolve-48 directly to **native complex-valued workloads** (quantum simulation, FFT/spectral PDEs, RF/radar beamforming) or use rationalized characteristic-0 orbit transforms (e.g., Dumas–Pernet–Sedoglavic 2025 rational rank-48 schemes) for real rings.

## 4. Classic Strassen (18 Adds) Without Winograd-CSE (15 Adds)
- **Failure Mode:** Textbook Strassen (1969) computes 10 input additions and 8 output additions (`18` per 2×2 block), recomputing linear combinations of `M_1..M_7` and inflating temporary buffer allocations.
- **Quantitative Impact:** Performs **20.0% more additions** than Winograd-CSE at every depth (`18 vs 15` at `2×2`, `198 vs 165` at `4×4`, `12,870 vs 10,725` at `16×16`), directly hurting memory-bandwidth-bound cache performance.
- **Salvage:** Always replace textbook Strassen with Strassen-Winograd-CSE (`winograd_cse_2x2_exact_identity` formally verified in `proofs.lean`).
