# Halko-Martinsson-Tropp Randomized SVD + FWHT-SRHT (`frontier-opt-r4-rsvd-srht-randomized-lowrank`)

Fundamental linear-algebra optimization collapsing $O(m n \min(m, n))$ full SVD to $O(m n \log n + (m + n) k^2)$ via **Halko-Martinsson-Tropp Randomized SVD (rSVD)**, **Subsampled Randomized Hadamard Transform (FWHT-SRHT)**, and **QR-stabilized Subspace Power Iteration** for LoRA initialization, KV-cache SVD compression, and MoE shared-delta extraction.

---

## Verified Benchmark Metrics (`sim.py` / `verify.py`, `1024 × 1024`, `k = 32`, `p = 8`)

| Workload | Method | `q` | Time (ms) | Speedup vs SVD | Rel Frob Err | Eckart-Young OPT | Err / OPT |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LoRA-ExactRank32` | `Full-SVD` | 0 | 1397.83 | 1.0× | 2.58e-15 | 0.00e+00 | 1.0000× |
| `LoRA-ExactRank32` | **`Gaussian-rSVD`** | 0 | **97.97** | **14.3×** | **2.93e-15** | 0.00e+00 | **1.0000×** |
| `LoRA-ExactRank32` | **`SRHT-rSVD`** | 1 | **139.78** | **10.0×** | **2.47e-15** | 0.00e+00 | **1.0000×** |
| `KV-PowerLaw-1.2` | `Full-SVD` | 0 | 917.50 | 1.0× | 6.26e-02 | 6.26e-02 | 1.0000× |
| `KV-PowerLaw-1.2` | `Gaussian-rSVD` | 0 | 29.25 | 31.4× | 9.49e-02 | 6.26e-02 | 1.5165× |
| `KV-PowerLaw-1.2` | **`Gaussian-rSVD`** | 2 | **65.00** | **14.1×** | **6.27e-02** | 6.26e-02 | **1.0025×** |
| `KV-PowerLaw-1.2` | **`SRHT-rSVD`** | 2 | **106.71** | **8.6×** | **6.27e-02** | 6.26e-02 | **1.0021×** |
| `MoE-SlowDecay-0.6` | `Full-SVD` | 0 | 7656.81 | 1.0× | 5.35e-01 | 5.35e-01 | 1.0000× |
| `MoE-SlowDecay-0.6` | `Gaussian-rSVD` | 0 | 220.38 | 34.7× | 6.65e-01 | 5.35e-01 | 1.2439× |
| `MoE-SlowDecay-0.6` | **`Gaussian-rSVD`** | 2 | **594.81** | **12.9×** | **5.37e-01** | 5.35e-01 | **1.0039×** |
| `MoE-SlowDecay-0.6` | **`SRHT-rSVD`** | 1 | **397.98** | **19.2×** | **5.43e-01** | 5.35e-01 | **1.0159×** |
| `MoE-SlowDecay-0.6` | **`SRHT-rSVD`** | 2 | **709.68** | **10.8×** | **5.37e-01** | 5.35e-01 | **1.0034×** |

- **Exact Rank-32 Recovery:** Both `Gaussian-rSVD` and `SRHT-rSVD` achieve **`~2.5e-15` machine precision** with **`10.0×–14.3×`** wall-clock speedup.
- **Near-Optimal Eckart-Young Error:** With `q = 2` QR-stabilized power iterations, both methods converge within **`+0.21%–0.39%` of exact Eckart-Young OPT** (`Err/OPT = 1.0021×–1.0039×`) while running **`8.6×–14.1×`** faster than `np.linalg.svd` (up to **`34.7×`** at `q = 0`).

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 (`Init`-only; **16 `theorem` declarations** = 12 main theorems + 4 helper lemmas, `0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):

1. `projector_idempotent` — `Q^T Q = I → (Q Q^T) Q = Q ∧ (Q Q^T)^2 = Q Q^T`.
2. `exact_rank_k_recovery` — `Q^T Q = I ∧ A = Q B → Q (Q^T A) = A` (zero error when `range(A Ω) = range(A)`).
3. `pythagorean_orthogonal_projection` — Exact `List Int` Pythagorean identity `normSq(u + v) = normSq u + normSq v` for `dot u v = 0`.
4. `projection_residual_le_total` — Orthogonal projection energy contraction `normSq v ≤ normSq(u + v)`.
5. `walsh_hadamard_2x2_isometry` — Exact Hadamard isometry `(x + y)^2 + (x - y)^2 = 2 * (x^2 + y^2)`.
6. `power_iteration_gap_amplification` — `s_j < s_i → s_j^(2q+1) < s_i^(2q+1)`.
7. `eckart_young_energy_split` — `sumNat (s.take k) + sumNat (s.drop k) = sumNat s`.
8. `eckart_young_tail_monotone` — `sumNat (s.drop (k + 1)) ≤ sumNat (s.drop k)`.
9. `eckart_young_near_optimal_iff` — `E - OPT ≤ eps * OPT ↔ E ≤ (1 + eps) * OPT`.
10. `complexity_collapse_rsvd_vs_full_svd` — `m * n * k < m * n * min m n`.
11. `complexity_collapse_srht_vs_gaussian` — `m * n * log2_n < m * n * k` when `log2_n < k`.
12. `complexity_collapse_total_srht_rsvd` — `m * n * log2_n + (m + n) * k^2 < m * n * min m n`.

---

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
