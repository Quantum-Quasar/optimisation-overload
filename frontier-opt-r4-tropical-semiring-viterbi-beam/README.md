# Tropical Semiring Unification: Parallel Viterbi, Constrained-Grammar FSM Beam Search, & APSP

Unifies **Viterbi Decoding**, **Constrained-Grammar FSM Beam Search**, and **All-Pairs Shortest Path (APSP)** under a single formally verified algebraic structure — the **Tropical Semiring $(\mathbb{R} \cup \{+\infty\}, \min, +)$** — unlocking:
1. **$O(\log T)$ Parallel Depth via Associative Tropical Matrix Reduction & Repeated Squaring:** Because tropical matrix multiplication $(A \otimes B)_{i,l} = \min_k (A_{i,k} + B_{k,l})$ is associative (`tMatMul_assoc`), sequential $O(T)$ Viterbi and $O(N)$ Floyd-Warshall collapse into $O(\log T)$ balanced binary-tree reductions and $O(\log N)$ repeated matrix squarings ($A^{2k} = A^k \otimes A^k$).
2. **Exact Constrained-Grammar Masking via Tropical Zero ($+\infty$):** Encoding forbidden FSM transitions as $+\infty$ (the tropical additive identity and multiplicative annihilator) automatically eliminates invalid trajectories without post-hoc filtering.
3. **Prefix-Memoized Tropical Dominance Pruning:** Merging trajectories colliding on `(step t, FSM state s)` via tropical `min` (`prefix_dominance_pruning_sound`) eliminates exponentially redundant paths ($9.88 \times 10^{15} \to 1,504$ evaluations at $T=32$) while preserving 100% exact global optimality.

## Verified Headline Metrics (`python3 sim.py`)

### 1. Parallel Tropical Tree Reduction vs Sequential Viterbi ($S=16$)

| Sequence Length $T$ | Sequential Depth | Parallel Tree Depth | Depth Reduction | Max Abs Error | Exp-Space Underflow? |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 16 | 16 | 5 | **3.2×** | `0.00e+00` | No |
| 64 | 64 | 7 | **9.1×** | `2.84e-14` | No |
| 256 | 256 | 9 | **28.4×** | `1.02e-12` | No |
| 1024 | 1024 | 11 | **93.1×** | `7.28e-12` | **Yes (`+inf`)** |

### 2. Repeated Tropical Matrix Squaring vs Floyd-Warshall APSP ($N=32$)

| Method | Parallel Depth Stages | Depth Reduction | Max Abs Error |
| :--- | ---: | ---: | ---: |
| Floyd-Warshall (sequential) | 32 | 1.0× | — |
| **Repeated Tropical Matrix Squaring** | **5** | **6.4×** | **`1.42e-14`** |

### 3. Prefix-Memoized Tropical Beam Pruning on Constrained-Grammar FSM ($T=32, S=16, K=16$)

| Policy | Best Cost | Exact Optimal? | Grammar Valid? | Trajectories Evaluated | Pruned |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `naive_unpruned_enum` | — | — | Yes | `9.883e+15` (OOM/timeout) | 0 |
| **`tropical_prefix_memo_beam`** | **81.523** | **True** | **True** | **1,504** | **7,316** |
| `unmemoized_beam` | 86.504 | False (`+4.981`) | True | 1,504 | 7,440 |
| `unconstrained_beam` | 28.283 | False | **False** | 7,952 | 7,344 |

## Formal Lean 4 Proofs (`proofs.lean`)

**25 pure Lean 4 `Init` theorems** (**0 `Mathlib`**, **0 `sorry`**, **0 custom `axiom`s**) in namespace `TropicalSemiring`:
- **Semiring Axioms (13 theorems):** `tAdd_inf_left`, `tAdd_inf_right`, `tAdd_comm`, `tAdd_assoc`, `tAdd_idem`, `tMul_zero_left`, `tMul_zero_right`, `tMul_inf_left`, `tMul_inf_right`, `tMul_comm`, `tMul_assoc`, `tMul_tAdd_left`, `tMul_tAdd_right`.
- **Finite Tropical Sums & Matrix Associativity (7 theorems):** `tSum_congr`, `tSum_const_inf`, `tSum_tAdd`, `tMul_tSum_left`, `tMul_tSum_right`, `tSum_comm`, and **`tMatMul_assoc`** (`(A ⊗ B) ⊗ C = A ⊗ (B ⊗ C)`).
- **Repeated Squaring & Pruning Soundness (5 theorems):** `tMatMul_id_left`, `tMatPow_add`, **`tMatPow_two_mul`** ($A^{2k} = A^k \otimes A^k$), **`prefix_dominance_pruning_sound`**, and **`admissible_bound_pruning_sound`**.

## Reproduction Commands

```bash
# 1. Verify all 25 Lean 4 Init theorems
/home/spark/.elan/bin/lean proofs.lean

# 2. Run simulator benchmarks
python3 sim.py

# 3. Run full verification suite (exits 0)
python3 verify.py

# 4. Run pytest suite (7 tests)
python3 -m pytest -q
```
