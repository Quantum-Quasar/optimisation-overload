# Batcher Bitonic Branchless SIMD Sorting Network for Top-K MoE Routing (`frontier-opt-r9-simd-bitonic-sorting-network`)

Pure algorithmic elimination of GPU warp divergence and branch-misprediction stalls in small-$N$ ($N \in \{8, 16, 32, 64, 128\}$ experts) Mixture-of-Experts (MoE) Top-K routing by replacing data-dependent quicksort with **oblivious, fixed-topology compare-and-swap sorting networks** ($O(\log^2 N)$ parallel depth) and a **Bitonic Top-K Merger** ($K \ll N$).

---

## Verified Headline Metrics (`sim.py`)

### 1. Exhaustive Zero-One Principle Verification
- **$N = 8$:** All `256 / 256` binary inputs sorted exactly with popcount preserved (**PASS**).
- **$N = 16$:** All `65,536 / 65,536` binary inputs sorted exactly with popcount preserved (**PASS**).

### 2. GPU 32-Lane Warp Divergence & Parallel Depth Simulation

| $N$ | QSort Div% | QSort SIMT Eff% | QSort Warp Cycles | Bubble Depth | Bitonic Depth | Bitonic Top-2 Depth | Bitonic Div% | Bitonic SIMT Eff% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | `69.8%` | `38.5%` | `73` | `7` | `6` | `5` | **`0.0%`** | **`100.0%`** |
| 16 | `93.8%` | `39.4%` | `186` | `15` | `10` | `7` | **`0.0%`** | **`100.0%`** |
| 32 | `93.4%` | `42.2%` | `439` | `31` | `15` | `9` | **`0.0%`** | **`100.0%`** |
| 64 | `96.0%` | `43.5%` | `1,031` | `63` | `21` | **`11`** | **`0.0%`** | **`100.0%`** |
| 128 | `95.0%` | `44.3%` | `2,381` | `127` | `28` | **`13`** | **`0.0%`** | **`100.0%`** |

### 3. MoE Top-K Routing Benchmark (`4,096` Tokens, FP64)

| $N$ | $K$ | Exact Match | Full Stages | Top-K Stages | Full Comparators | Top-K Comparators | Comparator Reduction |
|---:|---:|:---:|---:|---:|---:|---:|---:|
| 8 | 2 | PASS | 6 | 5 | 24 | 13 | `1.85x` |
| 16 | 2 | PASS | 10 | 7 | 80 | 29 | `2.76x` |
| 32 | 2 | PASS | 15 | 9 | 240 | 61 | `3.93x` |
| 64 | 2 | PASS | 21 | 11 | 672 | 125 | **`5.38x`** |
| 64 | 8 | PASS | 21 | 18 | 672 | 332 | `2.02x` |
| 128 | 2 | PASS | 28 | 13 | 1,792 | 253 | **`7.08x`** |
| 128 | 8 | PASS | 28 | 22 | 1,792 | 684 | `2.62x` |

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (**ZERO `Mathlib`**, **ZERO `sorry`**, **ZERO custom axioms**) — **15 public theorems**:

1. `cas_ordered` — Compare-and-swap outputs `min a b <= max a b`.
2. `cas_idempotent` — `cas (cas a b) = cas a b`.
3. `cas_sum_preservation` — `(cas a b).1 + (cas a b).2 = a + b`.
4. `zero_one_cas_commutation` — **Zero-One Principle core**: every monotone boolean threshold commutes with compare-and-swap.
5. `cas_monotone_order` — Componentwise monotonicity of `cas`.
6. `bitonic4_sorts_all_16_binary_inputs` — Exhaustive universal soundness of 4-wire Batcher bitonic sort over all $2^4 = 16$ inputs.
7. `bitonic4_preserves_popcount` — Exact permutation conservation of 4-wire network.
8. `bitonic8_sorts_all_256_binary_inputs` — Exhaustive universal soundness of 8-wire Batcher bitonic sort over all $2^8 = 256$ inputs.
9. `bitonic8_preserves_popcount` — Exact permutation conservation of 8-wire network.
10. `bitonic_depth_closed_form` — $2 \cdot \text{depth}(k) = k(k+1)$.
11. `bitonic_comparators_closed_form` — $4 \cdot \text{comps}(k) = 2^k \cdot k(k+1)$.
12. `bitonic_depth_beats_bubble_network` — $\text{depth}(k) < 2^k - 1$ for all $k \ge 5$.
13. `oblivious_network_zero_branch_divergence` — `branchDivergence = 0` across any two warp lanes.
14. `concrete_moe_depths_and_comparators` — Exact verified depth & comparator pairs for $N \in \{8, 16, 32, 64, 128\}$.
15. `bitonic_topk_depth_strictly_less_than_full` — Bitonic Top-K merger depth is strictly less than full sort whenever $m + 2 \le k$.

---

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
