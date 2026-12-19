# `deterministic-fp-reduction-reproducibility` (`BitDet-FPReduce`)

Bitwise-deterministic parallel floating-point reduction via fixed-topology balanced binary trees and `int64` scaled Kulisch/Ozaki superaccumulation (`BitDet-FPReduce`), eliminating thread-schedule nondeterminism, batch-size variance, and RLVR greedy logit flips at `1.09×–1.11×` atomic-add latency.

## Lean 4 Theorem Inventory (`proofs.lean` — 10 Pure `Init` Theorems, `0 Mathlib`, `0 sorry`, `0 axioms`)
1. `superacc_add_assoc`: Exact associativity of integer superaccumulator addition `(a + b) + c = a + (b + c)`.
2. `superacc_add_comm`: Exact commutativity `a + b = b + a`.
3. `superacc_splitk_invariant`: Inductive split-K invariance `sumInt (xs ++ ys) = sumInt xs + sumInt ys`.
4. `superacc_reverse_invariant`: Exact reverse-order invariance `sumInt xs.reverse = sumInt xs`.
5. `superacc_swap_invariant`: Adjacent-transposition invariance `sumInt (a :: b :: xs) = sumInt (b :: a :: xs)` (generates full $S_N$ permutation invariance).
6. `fixed_tree_eval_eq_sumInt`: Structural induction proving ANY binary reduction tree `t` evaluates identically to `sumInt (treeLeaves t)`.
7. `binary_tree_log_depth_bound`: Logarithmic depth lower bound `treeSize t <= 2 ^ (treeDepth t)`.
8. `balanced_tree_exact_span`: Balanced fixed-tree achieves exact `2^d` leaves at depth `d` (`O(log N)` span).
9. `fp_non_associativity_witness`: Concrete rounded-addition non-associativity counterexample `(1000 +_fp 4) +_fp 4 != 1000 +_fp (4 +_fp 4)`.
10. `ozaki_three_slice_exact_reconstruction`: Exact multi-slice Ozaki/Kulisch additive reconstruction identity across 3 base-`B` slices.

## Verified Metrics (`sim.py`, `B = 32`, `16` Random Schedules)

| Length `K` | Method | Bitwise Mismatch | Max ULP Spread | Err vs FP64 | Parallel Span | Est. Latency | Overhead vs Atomic |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1,024` | **`bitdet_fpreduce`** | **`0.0%`** | **`0`** | **`1.81e-08`** | **`10`** | `5.45 us` | **`1.10×`** |
| `1,024` | `atomic_add_nondet` | `100.0%` | `267,190` | `1.21e-03` | `10` | `4.93 us` | `1.00×` |
| `1,024` | `batch_invariant_splitk` | `0.0%` | `0` | `2.41e-03` | `12` | `5.75 us` | `1.17×` |
| `1,024` | `naive_serial_fp32` | `0.0%` | `0` | `6.91e-02` | `1,024` | `6.30 us` | `1.28×` |
| `4,096` | **`bitdet_fpreduce`** | **`0.0%`** | **`0`** | **`8.25e-08`** | **`12`** | `5.88 us` | **`1.11×`** |
| `4,096` | `atomic_add_nondet` | `100.0%` | `393,216` | `4.81e-03` | `12` | `5.32 us` | `1.00×` |
| `4,096` | `batch_invariant_splitk` | `0.0%` | `0` | `1.14e-02` | `14` | `6.14 us` | `1.16×` |
| `4,096` | `naive_serial_fp32` | `0.0%` | `0` | `3.79e-01` | `4,096` | `13.20 us` | `2.48×` |
| `16,384` | **`bitdet_fpreduce`** | **`0.0%`** | **`0`** | **`9.31e-09`** | **`14`** | `6.75 us` | **`1.09×`** |
| `16,384` | `atomic_add_nondet` | `100.0%` | `423,298` | `1.77e-02` | `14` | `6.21 us` | `1.00×` |
| `16,384` | `batch_invariant_splitk` | `0.0%` | `0` | `2.38e-01` | `16` | `6.99 us` | `1.13×` |
| `16,384` | `naive_serial_fp32` | `0.0%` | `0` | `1.90e+00` | `16,384` | `40.79 us` | `6.57×` |

- **RLVR greedy logit-flip stress (`K=4,096`, `40` trials, margin `5e-4`):** `BitDet-FPReduce` **`0.0%`** flips vs. `atomic_add_nondet` **`100.0%`** flips.
- **Batch invariance (`B in {1, 8, 32}`):** `BitDet-FPReduce` `0` mismatches vs. dynamic split-K (`16,384` ULP mismatch between `B=1` and `B=32`).

## Reproduction Commands
```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/deterministic-fp-reduction-reproducibility
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
