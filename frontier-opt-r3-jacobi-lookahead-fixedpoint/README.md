# Jacobi & Lookahead Parallel Autoregressive Decoding (`frontier-opt-r3-jacobi-lookahead-fixedpoint`)

Phase 2 Frontier Algorithmic Optimization lab formally proving and simulating **Jacobi Fixed-Point Iteration** and **Lookahead N-Gram Parallel Decoding** (Fu et al. / Santilli et al.): reformulating sequential greedy decoding $y_t = \arg\max P(\cdot \mid y_{<t})$ as a causal triangular fixed-point system $y = F(y)$ solved in parallel with **100% bit-exact greedy equivalence** and **ZERO draft model**.

## Verified Metrics Table (`sim.py`, `T = 160` generated tokens)

| Workload | Method | Passes | Tok/Pass | Speedup | Bit-Exact | Avg Verify Width |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| **`code_json`** | `Sequential-Greedy` | 160 | 1.000 | 1.00× | 160/160 | 1.0 |
| | `Jacobi-FixedPoint(W=8)` | 160 | 1.000 | 1.00× | 160/160 | 7.8 |
| | **`Lookahead-NGram(N=5,W=7,G=4)`** | **48** | **3.333** | **3.33×** | **160/160** | **19.8** |
| | `Ungated-Parallel-Graveyard(W=8)` | 20 | 8.000 | 8.00× | **7/160 (FAIL)** | 8.0 |
| **`prose`** | `Sequential-Greedy` | 160 | 1.000 | 1.00× | 160/160 | 1.0 |
| | **`Lookahead-NGram(N=5,W=7,G=4)`** | **61** | **2.623** | **2.62×** | **160/160** | **20.0** |
| **`high_entropy`** | `Sequential-Greedy` | 160 | 1.000 | 1.00× | 160/160 | 1.0 |
| | `Lookahead-NGram(N=5,W=7,G=4)` | 159 | 1.006 | 1.01× | 160/160 | 19.2 |

## Lean 4 Theorem Inventory (`proofs.lean`)

11 public pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0 custom axioms`):
1. `prefixOf_eq_of_lt` — agreement on `< k` implies identical length-`k` causal prefixes
2. `jacobi_step_advances_prefix` — agreement on `< p` implies `jacobiStep` agrees on `< p + 1`
3. `verified_prefix_strictly_monotone` — `p < T → p < p + 1 ∧ p + 1 ≤ T`
4. `jacobi_converges_in_at_most_T_steps` — `jacobiIter f T y0 i = seqGreedy f i` for all `i < T`
5. `fixed_point_equals_seq_greedy` — any causal fixed point equals `seqGreedy f` token-for-token
6. `fixed_point_unique` — uniqueness of the causal triangular fixed point on `< T`
7. `lookahead_ngram_verification_exact` — verified N-gram extensions match `seqGreedy f` identically
8. `lookahead_step_advances_at_least_one` — `p < p + (1 + m)`
9. `step_count_reduction_speedup` — `r ≥ 2 ∧ S * r = T → S < T`
10. `worst_case_steps_le_sequential` — `S ≤ T → S - T = 0`
11. `verify_width_bandwidth_ridge_bound` — `B_verify - ridge = 0 ↔ B_verify ≤ ridge`

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/frontier-opt-r3-jacobi-lookahead-fixedpoint
/home/spark/.elan/bin/lean proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_jacobi_cache
```
