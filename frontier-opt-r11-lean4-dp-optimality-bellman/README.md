# Lean 4 Formal Bellman Principle of Optimality, Dual Relaxation & Quadrangle Monotonicity

A pure Lean 4 (`Init`-only) formalization of **Bellman's Principle of Optimality**, **shortest-path relaxation & primal-dual optimality certificates**, **Quadrangle (Monge) Monotone-Optima**, and **exponential-to-polynomial memoization collapse**, paired with a Python Bellman dual-potential and `O(N)` SMAWK / `O(N log N)` Divide-and-Conquer DP certificate auditor.

## Architecture
- `proofs.lean`: Pure Lean 4 (`Init` only — **0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`, 0 warnings**) with **19 formally verified theorems** (18 core + 1 monotonicity helper).
- `sim.py`: Python certificate auditor verifying (a) 100% Bellman primal-dual optimality across Dijkstra (`128V/640E`) and signed Bellman-Ford (`64V/320E`), (b) Monge/Quadrangle property + exact `O(N log N)` Divide-and-Conquer and `O(N)` SMAWK row-minima against `O(N^2)` brute force on `N = 256, 512`, and (c) `> 86,000x` memoization collapse at `N = 30`.
- `verify.py`: Standalone verification suite exiting `0`.
- `test_bellman_optimality.py`: 9 pytest unit & integration tests.
- `graveyard.md`: 3 rejected DP/shortest-path pitfalls with exact quantitative failure modes.

## Lean 4 Theorem Inventory (19 Theorems — Pure `Init`)
| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1–4 | `pathAppend_cost`, `bellman_subpath_prefix_optimal`, `bellman_subpath_suffix_optimal`, `bellman_subpath_middle_optimal` | Bellman Principle of Optimality: every prefix, suffix, and interior subpath of an optimal path is optimal |
| 5–7 | `relax_le_old`, `relax_le_new`, `relax_preserves_upper_bound` | Edge relaxation monotonicity, triangle enforcement, and upper-bound invariance |
| 8–11 | `bellman_dual_lower_bound`, `bellman_source_zero_lower_bound`, `bellman_tight_path_is_optimal`, `negative_cycle_infeasible_dual` | Primal-dual shortest-path optimality certificate & negative-cycle dual infeasibility |
| 12–15 | `quadrangle_monotone_optima_leftmost`, `quadrangle_monotone_optima_rightmost`, `quadrangle_implies_total_monotonicity`, `monge_preserved_by_dp_offset` | Quadrangle (Monge) inequality implies total monotonicity and monotone `argmin` (preserved under 1D/1D DP offsets) |
| H1, 16–18 | `naiveRecCalls_mono`, `naive_rec_exponential_lb`, `memo_collapse_concrete_n30`, `dc_dp_vs_quadratic_n512` | `2^k <= naiveRecCalls (2k)`, `> 86,000x` memoization collapse at `N=30`, and `> 56x` DC-DP collapse at `N=512` |

## Verified Auditor Benchmarks (`sim.py`)
### 1. Bellman Primal-Dual Shortest-Path Certificates
| Graph Workload | Reachable | Dual Violations | Tight Violations | Certified Optimal |
|---|---:|---:|---:|:---:|
| `dijkstra_128v` (128V, 640E, `w > 0`) | 128 / 128 | `0` | `0` | `True` |
| `bellman_ford_signed_64v` (64V, 320E, signed) | 64 / 64 | `0` | `0` | `True` |

### 2. Quadrangle Monotone-Optima (`O(N^2)` vs `O(N log N)` DC vs `O(N)` SMAWK)
| Matrix `N` | Brute Evals (`N^2`) | DC Evals (`O(N log N)`) | SMAWK Evals (`O(N)`) | DC Speedup | SMAWK Speedup | Exact Match |
|---:|---:|---:|---:|---:|---:|:---:|
| `256` | 65,536 | 2,298 | 2,608 | **28.52x** | **25.13x** | `True` |
| `512` | 262,144 | 5,111 | 5,388 | **51.29x** | **48.65x** | `True` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
