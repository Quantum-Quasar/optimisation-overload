# Lean 4 Formal Hong-Kung I/O Complexity Lower Bound & Cache-Oblivious Recursive GEMM

A pure Lean 4 (`Init`-only) formalization of the **Loomis-Whitney geometric projection inequality**, the **Hong-Kung GEMM I/O lower bound** ($Q = \Omega(N^3 / (B \sqrt{M}))$), and **Cache-Oblivious Recursive GEMM optimality** ($T(N) = 8 T(N/2) + O(N^2/B)$), paired with an exact LRU Tall-Cache & Red-Blue Pebble Game simulator.

## Architecture
- `proofs.lean`: Pure Lean 4 (`Init` only — **0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`**) with **21 formally verified theorems** (18 core theorems + 3 algebraic helpers) covering discrete Cauchy-Schwarz, Loomis-Whitney (exact box, subset box, and exhaustive all-256 subsets of `{0,1}^3`), Red-Blue Pebble Game phase work (`W_phase^2 <= (2M)^3`), Hong-Kung squared & linearized lower bounds, recursive GEMM closed forms (with and without `O(N^2/B)` combine overhead), and `Omega(sqrt(M))` I/O collapse.
- `sim.py`: Exact fully-associative LRU cache-line simulator (`B = 4`) & Red-Blue Pebble Game tracker comparing Naive `ijk`, Fixed-Tile `b = 4`, Fixed-Tile `b = 16`, and a single unchanging Cache-Oblivious Recursive GEMM across `M = 64, 256, 1024, 4096`.
- `verify.py`: Standalone verification suite exiting `0`.
- `test_hong_kung_io.py`: 9 pytest unit & integration tests.
- `graveyard.md`: 3 rejected memory-hierarchy designs (naive `O(N^3)` blowup, fixed-tile thrashing/under-utilization, and ignoring cache-line width `B`).

## Lean 4 Theorem Inventory (21 Theorems — Pure `Init`)
| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| H1–H3 | `int_sq_nonneg`, `finSum_add`, `finSum_mul_left` | Integer square non-negativity & `finSum` linearity |
| 1–3 | `cauchy_schwarz_2`, `finSum_nonneg`, `finSum_cauchy_schwarz` | General discrete Cauchy-Schwarz inequality over `Fin n` |
| 4–6 | `loomis_whitney_box`, `loomis_whitney_subset_box`, `loomis_whitney_2x2x2_all_subsets` | Loomis-Whitney `|V|^2 <= |P_xy| * |P_yz| * |P_xz|` (incl. all 256 subsets of `{0,1}^3`) |
| 7–8 | `pebble_phase_work_bound`, `pebble_phase_work_sqrtM` | Pebble-game phase work `W_phase^2 <= (2M)^3` and `W_phase < 3 * s^3` |
| 9–11 | `hong_kung_phase_count_lb`, `hong_kung_io_lower_bound_squared`, `hong_kung_linear_sqrtM` | Exact Hong-Kung I/O lower bound `(N^3)^2 <= 8 * M * (Q * B)^2` |
| 12–14 | `recGEMM_IO_closed_form`, `pow8_eq_pow2_cube`, `recGEMM_overhead_upper_bound` | Cache-oblivious recurrence `T(N) = 8 T(N/2) + O(N^2/B) <= 8^k (c_base + c_add)` |
| 15–18 | `cache_oblivious_matches_hong_kung`, `naive_vs_optimal_sqrtM_collapse`, `fixed_tile_thrashing_threshold`, `concrete_20x_io_collapse` | Cache-oblivious matches Hong-Kung without knowing `M` or `B`; `Omega(sqrt(M))` collapse |

## Verified Tall-Cache & Red-Blue Pebble-Game Benchmarks (`sim.py`, `N = 64, B = 4`)
| Cache `M` | Hong-Kung `Q_min` | Naive `ijk` | Fixed `b=4` | Fixed `b=16` | **Cache-Oblivious** | CO vs Naive | **CO / HK** | `W_phase <= (2M)^(3/2)` |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `64` | 2,896.3 | 328,704 | 33,792 | 73,728 (thrash) | **34,524** | **9.52x** | **11.92x** | `True` |
| `256` | 1,448.2 | 328,704 | 33,792 | 73,728 (thrash) | **17,264** | **19.04x** | **11.92x** | `True` |
| `1,024` | 724.1 | 67,584 | 18,432 | 11,232 | **8,640** | **7.82x** | **11.93x** | `True` |
| `4,096` | 362.0 | 67,584 | 18,432 | 6,144 | **4,352** | **15.53x** | **12.02x** | `True` |

Quadrupling `M` (`64 -> 256 -> 1024 -> 4096`) halves Cache-Oblivious I/O (`34,524 -> 17,264 -> 8,640 -> 4,352`, exact $\sqrt{M}$ scaling) with a constant `CO / HK` ratio of **`11.92x–12.02x`** across all 4 cache levels simultaneously.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
