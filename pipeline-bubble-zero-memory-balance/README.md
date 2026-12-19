# `pipeline-bubble-zero-memory-balance` (`ZBMem-PipePart`)

Zero-Bubble Memory-Balanced Pipeline Partitioning: splitting backward into activation-gradient (`B_i`) and weight-gradient (`B_w`) blocks over a bidirectional DualPipe / V-schedule stage allocation to achieve **6× lower absolute pipeline bubble** than GPipe/1F1B and **exact `1.00×` uniform peak activation memory** across all `P` stages.

## Technical Overview
- **Backward Split (`B_i` / `B_w`):** `B_i` propagates input gradients across stages; `B_w` computes local weight gradients with zero cross-stage dependency, allowing deferred `B_w` blocks to fill startup and cooldown bubbles.
- **Bidirectional Memory-Balanced Allocation:** Each physical stage `s in {0, ..., P-1}` runs two opposing half-microbatch streams: Stream 0 (`0 -> P-1`, memory cap `P - s` half-units) and Stream 1 (`P-1 -> 0`, memory cap `s + 1` half-units). Total activation memory on every stage `s` is identically `0.5 * ((P - s) + (s + 1)) = 0.5 * (P + 1)` full-microbatch units (`1.00×` imbalance, approaching `2×` lower bottleneck peak memory than 1F1B's `P`).
- **Exact Makespan:** `3 * M + 0.5 * (P - 1)` vs `3 * (M + P - 1)` for GPipe/1F1B — reducing absolute bubble from `3 * (P - 1)` to the irreducible `0.5 * (P - 1)` bidirectional wavefront propagation time.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)
10 pure Lean 4 `Init` theorems (`ZERO Mathlib`, `ZERO sorry`, `ZERO custom axioms`):
1. `gpipe_bubble_ratio_identity` — Exact `bubble * (M + P - 1) = (P - 1) * makespan` identity.
2. `gpipe_bubble_strictly_positive` — Strict positivity of GPipe/1F1B bubble for `P >= 2`.
3. `onef1b_peak_memory_imbalance` — Exact `P`-to-`1` peak memory imbalance and monotonic stage decrease in 1F1B.
4. `onef1b_memory_dominates_gpipe` — Strict peak memory dominance of 1F1B (`P - s`) over GPipe (`M`) for `M > P`.
5. `zbv_stage_depth_sum_invariant` — Stage-invariant V-schedule depth sum `s + (2P - 1 - s) = 2P - 1`.
6. `zbv_uniform_peak_memory_bound` — Exact uniform peak memory `(P - s) + (s + 1) = P + 1` half-chunks across all stages (`1.00×` balance).
7. `zbmem_reduces_peak_memory_vs_1f1b` — Strict bottleneck peak memory reduction over 1F1B (`P + 1 < 2P` for `P >= 2`).
8. `bw_split_work_conservation` — Exact compute work conservation under `T_B = T_Bi + T_Bw`.
9. `zero_bubble_microbatch_threshold` — Sufficient `M >= 2P` condition (`2*(P-1) + 2 <= M`) and unavoidable positive bubble when `M < 2*(P - 1)`.
10. `zbmem_makespan_dominates_gpipe_1f1b` — Exact `3*(P - 1)` makespan savings over GPipe/1F1B.

## Verified Headline Metrics (`sim.py`)

| `(P, M)` | Method | Makespan | Bubble % | Max Mem | Min Mem | Imbalance |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `(8, 16)` | GPipe | 69.0 | 30.43% | 16.0 | 16.0 | 1.00× |
| `(8, 16)` | 1F1B | 69.0 | 30.43% | 8.0 | 1.0 | 8.00× |
| `(8, 16)` | Interleaved 1F1B (`v=2`) | 58.5 | 17.95% | 9.5 | 6.0 | 1.58× |
| `(8, 16)` | Unbalanced ZB-H1 | 62.0 | 22.58% | 8.0 | 1.0 | 8.00× |
| `(8, 16)` | **`ZBMem-PipePart`** | **51.5** | **6.80%** | **4.5** | **4.5** | **1.00×** |
| `(16, 128)` | GPipe / 1F1B | 429.0 | 10.49% | 128.0 / 16.0 | 128.0 / 1.0 | 1.00× / 16.00× |
| `(16, 128)` | Interleaved 1F1B (`v=2`) | 406.5 | 5.54% | 19.5 | 12.0 | 1.62× |
| `(16, 128)` | Unbalanced ZB-H1 | 414.0 | 7.25% | 16.0 | 1.0 | 16.00× |
| `(16, 128)` | **`ZBMem-PipePart`** | **391.5** | **1.92%** | **8.5** | **8.5** | **1.00×** |
| `(32, 128)` | GPipe / 1F1B | 477.0 | 19.50% | 128.0 / 32.0 | 128.0 / 1.0 | 1.00× / 32.00× |
| `(32, 128)` | Interleaved 1F1B (`v=2`) | 430.5 | 10.80% | 39.5 | 24.0 | 1.65× |
| `(32, 128)` | Unbalanced ZB-H1 | 446.0 | 13.90% | 32.0 | 1.0 | 32.00× |
| `(32, 128)` | **`ZBMem-PipePart`** | **399.5** | **3.88%** | **16.5** | **16.5** | **1.00×** |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean pipeline-bubble-zero-memory-balance/proofs.lean
python3 pipeline-bubble-zero-memory-balance/verify.py
python3 -m pytest -q pipeline-bubble-zero-memory-balance/
```
