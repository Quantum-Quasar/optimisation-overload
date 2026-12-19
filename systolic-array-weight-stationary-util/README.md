# Systolic Array Dataflow Utilization (`SysFlow-ArrayUtil`)

**Wave 33 Research Lab** — Cycle-accurate modeling of Weight-Stationary (WS) vs Output-Stationary (OS) systolic array utilization, pipeline fill/drain ramp latency (`2*S - 1`), and sub-array partitioning + batch-folding on a `65,536` MAC/cycle TPU/NPU engine (`256×256` equivalent).

## 1. Technical Overview

Monolithic `256×256` Weight-Stationary (WS) systolic arrays suffer severe temporal underutilization (`M / 256`) on tall-skinny LLM decode (`B = 1..32`) and imbalanced MoE expert GEMMs (`B_e ∈ [4, 48]`), because every weight-tile preload floors latency at `S = 256` cycles plus a `511`-cycle fill/drain ramp. Conversely, fixed `128×128` Output-Stationary (OS) arrays suffer spatial underutilization at `B < 128` and a sharp quantization cliff at `B = 144` (`ceil(144/128) = 2` tiles $\implies$ `54.4%` util).

**`SysFlow-ArrayUtil`** partitions the exact same `65,536` MACs into **`16 × (64×64)` sub-arrays** (cutting ramp latency 4x to `127` cycles without the NoC/SRAM-port tax of `16×16`), and pairs it with **dynamic WS/OS dataflow selection + bounded OS batch-folding (`2x–4x`)** for `B < 64` and seamless switching to `WS` for `B >= 64`.

## 2. Verified Metrics Table (`K = 4096, N = 4096`, Exact `65,536` MACs/cycle)

| Workload / Batch $B$ | Fixed `256×256` WS | Fixed `128×128` OS | **`SysFlow-ArrayUtil`** | Speedup vs `256` WS | Speedup vs `128` OS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decode `B = 1` | 66,047 cyc (0.4%) | 33,919 cyc (0.8%) | **4,671 cyc (5.5%)** [`OS-Fold4x`] | **14.14x** | **7.26x** |
| Decode `B = 16` | 66,047 cyc (6.2%) | 33,919 cyc (12.1%) | **4,671 cyc (87.7%)** [`OS-Fold4x`] | **14.14x** | **7.26x** |
| Decode `B = 32` | 66,047 cyc (12.4%) | 33,919 cyc (24.2%) | **8,639 cyc (94.8%)** [`OS-Fold2x`] | **7.65x** | **3.93x** |
| Decode `B = 64` | 66,047 cyc (24.8%) | 33,919 cyc (48.3%) | **16,511 cyc (99.2%)** [`WS`] | **4.00x** | **2.05x** |
| Misaligned `B = 144` | 66,047 cyc (55.8%) | 67,711 cyc (54.4%) | **36,991 cyc (99.7%)** [`WS`] | **1.79x** | **1.83x** |
| Large `B = 256` | 66,047 cyc (99.2%) | 67,711 cyc (96.8%) | **65,663 cyc (99.8%)** [`WS`] | **1.01x** | **1.03x** |
| **8-Expert MoE (`B_e ∈ [4..48]`)** | 528,376 cyc (7.3%) | 271,352 cyc (14.2%) | **57,144 cyc (67.2%)** | **9.25x** | **4.75x** |

## 3. Lean 4 Pure `Init` Theorem Inventory (`proofs.lean`, 10 Theorems, 0 `sorry`, 0 `Mathlib`)

1. `systolic_ramp_cycles_exact` — Exact fill/drain pipeline ramp latency `(S - 1) + 1 + (S - 1) = 2 * S - 1`.
2. `systolic_ramp_partition_reduction` — Partitioning $S = p \cdot S_{\text{sub}}$ ($p \ge 2$) strictly reduces ramp cycles.
3. `ceil_padded_ge_M` — Ceiling-padded row capacity `ceilS M S ≥ M`.
4. `utilization_upper_bound_spatial` — Exact spatial utilization bound `M / ceilS(M) ≤ 1` and strict `< 1` for `M < S`.
5. `ws_small_batch_underutilization` — Tall-skinny WS temporal floor `max S M = S > M` for `M < S`.
6. `ws_vs_os_crossover_os_wins` — Exact crossover condition where OS strictly beats WS (`T_M * (K + S) < T_K * (S + M)`).
7. `ws_vs_os_crossover_ws_wins` — Exact dual crossover condition where WS strictly beats OS.
8. `subarray_total_macs_conserved` — Exact silicon MAC conservation `(p * p) * (S_sub * S_sub) = (p * S_sub)^2`.
9. `subarray_partitioning_gain` — Strict cycle reduction from `p × p` sub-array partitioning at small batch `M ≤ S_sub`.
10. `adaptive_ws_os_dominates_both` — Dynamic `min(WS, OS)` selector weakly dominates both fixed dataflows.

## 4. Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/systolic-array-weight-stationary-util

# 1. Verify pure Lean 4 Init proofs
/home/spark/.elan/bin/lean proofs.lean

# 2. Run full verification suite
python3 verify.py

# 3. Run pytest test suite
python3 -m pytest -q
```
