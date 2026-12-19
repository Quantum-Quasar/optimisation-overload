# Warp-Specialized TMA Ping-Pong GEMM Scheduling (`TMAPingPong-GEMM`)

Wave 27 research lab formalizing and simulating Hopper/Blackwell async **TMA producer-consumer warpgroup ping-pong GEMM** with exact multi-stage circular buffer depth `S_buf`, `228 KB` SMEM capacity constraints, `setmaxnreg` register reallocation (`128×40 + 256×232 = 64,512 ≤ 65,536`), and persistent MMA–epilogue overlap.

## Architecture & Tile Configuration

- **BF16 CTA Tile:** `BM = 128, BN = 128, BK = 64` → `32 KB` per A+B stage + `18 KB` epilogue/barrier staging.
- **Exact SMEM Ceiling (`228 KB`):** `S_max = floor((228 - 18) / 32) = 6` stages (`210 KB` fits; `S = 7` needs `242 KB` and overflows).
- **Adaptive Depth `S_buf*`:** Picks minimal `S ∈ [3..6]` satisfying `(S - 1) * T_mma ≥ T_tma` (`S=4` on H100 large shapes, `S=5` on B200 large shapes, `S=6` on B200 skinny-M).

## Verified Metrics Table (`sim.py`)

| Arch | Shape (`M×N×K`) | Strategy | `S_buf` | SMEM | Spills | TFLOPS | Peak % | TMA Stall | Epi Hidden % |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H100-SXM5** | `4096³` | `Sync-DoubleBuffer` | 2 | 82 KB | 40 | 293.4 | 29.7 | 948.2 | 0.0 |
| (`989 TFLOPS`) | `4096³` | **`TMAPingPong-GEMM`** | **4** | **146 KB** | **0** | **839.6** | **84.9** | **0.0** | **87.5** |
| | `8192³` | `Naive-SingleBuffer` | 1 | 50 KB | 24 | 225.1 | 22.8 | 1512.4 | 0.0 |
| | `8192³` | `Sync-DoubleBuffer` | 2 | 82 KB | 40 | 294.9 | 29.8 | 948.2 | 0.0 |
| | `8192³` | `OverStaged-Spill` | 8 | 274 KB (OVF) | 64 | 370.6 | 37.5 | 740.0 | 0.0 |
| | `8192³` | **`TMAPingPong-GEMM`** | **4** | **146 KB** | **0** | **844.7** | **85.4** | **0.0** | **96.9** |
| | `16384×8192×4096` | **`TMAPingPong-GEMM`** | **4** | **146 KB** | **0** | **858.2** | **86.8** | **0.0** | **98.4** |
| | `128×8192×8192` | **`TMAPingPong-GEMM`** | **5** | **178 KB** | **0** | **408.1** | **41.3** | **0.0** | **0.0** |
| **B200-SXM** | `8192³` | `Naive-SingleBuffer` | 1 | 50 KB | 0 | 465.0 | 20.7 | 925.9 | 0.0 |
| (`2250 TFLOPS`) | `8192³` | `Sync-DoubleBuffer` | 2 | 82 KB | 0 | 599.1 | 26.6 | 653.5 | 0.0 |
| | `8192³` | `OverStaged-Spill` | 8 | 274 KB (OVF) | 32 | 646.5 | 28.7 | 580.0 | 0.0 |
| | `8192³` | **`TMAPingPong-GEMM`** | **5** | **178 KB** | **0** | **1937.9** | **86.1** | **0.0** | **96.4** |
| | `16384×8192×4096` | **`TMAPingPong-GEMM`** | **5** | **178 KB** | **0** | **1938.5** | **86.2** | **0.0** | **98.2** |
| | `128×8192×8192` | **`TMAPingPong-GEMM`** | **6** | **210 KB** | **0** | **812.5** | **36.1** | **0.0** | **0.0** |

## Lean 4 Theorem Inventory (`proofs.lean`)

10 pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0 custom axioms`):
1. `circular_buffer_smem_feasible` — exact SMEM capacity iff-condition
2. `overstaged_buffer_overflows_smem` — SMEM overflow certificate for over-staged `S_buf`
3. `tma_latency_hiding_threshold` — `T_tma - (S_buf - 1) * T_mma = 0 ↔ T_tma ≤ (S_buf - 1) * T_mma`
4. `tma_stall_monotone_in_stages` — stall monotonicity in `S_buf`
5. `pingpong_epilogue_overlap_gain` — exact `(M_tiles - 1) * T_epi` cycle savings & strict dominance
6. `register_reallocation_conservation` — general producer→consumer `setmaxnreg` conservation
7. `hopper_setmaxnreg_exact_fit` — `128 * 40 + 256 * 232 = 64,512 ≤ 65,536` (`1,024` reg headroom)
8. `uniform_reg_spill_lower_bound` — positive spill lower bound when `R_unif < R_need`
9. `multistage_dominates_single_buffer` — `S_buf ≥ 2` strictly beats `S_buf = 1`
10. `joint_smem_and_tma_window` — joint SMEM-feasible + zero-stall operating window

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/warp-specialized-tma-pingpong-gemm
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
