# `fused-rmsnorm-rope-swiglu-bandwidth` (`FuseBound-ElemOps`)

Operator Fusion Bandwidth & Register-Spill Thresholds for the LLM elementwise chain `ResidualAdd + RMSNorm + RoPE + SwiGLU`, establishing exact HBM traffic reduction ratios, register-file occupancy limits, and the exact spill-penalty crossover.

## Technical Overview
- **Elementwise Chain:** `h = x + residual`, `z = RMSNorm(h, gamma)`, `y_rope = RoPE(z, cos, sin)`, `y_swiglu = SiLU(gate) * up`.
- **HBM Pass Accounting:**
  - `unfused_eager` (6 kernels): **13** tensor passes (`26 B/elem` in BF16).
  - `partial_fusion` (3 kernels: `Add+RMSNorm`, `RoPE`, `SwiGLU`): **9** tensor passes (`18 B/elem`).
  - **`fusebound_elemops`** (2 register-budgeted kernels: `Add+RMSNorm+RoPE` + `SwiGLU`, `R <= R_max = 64`): **7** tensor passes (`14 B/elem`, **`1.857×`** exact HBM reduction vs. unfused, **`1.286×`** vs. partial), **0 register spills**, **1.00 warp occupancy**.
  - `overfused_spill` (1 monolithic kernel): **6** base passes, but `R_req(D) = 76..136 > 64` induces `12..72` spilled registers/thread and occupancy collapse (`0.84 -> 0.47`), crossing over to a net slowdown (`0.56× -> 0.15×`) for `D >= 8192`.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)
10 pure Lean 4 `Init` theorems (`ZERO Mathlib`, `ZERO sorry`, `ZERO custom axioms`):
1. `vertical_fusion_eliminates_two_passes` — Each fused intermediate edge eliminates 1 write + 1 read (`2` tensor passes).
2. `hbm_traffic_reduction_ratio` — Exact size-independent ratio identity `B_u * p_f = B_f * p_u`.
3. `memory_bound_speedup_identity` — Exact roofline speedup identity in the memory-bound regime.
4. `register_occupancy_threshold` — Full occupancy iff `R <= R_max`; `R > R_max` forces warp occupancy drop.
5. `zero_spill_iff_within_budget` — `spillRegs R R_cap = 0 <-> R <= R_cap` and strict positivity when `R > R_cap`.
6. `spill_penalty_crossover` — Exact crossover: fusion reduces traffic iff `B_spill < B_unfused - B_fused`.
7. `fusebound_strictly_dominates_passes` — Strict ordering `7 < 9 < 13` tensor passes (`FuseBound < Partial < Unfused`).
8. `launch_overhead_reduction_bound` — Exact `(k_u - k_f) * L > 0` launch-latency savings.
9. `arithmetic_intensity_increases` — Strict arithmetic-intensity gain under spill-free fusion.
10. `roofline_memory_bound_dominance` — `max(tComp, tMem) = tMem` whenever `tComp <= tMem`.

## Verified Headline Metrics (`sim.py`, H100-SXM5, `T = 2048` tokens, BF16)

| `D` | Method | Passes | Regs | Spills | Occ | Total HBM | Time (`us`) | Speedup | FP64 Max Err |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | `unfused_eager` | 13 | 28 | 0 | 1.00 | 218.1 MB | 104.1 | 1.00× | 8.9e-16 |
| 4096 | `partial_fusion` | 9 | 44 | 0 | 1.00 | 151.0 MB | 64.6 | 1.61× | 8.9e-16 |
| 4096 | **`fusebound_elemops`** | **7** | **52** | **0** | **1.00** | **117.4 MB** | **48.1** | **2.17×** | **8.9e-16** |
| 4096 | `overfused_spill` | 6 | 76 | 12 | 0.84 | 200.1 MB | 66.2 | 1.57× | 8.9e-16 |
| 8192 | `unfused_eager` | 13 | 28 | 0 | 1.00 | 436.2 MB | 169.2 | 1.00× | 1.8e-15 |
| 8192 | `partial_fusion` | 9 | 44 | 0 | 1.00 | 302.0 MB | 109.6 | 1.54× | 1.8e-15 |
| 8192 | **`fusebound_elemops`** | **7** | **56** | **0** | **1.00** | **234.9 MB** | **83.1** | **2.04×** | **1.8e-15** |
| 8192 | `overfused_spill` | 6 | 96 | 32 | 0.67 | 989.5 MB | 301.9 | **0.56×** | 1.8e-15 |
| 12288 | **`fusebound_elemops`** | **7** | **60** | **0** | **1.00** | **352.3 MB** | **118.2** | **1.98×** | **8.9e-16** |
| 12288 | `overfused_spill` | 6 | 116 | 52 | 0.55 | 2851.2 MB | 959.4 | **0.24×** | 8.9e-16 |
| 16384 | `unfused_eager` | 13 | 28 | 0 | 1.00 | 872.4 MB | 299.4 | 1.00× | 8.9e-16 |
| 16384 | `partial_fusion` | 9 | 44 | 0 | 1.00 | 604.0 MB | 199.8 | 1.50× | 8.9e-16 |
| 16384 | **`fusebound_elemops`** | **7** | **64** | **0** | **1.00** | **469.8 MB** | **153.2** | **1.95×** | **8.9e-16** |
| 16384 | `overfused_spill` | 6 | 136 | 72 | 0.47 | 5234.5 MB | 1945.5 | **0.15×** | 8.9e-16 |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean fused-rmsnorm-rope-swiglu-bandwidth/proofs.lean
python3 fused-rmsnorm-rope-swiglu-bandwidth/verify.py
python3 -m pytest -q fused-rmsnorm-rope-swiglu-bandwidth/
```
