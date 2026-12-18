# Ledger: HBM4 Base-Die Logic / PIM Decode Offloads vs. GPU Tensor Core Crossover
- **Directory:** `memory-centric-pim-hbm4-sim/`
- **Audit Section(s):** `Section 5.3 (2027+ Silicon & Fabrics)`
- **Verification Contract:** `python3 memory-centric-pim-hbm4-sim/verify.py` (`PASS`)
- **Last Updated:** Loop 17-3 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `RooflineDispatch-HBM4-PIM + BankTileStream-PIM` (Thermal-Gated Hybrid GPU+HBM4-PIM Scheduler + Online Tile-Max Streaming) | `[PROMISING]` | `3.86x` over Rubin HBM4 GPU (`9.68 -> 2.51 ms`) and `7.34x` over B200 (`18.41 ms`) on 70B Dense FP16 (`B=1, L=8K`) with `9.93x` lower energy/token (`5481.9 -> 552.1 mJ/tok`) and `Tj <= 85.0C`; at `B=64, L=128K` strictly beats BOTH Rubin GPU (`1.90x`, `181.34 -> 95.28 ms`, `4.39x` energy) and Pure-PIM (`120.54 ms`); on 671B-MoE FP16 delivers `3.34x` (`6.62x` vs B200, `6.86x` energy) at `B=32, L=1K` and `2.19x` (`5.81x` energy) at `B=64, L=128K` | Exact (`0.000e+00` FP64 attention parity under `+/-12 sigma` outliers; `8.882e-15` INT4-dequant GEMV parity; 9 Lean 4.36.0 core theorems) | Requires per-operator roofline dispatch, output-stationary bank alignment, online tile-max streaming, and thermal-budget gating (`<= 15-25 W/stack`) |
| Exact `B*(L)` & `L*(B)` Crossover Model (Dense 70B vs 671B-MoE) | `[PROMISING]` | Closed-form `I*_fp16 = 16.00 FLOP/B` (`B*_dense = 16`), `I*_int4 = 18.40 FLOP/B` (`B*_dense = 4.89`); empirical Pure-PIM vs Rubin crossovers: 70B FP16 `B*(1K)=18, B*(32K)=46`, `L*(24)=15024, L*(32)=24338, L*(48)=33653`; 671B-MoE extends PIM-favorable batch `16.6x` to `B*(1K)=299` (FP16) and `89` (INT4) via sparse active-expert occupancy `B_eff = B*k/E_active(B)` | Exact closed-form + deterministic sweep | Thermal ceiling caps sustainable `AI=1` internal BW at `66.34 TB/s` (vs `96.0 TB/s` raw `6x`) and `AI=8` KV attention at `32.00 TB/s` |
| `Offload-Prefill-LargeB-PIM` (Offloading Prefill or Large-Batch `B >= 32` Dense GEMMs to PIM Base Die) | `[NOT PROMISING]` | `13.91x` slower than Rubin GPU on 70B Dense FP16 prefill `L=2048` (`80.37 -> 1117.76 ms`); on short-context large-batch decode (`B=32/64, L=1K`), regresses `1.75x-3.25x` slower in FP16 (`10.20 -> 17.84 ms`, `10.88 -> 35.32 ms`) and `3.98x-6.51x` slower in INT4 (`3.92 -> 15.61 ms`, `4.74 -> 30.85 ms`) | Exact analytical roofline | HBM4 base-die compute (`256 TFLOP/s`) is `14.1x` below Rubin GPU FP16 (`3600 TFLOP/s`), causing severe compute-bound regression past `I* = 16 FLOP/B` |
| `Ungated-Thermal-PIM` (Sustained All-Bank MACs Ignoring HBM4 Base-Die Thermal Budget) | `[NOT PROMISING]` | Sustained `6x-8x` all-bank MACs drive stack junction temp to `97.2C-110.3C` (`>95C` PROCHOT trip), triggering hardware duty-cycle clamp + DRAM 2x refresh and collapsing throughput `1.90x-2.11x` vs `RooflineDispatch-HBM4-PIM` (`70B FP16 B=1, L=8K: 2.51 -> 5.30 ms`) | Exact physical power/RC thermal model | Stacked DRAM retention limits strictly cap base-die TDP at `15-25 W/stack` (`Tj <= 85C`); raw `6x-8x` all-bank MACs draw `27.6-35.8 W/stack` |
| `Unaligned-CrossStack-Reduction` (Inner-K Split / Unaligned Score Reductions Over HBM4 Pins) | `[NOT PROMISING]` | Collapses throughput `2.36x-5.18x` vs `RooflineDispatch-HBM4-PIM` (`70B FP16 B=1, L=8K: 2.51 -> 5.92 ms`; `B=32, L=32K: 20.08 -> 77.03 ms`, `3.84x`; `671B-MoE INT4 B=32, L=1K: 7.78 -> 40.28 ms`, `5.18x`), completely negating internal bank bandwidth | Exact analytical + pin-traffic model | 512-pseudo-channel partial-sum flooding over 2048-bit external pins + DRAM row-buffer misses (`2.5x` penalty) bottleneck on external pins |
| `Naive-FP16-Softmax-PIM` (2-Pass FP16 Attention Offload Without Online Tile-Max Streaming) | `[NOT PROMISING]` | Complete numerical failure (`Inf/NaN` overflow in FP16 `exp` when `max(score) > 11.09` under `+/-12 sigma` outlier logits) + `1.26x-1.45x` long-context latency blowup (`70B FP16 B=64, L=128K: 95.28 -> 136.90 ms`, `1.44x`; `671B-MoE INT4: 142.29 -> 205.78 ms`, `1.45x`) | Fails exactness (`NaN`/`Inf`) | 2-pass score materialization doubles KV/score bank traffic, transfers `O(L)` scores over pins, and lacks max-subtraction stability |

## Reusable Verified Primitives (For Other Problems)
- **Thermal-Feasible PIM Bandwidth Ceiling (`BW_pim^th(I) = min(BW_int, F_pim/I, P_dyn_max/(e_bank + e_mac*I))`)**: Machine-checked in `memory-centric-pim-hbm4-sim/proofs.lean` (`thermal_tdp_feasibility_invariant`, `thermal_throttle_bandwidth_cap`) and implemented in `hardware.py:HBM4PIMProfile.thermal_feasible_bw_tbps`. Reusable for any 3D-stacked logic-under-DRAM or near-memory accelerator thermal modeling.
- **Exact Dense & MoE Batch-Size Crossover Formula (`B*_dense = b_w * I* / 2`, `B_eff = B*k/E_active(B)`)**: Machine-checked in `proofs.lean` (`exact_batch_crossover_iff`, `batch_crossover_monotonicity`, `large_batch_compute_bound_regression`) and implemented in `algorithms.py:closed_form_dense_batch_crossover`.
- **Hybrid Per-Operator Dominance Theorem (`hybrid_dispatch_dominates_pure_regimes`)**: Machine-checked in `proofs.lean`, proving GPU-projection + PIM-KV/MoE hybrid dispatch strictly beats both Pure-GPU and Pure-PIM whenever `B > B*_dense` and `I_kv < I*`.
- **`BankTileStream-PIM` Online Tile-Max Streaming Attention & Near-Bank INT4 Dequant GEMV**: Runnable NumPy kernels in `algorithms.py` (`bank_tile_stream_attention`, `bank_local_int4_dequant_gemv`) with machine-checked pin-traffic bound (`online_tile_streaming_pin_traffic_dominance`) and `<1e-12` FP64 parity.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Offloading prefill or large-batch (`B >= 32`) dense GEMMs to the HBM4 logic base-die PIM.
  - **`breaks_at`:** Arithmetic intensity `I >= I* = 16.0 FLOP/B` (`B >= 18` FP16 or `B >= 7` INT4 on 70B Dense at `L=1K`, and all prefill `L >= 512`): Pure-PIM regresses `1.75x-6.51x` slower on large-batch short-context decode and `13.91x` slower on `L=2048` prefill (`80.37 -> 1117.76 ms`) because base-die compute (`256 TFLOP/s`) is `14.1x` below Rubin GPU Tensor Cores (`3600 TFLOP/s`).
  - **`salvage`:** HBM4-PIM remains `2.0x-3.86x` faster on batch-independent KV-cache attention (`AI = 8 FLOP/B`) and sparse routed MoE experts (`B_eff << B`) even when dense projections run on GPU.
  - **`closeness`:** Solved across the entire `(B, L)` plane by `RooflineDispatch-HBM4-PIM`, which keeps prefill (`0` ops to PIM) and dense `B > B*` GEMMs on GPU Tensor Cores.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Running sustained `6x-8x` all-bank MACs on HBM4 base dies without thermal-budget gating (`P_stack <= P_TDP`).
  - **`breaks_at`:** Stack dynamic power `e_bank * BW + e_mac * F > P_TDP - P_static` (`17 W/stack` at `20 W` TDP): raw `6x-8x` all-bank reads push `Tj` to `97.2C-110.3C` (`>95C` PROCHOT), triggering hardware duty-cycle clamp + DRAM 2x refresh and collapsing throughput `1.90x-2.11x` vs thermally-gated PIM (`2.51 -> 5.30 ms` on 70B FP16 `B=1, L=8K`).
  - **`salvage`:** Near-bank sensing (`1.8 pJ/B` vs `28.0 pJ/B` off-stack) still sustains `66.34 TB/s` (`4.15x` external pins) at `Tj <= 85.0C` when explicitly thermal-gated.
  - **`closeness`:** Only removable if liquid microchannel cooling raises per-stack HBM4 TDP to `>= 36 W/stack` or bank-sensing energy drops below `1.0 pJ/B`.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Partitioning GEMV along the inner `K` reduction dimension or scattering KV scores across HBM4 stacks/pseudo-channels without bank-local tree reduction.
  - **`breaks_at`:** Unaligned 512-pseudo-channel partial-sum transfers over 2048-bit external pins + DRAM row-buffer misses (`2.5x` penalty): collapses throughput `2.36x-5.18x` vs `RooflineDispatch-HBM4-PIM` (`20.08 -> 77.03 ms` on 70B `B=32, L=32K`; `7.78 -> 40.28 ms` on 671B-MoE INT4 `B=32, L=1K`).
  - **`salvage`:** Bank-level internal bandwidth (`4x-8x` pins) is fully preserved by output-stationary row sharding for GEMV and per-stack online `(m_s, l_s, o_s)` reduction for KV attention.
  - **`closeness`:** Eliminated completely by output-stationary sharding + `BankTileStream-PIM`.

- **`kind`:** `counterexample`
  - **`strategy`:** Offloading full 2-pass FP16 attention softmax to HBM4-PIM without online tile-max streaming.
  - **`breaks_at`:** Any logit `max(q*k/sqrt(d)) > 11.09` (e.g., `+/-12 sigma` attention sinks/outliers) overflows FP16 `exp` (`>65504`) to `Inf/NaN`, while 2-pass score materialization + `O(L)` pin sync inflates long-context latency `1.26x-1.45x` (`95.28 -> 136.90 ms` at `B=64, L=128K`).
  - **`salvage`:** Bank-local `Q*K^T` scoring remains ideal for HBM4-PIM once fused with FP32 online tile-max streaming.
  - **`closeness`:** Universally solved by `BankTileStream-PIM` (`0.000e+00` FP64 parity, `15.8x-126.0x` pin-traffic reduction).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `RooflineDispatch-HBM4-PIM` with disaggregated prefill-decode routing (`disaggregated-pd-routing`) and CXL 3.1 KV fabrics (`cxl3-learned-kv-fabric`) so decode nodes use HBM4-PIM for hot local KV + routed MoE experts while prefill nodes stay 100% Tensor Core.
- [ ] Extend `BankLocal-INT4-Dequant-GEMV` to MXFP4 microscaling (`fp8-fp4-microscaling-formats`, `gemmini-subarray-dequant`) on HBM4 base dies to quantify sub-10W/stack thermal operating points.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.3 (2027+ Silicon & Fabrics):** `[Empirical Note — Promising]` `RooflineDispatch-HBM4-PIM` + `BankTileStream-PIM` (hybrid GPU Tensor Core + thermal-gated HBM4 logic base-die PIM with online tile-max streaming and near-bank INT4 dequant) achieves `3.86x` speedup over Rubin HBM4 GPU (`7.34x` over B200) and `9.93x` lower energy/token on 70B Dense FP16 (`B=1, L=8K`, `Tj <= 85.0C`), strictly beats both Pure-GPU (`1.90x`) and Pure-PIM at `B=64, L=128K`, and extends the PIM-favorable batch regime `16.6x` on DeepSeek-671B-MoE (`B*(1K)=299` vs `18` dense, `3.34x` at `B=32, L=1K`); 9 pure Lean 4.36.0 core theorems verified (`0 sorry`, `<1e-12` FP64 parity under `+/-12 sigma` outliers).
- **Section 5.3 (2027+ Silicon & Fabrics):** `[Empirical Note — Not Promising / Falsified]` Four HBM4-PIM dead ends falsified: prefill/large-batch dense GEMM offload (`13.91x` slower on `L=2048` prefill, `1.75x-6.51x` slower on `B=32/64` short-context decode), ungated thermal all-bank MACs (`97.2C-110.3C` PROCHOT throttling, `1.90x-2.11x` throughput collapse), unaligned 512-PC cross-stack pin reductions (`2.36x-5.18x` slowdown), and naive 2-pass FP16 softmax offload (`Inf/NaN` overflow on `+/-12 sigma` outliers + `1.26x-1.45x` long-context latency blowup).
