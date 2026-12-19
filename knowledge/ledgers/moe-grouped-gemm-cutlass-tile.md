# Ledger: CUTLASS Grouped GEMM Dynamic Tile-Size Selection for Skewed MoE Expert Token Counts
- **Directory:** `moe-grouped-gemm-cutlass-tile/`
- **Audit Section(s):** `Wave 75 — CUTLASS Grouped GEMM Dynamic Tile-Size Selection for Skewed MoE Expert Token Counts`
- **Verification Contract:** `python3 moe-grouped-gemm-cutlass-tile/verify.py` (`PASS`), `/usr/bin/lean moe-grouped-gemm-cutlass-tile/proofs.lean` (`PASS`), `pytest -q moe-grouped-gemm-cutlass-tile/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 75 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Bucketed-MultiTile-GroupedGEMM`** | `[PROMISING]` | Roofline-optimal `BM in {16,32,64,128}` per expert cuts latency `>= 1.30x` vs static `BM=128` and `BM=16`. | Exact FP64 (`< 1e-12`) | Matches tile height to per-expert `M_e` |
| **`CostModel-SplitK-WaveBalanced-GroupedGEMM`** | `[PROMISING]` | Single persistent launch with dynamic `(BM, split_k)` + LPT SM scheduler achieves `>= 1.40x` vs `BM=128`, `>= 1.30x` vs `BM=16`, `>= 2.00x` vs sequential. | Exact FP64 (`< 1e-12`) | Eliminates both small-expert padding and hot-expert HBM/wave stalls |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving tile padding bounds, `>=75%` waste floor for `BM=128` on `M<=32`, weight-read doubling, and dynamic tile dominance. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Static-LargeTile-BM128`** | `[NOT PROMISING]` | Wastes `>= 45%` of MMA FLOPs on zero-padded M-rows under Zipfian skew. | Exact FP64 | Cold experts (`M_e <= 32`) waste `>= 75%` of each `128`-row tile |
| **Dead End D2: `Static-SmallTile-BM16`** | `[NOT PROMISING]` | Causes `>= 1.35x` HBM weight-traffic blowup on hot experts (`>= 1.30x` slower). | Exact FP64 | Re-reads `K x N` expert weights up to `8x` more frequently |
| **Dead End D3: `Sequential-PerExpert-Launch`** | `[NOT PROMISING]` | Incurs `>= 30` kernel launches and per-expert SM wave stalls (`>= 2.00x` slower). | Exact FP64 | Launch latency + per-expert tail wave quantization |

## Reusable Verified Primitives (For Other Problems)
- **`_select_best_bm_for_expert` & `_schedule_lpt_on_sms`** (`moe-grouped-gemm-cutlass-tile/simulator.py`): Analytical H100 roofline tile selector and LPT persistent CTA wave scheduler.
- **Lean 4.36.0 Tiling Theorems (`moe-grouped-gemm-cutlass-tile/proofs.lean`)**: `tile_padding_bounded_by_bm`, `bm128_waste_ge_3x_for_m_le_32`, `halving_bm_doubles_weight_reads`, `dynamic_tile_selector_dominates_static`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Use a single static `BM = 128` CUTLASS Grouped GEMM tile for all experts.
  - **`breaks_at`:** Under Zipfian skew (`alpha >= 1.2`), cold experts with `M_e <= 32` waste `>= 75%` of their tile rows, driving aggregate MMA padding waste to `>= 45%`.
  - **`salvage`:** `BM = 128` remains optimal for hot experts (`M_e >= 96`).
  - **`closeness`:** Use `CostModel-SplitK-WaveBalanced-GroupedGEMM` to assign `BM in {16, 32}` to cold experts and `BM in {64, 128}` to hot experts.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Shrink static tile size globally to `BM = 16` to eliminate row padding.
  - **`breaks_at`:** Halving `BM` repeatedly multiplies HBM weight reads, causing `>= 1.35x` total HBM traffic and hitting the 3.35 TB/s HBM3 bandwidth wall (`>= 1.30x` slower).
  - **`salvage`:** `BM = 16` is optimal for cold experts (`M_e <= 24`).
  - **`closeness`:** Combine `BM = 16` for cold experts with `BM = 128` for hot experts in a multi-tile grouped kernel.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Launch `E` separate cuBLAS GEMMs sequentially without grouping.
  - **`breaks_at`:** Incurs `E * 5 us` launch latency plus per-expert SM wave quantization stalls (`>= 2.00x` slower).
  - **`salvage`:** Individual GEMM math is exact.
  - **`closeness`:** Fuse all experts into a single persistent grouped kernel (`num_launches = 1`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `_tile_roofline_us` to FP8 W8A8 Tensor Core tiles (`BM in {16, 32, 64, 128, 256}`) on Blackwell B200.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 75 (CUTLASS Grouped GEMM Dynamic Tiling):** `[Empirical Note — Promising]` `Bucketed-MultiTile-GroupedGEMM` and `CostModel-SplitK-WaveBalanced-GroupedGEMM` achieve `>= 1.40x` speedup over static `BM=128`, `>= 1.30x` over static `BM=16`, `>= 2.00x` over sequential launches, exact FP64 parity (`< 1e-12`), and `10` Lean 4.36.0 proofs (`moe-grouped-gemm-cutlass-tile/`).
- **Wave 75:** `[Empirical Note — Not Promising / Falsified]` Static `BM=128` (`>= 45%` MMA waste), static `BM=16` (`>= 1.35x` HBM blowup), and sequential per-expert launches (`>= 2.00x` slower) are falsified (`moe-grouped-gemm-cutlass-tile/`).
