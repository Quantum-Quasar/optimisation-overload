# Ledger: Fine-Grained Tile-Pipelined GEMM + ReduceScatter / AllGather Overlap (Async-TP / Flux)
- **Directory:** `tensor-parallel-async-gemm-rs/`
- **Audit Section(s):** `Wave 53 — Fine-Grained Tile-Pipelined GEMM + ReduceScatter / AllGather Overlap (Async-TP / Flux)`
- **Verification Contract:** `python3 tensor-parallel-async-gemm-rs/verify.py` (`PASS`)
- **Last Updated:** Wave 53 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Flux-TilePipe-GEMM-RS`** (16-Tile Swizzled RowGEMM + Fused ReduceScatter) | `[PROMISING]` | **`21.982 ms`** 32-layer step (**`92.37%`** RS hidden; **`1.19x`** vs F1, **`1.50x`** vs F2), `100%` TC util, `4.09e-16` FP64 relL2 | **Yes** (`<1e-13` FP64 parity; 10 Lean 4 theorems) | Breaks at tiny decode batches (`M <= 64`) where tile row count falls below Tensor Core saturation |
| **`AsyncTP-Swizzled-AG-GEMM`** (Full Async-TP: Swizzled AG+ColGEMM + Flux RowGEMM+RS) | `[PROMISING]` | **`17.422 ms`** step (**`96.51%`** combined AG+RS hidden; **`1.51x`** vs F1, **`1.90x`** vs F2), `0.00e+00` / `4.09e-16` FP64 relL2 | **Yes** (bit-exact ColGEMM, `<1e-13` RowGEMM) | Requires intra-node NVLink-5 bandwidth; breaks for inter-node TP over slow IB |
| **`Sync-TP-Bulk-Barrier`** (F1) | `[NOT PROMISING]` | `26.223 ms` step (`0.00%` overlap, `1.51x` slower than AsyncTP-Full) | Yes | Exposes 100% of AG+RS collectives and 2 global barriers/layer (`flux_tilepipe_beats_sync_barrier`) |
| **`OverTiled-MicroChunk-TP`** (F2) | `[NOT PROMISING]` | `33.059 ms` step (`35%` TC utilization; `1.90x` slower than AsyncTP-Full and `1.26x` slower than Sync-TP) | Yes | `S=256` tiles (`16` rows/tile) destroys WGMMA/UMMA efficiency and inflates launch overhead `16x` (`overtiled_tc_util_penalty`) |

## Reusable Verified Primitives (For Other Problems)
- **`exact_tp_mlp_parity_fp64` (`tensor-parallel-async-gemm-rs/simulator.py`)**: Exact FP64 verification harness for swizzled ring AllGather+ColGEMM and tile-pipelined RowGEMM+ReduceScatter (`0.00e+00` / `4.09e-16` relL2).
- **`flux_tilepipe_beats_sync_barrier` & `asynctp_ag_stage_overlap` (`tensor-parallel-async-gemm-rs/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of barrier-free tile-pipelined TP overlap and over-tiling failure thresholds.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Synchronous Megatron-LM bulk AllGather -> Barrier -> GEMM -> Barrier -> bulk ReduceScatter (`Sync-TP-Bulk-Barrier`).
  - **`breaks_at`:** `T=8` NVLink-5 GPUs at `M=4096, K=8192, N=28672`; serializes `8.98 ms` of pure NVLink collective + barrier bubbles across 32 layers (`26.223 ms` vs `17.422 ms`, `1.51x` slowdown).
  - **`salvage`:** Standard BLAS/cuBLAS GEMM kernels remain reusable inside `AsyncTP-Swizzled-AG-GEMM` once inputs/outputs are split into `>=128`-row swizzled tiles.
  - **`closeness`:** Acceptable only when TP=2 on massive batch sizes (`M >= 32768`) where collective time is `<3%` of GEMM compute.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Ultra-fine-grained 256-tile micro-chunking (`OverTiled-MicroChunk-TP`, `16` rows/tile) attempting to minimize the `1/S` pipeline tail drain.
  - **`breaks_at`:** `M/S < 64` rows/tile (`S=256` at `M=4096`); Tensor Core utilization collapses to `35%` and per-tile NVLink launch overhead jumps `16x`, pushing step time to `33.059 ms` (`1.90x` slower than `S=16` Async-TP).
  - **`salvage`:** Tile pipelining works cleanly when constrained to `M/S >= 128` rows/tile (`S=16` at `M=4096`).
  - **`closeness`:** Viable only if `M >= 32768` so that `S=256` still yields `>=128` rows per tile.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Flux-TilePipe-GEMM-RS` to FP4/FP8 quantized ReduceScatter epilogues with NVLink-5 SHARP multicast reduction.
- [ ] Compose `AsyncTP-Swizzled-AG-GEMM` with `context-parallel-ring-double-buf/` in a unified 2D TPxCP schedule.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 53 (Async-TP / Flux Tile-Pipelined GEMM + RS/AG):** `[Empirical Note — Promising]` `Flux-TilePipe-GEMM-RS` (`92.37%` RS overlap, `21.982 ms`) and `AsyncTP-Swizzled-AG-GEMM` (`96.51%` AG+RS overlap, `17.422 ms`, `1.51x` vs Sync-TP, `1.90x` vs OverTiled-256) eliminate synchronous TP barrier bubbles with `<5e-16` FP64 parity (10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Synchronous bulk TP stalls to `26.223 ms`, and 256-tile micro-chunking collapses TC utilization to `35%` (`33.059 ms`).
