# Ledger: DeepEP Low-Latency Decode All-to-All RDMA Dispatch & Combine Kernel Overlap
- **Directory:** `moe-deepep-low-latency-rdma/`
- **Audit Section(s):** `Wave 75 — DeepEP Low-Latency Decode All-to-All RDMA Dispatch & Combine Kernel Overlap`
- **Verification Contract:** `python3 moe-deepep-low-latency-rdma/verify.py` (`PASS`), `/usr/bin/lean moe-deepep-low-latency-rdma/proofs.lean` (`PASS`), `pytest -q moe-deepep-low-latency-rdma/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 75 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DeepEP-IBGDA-FP8-ZeroProxy`** | `[PROMISING]` | Eliminates 22 us CPU proxy RTT and cuts dispatch wire bytes by `48.4%` (`< 2%` FP8 rel err). | Exact combine (`< 1e-13`) | GPU-initiated one-sided RDMA puts + FP8 E4M3 dispatch |
| **`DualMicrobatch-ZeroSM-HookOverlap`** | `[PROMISING]` | `0` SMs stolen, `>= 1.35x` vs NCCL bulk-sync, `>= 1.35x` vs SM-stealing comm, `>= 1.24x` vs serial BF16 IBGDA. | Exact combine (`< 1e-13`) | Dual-microbatch RDMA hook pipelining hides comm behind GEMM/attention |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 2x FP8 wire cut, proxy elimination, overlap dominance, zero-SM preservation, and combine commutativity. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `NCCL-BulkSync-HostProxy`** | `[NOT PROMISING]` | Incurs `>= 1.35x` higher decode layer latency from host-CPU proxy RTT and bulk-sync barriers. | Exact BF16 | Proxy launch overhead dominates small-batch decode |
| **Dead End D2: `SM-Stealing-Persistent-Comm`** | `[NOT PROMISING]` | Stealing `36/132` SMs degrades GEMM bandwidth, leaving `>= 1.35x` higher latency than zero-SM hooks. | Exact BF16 | Stealing SMs directly inflates the critical-path GEMM stage |
| **Dead End D3: `BF16-Unquantized-FullBarrier-RDMA`** | `[NOT PROMISING]` | Sends `1.94x` more dispatch bytes and serializes all stages (`>= 1.24x` slower). | Exact BF16 | Leaves both FP8 wire cut and microbatch overlap unexploited |

## Reusable Verified Primitives (For Other Problems)
- **`_stage_times_us` & `_eval_alg2_dual_microbatch_hook`** (`moe-deepep-low-latency-rdma/simulator.py`): RDMA IBGDA + dual-microbatch zero-SM hook-overlap decode pipeline model.
- **Lean 4.36.0 Communication Theorems (`moe-deepep-low-latency-rdma/proofs.lean`)**: `fp8_dispatch_halves_wire_bytes`, `overlap_strictly_beats_serial`, `zero_sm_hook_preserves_all_sms`, `combine_reduction_order_invariant`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Use two-sided NCCL All-to-All with host-CPU proxy and global barriers for low-latency MoE decode.
  - **`breaks_at`:** 22 us proxy/barrier RTT per collective (44 us/layer) dominates small-batch (`B=32..128`) decode latency (`>= 1.35x` slower).
  - **`salvage`:** Collective ring/tree topology remains useful for large-batch prefill.
  - **`closeness`:** Switch to GPU-initiated one-sided IBGDA RDMA puts (`DeepEP-IBGDA-FP8-ZeroProxy`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Dedicate 36/132 SMs to persistent communication kernels to overlap All-to-All with MoE GEMM.
  - **`breaks_at`:** Removing 36 SMs cuts effective GEMM SM/HBM issue capacity by `27.3%`, yielding `>= 1.35x` worse end-to-end latency than zero-SM hook overlap.
  - **`salvage`:** Dual-microbatch pipelining structure is reusable once decoupled from SM-resident comm.
  - **`closeness`:** Offload RDMA WQEs to NIC hardware via IBGDA hooks (`0` SMs stolen).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Use IBGDA RDMA with unquantized BF16 dispatch and full barrier serialization.
  - **`breaks_at`:** Transmits `1.94x` more dispatch bytes and serializes dispatch/GEMM/combine (`>= 1.24x` slower).
  - **`salvage`:** One-sided IBGDA transport and BF16 combine reduction are retained in Alg 1 & Alg 2.
  - **`closeness`:** Add FP8 E4M3 dispatch quantization and 2-microbatch hook overlap.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `DualMicrobatch-ZeroSM-HookOverlap` with `CostModel-SplitK-WaveBalanced-GroupedGEMM` (`moe-grouped-gemm-cutlass-tile/`) for end-to-end decode layer co-design.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 75 (DeepEP Low-Latency RDMA Overlap):** `[Empirical Note — Promising]` `DeepEP-IBGDA-FP8-ZeroProxy` and `DualMicrobatch-ZeroSM-HookOverlap` achieve `0` SMs stolen, `48.4%` dispatch wire reduction, `>= 1.35x` speedup vs NCCL bulk-sync, `>= 1.35x` vs SM-stealing comm, and `10` Lean 4.36.0 proofs (`moe-deepep-low-latency-rdma/`).
- **Wave 75:** `[Empirical Note — Not Promising / Falsified]` NCCL bulk-sync host-proxy (`>= 1.35x` slower), SM-stealing persistent comm (`36` SMs stolen, `>= 1.35x` slower), and serial BF16 IBGDA (`>= 1.24x` slower) are falsified (`moe-deepep-low-latency-rdma/`).
