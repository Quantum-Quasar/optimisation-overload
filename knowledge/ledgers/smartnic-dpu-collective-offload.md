# Ledger: BlueField-4 / SmartNIC DPU Asynchronous Gradient-Compression & AllReduce Offload
- **Directory:** `smartnic-dpu-collective-offload/`
- **Audit Section(s):** `Wave 44 — BlueField-4 / SmartNIC DPU Asynchronous Gradient-Compression & AllReduce Offload (0 GPU SMs)`
- **Verification Contract:** `python3 smartnic-dpu-collective-offload/verify.py` (`PASS`)
- **Last Updated:** Wave 44 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DPU-ZeroSM-AsyncAllReduce`** (Single-Doorbell BlueField-4 DPU Offload for Full Collective Progression) | `[PROMISING]` | **`132/132`** GPU SMs free (`1` GEMM wave vs `2` in F1), **`20.904 ms`** step (**`1.51x`** vs F1 NCCL `31.648 ms`) | **Yes** (bit-exact FP32 parity; 10 Lean 4 theorems) | Breaks for tiny `<64 KB` collectives where `~15 us` PCIe doorbell exceeds GPU-local NVLink launch |
| **`DPU-Inline-BlockFP8-Compress`** (16-Chunk Pipelined DPU Block-Scaled 8-Bit Compression + Error-Feedback) | `[PROMISING]` | **`18.400 ms`** step (`0%` comm overhead; **`1.72x`** vs F1, **`7.48x`** vs F2), **`3.88x`** wire reduction (`32.48` vs `126.00 MB/layer`), `0.00e+00` EF err, `3.78e-3` relL2 | **Exact EF conservation** (bounded `3.78e-3` relL2 over 8 steps) | Requires PCIe P2P DMA + inline DPU hardware compression + DPU LPDDR5 budget for residuals |
| **`GPU-SM-Stealing-NCCL`** (F1) | `[NOT PROMISING]` | `116/132` free SMs (`2`-wave GEMM cliff), `31.648 ms` step (`1.72x` slower than DPU-FP8) | Yes (SM wave cliff) | Stealing 16 SMs pushes 132-CTA GEMMs from 1 wave to 2 waves (`wave_quantization_ceiling_cliff`) |
| **`Unpipelined-DPU-CPU-Copy`** (F2) | `[NOT PROMISING]` | `137.660 ms` step (`7.48x` slower than pipelined P2P DPU offload) | Yes (PCIe/DRAM serial wall) | Host-DRAM bounce (28 GB/s) + unpipelined ARM SW compress (18 GB/s) breaks overlap (`unpipelined_host_bounce_strictly_worse`) |

## Reusable Verified Primitives (For Other Problems)
- **`simulate_dpu_block_quant_error_feedback` (`smartnic-dpu-collective-offload/simulator.py`)**: Block-scaled 8-bit (`B=32`, `33/128` byte ratio) gradient quantizer with exact telescoping error-feedback residual conservation (`0.00e+00` drift).
- **`wave_quantization_ceiling_cliff` & `zero_sm_perfect_overlap_bound` (`smartnic-dpu-collective-offload/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of SM wave-quantization cliffs and zero-overhead collective overlap.
- **`error_feedback_telescoping_conservation` & `block_fp8_wire_traffic_reduction` (`smartnic-dpu-collective-offload/proofs.lean`)**: Formal proofs of exact gradient-mass conservation and `3.88x` wire traffic reduction.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Running standard GPU-driven NCCL AllReduce using 16 persistent GPU SMs concurrently with backward-pass Transformer GEMMs (`GPU-SM-Stealing-NCCL`).
  - **`breaks_at`:** `132`-SM GPU running `132`-CTA GEMMs; stealing `16` SMs leaves `116` SMs, forcing `ceil(132 / 116) = 2` waves and inflating 16-layer backward step time from `18.400 ms` to `31.648 ms` (`1.72x` slowdown).
  - **`salvage`:** GPU-driven collectives remain optimal strictly for intra-node NVLink-only TP AllReduce when the GPU is not running overlapped GEMMs.
  - **`closeness`:** Overhead is minor only when GEMM CTA counts are huge (`>1000` CTAs) so wave-quantization quantization rounding is `<5%`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Naive SmartNIC/DPU collective offload copying full FP32 gradients synchronously through host DRAM into DPU ARM cores for unpipelined software compression (`Unpipelined-DPU-CPU-Copy`).
  - **`breaks_at`:** `64 MB` per-layer gradients over `28 GB/s` contended host DRAM bounce + `18 GB/s` unpipelined ARM SW compression; comm time balloons to `137.660 ms` (`7.48x` worse than pipelined P2P DPU offload), destroying overlap.
  - **`salvage`:** The DPU offload control plane is sound once upgraded to direct GPU-to-DPU PCIe P2P DMA + 16-chunk pipelined hardware compression (`DPU-Inline-BlockFP8-Compress`).
  - **`closeness`:** Viable only for background asynchronous checkpointing or telemetry where latency is off the critical training path.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `DPU-Inline-BlockFP8-Compress` with `uec-ultra-ethernet-packet-spray/` to spray compressed 33-byte micro-blocks across 64 UEC spine paths with zero GPU SM usage.
- [ ] Extend DPU hardware quantization to MXFP4 (4-bit + E8M0 shared exponent) for `7.7x` inter-node wire reduction on 100K-GPU fabrics.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 44 (BlueField-4 / SmartNIC DPU Collective Offload):** `[Empirical Note — Promising]` `DPU-ZeroSM-AsyncAllReduce` + `DPU-Inline-BlockFP8-Compress` frees 100% of GPU SMs (`132/132`), eliminates the `1->2` GEMM wave-quantization cliff, cuts wire traffic `3.88x` (`32.48` vs `126.00 MB/layer`), and achieves `18.400 ms` zero-overhead overlapped backward steps (`1.72x` vs SM-stealing NCCL, `7.48x` vs unpipelined host-copy DPU; `0.00e+00` EF conservation error; 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` SM-stealing NCCL stalls to `31.648 ms` via wave quantization, and unpipelined host-DRAM DPU copy stalls to `137.660 ms`.
