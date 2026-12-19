# Ledger: Hybrid GPU-Dense + CPU-AMX-Cold-Expert MoE Inference (PCIe Gen5/CXL Async Overlap)
- **Directory:** `cpu-amx-bf16-fp8-moe-hybrid/`
- **Audit Section(s):** `Wave 41 — Hybrid GPU-Dense + CPU-AMX-Cold-Expert MoE Inference with PCIe Gen5/CXL Async Overlap Scheduling`
- **Verification Contract:** `python3 cpu-amx-bf16-fp8-moe-hybrid/verify.py` (`PASS`)
- **Last Updated:** Wave 41 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`HybridSplit-GPUHot-AMXCold`** (Top-16 Hot-Pinned GPU + In-Place CPU-AMX Cold Experts) | `[PROMISING]` | Fits 235B MoE on 1x 80 GB GPU (`52.0 GB` HBM), **`733.0x`** less PCIe traffic vs F1 (`2.33` vs `1704.90 MB/L`), **`36.83x`** lower TPOT vs F1 (`57.88` vs `2131.78 ms`) & **`1.30x`** vs F3 (`75.37 ms`) | **Yes** (`0.0` FP64 max diff, `128/128` routes conserved; 8 Lean 4 theorems) | Breaks under uniform routing ($\alpha < 0.2$) or giant batches ($B > 512$) where cold CPU compute overwhelms GPU time |
| **`AsyncOverlap-PCIeCXL-Sched`** (2-Microbatch Overlap Over Dual-Path PCIe Gen5 + CXL) | `[PROMISING]` | `88%` overlap efficiency, **`1.43x`** lower mean TPOT (`57.88` vs `83.03 ms`) & **`1.38x`** lower p99 (`66.30` vs `91.63 ms`) vs F2, **`1105.8 tok/s`** batch throughput | **Yes** (deterministic micro-batch overlap + Lean 4 Theorem 3) | Breaks at $B = 1$ where micro-batch splitting cannot keep both GPU and AMX busy |
| **`Naive-Weight-Offload-PCIe`** (F1) | `[NOT PROMISING]` | `1704.90 MB/L` PCIe traffic (`733.0x` worse), `2131.78 ms` mean / `2462.69 ms` p99 TPOT (`36.83x` worse), `30.0 tok/s` | Yes | Streaming 70+ active `24 MiB` cold experts/layer saturates 64 GB/s PCIe Gen5 (`activation_vs_weight_transfer_crossover`) |
| **`Sync-CPU-Fallback-NoOverlap`** (F2) | `[NOT PROMISING]` | `83.03 ms` mean / `91.63 ms` p99 TPOT (`1.43x`/`1.38x` worse), `770.9 tok/s` | Yes | Serializing GPU and CPU-AMX phases leaves the 1000 TFLOPS GPU idle on every layer (`async_overlap_beats_serialized`) |
| **`CPU-AVX512-NoAMX-Cold`** (F3) | `[NOT PROMISING]` | `75.37 ms` mean / `89.47 ms` p99 TPOT (`1.30x`/`1.35x` worse), `849.2 tok/s` | Yes | 8x lower CPU compute (`20` vs `160 TFLOPS`) makes cold experts the unhideable critical-path straggler (`amx_tile_speedup_over_avx512`) |

## Reusable Verified Primitives (For Other Problems)
- **`verify_hybrid_token_recombination_parity` (`cpu-amx-bf16-fp8-moe-hybrid/simulator.py`)**: Exact `0.0` FP64 diff hot/cold MoE dispatch & recombination verifier.
- **`activation_vs_weight_transfer_crossover` (`cpu-amx-bf16-fp8-moe-hybrid/proofs.lean`)**: Machine-checked Lean 4.36.0 crossover condition $B_c \cdot A_{\text{bytes}} < E_c \cdot W_{\text{exp}}$ determining when in-place remote execution beats weight streaming.
- **`microbatch_overlap_with_sync_tax` (`cpu-amx-bf16-fp8-moe-hybrid/proofs.lean`)**: Reusable overlap bound $\max(t_{\text{gpu}}, t_{\text{cold}}) + s < t_{\text{gpu}} + t_{\text{cold}}$ for heterogeneous co-processors.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Streaming cold expert weights on demand from host DDR5 to GPU over PCIe Gen5 (`Naive-Weight-Offload-PCIe`).
  - **`breaks_at`:** At $B = 64$, ~71 cold experts/layer (`1704.90 MB/layer`) over `64 GB/s` PCIe Gen5 takes `31+ ms/layer` (`2131.78 ms` TPOT across 64 layers, `30.0 tok/s`).
  - **`salvage`:** Top-16 hot-expert GPU HBM pinning (`52.0 GB`) remains valid once cold experts stay in CPU RAM and only activations cross PCIe/CXL.
  - **`closeness`:** Only viable at $B = 1$ with tiny `<2 MB` experts or NVLink-C2C (`900 GB/s`) coherent interconnects.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Synchronous CPU-AMX cold-expert fallback without micro-batch overlap (`Sync-CPU-Fallback-NoOverlap`).
  - **`breaks_at`:** Serializing `~0.40 ms` CPU-AMX cold compute behind GPU dense+hot compute adds `25.15 ms/token` across 64 layers (`83.03` vs `57.88 ms`, `1.43x` worse).
  - **`salvage`:** In-place CPU-AMX execution and activation-only PCIe transfer are directly reusable once pipelined across 2 micro-batches.
  - **`closeness`:** Acceptable only when hot-expert hit rate exceeds `98%` so cold compute is negligible.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Running cold experts on CPU using AVX-512 instead of Intel AMX BF16/FP8 tiles (`CPU-AVX512-NoAMX-Cold`).
  - **`breaks_at`:** At `20 TFLOPS` (`35%` eff), cold-expert compute outstrips GPU layer time, inflating mean TPOT to `75.37 ms` (`1.30x` worse) and p99 TPOT to `89.47 ms` (`1.35x` worse).
  - **`salvage`:** 2-microbatch overlap and PCIe activation scatter/gather still work once cold-expert GEMMs target AMX `TDPBF16PS`/`TDPFP8PS` tiles.
  - **`closeness`:** Viable only at very small batch sizes ($B \le 8$) where CPU cold execution is strictly DDR5-bandwidth-bound rather than compute-bound.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `HybridSplit-GPUHot-AMXCold` with dynamic hot-expert promotion (`PredMig-CUSUM`) to adapt the 16 GPU-pinned slots when domain shifts alter the Zipfian head.
- [ ] Extend `AsyncOverlap-PCIeCXL-Sched` to 3-way pipeline overlap with FP4-compressed PCIe activations for `B = 256+` prefill-heavy workloads.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 41 (Hybrid GPU-Dense + CPU-AMX-Cold MoE Inference):** `[Empirical Note — Promising]` `HybridSplit-GPUHot-AMXCold` + `AsyncOverlap-PCIeCXL-Sched` serves a 235B FP8 MoE on 1x 80 GB GPU (`52.0 GB` HBM, `0.0` FP64 diff) at `1105.8 tok/s` (`57.88 ms` TPOT), slashing PCIe traffic `733.0x` vs weight offload (`2.33` vs `1704.90 MB/L`), beating weight offload `36.83x`, sync fallback `1.43x`, and AVX-512 cold `1.30x` (8 Lean 4 theorems verified). `[Empirical Note — Not Promising]` PCIe weight streaming collapses to `30.0 tok/s`, serialized CPU fallback loses `1.43x`, and non-AMX AVX-512 cold compute spikes p99 TPOT to `89.47 ms`.
