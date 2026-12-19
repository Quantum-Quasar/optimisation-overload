# Ledger: Asynchronous Double-Buffered PCIe/NVLink LoRA Adapter Hot-Swapping
- **Directory:** `lora-hot-swap-zero-stall-pipeline/`
- **Audit Section(s):** `Sec 6.7`
- **Verification Contract:** `python3 lora-hot-swap-zero-stall-pipeline/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `DoubleBuffered-AsyncDMA-LoRA-Pipeline` | `[PROMISING]` | `100.0%` DMA latency hidden (`0.00 ms` stall, `14.86 ms/step`), `1,076.4 tok/s` (`99.9%` oracle), `0` race hazards | Yes (bit-exact SGMV, disjoint slots) | Ping-pong double buffers (`buf[t%2]`) overlap `Stream_H2D` completely behind `14.85 ms` 70B decode |
| `SLRU-Pinned-Lookahead-Prefetch` | `[PROMISING]` | `99.2%` DMA latency hidden (`0.03 ms` stall, `14.90 ms/step`), `1,073.9 tok/s` (`99.7%` oracle), `0` race hazards | Yes | Top-10 pinned hot segment + probationary LRU + double-buffered async prefetch hides nearly all swaps |
| `Sync-Blocking-Swap-PerStep` | `[NOT PROMISING]` | `0.0%` hidden (`1.96 ms/step` stall), `951.8 tok/s` (`88.3%` oracle eff) | Yes | Blocking `cudaMemcpy` on default stream exposes `100%` of PCIe H2D transfer latency |
| `SingleBuffer-Async-RaceHazard` | `[NOT PROMISING]` | `0.0%` hidden (`1.98 ms/step` stall), `951.0 tok/s`, read-write hazard on every miss step | No (requires sync barrier) | Single HBM adapter slot collides with active SGMV GEMM read, forcing serialization |
| `ZeroCache-ColdReload-AllRequests` | `[NOT PROMISING]` | `482.1 tok/s` (`44.7%` oracle eff), `18.34 ms/step` stall, `601.6 GB` PCIe (`9.36x` traffic blowup) | Yes | Cold-reloading all active adapters saturates PCIe (`t_dma > t_comp`) every step |

## Reusable Verified Primitives (For Other Problems)
- **Ping-Pong Double-Buffered Async DMA Pipeline (`simulate_lora_policy`, Lean: `full_latency_hiding`, `double_buffer_disjoint_slots`)**: Guarantees zero read-write hazards and `100%` latency hiding whenever $k_{\text{miss}} \cdot S_{\text{adapter}} / B_{\text{PCIe}} \le t_{\text{comp}}$.
- **HBM Adapter Cache Traffic Filter (Lean: `cache_hits_reduce_dma`)**: `16`-slot HBM LRU cuts PCIe traffic by `9.36x` (`601.6 GB -> 64.3 GB`), keeping per-step DMA strictly inside the decode shadow.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Sync-Blocking-Swap-PerStep` — Synchronous `cudaMemcpy` of missed LoRA adapters on the compute stream before launching SGMV decode.
  - **`breaks_at`:** Any multi-tenant workload with `>=1` adapter miss/step on 70B (`48 MB` rank-32 at `28 GB/s` = `1.71 ms/adapter`): exposes `1.96 ms/step` mean stall and cuts throughput by `11.7%` (`951.8` vs `1,076.4 tok/s`).
  - **`salvage`:** The `16`-slot HBM LRU cache (`89.3%` hit rate) is directly reusable inside the double-buffered async pipeline.
  - **`closeness`:** Only acceptable when HBM capacity holds `100%` of active tenant adapters (`0` swaps in steady state).
- **`kind`:** `false_step`
  - **`strategy`:** `SingleBuffer-Async-RaceHazard` — Issuing async H2D prefetch into the same HBM adapter buffer currently read by active decode SGMV kernels.
  - **`breaks_at`:** Every cache-miss step (`slot == slot` read-write hazard); adding a safety `cudaStreamSynchronize` eliminates corruption but degenerates to `0.0%` hiding (`1.98 ms/step` stall, `951.0 tok/s`).
  - **`salvage`:** Dedicated `Stream_H2D` + CUDA event signaling works cleanly once paired with a second ping-pong buffer slot (`+48 MB` per slot).
  - **`closeness`:** Cannot work safely without double buffering (or per-layer streaming ring buffers).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `ZeroCache-ColdReload-AllRequests` — Evicting LoRA weights after every decode step to reclaim HBM for KV cache and reloading all active adapters over PCIe.
  - **`breaks_at`:** Multi-tenant batches with `~10.7` unique adapters/step (`18.34 ms` DMA > `14.85 ms` compute), blowing up PCIe traffic `9.36x` (`601.6 GB`) and collapsing throughput to `482.1 tok/s` (`44.7%` oracle).
  - **`salvage`:** Extreme HBM reclamation is only needed when KV cache is near OOM; even `8–16` pinned slots (`<800 MB`) eliminate `89%` of PCIe load.
  - **`closeness`:** Only viable over NVLink-C2C (`>=450 GB/s`) where loading 12 adapters takes `<1.3 ms`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Layer-wise pipelined LoRA streaming (prefetching layer `l+1` adapter while executing layer `l`) to reduce double-buffer HBM footprint by `80x`.
- [ ] Joint adapter-aware request batching to cluster requests sharing the same cold adapter into a single prefetch window.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.7:** `[Empirical Note — Promising]` Double-buffered async DMA LoRA hot-swapping (`lora-hot-swap-zero-stall-pipeline/`) hides `100.0%` of steady-state adapter load latency (`0.00 ms` stall, `1,076.4 tok/s`, `99.9%` oracle efficiency, `0` race hazards).
- **Section 6.7:** `[Empirical Note — Not Promising / Falsified]` Sync blocking swaps (`11.7%` loss), single-buffer async (race-forced serialization), and zero-cache cold reloads (`55.3%` throughput collapse) are falsified.
