# Ledger: WebGPU Subgroup-Matrix Quantized Browser LLM Inference (4GB Chunking & Pipeline-Stall Elimination)
- **Directory:** `wasm-webgpu-browser-llm-opt/`
- **Audit Section(s):** `Wave 40 — WebGPU Subgroup-Matrix Quantized Browser LLM Inference with 4GB Buffer Chunking & Pipeline-Stall Elimination`
- **Verification Contract:** `python3 wasm-webgpu-browser-llm-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 40 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Chunked4GB-RingPool`** (512 MB Sharded GPUBuffer Arena + 2-Slot Staging Ring) | `[PROMISING]` | Eliminates Wasm32/WebGPU 4 GB OOM on `4608 MB` 8B Q4 model via `9 x 512 MB` shards, **`8.88e-15`** FP64 parity, `0 ms` staging stall | **Yes** (`<1e-12` FP64 parity; exact `(g//S, g%S)` bijection in Lean 4) | Breaks if total quantized model + KV exceeds device VRAM (>12–16 GB) |
| **`SubgroupMat-CmdBatch`** (Fused Subgroup-Matrix Q4 WGSL + Single Batched `GPUCommandEncoder`) | `[PROMISING]` | **`27.02 tok/s`** (`37.02 ms` mean / `38.02 ms` p99 TPOT); **`2.12x`** faster mean & **`2.24x`** faster p99 vs F2 (`78.41`/`85.11 ms`), **`9.31x`** faster & **`7.65x`** less VRAM BW vs F3 (`344.56 ms`) | **Yes** (8 Lean 4 theorems verified, 0 sorry) | Requires WebGPU `subgroups` / subgroup-matrix extension; falls back to tiled shared-memory WGSL on legacy GPUs |
| **`Single-Flat-Buffer-Wasm32`** (F1) | `[NOT PROMISING]` | **OOM crash** (`4608 MB > 4096 MB` Wasm32 ceiling; `0.0 tok/s`) | Yes | Hard 4 GB Wasm32/ArrayBuffer and WebGPU `maxBufferSize` limit (`shard_respects_4gb_ceiling`) |
| **`Per-Op-QueueSubmit-Sync`** (F2) | `[NOT PROMISING]` | `41.58 ms/tok` browser IPC overhead (`224` submits/tok), `78.41 ms` mean / `85.11 ms` p99 TPOT (`2.12x`/`2.24x` worse) | Yes | Browser IPC + Dawn command validation dominates GPU compute when unbatched (`cmd_batching_eliminates_ipc_overhead`) |
| **`Scalar-WGSL-DeqThenMatmul`** (F3) | `[NOT PROMISING]` | `37696.0 MB/tok` VRAM traffic (`7.65x` worse), `344.56 ms` mean TPOT, `2.90 tok/s` (`9.31x` slower) | Yes | Materializing FP16 weights to global VRAM multiplies memory traffic by `7.65x` (`fused_q4_saves_materialization_bw`) |

## Reusable Verified Primitives (For Other Problems)
- **`verify_chunked_shard_exact_parity` (`wasm-webgpu-browser-llm-opt/simulator.py`)**: Exact `(g // S, g % S)` multi-buffer Q4 shard addressing with 8x8 subgroup-tile accumulation (`8.88e-15` FP64 parity).
- **`shard_addressing_bijection` & `staging_ring_zero_stall` (`wasm-webgpu-browser-llm-opt/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of zero-corruption sharded addressing and collision-free double-buffered staging rings.
- **`cmd_batching_eliminates_ipc_overhead` (`wasm-webgpu-browser-llm-opt/proofs.lean`)**: Machine-checked bound quantifying exact `(N - 1) * t_ipc` savings from command-encoder coalescing.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Allocating one flat contiguous `ArrayBuffer`/`GPUBuffer` for 8B Q4 weights (`Single-Flat-Buffer-Wasm32`).
  - **`breaks_at`:** `4608 MB > 4096 MB` Wasm32 32-bit address space and WebGPU `maxStorageBufferBindingSize` (`<= 1024 MB`), causing immediate `RangeError` / OOM crash (`0.0 tok/s`).
  - **`salvage`:** Contiguous weight layout remains valid *inside* each `<= 512 MB` shard.
  - **`closeness`:** Only works for small `<= 3B` Q4 models (`< 2 GB`) or future Wasm64 + lifted WebGPU buffer limits.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Submitting one `device.queue.submit()` per matmul operator with synchronous `mapAsync` readback (`Per-Op-QueueSubmit-Sync`).
  - **`breaks_at`:** `224` submits/token at `0.18 ms` IPC/Dawn validation + `0.85 ms` `mapAsync` stall adds `41.58 ms/tok` overhead (`53%` of total `78.41 ms` TPOT, `85.11 ms` p99).
  - **`salvage`:** The underlying subgroup-matrix WGSL kernels are fast (`36.8 ms`) once coalesced into 1 token-level `GPUCommandEncoder` batch.
  - **`closeness`:** Tolerable only for tiny models (`<= 4` layers) or huge prefill batches where kernel time exceeds `500 ms/submit`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unfused Q4-to-FP16 dequantization to global VRAM followed by scalar WGSL matmul (`Scalar-WGSL-DeqThenMatmul`).
  - **`breaks_at`:** Writing + reading `16,384 MB` FP16 weights per token inflates VRAM traffic `7.65x` (`37696 MB` vs `4928 MB`), collapsing decode to `2.90 tok/s` (`344.56 ms` TPOT).
  - **`salvage`:** Q4 scale/offset layout is directly reusable once dequantization is fused into register/subgroup-matrix loads.
  - **`closeness`:** Only viable for very large compute-bound prefill batches (`B >= 64`) where FP16 weight reuse amortizes materialization.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Chunked4GB-RingPool` with OPFS (Origin Private File System) streaming weight prefetch to cut cold browser page-load TTFT for 8B+ models.
- [ ] Extend `SubgroupMat-CmdBatch` with WebGPU indirect dispatch (`dispatchWorkgroupsIndirect`) for dynamic speculative-decoding tree verification in browsers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 40 (WebGPU Browser Quantized LLM Inference):** `[Empirical Note — Promising]` `Chunked4GB-RingPool` + `SubgroupMat-CmdBatch` runs `4.5 GB` 8B Q4_K_M models in browser WebGPU without 4 GB Wasm32 OOM (`9 x 512 MB` shards, `8.88e-15` parity) at `27.02 tok/s` (`37.02 ms` TPOT), beating per-op `queue.submit()` `2.12x` mean / `2.24x` p99 and unfused scalar WGSL `9.31x` (`7.65x` lower VRAM BW; 8 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Flat >4 GB buffers crash immediately, 224 per-op submits burn `41.58 ms/tok` in browser IPC, and unfused FP16 materialization collapses speed to `2.90 tok/s`.
