# Ledger: Layer-l Router-Lookahead Prefetching for Offloaded Cold MoE Experts
- **Directory:** `moe-expert-offload-lru-prefetch/`
- **Audit Section(s):** `Wave 65 — Layer-l Router-Lookahead Prefetching for Offloaded Cold MoE Experts`
- **Verification Contract:** `python3 moe-expert-offload-lru-prefetch/verify.py` (`PASS`), `/usr/bin/lean moe-expert-offload-lru-prefetch/proofs.lean` (`PASS`), `pytest -q moe-expert-offload-lru-prefetch/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 65 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LayerL-Router-Lookahead-Prefetch`** | `[PROMISING]` | `> 95%` PCIe/NVMe DMA overlap across all 4 consumer/workstation GPU workloads with `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64) | Requires lookahead recall `>= 95.5%` and `t_pred_dma <= t_comp` |
| **`Frequency-Tiered-LFU-LRU-Pinning-Prefetch`** | `[PROMISING]` | `> 95%` overlap, strictly higher VRAM hit rate than pure LRU (D2), `> 20x` less exposed stall than D1, `>= 1.5x` faster than D1 and `>= 6.0x` faster than D3. | Exact (`< 1e-13` FP64) | Pinned 75% LFU hot tier prevents cold-tail burst thrashing |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `>= 95%` overlap bound, `25x` stall cut at `96%` recall, and `8x` streaming waste. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Demand-Only-Synchronous-Offload`** | `[NOT PROMISING]` | `0%` overlap; synchronous PCIe/NVMe stalls incur `> 20x` more exposed stall and `>= 1.5x` slower layer latency. | Exact baseline | PCIe Gen4/5 bandwidth (`26–52 GB/s`) stalls GPU when unoverlapped |
| **Dead End D2: `Pure-LRU-NoPinning-Thrash`** | `[NOT PROMISING]` | Periodic cold-tail bursts evict hot experts; reactive misses make latency `>= 1.14x` slower than Alg 2. | Exact | Pure recency eviction fails under skewed + bursty MoE traffic |
| **Dead End D3: `All-Expert-Sequential-Streaming`** | `[NOT PROMISING]` | Transfers all `E` experts every layer (`E/k` excess bytes), running `>= 6.0x` slower than Alg 2. | Exact | Destroys MoE sparsity advantage over PCIe/NVMe |

## Reusable Verified Primitives (For Other Problems)
- **`_run_pinned_lfu_lru_sim` & `evaluate_offload_workload`** (`moe-expert-offload-lru-prefetch/simulator.py`): Tiered LFU-pinned + LRU cache and PCIe/NVMe overlap simulator.
- **Lean 4.36.0 Offload Theorems (`moe-expert-offload-lru-prefetch/proofs.lean`)**: `overlap_95pct_iff_exposed_le_5pct`, `lookahead_96pct_cuts_stall_25x`, `higher_hit_rate_cuts_dma_bytes`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Fetch cold experts synchronously over PCIe/NVMe after layer `l+1` router executes.
  - **`breaks_at`:** `0%` DMA overlap exposes `100%` of PCIe/NVMe latency (`> 20x` higher stall, `>= 1.5x` slower layer time).
  - **`salvage`:** Exact fallback fetch path is still required for the `< 5%` lookahead mispredictions.
  - **`closeness`:** Issue async H2D prefetch from layer `l` lookahead projection overlapped with layer `l` compute.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Pure LRU VRAM cache without frequency pinning or lookahead prefetch.
  - **`breaks_at`:** Periodic cold-tail bursts (1 in 12 steps) evict hot Zipfian experts, reducing hit rate and running `>= 1.14x` slower than Alg 2.
  - **`salvage`:** LRU works well for the remaining `25%` warm-ring slots.
  - **`closeness`:** Pin top `75%` of VRAM slots to LFU hot experts and add layer-`l` lookahead prefetch.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Stream all `E` experts sequentially over PCIe/NVMe to avoid routing stalls.
  - **`breaks_at`:** Transfers `E / k` (`4x–16x`) excess bytes per layer, running `>= 6.0x` slower than selective lookahead offload.
  - **`salvage`:** Sequential pinned host buffers maximize DMA bus utilization.
  - **`closeness`:** Only viable if `E == k` (dense model) or batch size activates 100% of experts simultaneously.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Frequency-Tiered-LFU-LRU-Pinning-Prefetch` with `CXL31-RO-SharedColdPool` (`cxl-memory-pooling-tiered-moe/`) for multi-workstation shared cold-expert banks.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 65 (MoE Expert Offload Lookahead Prefetch):** `[Empirical Note — Promising]` `LayerL-Router-Lookahead-Prefetch` and `Frequency-Tiered-LFU-LRU-Pinning-Prefetch` hit `> 95%` PCIe/NVMe DMA overlap on 24–48GB workstation GPUs with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`moe-expert-offload-lru-prefetch/`).
- **Wave 65:** `[Empirical Note — Not Promising / Falsified]` Synchronous demand-only offload (`0%` overlap), pure-LRU without pinning (cold-burst thrash), and all-expert sequential streaming (`>= 6.0x` slower) are falsified (`moe-expert-offload-lru-prefetch/`).
