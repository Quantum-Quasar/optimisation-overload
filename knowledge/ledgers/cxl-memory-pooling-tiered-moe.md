# Ledger: Multi-Host CXL 3.1 Shared Memory Pool for Disaggregated Cold-MoE Experts
- **Directory:** `cxl-memory-pooling-tiered-moe/`
- **Audit Section(s):** `Wave 56 — Multi-Host CXL 3.1 Shared Memory Pool for Disaggregated Cold-MoE Experts`
- **Verification Contract:** `python3 cxl-memory-pooling-tiered-moe/verify.py` (`PASS`), `/usr/bin/lean cxl-memory-pooling-tiered-moe/proofs.lean` (`PASS`), `pytest -q cxl-memory-pooling-tiered-moe/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 56 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CXL31-RO-SharedColdPool`** | `[PROMISING]` | Exact `16.0x` (`93.75%`) cold-expert host-DRAM reduction across 16 servers; `>= 3.0x` faster than D2 (all-CXL) and `>= 1.8x` faster than D3 (RW snoop) with `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64) | Requires Zipfian hot-expert skew (`>= 75%` hits in top 20–25% HBM tier) |
| **`Router-Speculative-CXL-Prefetch`** | `[PROMISING]` | Cuts exposed CXL stall by `> 70%` below `CXL31-RO-SharedColdPool` via layer `L->L+1` speculative prefetch while maintaining `16.0x` RAM dedup and `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64) | Best when next-layer router prefetch accuracy `>= 80%` |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `16x` RAM dedup, `5x` CXL traffic reduction from HBM hot tier, and `> 6x` speculative stall cut. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Local-HostDRAM-16x-Duplication`** | `[NOT PROMISING]` | Duplicates full cold expert bank on all 16 servers (`16.0x` host RAM footprint, `6.75–14.4 TB` wasted DRAM). | Exact baseline | Unacceptable rack-scale DRAM capex for 671B–1T MoE models |
| **Dead End D2: `All-Experts-CXL-NoHBM-Tier`** | `[NOT PROMISING]` | Hot experts saturate `64 GB/s` CXL link every step; `>= 3.0x` slower than HBM+CXL tiering. | Exact | `125x` HBM-to-CXL bandwidth gap makes hot-expert CXL streaming untenable |
| **Dead End D3: `CXL-RW-Coherent-SnoopStorm`** | `[NOT PROMISING]` | Cross-host RW `HDM-DB` back-invalidation snoops halve effective CXL bandwidth (`>= 1.8x` slower than RO mapping). | Exact | Immutable inference weights never need write coherence |

## Reusable Verified Primitives (For Other Problems)
- **`eval_cxl31_ro_shared_cold_pool` & `eval_router_speculative_cxl_prefetch`** (`cxl-memory-pooling-tiered-moe/simulator.py`): Multi-host CXL 3.1 RO pooling & speculative prefetch latency/capacity models.
- **Lean 4.36.0 CXL Pooling Theorems (`cxl-memory-pooling-tiered-moe/proofs.lean`)**: 10 zero-dependency theorems (`cxl_pool_16host_dedup_ratio`, `hot_hbm_tier_cuts_cxl_traffic_5x`, `spec_prefetch_85pct_cuts_stall_over_6x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Offload cold MoE experts to each server's local host DRAM independently across a 16-server rack.
  - **`breaks_at`:** `N_hosts = 16` multiplies `450–960 GB` cold weights into `7.2–15.4 TB` of redundant host DRAM (`16.0x` over-provisioning).
  - **`salvage`:** Local HBM hot-expert tiering remains essential.
  - **`closeness`:** Map cold experts as a single read-only CXL 3.1 Type-3 shared pool (`CXL31-RO-SharedColdPool`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Place 100% of MoE experts in the shared CXL 3.1 pool without a local GPU HBM hot-expert tier.
  - **`breaks_at`:** Local HBM (`8000 GB/s`) is `125x` faster than CXL 3.1 x16 (`64 GB/s`); streaming hot experts over CXL increases layer latency by `>= 3.0x`.
  - **`salvage`:** CXL 3.1 pooling works cleanly for the cold tail (`<= 25%` of activations).
  - **`closeness`:** Pin top `20–25%` hot experts in HBM and pool only cold experts in CXL.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Mount the shared CXL 3.1 expert pool in Read-Write (`HDM-DB`) coherent mode across 16 hosts.
  - **`breaks_at`:** Cross-host snoop/back-invalidation directory overhead cuts effective CXL bandwidth by `2.2x` (`>= 1.8x` slower layer latency).
  - **`salvage`:** Hardware CXL 3.1 switch topology is unchanged.
  - **`closeness`:** Configure CXL 3.1 memory regions as immutable Read-Only (`HDM-H`) for inference weights.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Router-Speculative-CXL-Prefetch` with `Block-Adaptive-rANS-ZeroRun` (`huffman-rans-weight-entropy-decode/`) to raise effective CXL 3.1 x16 expert streaming bandwidth from `64 GB/s` to `> 95 GB/s` INT4-equivalent.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 56 (CXL 3.1 Shared Cold-MoE Pooling):** `[Empirical Note — Promising]` `CXL31-RO-SharedColdPool` and `Router-Speculative-CXL-Prefetch` achieve exact `16.0x` (`93.75%`) cold-expert DRAM deduplication across 16 servers with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`cxl-memory-pooling-tiered-moe/`).
- **Wave 56:** `[Empirical Note — Not Promising / Falsified]` Per-host cold DRAM duplication (`16x` RAM waste), all-CXL no-HBM placement (`>= 3.0x` slower), and RW coherent CXL snooping (`>= 1.8x` slower) are falsified (`cxl-memory-pooling-tiered-moe/`).
