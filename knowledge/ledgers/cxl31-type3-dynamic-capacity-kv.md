# Ledger: CXL 3.1 Type-3 Dynamic Capacity Device (DCD) Hot-Add KV-Cache Extent Allocation
- **Directory:** `cxl31-type3-dynamic-capacity-kv/`
- **Audit Section(s):** `Wave 71 — CXL 3.1 Type-3 Dynamic Capacity Device (DCD) Hot-Add KV-Cache Extent Allocation`
- **Verification Contract:** `python3 cxl31-type3-dynamic-capacity-kv/verify.py` (`PASS`), `/usr/bin/lean cxl31-type3-dynamic-capacity-kv/proofs.lean` (`PASS`), `pytest -q cxl31-type3-dynamic-capacity-kv/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 71 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DCD-Watermark-PreAlloc-Extent`** | `[PROMISING]` | Cuts p99 alloc latency `45x` (`204 us -> 4.5 us`), eliminates static-partition OOM recomputation, `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64) | Duplicates shared prefix KV across hosts (higher CXL link traffic) |
| **`CXL31-SharedRO-PrefixExtent-Coalesce`** | `[PROMISING]` | `>= 2.0x` faster & `>= 2.0x` lower CXL link traffic vs Alg 1, `>= 4.0x` vs D1, `>= 3.0x` vs D2, `>= 1.8x` vs D3; `0` `BI-Snp` snoops. | Exact (`< 1e-13` FP64) | Requires immutable prefix extents (`shared_prefix_frac >= 0.30`) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 256B flit alignment, zero watermark stall, `64x` mailbox reduction, and `(H-1)*S` RO savings. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Sync-OnDemand-FineExtent-4MB`** | `[NOT PROMISING]` | Synchronous `4 MiB` hot-add causes `64x` mailbox storm & `204 us` p99 alloc stall (`>= 4.0x` slower than Alg 2). | Exact baseline | FM-API mailbox latency (`85 us`) dominates fine-grained page faults |
| **Dead End D2: `Static-Equal-Host-Partition`** | `[NOT PROMISING]` | Static `512 GiB`/host slices overflow under skewed bursts, triggering KV recomputation (`>= 3.0x` slower than Alg 2). | Exact | Cannot borrow idle pool capacity from lightly loaded hosts |
| **Dead End D3: `Coherent-RW-Shared-NoROLock`** | `[NOT PROMISING]` | Mutable RW shared prefix extents trigger `> 100K` `BI-Snp` back-invalidations (`>= 1.8x` slower than Alg 2). | Exact | Cross-host coherence snoops saturate CXL.mem directory |

## Reusable Verified Primitives (For Other Problems)
- **`align_to_flit` & `evaluate_policy`** (`cxl31-type3-dynamic-capacity-kv/simulator.py`): CXL 3.1 256B-flit-aligned DCD extent allocator and multi-host RO prefix deduplication model.
- **Lean 4.36.0 CXL 3.1 DCD Theorems (`cxl31-type3-dynamic-capacity-kv/proofs.lean`)**: 10 zero-dependency theorems (`watermark_zero_hotadd_stall`, `coarse_256m_cuts_mailbox_ops_64x`, `shared_ro_exact_savings`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Allocating 4 MiB CXL DCD extents synchronously on page fault via FM-API mailbox.
  - **`breaks_at`:** At `85 us` mailbox latency per 4 MiB slab, 64 GiB of KV growth incurs `16,384` synchronous extent adds (`>= 4.0x` slower than Alg 2, `204 us` p99 stall).
  - **`salvage`:** Page-table slab mapping logic transfers directly to coarse 256 MiB slabs.
  - **`closeness`:** Increase extent granularity to `256 MiB` and pre-allocate asynchronously via high/low watermarks (`DCD-Watermark-PreAlloc-Extent`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Static equal partitioning (`512 GiB` per host) of a 2 TiB CXL pool without DCD dynamic hot-add.
  - **`breaks_at`:** Any host skew exceeding `25%` of pool capacity (`> 512 GiB`) triggers OOM KV eviction and `420 us/MiB` prefill recomputation (`>= 3.0x` slower than Alg 2) even when total pool utilization is `< 85%`.
  - **`salvage`:** Static baseline works only for strictly uniform, zero-skew batch workloads.
  - **`closeness`:** Enable CXL 3.1 DCD dynamic extent hot-add/release across hosts.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Sharing prefix KV blocks across hosts in mutable coherent CXL.mem RW regions without immutable RO extent marking.
  - **`breaks_at`:** Cross-host metadata and false-sharing writes trigger `> 100K` `BI-Snp` back-invalidations at `180 ns` each (`>= 1.8x` slower than Alg 2).
  - **`salvage`:** Multi-host prefix deduplication remains valid once extents are sealed read-only.
  - **`closeness`:** Seal shared prefix extents as CXL 3.1 immutable RO (`CXL31-SharedRO-PrefixExtent-Coalesce`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CXL31-SharedRO-PrefixExtent-Coalesce` with FP4/KV-quantized prefix blocks to extend 2 TiB DCD pools to 1M-token multi-agent contexts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 71 (CXL 3.1 Type-3 DCD KV-Cache):** `[Empirical Note — Promising]` `CXL31-SharedRO-PrefixExtent-Coalesce` achieves `>= 2.0x` lower CXL link traffic than watermark-only DCD, `>= 4.0x` speedup over synchronous 4 MiB hot-add, and `0` `BI-Snp` snoops with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`cxl31-type3-dynamic-capacity-kv/`).
- **Wave 71:** `[Empirical Note — Not Promising / Falsified]` Synchronous 4 MiB extent hot-add (`>= 4.0x` slower), static equal host partitioning (`>= 3.0x` slower), and mutable RW shared prefix extents (`>= 1.8x` slower) are falsified (`cxl31-type3-dynamic-capacity-kv/`).
