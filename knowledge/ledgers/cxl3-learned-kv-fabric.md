# Ledger: Hardware-Coherent CXL 3.1 / NVLink-C2C KV Fabrics with Learned Online Survival Prefetch at 1M+ Context
- **Directory:** `cxl3-learned-kv-fabric/`
- **Audit Section(s):** `Section 4.2 (2027+ Frontier #6)`
- **Verification Contract:** `python3 cxl3-learned-kv-fabric/verify.py` (`PASS`)
- **Last Updated:** Loop 16-2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `HazardPrefetch-CXL + CoherentPool-KV` (Composed Online Survival Prefetch + Zero-Copy RO CXL 3.1 Shared-Prefix Fabric) | `[PROMISING]` | Cuts 1M-context mean TTFT `-59.8%` on 8-node Agentic (`17200.2 -> 6922.6 ms`; `6895.1 ms` on 128 GB/s) and `-65.9%` on 8-node RAG (`36343.5 -> 12406.1 ms`) vs LRU & `Lookahead-CN-Belady`; cuts p99 fabric stall `-88.0%` (`5.641 -> 0.677 ms`) / `-88.1%` (`6.909 -> 0.819 ms`) with `100.0%` sub-ms (`<1.0 ms`) attainment (`p99 ITL -28.1% / -32.2%`); `0.00 GB` BI traffic; saves `655.5–1521.5 GB` CXL DRAM via zero-copy sharing | Exact (lossless KV, 0 token error) | Requires coalesced `>=16-32 KB` CXL pages, immutable RO prefix separation, and dynamic utilization cap `rho_max <= 0.72` |
| `HazardPrefetch-CXL` (Standalone Causal Online Survival Hazard Predictor + Bandwidth Budget) | `[PROMISING]` | Boosts 1M-context RAG HBM hit rate `2.43x` over `Lookahead-CN-Belady` (`8.6% -> 20.9%`; `28.7%` composed, `3.38x` over LRU) and cuts standalone RAG p99 stall `-61.1%` vs `Lookahead-CN-Belady` (`0.669 -> 0.260 ms`) and `-96.2%` vs LRU; under adversarial 85%-unseen traffic, holds `p99 rho = 0.411` and `p99 stall = 0.321 ms` (`100.0%` sub-ms) | Exact (lossless KV, 0 token error) | Standalone without `CoherentPool-KV` cannot deduplicate or share cross-node prefixes on CXL 3.1 |
| `CoherentPool-KV` (Standalone Zero-Copy RO CXL 3.1 Shared-Prefix Page Table) | `[MIXED]` | Slashes Agentic TTFT `-59.6%` (`17201.2 -> 6949.3 ms`) and RAG TTFT `-65.7%` (`36343.1 -> 12455.6 ms`) with `0.00 GB` BI traffic and `695.8–1621.4 GB` zero-copy savings, but without `HazardPrefetch-CXL` leaves RAG HBM hit rate at `8.6%` (vs `28.7%` composed) | Exact (lossless KV) | Dominated on HBM hit rate and bursty multi-turn stall headroom by the composed `HazardPrefetch-CXL + CoherentPool-KV` stack |
| Unbudgeted Aggressive Prefetching over CXL 3.1 | `[NOT PROMISING]` | Saturates 64 GB/s CXL 3.1 (`p99 rho = 0.975–0.992`), blowing up p99 fabric stall `10.62x` on Agentic (`0.677 -> 7.189 ms`), `26.19x` on RAG (`0.819 -> 21.450 ms`, `p99 ITL = 33.45 ms`), and `65.68x` on adversarial traffic (`0.321 -> 21.083 ms`); collapses sub-ms attainment `100.0% -> 0.0%` and pollutes RAG HBM hit rate (`28.7% -> 10.3%`) | Exact (lossless KV) | Violates M/G/1 queueing stability headroom (`rho -> 1`); Pollaczek-Khinchine delay diverges as `1 / (1 - rho)` |
| Fine-Grained 64B Cacheline Random Reads over CXL 3.1 | `[NOT PROMISING]` | Collapses effective CXL 3.1 bandwidth `6.25x` on 64 GB/s (`64.0 -> 10.24 GB/s`) and `10.16x` on 128 GB/s (`128.0 -> 12.60 GB/s`), blowing up p99 fabric stall `180.0x` on Agentic (`121.881 ms`) and `151.4x` on RAG (`124.032 ms`) and inflating RAG TTFT `+79.2%` (`12406.1 -> 22230.2 ms`) | Exact (lossless KV) | Hits Little's Law concurrency ceiling `QD * 64B / L_cxl` + 16B flit header overhead |
| Mutable In-Place KV Writes on Shared CXL 3.1 Pages (MESI/BI Storms) | `[NOT PROMISING]` | Generates `47.18 GB` (Agentic) to `105.78 GB` (RAG) of CXL 3.1 Back-Invalidation (`BI-Inv`) storm traffic across 8 sharing nodes (vs `0.00 GB` for `CoherentPool-KV`), collapsing sub-ms attainment to `0.0%`, blowing up p99 stall `6.38x` (`4.322 ms`) / `5.33x` (`4.364 ms`), and inflating TTFT `+51.1%` / `+92.3%` | Exact (lossless KV) | Cross-node `BI-Inv` broadcast scales linearly as `w * (N_sharers - 1) * msg_bytes` with 650 ns RTT stalls |
| Flat Remote Tier Ignoring NVLink-C2C vs CXL 3.1 Asymmetry | `[NOT PROMISING]` | Cuts NVLink-C2C hit rate `3.37x` on Agentic (`13.8% -> 4.1%`) and `1.96x` on RAG (`20.2% -> 10.3%`), blowing up p99 fabric stall `4.91x` (`3.321 ms`, `70.0%` sub-ms) on Agentic and `4.26x` (`3.493 ms`, `17.5%` sub-ms) on RAG | Exact (lossless KV) | Violates rearrangement optimality (`L_c2c = 150 ns < L_cxl = 320 ns`, `900 vs 64 GB/s`) by placing hot active blocks on slow CXL |

## Reusable Verified Primitives (For Other Problems)
- **Dynamic Prefetch Bandwidth Stability Cap (`lambda_p <= max(0, rho_max * B - lambda_d)`)**: Machine-checked in `cxl3-learned-kv-fabric/proofs.lean` (`prefetch_bandwidth_stability`, `budgeted_prefetch_cap_safety`, `tail_latency_queueing_headroom_bound`). Guarantees strict M/G/1 queueing headroom and automatic demand-spike throttling for any shared fabric/interconnect prefetcher.
- **Exact Survival Hazard Break-Even Threshold (`p*_pref = C_false / (C_stall + C_false)`)**: Machine-checked in `cxl3-learned-kv-fabric/proofs.lean` (`hazard_breakeven_optimality`, `false_prefetch_waste_bound`) and implemented in `algorithms.py:OnlineHazardSurvivalPredictor`. Reusable for speculative KV, expert, or embedding prefetching.
- **Immutable RO Shared-Prefix / Private-Mutable-Tail Separation (`BI = 0`)**: Machine-checked in `cxl3-learned-kv-fabric/proofs.lean` (`immutable_prefix_zero_coherency_traffic`, `mutable_cxl_writes_bi_storm_growth`, `zero_copy_pool_capacity_savings`). Eliminates CXL 3.1 Back-Invalidation storms identically while yielding `N x` pooled memory savings.
- **CXL 3.1 Little's Law Coalescing Threshold (`coalesced_cxl_page_beats_cacheline_wall`)**: Machine-checked in `proofs.lean` and modeled in `hardware_fabric.py:FabricProfile.effective_cxl_bw_gbps`, proving `>=16 KB` coalescing is mandatory to saturate `64–128 GB/s` CXL 3.1 links.
- **Tier-Asymmetry Rearrangement Placement (`tier_asymmetry_placement_dominance`)**: Machine-checked in `proofs.lean`, proving hot working sets must map to low-latency/high-BW tiers (`NVLink-C2C`) over shared remote tiers (`CXL 3.1`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Unbudgeted aggressive prefetching over CXL 3.1 without a utilization cap or calibrated false-prefetch budget.
  - **`breaks_at`:** Fabric utilization `rho >= 0.90` on 64 GB/s CXL 3.1 (`p99 rho = 0.975–0.992`): p99 fabric stall explodes `10.62x` on Agentic (`7.189 ms`), `26.19x` on RAG (`21.450 ms`), and `65.68x` on adversarial traffic (`21.083 ms`), collapsing sub-ms attainment to `0.0%` and polluting RAG HBM hit rate (`28.7% -> 10.3%`).
  - **`salvage`:** Asynchronous prefix prefetching remains highly effective once gated by `p*_pref` and capped by `rho_max <= 0.72` with HBM staging cap `<= 18%`.
  - **`closeness`:** Revived by `HazardPrefetch-CXL`, which holds `p99 rho <= 0.559` (`<= 0.411` even on 85%-unseen adversarial traffic) and `100.0%` sub-ms stall attainment.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Fine-grained 64B cacheline random `CXL.mem` reads for KV blocks over CXL 3.1.
  - **`breaks_at`:** Transfer granularity `< 1 KB` at `QD = 64`, `L_cxl = 260–320 ns`: at `64 B`, effective CXL 3.1 bandwidth collapses `6.25x` on 64 GB/s (`10.24 GB/s`) and `10.16x` on 128 GB/s (`12.60 GB/s`), blowing up p99 fabric stall `151–180x` (`121.9–124.0 ms`) and inflating RAG TTFT `+79.2%`.
  - **`salvage`:** Load-store CXL 3.1 byte addressability remains useful for metadata descriptors and page-table pointers, while bulk KV payload fetches must be coalesced.
  - **`closeness`:** Line rate recovers cleanly (`>99.9%` of `64–128 GB/s`) at `16–64 KB` coalesced DMA pages.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Mutable read-write in-place KV appends and eviction metadata updates on shared multi-node CXL 3.1 pages.
  - **`breaks_at`:** Multi-node sharing `N_sharers >= 2` (tested at `N = 8`): triggers `47.18 GB` (Agentic) to `105.78 GB` (RAG) of CXL 3.1 Back-Invalidation (`BI-Inv`) storm traffic, collapsing sub-ms attainment to `0.0%`, inflating p99 fabric stall `5.33–6.38x` (`4.32–4.36 ms`), and inflating TTFT `+51.1%` to `+92.3%`.
  - **`salvage`:** Multi-node pooled CXL 3.1 prefix sharing itself delivers `655–1521 GB` capacity savings and `-60%` to `-66%` TTFT once writes are decoupled from shared pages.
  - **`closeness`:** Works only at `N_sharers = 1` (no sharing); universally solved at any `N_sharers` by `CoherentPool-KV` immutable RO sealed prefix pages + private mutable tail buffers (`0.00 GB` BI traffic).

- **`kind`:** `false_step`
  - **`strategy`:** Flat remote memory pool ignoring the latency/bandwidth asymmetry between NVLink-C2C (`900 GB/s`, `150 ns`) and CXL 3.1 (`64 GB/s`, `320 ns`).
  - **`breaks_at`:** Any concurrent 512K–1M+ working set exceeding local HBM3e where hot active-session blocks spill uniformly onto CXL 3.1: NVLink-C2C hit rate drops `1.96–3.37x` (`13.8% -> 4.1%` Agentic, `20.2% -> 10.3%` RAG), blowing up p99 fabric stall `4.26–4.91x` (`3.32–3.49 ms`) and dropping sub-ms attainment to `17.5–70.0%`.
  - **`salvage`:** Unified virtual address space across C2C and CXL remains valid for addressing, provided the allocator enforces asymmetry-aware placement.
  - **`closeness`:** Only viable if CXL link bandwidth approaches NVLink-C2C (`>= 512+ GB/s`) and switch latency drops to `<= 150 ns`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `HazardPrefetch-CXL + CoherentPool-KV` with FP4/MLA KV compression (`kv-eviction-quant-lab`, `mla-nsa-attention-lab`) to double effective HBM3e and CXL 3.1 pool capacity to 2M–4M+ contexts.
- [ ] Extend `CoherentPool-KV` with disaggregated prefill-to-decode handoff (`disaggregated-pd-routing`) over CXL 3.1 Type-3 shared memory to eliminate RDMA KV transfer copies completely.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.2 (2027+ Frontier #6):** `[Empirical Note — Promising]` Composing `HazardPrefetch-CXL` (causal online survival hazard predictor with exact break-even `p*_pref = C_false/(C_stall+C_false)` and dynamic `rho_max = 0.72` cap) with `CoherentPool-KV` (zero-copy immutable RO CXL 3.1 shared-prefix page table + private mutable tails) cuts 1M-context multi-node TTFT `-59.8%` (Agentic) to `-65.9%` (RAG) over LRU and `Lookahead-CN-Belady`, achieves `100.0%` sub-millisecond (`0.677–0.819 ms` on 64 GB/s, `0.010 ms` on 128 GB/s) p99 fabric stall (`-28.1%` to `-32.2%` p99 ITL), eliminates CXL 3.1 BI coherency traffic (`0.00 GB`), and saves `655–1,521 GB` CXL DRAM via zero-copy sharing (9 Lean 4.36.0 core theorems verified, `0 sorry`).
- **Section 4.2 (2027+ Frontier #6):** `[Empirical Note — Not Promising / Falsified]` Four 1M-context CXL 3.1 KV dead ends falsified: unbudgeted aggressive prefetch (`10.6–65.7x` p99 stall blowup via M/G/1 saturation at `rho >= 0.975`, `0%` sub-ms SLO), 64B cacheline random reads (`6.25–10.16x` Little's Law BW collapse, `151–180x` p99 stall blowup), mutable in-place CXL writes (`47–106 GB` BI coherency storms across 8 nodes, `0%` sub-ms SLO), and flat remote tiers ignoring NVLink-C2C vs CXL 3.1 asymmetry (`4.3–4.9x` p99 stall blowup).
