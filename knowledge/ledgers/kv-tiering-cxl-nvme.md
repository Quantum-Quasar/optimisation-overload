# Ledger: 3-Tier KV-Cache Hierarchy (HBM3e -> Host DRAM / CXL 3.0 -> NVMe Gen5 SSD)
- **Directory:** `kv-tiering-cxl-nvme/`
- **Audit Section(s):** `Section 4.2`
- **Verification Contract:** `python3 kv-tiering-cxl-nvme/verify.py` (`PASS`)
- **Last Updated:** Loop 7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Lookahead-CN-Belady` (Layer-Lookahead Prefetch + Cost-Normalized Belady) | `[PROMISING]` | Mean TTFT `934.72 ms` vs `967.22 ms` Reactive-LRU (`-3.36%`) and `944.98 ms` Belady-MIN-Oracle on H100+CXL3+RAID0 (`390.81 ms` vs `416.67 ms` LRU [`-6.21%`] on B200+NVLink-C2C); RAG p99 ITL `34.40 -> 27.83 ms` (`-19.1%`) | Exact (lossless KV, 0 token error) | Requires bounded HBM prefetch staging (`<= 6%` HBM) and routing predictor accuracy `eta >= 0.85`; degrades if `delta >> delta*` |
| `Lookahead-CN-Belady + TierGate-KV` (Composed Stack with Admission-Filtered Write-Back) | `[PROMISING]` | Cuts NVMe writes `-74.1%` on Zipf H100 (`202.33 -> 52.34 GB`), `-75.4%` on B200 (`202.33 -> 49.83 GB`), `-97.5%` on 64K-256K RAG (`170.62 -> 4.19 GB`), `-100.0%` on zero-reuse (`187.23 -> 0.00 GB`); cuts p99 ITL `-9.3%` (Zipf H100), `-19.0%` (Zipf B200), `-32.7%` (RAG H100) | Exact (lossless KV, 0 token error) | On cold-start RAG corpus pages with first-seen eviction, strict admission filter trades `+2.3%` mean TTFT for `-97.5%` NVMe write reduction and `-32.7%` p99 ITL |
| `Prefix-Depth-LFU-LRU` (Reactive Baseline) | `[MIXED]` | Beats Reactive-LRU on Zipf TTFT (`951.60` vs `967.22 ms`, HBM hit `30.7%` vs `17.0%`) and cuts NVMe writes `-21.4%`, but lacks async prefetch hiding and write-back admission filtering | Exact (lossless KV) | Strictly dominated by `Lookahead-CN-Belady` on TTFT and by `+TierGate-KV` on p99 ITL and SSD endurance |
| Synchronous Blocking NVMe KV Fetch During Decode | `[NOT PROMISING]` | Blows up p99 ITL to `253.11 ms` on H100+PCIe5+1x-NVMe (`10.66x` over Lookahead+TierGate, `5.06x` past 50 ms SLO) and `116.08 ms` on 4x-RAID0 (`4.89x`); `0.0%` ITL SLO attainment | Exact (lossless KV) | Hardware latency wall: synchronous NVMe stalls accumulate linearly across all 80 layers |
| Unfiltered Write-Everything-to-NVMe on Low-Reuse Traffic | `[NOT PROMISING]` | Writes `187.23 GB` to Gen5 NVMe for `0` NVMe hits (`0.0%` hit benefit), saturating PCIe/SSD endurance; `TierGate-KV` writes `0.00 GB` | Exact (lossless KV) | Violates amortization threshold `p_reuse < p*_reuse = (T_write + T_read) / T_recompute` |
| Naive 4 KB Small-Page NVMe KV Reads (IOPS Wall) | `[NOT PROMISING]` | Collapses effective NVMe bandwidth `11.39x` on 4x-RAID0 (`56.0 -> 4.92 GB/s`) and `5.91x` on 1x-Gen5 NVMe (`14.0 -> 2.37 GB/s`); inflates RAG TTFT `+36.4%` (`2107.30 -> 2873.73 ms`) | Exact (lossless KV) | Hits NVMe random IOPS & queue-depth Little's Law ceiling below `64 KB` chunk size |
| Over-Aggressive Unbounded Prefetching (`delta=18`, `eta=0.25`) | `[NOT PROMISING]` | Collapses HBM hit rate `24.7% -> 0.0%`, regresses TTFT worse than Reactive-LRU (`970.64` vs `967.22 ms`), and spikes p99 ITL `2.61x` to `62.01 ms` (`55.6%` 50 ms SLO attainment) | Exact (lossless KV) | Unbounded staging evicts hot HBM working set and wastes DMA/NVMe bandwidth on mispredicted pages |

## Reusable Verified Primitives (For Other Problems)
- **Exact Optimal Lookahead Depth (`delta* = ceil(T_fetch / T_layer)`)**: Machine-checked in `kv-tiering-cxl-nvme/proofs.lean` (`lookahead_hiding_sufficiency`, `lookahead_ceiling_minimality`) and implemented in `hardware_model.py:exact_lookahead_depth`. Directly reusable for pipeline/expert/KV async overlap scheduling.
- **`TierGate-KV` Amortization Threshold (`p*_reuse = (T_write + T_read) / T_recompute`)**: Machine-checked in `kv-tiering-cxl-nvme/proofs.lean` (`fetch_vs_recompute_threshold_optimality`, `fetch_vs_recompute_strict_savings`, `admission_filter_net_savings_monotonicity`) and implemented in `hardware_model.py:exact_admission_threshold`. Guarantees non-negative (and strictly positive for `p < 1, T_read > 0`) expected latency savings.
- **Cost-Normalized Belady Priority Index (`v(p) = ReuseProb(p) * C_miss(tier(p)) / Size(p)`)**: Implemented in `policies.py:select_eviction_victim` (`cn_belady`), pairing strictly causal online prefix/session reuse estimation with tier-specific miss latency penalties.
- **IOPS-Wall Effective NVMe Bandwidth Model (`BW_eff(S_chunk)`)**: Implemented in `hardware_model.py:HardwareProfile.effective_nvme_read_bw_gbps` and formalized in `proofs.lean` (`iops_wall_bandwidth_collapse`), capturing sequential, random-IOPS, and Little's Law queue-depth ceilings.
- **3-Tier Disjoint Capacity & Migration Conservation Invariant**: Machine-checked in `proofs.lean` (`three_tier_capacity_bound`, `three_tier_migration_conservation`) and asserted every step in `simulator.py`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Synchronous blocking NVMe KV-cache fetch during autoregressive decode layers.
  - **`breaks_at`:** Any spilled NVMe working set `>= 8` coalesced 2 MB chunks per layer across 80 layers: `p99_ITL = 253.11 ms` on H100+PCIe5+1x-NVMe (`10.66x` over Lookahead+TierGate, `0.0%` 50 ms SLO) and `116.08 ms` on 4x-RAID0 (`4.89x`, `0.0%` SLO).
  - **`salvage`:** Coalesced 2 MB block layout and NVMe queue-depth bandwidth model remain valid once decoupled from synchronous layer execution.
  - **`closeness`:** Revived by asynchronous layer-$(l+\delta^*)$ prefetching (`Lookahead-CN-Belady`) when $\delta^* = \lceil T_{\text{fetch}} / T_{\text{layer}} \rceil$ and predictor accuracy $\eta \ge 0.85$.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Unfiltered write-everything-to-NVMe upon DRAM/CXL eviction regardless of expected reuse.
  - **`breaks_at`:** Single-turn low/zero-reuse traffic (`p_reuse < p*_reuse`, e.g., `p_reuse = 0.0 < 0.0715` at 64K context): writes `187.23 GB` to NVMe for `0` hits (`0.0%` benefit) and induces PCIe/NVMe write-queue contention that degrades decode p99 ITL by `+10–49%`.
  - **`salvage`:** Dual-tier DRAM->NVMe demotion path and coalesced write batching remain reusable when gated by an admission filter.
  - **`closeness`:** Works only when traffic is uniformly high-reuse (`p_reuse >= p*_reuse`); universally fixed by `TierGate-KV` online admission gating (`187.23 -> 0.00 GB` on zero-reuse, `-74.1%` on Zipf, `-97.5%` on RAG).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Naive 4 KB uncoalesced page-level NVMe reads for KV blocks.
  - **`breaks_at`:** Chunk size `< 64 KB` on Gen5 NVMe: at `4 KB`, random IOPS / queue-depth ceiling collapses 4x-RAID0 bandwidth `11.39x` (`56.0 -> 4.92 GB/s`) and 1x-Gen5 NVMe `5.91x` (`14.0 -> 2.37 GB/s`), inflating 64K-256K RAG mean TTFT `+36.4%` (`2107.30 -> 2873.73 ms`).
  - **`salvage`:** Fine-grained 128-token logical paging in HBM (PagedAttention) remains valid if coalesced into `>= 256 KB–2 MB` contiguous extents before NVMe spill.
  - **`closeness`:** Saturation recovers cleanly at `chunk_size >= 64 KB` (`256 KB–2 MB` optimal for full RAID-0 sequential bandwidth).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Over-aggressive unbounded HBM prefetching (`delta = 18 >> delta*`, low accuracy `eta = 0.25`).
  - **`breaks_at`:** Unbounded prefetch staging consuming `> 50%` of HBM with `eta <= 0.60`: at `delta = 18, eta = 0.25`, HBM hit rate collapses `24.7% -> 0.0%`, mean TTFT regresses past Reactive-LRU (`970.64` vs `967.22 ms`), and p99 ITL spikes `2.61x` to `62.01 ms` (50 ms SLO violation).
  - **`salvage`:** Layer-lookahead prefetch overlap math remains optimal when paired with strict staging-buffer capping (`<= 6%` HBM) and exact $\delta^* = \lceil T_{\text{fetch}} / T_{\text{layer}} \rceil$.
  - **`closeness`:** Safe and strictly dominant whenever $\delta = \delta^*$ (`1–2` layers), staging is capped, and predictor accuracy $\eta \ge 0.85$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Lookahead-CN-Belady + TierGate-KV` with lossy KV quantization (FP4/INT4 `kv-eviction-quant-lab`) to double effective HBM/CXL page capacity and shrink $\delta^*$ on 1× Gen5 NVMe.
- [ ] Extend `TierGate-KV` with a Count-Min / Bloom history sketch for cold-start RAG corpus detection to eliminate the `+2.3%` first-eviction TTFT gap while preserving `-97.5%` NVMe write savings.
- [ ] Model CXL 3.0 multi-host pooled memory coherence and disaggregated prefill-decode KV transfer (`disaggregated-pd-routing`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.2:** `[Empirical Note — Promising]` `Lookahead-CN-Belady` (exact $\delta^* = \lceil T_{\text{fetch}} / T_{\text{layer}} \rceil$ + cost-normalized eviction) beats both Reactive-LRU (`-3.36%` H100 / `-6.21%` B200 TTFT) and clairvoyant reactive Belady-MIN-Oracle; composing with `TierGate-KV` (`p*_reuse = (T_write + T_read) / T_recompute`) cuts NVMe writes `-74.1%` (Zipf) to `-97.5%` (RAG) and `-100.0%` (zero-reuse) while cutting p99 ITL `-9.3%` to `-32.7%` (6 Lean 4.36.0 core theorems verified, `0 sorry`).
- **Section 4.2:** `[Empirical Note — Not Promising / Falsified]` Four 3-tier KV dead ends falsified: synchronous blocking NVMe decode (`10.66x` p99 ITL blowup to `253.11 ms`, `0%` SLO), unfiltered NVMe writes on zero-reuse traffic (`187.23 GB` written for `0` hits), 4 KB uncoalesced NVMe reads (`11.39x` RAID-0 bandwidth collapse via IOPS wall), and unbounded over-aggressive prefetching (`0.0%` HBM hits, `62.01 ms` p99 ITL regression).
