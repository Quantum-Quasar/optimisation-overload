# Ledger: Coherent CXL 3.1 / NVLink-C2C KV Fabrics with Learned Survival Prefetch
- **Directory:** `cxl-kv-survival-prefetch/`
- **Audit Section(s):** `Audit v2 Frontier #6 / Section 4.2`
- **Verification Contract:** `python3 cxl-kv-survival-prefetch/verify.py` (`PASS`)
- **Last Updated:** Loop 2 (Wave 16, 2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `SurvPrefetch-CXL` (Weibull survival + 3-stage gating) | `[PROMISING]` | 1M Zipf mean latency `7.50 µs` vs LRU `9.91 µs` (`-24.3%`), LFU `8.76 µs` (`-14.4%`), Lookahead-CN-Belady `7.52 µs`; p99 `116.43 -> 18.37 µs` (`-84.2%`); NVMe `0.234 -> 0.000 GB`; prefetch precision `28.6%` vs `7.0%` (`4.1×`) | Lossless tiering (`0` token error); exact capacity/disjointness invariants; 8 Lean 4 `Init` theorems | Wins across 128K–1M Zipf and protects tail SLO under adversarial noise; `Lookahead-CN-Belady` retains slight edge on tight RAG bursts (`10.71` vs `12.86 µs`). |
| `SurvPrefetch-CXL` on 1M RAG multi-turn burst | `[MIXED]` | Mean latency `12.86 µs` vs LRU `19.88 µs` (`-35.3%`), LFU `17.48 µs` (`-26.4%`), NVMe `0.942 -> 0.124 GB` (`-86.8%`), `100.0%` SLO; behind Lookahead-CN-Belady `10.71 µs` | Lossless tiering | Tight 4–10 turn document bursts favor frequency-recency stickiness over hazard decay until shape $k$ converges. |
| `SurvPrefetch-Ungated` (adversarial noisy predictor) | `[NOT PROMISING]` | At `noise=0.80` (below $p^*_{\text{prefetch}}=0.5695$), p99 blows up to **`43,643.72 µs`** vs gated `18.37 µs` (`2,376×`) | Exact queue model | Missing Gate 2/3 causes unbounded speculative CXL queue backlog. |
| Unfiltered NVMe Write-Back on 1M zero-reuse streaming | `[NOT PROMISING]` | LRU/LFU burn **`2.880 GB`** NVMe writes for `0.0%` hits; `SurvPrefetch-CXL` writes **`0.000 GB`** (`-100.0%`) | Exact write accounting | Zero reuse violates TierGate-KV admission threshold $p^*_{\text{nvme}}=0.5257$. |
| `StaticDepth-Prefetch(d=8)` on 1M RAG over CXL 3.1 | `[NOT PROMISING]` | Saturates `128 GB/s` CXL link: p99 spikes to **`134,283.42 µs`** (**`3.0%`** SLO) vs `SurvPrefetch-CXL` `116.43 µs` (`100.0%` SLO) | Exact queue model | Fixed depth ignores coherent link slack budget. |
| `SurvPrefetch-Exp` (memoryless exponential hazard, $k=1$) | `[NOT PROMISING]` | On 1M RAG burst, C2C hit drops `39.1% -> 33.2%` (`-5.9 pp`) and mean latency rises `12.86 -> 17.67 µs` (`+37.4%`) | Lossless tiering | Constant hazard cannot distinguish bursty early-reuse blocks from aging cold blocks ($k<1$). |

## Reusable Verified Primitives (For Other Problems)
- **`OnlineSurvivalEstimator` (`cxl-kv-survival-prefetch/survival_model.py`)**: Strictly causal $O(1)$ per-access Welford/EWMA Weibull conditional reuse probability estimator $P(T \le a+H \mid T > a)$ with global repeat-rate shrinkage and CV moment-matched shape $k \in [0.35, 2.5]$.
- **`FabricProfile` (`cxl-kv-survival-prefetch/hardware_fabric.py`)**: Calibrated NVLink-C2C (`900 GB/s`) / CXL 3.1 (`128 GB/s`) / Gen5 NVMe (`28 GB/s`) model with closed-form `prefetch_break_even_prob`, `nvme_admission_threshold`, `optimal_lookahead_depth`, and `slack_prefetch_budget_blocks`.
- **Lean 4 Coherent Fabric & Gating Theorems (`cxl-kv-survival-prefetch/proofs.lean`)**: 8 pure Lean 4 `Init` theorems (`prefetch_breakeven_nonneg`, `prefetch_below_breakeven_regresses`, `write_amp_savings_bound`, `zero_reuse_optimal_admission`, `c2c_lt_cxl_latency_dominance`, `cxl_lt_nvme_latency_dominance`, `survival_gated_tail_slo_feasible`, `slack_overflow_violates_slo`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Ungated survival prefetching (`SurvPrefetch-Ungated`, `max_queue_depth=4`, no precision circuit breaker or slack gate) over CXL 3.1.
  - **`breaks_at`:** Predictor precision falls below break-even **`p*_prefetch = 0.5695`** (tested at `adversarial_noise = 0.80`), driving p99 latency to **`43,643.72 µs`** (`2,376×` worse than gated `18.37 µs`).
  - **`salvage`:** Online Weibull scoring remains useful when paired with Gate 2 (slack budget) and Gate 3 (empirical precision circuit breaker with cooldown).
  - **`closeness`:** Works safely only when predictor precision stays strictly above `0.5695` and CXL link queue utilization remains below `1 - T_fetch/T_slo`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Unfiltered write-everything-to-NVMe eviction policy on 1M-context single-turn streaming traffic.
  - **`breaks_at`:** Effective reuse probability falls below **`p*_nvme = 0.5257`**; at `0.0%` reuse, burns **`2.880 GB`** of SSD writes for **`0`** NVMe hits.
  - **`salvage`:** Tiered C2C/CXL resident hierarchy remains exact; only the NVMe write-back admission path requires gating.
  - **`closeness`:** Becomes net positive only when evicted-block reuse probability exceeds `(T_write + T_read) / T_recompute = 0.5257`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Static fixed-depth CXL prefetching (`d = 8` blocks per access) ignoring link queue backlog.
  - **`breaks_at`:** On `128 GB/s` CXL 3.1 with `2 MB` blocks (`15.98 µs` transfer each), queuing `d=8` blocks adds `~128 µs` > `120 µs` tail SLO, collapsing 1M RAG SLO attainment to **`3.0%`** (p99 **`134,283.42 µs`**).
  - **`salvage`:** Sequential block discovery logic (`bid + d`) is reusable as a candidate generator when filtered through Gate 1 and Gate 2.
  - **`closeness`:** Feasible only on `900 GB/s` NVLink-C2C links or when `d <= floor((SLO - base) / T_fetch)`.
- **`kind`:** `false_step`
  - **`strategy`:** Memoryless exponential hazard (`k = 1.0`) for survival-based KV prefetching and eviction under RAG multi-turn bursts.
  - **`breaks_at`:** Effective inter-reuse CV > 1 (bursty early reuse, Weibull shape `k < 1`), causing **`-5.9 pp`** C2C hit loss (`39.1% -> 33.2%`) and **`+37.4%`** mean latency regression (`12.86 -> 17.67 µs`).
  - **`salvage`:** `O(1)` gap tracking and conditional CDF gating framework transfer directly when generalized to Weibull `k < 1`.
  - **`closeness`:** Matches Weibull only on homogeneous Poisson traffic where `CV ≈ 1` (`k ≈ 1`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Hybridize `SurvPrefetch-CXL` Weibull hazard with `Lookahead-CN-Belady` cluster pinning to close the `2.15 µs` gap on tight 1M RAG bursts (`12.86 -> <=10.71 µs`).
- [ ] Extend coherent fabric simulator to multi-socket CXL 3.1 pooled memory contention across concurrent tenants.
- [ ] Add compiled C++/SIMD trace replay kernel for `>100M` event sweeps.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Audit v2 Frontier #6 / Sec 4.2:** `[Empirical Note — Promising]` `SurvPrefetch-CXL` (online Weibull survival hazard + 3-stage tail-latency gating over NVLink-C2C `900 GB/s` / CXL 3.1 `128 GB/s` / NVMe `28 GB/s`) cuts 1M Zipf mean latency `9.91 -> 7.50 µs` (`-24.3%` vs LRU, beating `Lookahead-CN-Belady` `7.52 µs`), reduces p99 latency `-84.2%`, eliminates `100.0%` of zero-reuse NVMe writes (`2.880 -> 0.000 GB`), achieves `4.1×` higher prefetch precision (`28.6%` vs `7.0%`), and prevents `2,376×` adversarial tail blowup; 8 pure Lean 4 `Init` theorems verified (`cxl-kv-survival-prefetch/proofs.lean`).
- **Audit v2 Frontier #6 / Sec 4.2:** `[Empirical Note — Not Promising]` Ungated survival prefetch under adversarial noise (`p99 = 43.6 ms`), static depth `d=8` CXL prefetch (`p99 = 134.3 ms`, `3.0%` SLO), unfiltered zero-reuse NVMe writes (`2.880 GB` for `0%` hits), and memoryless exponential hazard on RAG bursts (`+37.4%` mean latency vs Weibull) are falsified with exact `breaks_at` thresholds.
