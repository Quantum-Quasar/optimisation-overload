# Ledger: Bandwidth-Aware Checkpoint-Free 5-Continent DiLoCo Training
- **Directory:** `carbon-aware-inter-region-train/`
- **Audit Section(s):** Wave 50 — Geo-Distributed Carbon-Aware DiLoCo Training
- **Verification Contract:** `python3 carbon-aware-inter-region-train/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `BW-Adaptive-Async-OuterSync` (Algo 2) | `[PROMISING]` | `51.08 gCO2/GPU-hr` (`-71.47%` vs static), `49.66%` MFU, `4.50%` comm overhead, `0.0 h` downtime, `52.97 TB` WAN, `82,149.0` useful GPU-hrs | Exact waterfill CI bound + 9 Lean 4 theorems + deterministic 168h trace | Dynamically adapts inner horizon $H(B, \text{RTT}) \in [300, 1200]$ and 50% sparse-FP8 outer sync to live 8–24 Gbps WAN; breaks only if $H > 1200$ degrades convergence |
| `CarbonBound-DiLoCo-Waterfill` (Algo 1) | `[PROMISING]` | `52.17 gCO2/GPU-hr` (`-70.86%` vs static), `47.25%` MFU, `9.13%` comm overhead, `0.0 h` downtime, `102.59 TB` WAN | Exact waterfill CI bound + deterministic 168h trace | Fixed $H=500$ FP8 outer sync eliminates checkpoint migration completely; comm overhead rises during 8–10 Gbps WAN congestion troughs |
| `Checkpoint-Migrate-FollowSun` (F1) | `[NOT PROMISING]` | `17.86 h` migration downtime (`10.63%` of week), `46.47%` MFU, `76,870.6` useful GPU-hrs (`-5,278.4` vs Algo 2), `52.23 gCO2/GPU-hr` | Exact WAN transfer + idle-power model + Lean 4 Thm 3 | Migrating 1.12 TB FP32+AdamW states across 8–24 Gbps WAN burns idle power and stalls progress on every renewable shift |
| `Geo-Sync-AllReduce-DDP` (F2) | `[NOT PROMISING]` | `0.55%` MFU, `98.95%` comm overhead, `3,700.11 gCO2/GPU-hr` (`72.4x` worse than Algo 2), `1,184.42 TB` WAN | Exact Ring-AllReduce model + Lean 4 Thm 5 | Per-step 140 GB BF16 AllReduce over 16 Gbps WAN takes ~90–140 s per 1.2 s compute step, destroying both throughput and carbon efficiency |

## Reusable Verified Primitives (For Other Problems)
- **`CarbonWaterfillUpperBound`**: Hourly greedy waterfilling onto lowest-CI continental islands under capacity caps guarantees $\sum w_r I_r \le W \cdot I_{\max}$ with zero state migration when paired with local-state DiLoCo (`carbon-aware-inter-region-train/simulator.py`, `proofs.lean` Theorems 1–2).
- **`BandwidthAdaptiveDiLoCoHorizon`**: Computing $H(B) = \lceil T_{\text{sync}}(B)(1-\epsilon)/(\epsilon T_{\text{step}}) \rceil$ with sparse-FP8 outer pseudo-gradients strictly caps WAN communication overhead at $\epsilon = 4.5\%$ across fluctuating WAN links (`carbon-aware-inter-region-train/simulator.py`, `proofs.lean` Theorems 4, 6, 7).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Checkpoint-Migrate-FollowSun` — pause training and transfer full 1.12 TB FP32+AdamW checkpoints across continents whenever a cleaner renewable region opens.
  - **`breaks_at`:** At 70B scale (`1.12 TB` state) over `8–24 Gbps` WAN, each migration takes `~20–30 min` including warm-up, burning `17.86 hours` (`10.63%` of wall-clock) and `5,278.4` lost GPU-hours per week while emitting more carbon per useful GPU-hour (`52.23 g`) than checkpoint-free DiLoCo (`51.08 g`).
  - **`salvage`:** Hourly renewable ranking across 5 continents remains optimal for deciding which islands execute active compute when paired with checkpoint-free DiLoCo.
  - **`closeness`:** Only viable for tiny models (`< 1B` params, `< 16 GB` state) or coarse weekly migrations where transfer time is `< 0.5%` of stay duration.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Geo-Sync-AllReduce-DDP` — run standard step-by-step synchronous BF16 Ring-AllReduce across all 5 continents.
  - **`breaks_at`:** Breaks catastrophically whenever $T_{\text{comm}} > T_{\text{comp}}$ (any WAN `< 100 Gbps` for 70B models): at `16 Gbps` average WAN, `98.95%` of time is spent stalled in WAN sync, collapsing MFU to `0.55%` and inflating carbon intensity `72.4x` to `3,700.11 gCO2/GPU-hr`.
  - **`salvage`:** Ring-AllReduce topology remains efficient *within* each continental island (NVLink/InfiniBand) and at the outer DiLoCo sync layer once amortized over $H \ge 300$ inner steps with FP8 compression.
  - **`closeness`:** Requires `> 1.5 Tbps` dedicated intercontinental optical WAN links (or $H \ge 300$ outer sync amortization) to keep MFU above `45%`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Incorporate embodied GPU carbon amortization across idle continental islands when total fleet over-provisioning ratio exceeds `2.5x`.
- [ ] Couple `BW-Adaptive-Async-OuterSync` with real-time electricity spot-price arbitrage (joint \$/token + gCO2/token Pareto frontier).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 50 (Carbon-Aware Geo-Training):** `[Empirical Note — Promising]` Checkpoint-free 5-continent DiLoCo with hourly carbon waterfilling and WAN-adaptive sparse-FP8 outer sync (`BW-Adaptive-Async-OuterSync`) cuts carbon intensity by `71.47%` (`51.08` vs `179.03 gCO2/GPU-hr`) while sustaining `49.66%` MFU and `4.50%` WAN overhead (`0.0 h` migration downtime).
- **Wave 50 (Carbon-Aware Geo-Training):** `[Empirical Note — Not Promising / Falsified]` Full-checkpoint follow-the-sun migration (`17.86 h/wk` downtime) and synchronous 5-continent AllReduce DDP (`0.55%` MFU, `72.4x` carbon blowup) are formally falsified.
