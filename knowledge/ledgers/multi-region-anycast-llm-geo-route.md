# Ledger: Latency- and Queue-Aware Global Anycast LLM Geo-Routing
- **Directory:** `multi-region-anycast-llm-geo-route/`
- **Audit Section(s):** `Sec 6.5`
- **Verification Contract:** `python3 multi-region-anycast-llm-geo-route/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Joint-RTT-Queue-Prefix-Router` | `[PROMISING]` | `97.3 ms` mean / `230.3 ms` P99 TTFT, `100.0%` SLO (`<450 ms`), `92.2%` prefix hit, `35.6 ms` WAN RTT | Yes (exact FIFO+LRU sim) | Jointly minimizes `RTT + Q + prefill(cache_hit)`, spilling `us-east` burst to warm/idle neighbors |
| `Power-of-Two-CacheAware-Anycast` | `[PROMISING]` | `100.4 ms` mean / `238.0 ms` P99 TTFT, `100.0%` SLO, `91.2%` prefix hit, `34.7 ms` WAN RTT | Yes | Decentralized $O(1)$ probing (nearest + warm neighbor + overflow probe) matches global oracle within `3.3%` |
| `Geo-Nearest-BGP-Anycast` | `[NOT PROMISING]` | `10,386.7 ms` mean / `32,827.7 ms` P99 TTFT, `43.6%` SLO, `128.8%` max region util | Yes | Local queue explodes unboundedly during `2.6x` `us-east` diurnal burst (`rho > 1.0`) |
| `Global-Least-Queue-NoRTT` | `[NOT PROMISING]` | `187.5 ms` mean (`1.93x` worse), `421.1 ms` P99, `67.0%` hit (`-25.2pp`), `91.8 ms` WAN RTT | Yes | Cross-oceanic ping-pong inflates WAN RTT `2.58x` and thrashes regional KV prefix caches |
| `Hash-Sticky-Prefix-Only` | `[NOT PROMISING]` | `156.9 ms` mean (`1.61x` worse), `350.2 ms` P99, `79.7 ms` WAN RTT despite `100%` cache hit | Yes | Rigid prefix pinning forces remote PoPs across oceans even when local region is idle |

## Reusable Verified Primitives (For Other Problems)
- **Joint TTFT Crossover Rule (`simulate_geo_policy`, Lean: `remote_warm_beats_local_cold`, `spillover_beats_local`)**: Routes cross-region iff $\Delta Q + \Delta T_{\text{prefill}} > \Delta\text{RTT}$.
- **Cache-Aware Power-of-Two Anycast Probe (`Power-of-Two-CacheAware-Anycast`, Lean: `joint_router_dominates_geonearest`)**: $O(1)$ decentralized routing avoiding global state sync while preserving `91.2%` prefix locality.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Geo-Nearest-BGP-Anycast` — Standard BGP shortest-RTT Anycast always routing users to their closest PoP.
  - **`breaks_at`:** Any regional traffic burst pushing local utilization $\rho_o > 1.0$ (`us-east` at `56%` share $\implies \rho = 1.288$), collapsing SLO attainment to `43.6%` and spiking P99 TTFT to `32,827.7 ms`.
  - **`salvage`:** Minimizes WAN RTT (`12.7 ms`) and serves as the optimal default when all regions operate below `70%` utilization.
  - **`closeness`:** Viable only when every region is over-provisioned for its peak diurnal burst ($\rho_{\max} < 0.75$).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Global-Least-Queue-NoRTT` — Balancing purely on instantaneous queue depth across all global regions.
  - **`breaks_at`:** Inter-continental WAN RTTs (`82–215 ms`) combined with `4x` prefix-cache speedup: routing without RTT or cache awareness inflates WAN RTT to `91.8 ms`, slashes prefix hit rate from `92.2%` to `67.0%`, and nearly doubles mean TTFT (`187.5 ms` vs `97.3 ms`).
  - **`salvage`:** Queue-depth telemetry is essential once combined with WAN RTT and prefix-hit cost terms.
  - **`closeness`:** Only viable inside a single metro/campus cluster where inter-zone RTT is `<2 ms` and KV caches are disaggregated over RDMA.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Hash-Sticky-Prefix-Only` — Consistent hashing requests by prefix ID to guarantee `100%` KV cache hits.
  - **`breaks_at`:** Geographically dispersed users sharing popular system prompts: cross-oceanic WAN RTT (`79.7 ms` avg) plus hot-prefix skew inflates mean TTFT by `1.61x` (`156.9 ms`) and P99 by `1.52x` (`350.2 ms`).
  - **`salvage`:** Soft prefix-affinity tracking is valuable as a weighted term inside `Joint-RTT-Queue-Prefix-Router`.
  - **`closeness`:** Viable only for massive `>16K`-token prompts where cold prefill (`>1,000 ms`) dwarfs `200 ms` trans-oceanic RTT.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Stale-telemetry hysteresis damping when inter-region queue broadcasts lag by `50–200 ms`.
- [ ] Joint geo-routing with regional carbon-intensity / Spot-GPU pricing arbitrage.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.5:** `[Empirical Note — Promising]` Joint RTT-Queue-Prefix Anycast (`multi-region-anycast-llm-geo-route/`) achieves `97.3 ms` mean / `230.3 ms` P99 TTFT and `100.0%` SLO attainment under a `2.6x` regional burst (`Po2` decentralized probe matches within `3.3%`).
- **Section 6.5:** `[Empirical Note — Not Promising / Falsified]` Geo-Nearest BGP Anycast (`43.6%` SLO, `32.8 s` P99), Global-Least-Queue (`-25.2pp` prefix hit collapse), and Hash-Sticky (`1.61x` mean TTFT) are falsified.
