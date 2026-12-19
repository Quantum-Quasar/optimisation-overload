# Ledger: UCIe 2.0 Die-to-Die Chiplet Interconnect & MoE Expert Placement
- **Directory:** `chiplets-ucie-die-to-die-moe/`
- **Audit Section(s):** Wave 31 — UCIe 2.0 Die-to-Die Chiplet Interconnect Topology & MoE Placement
- **Verification Contract:** `python3 chiplets-ucie-die-to-die-moe/verify.py` (`PASS`)
- **Last Updated:** Wave 31 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`UCIe-Shoreline-CoActPlace`** (Compute-Capped Co-Activation & Interior-Shoreline Placement) | `[PROMISING]` | `35.16%` co-location (vs `1.56%` Modulo), `-37.11%` peak shoreline link load (`488.0` vs `776.0 KB` Modulo; `1176.0 KB` Corner) | Exact (deterministic placement + Lean 4 bounds) | Requires compute-cap guard (`<= 1.5x` mean load) to avoid single-chiplet compute skew on top-1 Zipf pair |
| **`UCIe-TokenCoalesce-AllToAll`** (Destination-Chiplet Token Dedup + Overlapped XY Dispatch) | `[PROMISING]` | `3.2374 µs/layer` (`1.484×` vs Modulo, `3.325×` vs Corner, `4.177×` vs Std-Pkg); `45` deduped transfers; `10.72 µJ` (`2.84×` lower energy vs Std-Pkg) | Exact FP64 parity (`max_abs_err = 0.0 < 1e-12`) | Gains scale with top-$k$ co-location rate; minimal dedup gain if co-location approaches `0%` |
| **`Corner-Zipf-SkewBlind-Place`** (Hot Experts on Degree-2 Corners) | `[NOT PROMISING]` | `10.7632 µs/layer` (`3.325×` slower), `1176.0 KB` peak link load (`2.41×` higher) | Exact cycle/link model | Degree-2 corner chiplets have `33%` less shoreline BW than degree-3 interior chiplets |
| **`Naive-ModPartition-NoDedup`** (Modulo Sharding, No Dedup) | `[NOT PROMISING]` | `4.8027 µs/layer` (`1.484×` slower), `776.0 KB` peak link load (`+59.0%`), `15.20 µJ` (`+41.9%` energy) | Exact cycle/link model | Modulo assignment breaks pairwise co-activation (`1.56%` co-location) and sends duplicate activations |
| **`Standard-Pkg-UCIe-NoDedup`** (`160 GB/s/mm` Organic Substrate) | `[NOT PROMISING]` | `13.5223 µs/layer` (`4.177×` slower; `comm = 9.95 µs`), `30.41 µJ` (`2.84×` energy) | Exact roofline/link model | Standard-package shoreline density (`80 GB/s/link`) stalls MoE dispatch behind die-edge BW wall |

## Reusable Verified Primitives (For Other Problems)
- **`Compute-Capped-CoAct-BinPack` (`chiplets-ucie-die-to-die-moe/simulator.py`: `place_experts_shoreline_coact`)**: Co-locates co-activated pairs under a `1.5×` mean-load compute cap and LPT-packs onto highest-degree interior chiplets first.
- **`Token-Dedup-Exact-Savings` (`chiplets-ucie-die-to-die-moe/proofs.lean`: `token_dedup_exact_savings`, `token_dedup_strictly_saves`)**: Machine-checked Lean 4 identity $D + (c-1)D = c D$ proving exact cross-die byte reduction for destination-coalesced All-to-All.
- **`Interior-Shoreline-Dominance` (`chiplets-ucie-die-to-die-moe/proofs.lean`: `interior_shoreline_dominates_corner`, `bisection_time_lower_bound`)**: Reusable Lean 4 bounds for multi-chiplet bisection bandwidth and interior vs corner shoreline capacity.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Unconstrained co-activation clustering (or corner-pinned Zipf placement) without a per-chiplet compute-load cap under heavy Zipfian skew ($\alpha = 1.2$).
  - **`breaks_at`:** When `pop[e0] + pop[e1] = 113` tokens (`3.53×` mean chiplet load `32.0` at $B=128, \alpha=1.2$), co-locating the super-hot pair on one chiplet inflates compute latency to `5.69 µs` (`1.59×` worse than Modulo), while pinning hot experts on degree-2 corners blows up layer latency to `10.7632 µs` (`3.325×` slower).
  - **`salvage`:** Pairwise co-location and token deduplication remain strictly optimal for all warm pairs whose combined load is $\le 1.5\times$ mean chiplet load.
  - **`closeness`:** Adding the `1.5×` compute-cap guard (splitting only super-hot pairs onto adjacent degree-3 interior chiplets) or replicating the top-1 expert resolves the compute bottleneck while preserving `35.16%` co-location.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Modulo expert sharding (`e % 8`) with naive per-expert activation dispatch (no destination-chiplet token deduplication).
  - **`breaks_at`:** Any top-$k \ge 2$ MoE with co-activation affinity ($\ge 0.5$): modulo scatters pairs to `1.56%` co-location, inflating peak shoreline link traffic by `+59.0%` (`776.0` vs `488.0 KB`) and interconnect energy by `+41.9%` (`15.20` vs `10.72 µJ`).
  - **`salvage`:** Modulo sharding provides a low-variance compute-load baseline (`max_chiplet_tokens = 71` vs `177` for Corner-Zipf).
  - **`closeness`:** Only competitive when top-$k = 1$ (no deduplication possible) and routing is strictly uniform ($\alpha \approx 0$).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Deploying 64-expert MoE All-to-All across 8 chiplets over Standard Package UCIe 2.0 (`160 GB/s/mm`, `80 GB/s` per 0.5 mm link, `0.50 pJ/bit`).
  - **`breaks_at`:** At $B = 128, d_{\text{model}} = 4096$, communication time reaches `9.9488 µs` (`2.78×` longer than compute `3.5735 µs`), slowing total layer latency by `4.177×` (`13.5223` vs `3.2374 µs`) and raising interconnect energy by `2.84×`.
  - **`salvage`:** Standard Package UCIe remains viable for compute-heavy dense layers with high arithmetic intensity or coarse pipeline-parallel stages (1 transfer per layer).
  - **`closeness`:** Switching to Advanced Package silicon interposer/bridge (`1.31 TB/s/mm`) or FP4 activation quantization (`4×` smaller dispatch payloads) lifts the shoreline wall.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `UCIe-Shoreline-CoActPlace` with dynamic 2-way replication of the single hottest Zipfian expert across two interior chiplets to push $B=128$ compute latency below `2.5 µs`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 31 (UCIe 2.0 Chiplet MoE):** `[Empirical Note — Promising]` Compute-capped co-activation placement (`UCIe-Shoreline-CoActPlace`) paired with destination-chiplet token deduplication (`UCIe-TokenCoalesce-AllToAll`) achieves exact FP64 parity (`0.0` error), cuts peak UCIe shoreline load by `37.11%` vs Modulo (`488.0` vs `776.0 KB`), and delivers `1.484×`–`4.177×` speedup (`3.24 µs/layer`) with `2.84×` lower interconnect energy vs Standard-Package UCIe (10 Lean 4 theorems proved).
- **Wave 31 (UCIe 2.0 Chiplet MoE):** `[Empirical Note — Not Promising / Falsified]` Corner-pinned Zipf placement (`3.325×` slower), modulo sharding without token deduplication (`+59.0%` link load), and Standard-Package UCIe (`4.177×` slower, `9.95 µs` shoreline stall) all hit reticle-limit bandwidth or compute-skew walls.
