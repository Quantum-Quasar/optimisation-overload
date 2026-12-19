# Ledger: Zero-Downtime Elastic Expert Parallelism & Predictive Hot-Expert Migration (1T+ MoE Serving)
- **Directory:** `elastic-ep-moe-hot-expert-mig/`
- **Audit Section(s):** `Wave 30 — Zero-Downtime Elastic Expert Parallelism & Predictive Hot-Expert Migration for 1T+ MoE Serving`
- **Verification Contract:** `python3 elastic-ep-moe-hot-expert-mig/verify.py` (`PASS`)
- **Last Updated:** Wave 30 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ElasticEP-LiveShadowRep`** (Rate-Limited Async Shadow Replication + Atomic Epoch-Pointer Cutover) | `[PROMISING]` | **`0.110 ms`** bounded handoff (**`522.91x`** faster than F2 `57.520 ms`), **`0.0`** FP64 output diff, `78.2 GB/s` foreground All-to-All BW preserved; **`2.07x`** lower mean ITL vs F1 (`23.185` vs `47.968 ms`) & **`3.85x`** lower p99 ITL vs F2 (`36.279` vs `139.613 ms`) | **Yes** (`0.0` FP64 max abs diff, exact `256/256` token conservation; 10 Lean 4 theorems) | Breaks if simultaneous hot-spot demand exceeds total cluster shadow-slot capacity (`128` slots across `64` GPUs) |
| **`PredMig-CUSUM-WaterFill`** (Holt-Trend EWMA + One-Sided CUSUM Drift Detector with Hysteresis & Water-Filling Placement) | `[PROMISING]` | **`3.73x`** lower migration churn vs F3 (`37` vs `138`), **`3.00x`** fewer SLA violations vs F1 (`31` vs `93`) and **`1.74x`** fewer vs F2/F3 (`31` vs `54`), **`2.89x`** lower mean imbalance (`1.938x` vs `5.606x`), 100% HBM cap compliance | **Yes** (exact integer water-filling + strict HBM slot cap) | Instantaneous 1-step `10x` step-function spikes with zero ramp lead time still pay 1-step copy lag before cutover |
| **`Static-Uniform-EP`** (F1) | `[NOT PROMISING]` | `47.968 ms` mean / `75.945 ms` p99 ITL (`2.07x`/`2.09x` worse), `5.606x` mean / `10.406x` max imbalance, `93/120` SLA violations (`3.00x` worse) | Yes | Synchronous All-to-All barrier stalls all 64 GPUs on the single hottest GPU (`ep_alltoall_barrier_wasted_capacity`) |
| **`StopTheWorld-LiveMigration`** (F2) | `[NOT PROMISING]` | `57.520 ms` serving freeze per migration (`522.91x` worse handoff), `139.613 ms` p99 (`3.85x` worse) & `197.213 ms` max ITL (`4.72x` worse) | Yes | Synchronous 96-layer FP8 expert copy (`52.52 ms`) + `5.0 ms` global barrier sits directly on the decode critical path (`zero_downtime_handoff_beats_stop_the_world`) |
| **`Reactive-ZeroHysteresis-Mig`** (F3) | `[NOT PROMISING]` | `138` migrations/evictions (`3.73x` excessive churn) and `54` SLA violations (`1.74x` worse) | Yes | Single threshold with zero deadband oscillates on borderline noise (`hysteresis_prevents_single_step_oscillation`) and lags burst onset |

## Reusable Verified Primitives (For Other Problems)
- **`route_tokens_waterfill` (`elastic-ep-moe-hot-expert-mig/simulator.py`)**: Exact integer token-conserving water-filling router across heterogeneous multi-replica expert placements.
- **`hot_expert_replication_strictly_reduces_peak` & `waterfilling_placement_dominates_colocation` (`elastic-ep-moe-hot-expert-mig/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs that $r$-way replication strictly reduces ceiling load and cooler-GPU placement strictly beats colocation.
- **`zero_downtime_handoff_beats_stop_the_world` & `hysteresis_prevents_single_step_oscillation` (`elastic-ep-moe-hot-expert-mig/proofs.lean`)**: Machine-checked certificates for bounded cutover latency and deadband anti-thrashing.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Static uniform EP placement (`Static-Uniform-EP`) without dynamic hot-expert replication.
  - **`breaks_at`:** Non-stationary Zipfian/domain-shift bursts push peak GPU load to `10.41x` mean (`5.61x` average imbalance), causing `75.945 ms` p99 ITL and `93/120` violations of the `25.0 ms` SLA.
  - **`salvage`:** Static placement remains valid as the base 4-expert/GPU mapping onto which elastic shadow slots are layered.
  - **`closeness`:** Viable only for near-uniform routing ($\alpha < 0.3$) or offline batch inference without ITL SLAs.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Stop-the-world synchronous expert migration (`StopTheWorld-LiveMigration`) pausing decode to copy weights across 96 layers.
  - **`breaks_at`:** Copying one `50.33 MB` expert across `L=96` layers over `92 GB/s` IB XDR plus a `5.0 ms` global barrier freezes serving for `57.520 ms` (`2.30x` the entire `25.0 ms` SLA), spiking p99 ITL to `139.613 ms` and max ITL to `197.213 ms`.
  - **`salvage`:** The underlying CUSUM placement decision is reusable once decoupled from the critical path via asynchronous rate-limited background shadow copy (`ElasticEP-LiveShadowRep`).
  - **`closeness`:** Only tolerable for tiny `<10B` MoE models (`<2 MB` expert weights) or offline jobs with `>200 ms` pause budgets.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Reactive single-threshold migration with zero hysteresis or cooldown (`Reactive-ZeroHysteresis-Mig`).
  - **`breaks_at`:** Noisy borderline routing around the `24`-token threshold triggers `138` migrations/evictions in `120` steps (`3.73x` excessive churn vs `PredMig-CUSUM-WaterFill` `37`) and `54` SLA violations (`1.74x` worse).
  - **`salvage`:** Asynchronous cutover mechanics remain valid once gated by Holt-trend CUSUM drift detection and a hysteresis deadband ($\theta_{\text{lo}} < \theta_{\text{hi}}$).
  - **`closeness`:** Only avoids thrashing under piecewise-constant noiseless traffic with wide separation between hot and cold experts.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ElasticEP-LiveShadowRep` to co-schedule KV-cache page migration alongside hot-expert shadow replication for disaggregated prefill-decode MoE pools.
- [ ] Compose `PredMig-CUSUM-WaterFill` with `fp4-nvlink5-moe-alltoall/` to halve background shadow-copy time (`3.65 ms -> 1.82 ms`) via FP4 expert weight compression.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 30 (Zero-Downtime Elastic EP for 1T+ MoE Serving):** `[Empirical Note — Promising]` `ElasticEP-LiveShadowRep` + `PredMig-CUSUM-WaterFill` achieves `0.110 ms` bounded atomic handoff (`522.91x` faster than stop-the-world `57.520 ms`), `0.0` FP64 output diff, `2.07x` lower mean ITL (`23.185` vs `47.968 ms` F1), `3.85x` lower p99 ITL vs F2 (`36.279` vs `139.613 ms`), and `3.73x` lower migration churn vs F3 (`37` vs `138`; 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Static EP violates the 25 ms SLA on `93/120` steps, stop-the-world migration spikes p99 ITL to `139.6 ms`, and zero-hysteresis reactive migration thrashes `138` times.
