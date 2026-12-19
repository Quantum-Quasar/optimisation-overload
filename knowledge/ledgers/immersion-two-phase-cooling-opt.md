# Ledger: Two-Phase Liquid Immersion Cooling CHF Placement & Pump-Power Pareto Optimization
- **Directory:** `immersion-two-phase-cooling-opt/`
- **Audit Section(s):** Wave 38 — Two-Phase Immersion Cooling CHF Placement & Pump-Power Pareto Optimization
- **Verification Contract:** `python3 immersion-two-phase-cooling-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 38 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `VaporPlume-CHFAware-Placer`** | `[PROMISING]` | Cuts peak CHF ratio from `0.9895` (`4` margin violations) to **`0.7418`** (`0` violations) at nominal flow with **`1.0000x`** throughput | Exact FP64 + Lean 4 (`bottom_heavy_rearrangement_dominance`) | Placing high-TDP workloads at chimney inlet eliminates upstream vapor blanketing on peak-flux dies |
| **Algo 2: `SubcoolFlow-Pareto-Optimizer`** | `[PROMISING]` | Cuts total cooling power by **`82.77%`** (`9907.40W -> 1706.89W`) and pump power by **`29.70x`** vs F2 (`pPUE 1.7894 -> 1.1360`, `0` violations) | Exact grid Pareto (`440` points) + Lean 4 | Jointly balances cubic pump power ($\propto f^3$) against linear subcooling chiller penalty |
| **F1: `Uniform-CHF-Blind-BinPack`** | `[NOT PROMISING]` | Peak CHF ratio hits **`0.9895`** (`4` safety-margin violations), risking film-boiling burnout at nominal flow | Exact FP64 | Ignores cumulative upstream vapor blanketing in vertical immersion chimneys |
| **F2: `Fixed-MaxFlow-Overpump`** | `[NOT PROMISING]` | Consumes **`6998.40W`** pump power (`9907.40W` total cooling, `pPUE = 1.7894`), wasting `82.77%` cooling power | Exact FP64 | Cubic pump affinity law ($f^3$) severely penalizes static worst-case overpumping |
| **F3: `Reactive-TDP-ThrottleOnly`** | `[NOT PROMISING]` | Degrades synchronous AllReduce training throughput to **`0.8085x`** (`19.15%` straggler loss) | Exact FP64 + Lean 4 | Throttling upper-chimney GPUs creates synchronous collective stragglers |

## Reusable Verified Primitives (For Other Problems)
- **`BottomHeavyChimneySort`**: Snake-draft column heat balancing + descending inlet-to-outlet TDP sorting (`immersion-two-phase-cooling-opt/simulator.py:place_vapor_plume_aware`, proved in `proofs.lean:bottom_heavy_rearrangement_dominance`).
- **`CubicPumpSubcoolPareto`**: Non-dominated 2D Pareto solver trading off cubic circulation pump power against linear subcooling chiller cost under strict local CHF constraints (`simulator.py:optimize_subcool_flow_pareto`, `proofs.lean:cubic_pump_affinity_scaling`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Thermal-blind / top-heavy workload placement inside vertical two-phase immersion chimneys.
  - **`breaks_at`:** Upstream vapor-plume degradation $\gamma \ge 0.14\text{/kW}$ with upper-slot GPU TDP $\ge 1050\text{ W}$, pushing local CHF ratio to `0.9895` (`4` slots violating the `0.80` safety margin).
  - **`salvage`:** The per-slot vapor-accumulation CHF model accurately predicts incipient dryout slots and directly guides `VaporPlume-CHFAware-Placer`.
  - **`closeness`:** Only safe in single-tier horizontal tanks with zero vertical vapor-plume coupling ($\gamma = 0$).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Running circulation pumps and condenser subcooling statically at maximum rating (`flow_ratio=1.80`, `subcool=15C`) to mask blind placement.
  - **`breaks_at`:** Cubic pump affinity law ($1.80^3 = 5.832\times$ nominal pump power = `6998.40W`), driving `pPUE` to `1.7894` (`82.77%` wasted cooling power vs Algo 2).
  - **`salvage`:** Maximum flow/subcooling envelope remains valid as a short-duration emergency transient reserve.
  - **`closeness`:** Only justified during brief thermal-runaway excursions lasting seconds.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F3 — Leaving workloads thermal-blind and relying on reactive per-GPU TDP throttling upon CHF alarm.
  - **`breaks_at`:** Any synchronous multi-GPU training job (AllReduce/FSDP); throttling top-chimney GPUs by `19.15%` drags the entire collective down to `0.8085x` throughput.
  - **`salvage`:** Per-GPU safe-power envelope calculation is reusable for asynchronous/embarrassingly-parallel inference fallback.
  - **`closeness`:** Acceptable only for independent non-synchronized batch jobs with no straggler barrier.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `VaporPlume-CHFAware-Placer` to dynamic live-migration under bursty MoE expert routing power spikes.
- [ ] Couple `SubcoolFlow-Pareto-Optimizer` with campus-level BESS peak shaving (`battery-bess-peak-shaving-ai/`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 38 (Two-Phase Immersion Cooling CHF Optimization):** `[Empirical Note — Promising]` `VaporPlume-CHFAware-Placer` + `SubcoolFlow-Pareto-Optimizer` eliminate all vapor-blanketing CHF safety violations (`0.9895 -> 0.7418` at nominal flow) and cut cooling power by `82.77%` (`29.70x` pump reduction, `pPUE 1.7894 -> 1.1360`) with `1.00x` throughput, falsifying thermal-blind bin-packing, static max-flow overpumping, and reactive straggler throttling (`immersion-two-phase-cooling-opt/`, 10 Lean 4.36.0 theorems).
