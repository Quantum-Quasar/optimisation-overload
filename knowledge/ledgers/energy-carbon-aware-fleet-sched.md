# Ledger: Multi-Datacenter Carbon-Intensity & Grid-Price Aware Elastic Fleet Scheduling
- **Directory:** `energy-carbon-aware-fleet-sched/`
- **Audit Section(s):** `Section 5.3.2`
- **Verification Contract:** `python3 energy-carbon-aware-fleet-sched/verify.py` (`PASS`)
- **Last Updated:** Wave 17 Extension Loop 3/5 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CarbonShift-HystOpt`** (Hysteresis-Gated Online Migration + Int8-Muon 100G Delta Checkpoints) | `[PROMISING]` | Cuts 7d operational CO₂ **-39.77%** (8,244.4 → 4,965.9 kg), total lifecycle CO₂/Mtok **-29.37%** (0.0592 → 0.0418), and elec+mig $/Mtok **-32.21%** ($0.0164 → $0.0111) vs `StaticHome(us-east)`; **20 migrations** (0.20h downtime); **1.0226×** offline `OracleDP` on 7d (**1.0518×** on 24h) | Exact offline `OracleDP` bound; 9 Lean 4.36.0 theorems (0 `sorry`) | Requires compressed delta checkpoints (`≤140 GB`) and `≥100G` inter-DC WAN; degrades gracefully to 0 migrations if WAN overhead exceeds window gain |
| **`GeoCarbon-SLO`** (RTT-Gated Dual-Class Interactive + Batch Inference Load Balancer) | `[PROMISING]` | Cuts 7d 6-region inference fleet CO₂ **-9.94%** (0.12117 → 0.10914 kg/Mtok) and elec OPEX **-9.27%** ($0.05171 → $0.04691/Mtok) vs `NearestRegion` at **100.0% TTFT SLO** (p99=174.3ms ≤ 180ms), **100.0% TPOT SLO** (p99=26.6ms ≤ 35ms), `max_rho=0.820`, 0.0% trans-oceanic interactive routing | Exact RTT-SLO feasibility & queueing cap bounds in Lean 4 | Carbon reduction scales with deferrable batch share (~45% here) and intra-continental regional CI spread |
| **Myopic Greedy Follow-the-Sun Migration (No Hysteresis)** | `[NOT PROMISING]` | Thrashes **93 migrations** in 7d (4.65× `CarbonShift-HystOpt`), burning **5.25×** migration CO₂ (212.1 vs 40.4 kg) and worse $/Mtok ($0.0129 vs $0.0111); under FP32 AdamW 10G WAN, increases lifecycle CO₂/Mtok **+20.10%** vs `StaticHome(us-west)` | Deterministic 7d trace (`seed=42`) | Zero hysteresis (`eta=0`) chases 15-min dispatch noise (`sigma=18 gCO2/kWh`) |
| **Full 70B FP32 AdamW Checkpoint Migration (1,120 GB) Over 10G WAN** | `[NOT PROMISING]` | **80×** slower WAN transfer than Int8-Muon 100G (1,054.1s vs 13.2s/hop; 19.6 min stall + 67.2 kWh WAN energy + $22.40 egress/hop); myopic shifting stalls **30.33h** and explodes elec+mig $/Mtok **4.30×**; even `OracleDP` capped at 1 hop in 7d | Exact analytical transfer + Lean 4 dominance theorem | Migration overhead exceeds 4–6h diurnal solar/wind trough savings |
| **Unconstrained Global-Greenest Inference Routing Across Oceans** | `[NOT PROMISING]` | Routes **59.8%** of interactive traffic across oceans (`RTT ≥ 80ms`) and saturates greenest regions to `rho=0.985`, collapsing p99 TTFT SLO **100.0% → 0.0%** (p99=1,999.6ms) and p99 TPOT SLO **100.0% → 0.1%** (p99=91.3ms) | Exact speed-of-light RTT impossibility theorem in Lean 4 | Violates physical propagation RTT + M/G/1 tail queueing wall |
| **Embodied-Blind Idle-Wait Pausing for Local Green Windows** | `[NOT PROMISING]` | Pausing `us-west` when `CI > 200 gCO2/kWh` idles GPUs **114.8h/168h**, **increasing** lifecycle CO₂/Mtok **+78.77%** (0.0447 → 0.0800) and total $/Mtok **3.01×** ($0.2229 → $0.6721); exact 4h-job break-even wait is `t_wait* = 6.25h` | Exact algebraic iff threshold (<1e-12 parity + Lean 4 proof) | Embodied manufacturing carbon (`128.4 gCO2/GPU-h`) and CAPEX depreciation (`$1.80/GPU-h`) tick continuously while idling |

## Reusable Verified Primitives (For Other Problems)
- **`HysteresisBreakEvenGate`**: Scaled hysteresis migration condition $\Delta_t(u \to v) \ge \eta M_{u \to v}$ ($\eta > 1$) with certified net margin $(\eta - 1)M$, anti-thrashing cap $K \le \lfloor V / (\eta M) \rfloor$, and 2-/3-competitive online ski-rental/MTS bounds (`energy-carbon-aware-fleet-sched/proofs.lean`, Theorems 1–3; `schedulers.py:run_carbonshift_hystopt`).
- **`EmbodiedOperationalBreakEven`**: Exact closed-form maximum idle-wait horizon $t_{\text{wait}}^* = \frac{t_{\text{job}} P_{\text{act}} (\text{CI}_{\text{high}} - \text{CI}_{\text{low}})}{P_{\text{idle}} \text{CI}_{\text{wait}} + C_{\text{emb}}}$ proving when pausing GPUs inverts lifecycle carbon (`energy-carbon-aware-fleet-sched/proofs.lean`, Theorem 5; `schedulers.py:embodied_wait_breakeven_hours`).
- **`RTTFeasibleDualClassRouter`**: Two-stage RTT-SLO feasibility filter + utilization-capped ($\rho \le \rho_{\max}$) convex carbon-cost routing separating interactive latency-bound traffic from globally-shiftable batch traffic (`energy-carbon-aware-fleet-sched/proofs.lean`, Theorems 6–8; `schedulers.py:run_inference_geocarbon_slo`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Myopic greedy follow-the-sun training migration (`eta = 0`, switching every 15-min slot to instantaneous lowest-CI/price region).
  - **`breaks_at`:** 15-minute real-time grid dispatch noise (`sigma = 18 gCO2/kWh`) triggers **93 migrations in 7d** (4.65× `CarbonShift-HystOpt`), burning 212.1 kgCO₂ migration overhead on 100G Int8-Muon and **+20.10% net lifecycle CO₂/Mtok increase** vs `StaticHome(us-west)` on 10G FP32 AdamW.
  - **`salvage`:** Instantaneous scalarized cost evaluator $J_{t,r}$ and `OracleDP` offline lower-bound reference.
  - **`closeness`:** Only viable if migration cost $M \to 0$ (e.g., stateless inference requests) or grid CI has zero high-frequency jitter; revivable immediately by adding the `CarbonShift-HystOpt` hysteresis gate ($\eta = 1.6$, 2h dwell).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Migrating full 70B FP32 AdamW checkpoints (`1,120 GB`, 16 B/param) across regions over a `10 Gbps` WAN link (`120s` cold NCCL restart).
  - **`breaks_at`:** Per-hop WAN transfer takes **1,054.1 s** (`19.6 min` total stall), consumes `67.2 kWh` WAN energy and `$22.40` egress; myopic shifting stalls **30.33 h** in 7d and explodes elec+mig $/Mtok **4.30×** ($0.0706 vs $0.0164), while even omniscient `OracleDP` can only justify **1 hop** in 7d.
  - **`salvage`:** Exact linear migration cost decomposition `migCost(S_ckpt, c_unit, c_fixed)` and `CarbonShift-HystOpt` hysteresis gate (which safely blocks unprofitable hops, executing 0 migrations on FP32 10G).
  - **`closeness`:** Revived by switching to **Int8-Muon compressed delta checkpoints (140 GB)** over **100G inter-DC WAN** (80× faster transfer: `13.2 s/hop`, `35.2 s` total stall), unlocking 20 profitable diurnal migrations/week.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Unconstrained global-greenest inference routing (sending all interactive and batch prompts to the globally lowest-CI region, e.g., `no-west` hydro).
  - **`breaks_at`:** Trans-oceanic fiber propagation RTT (`96–238 ms`) plus `42 ms` prefill exceeds the `180 ms` p99 TTFT SLO even at zero load (Theorem 6), and concentrating global demand saturates greenest regions to `rho = 0.985`, collapsing TTFT SLO **100.0% → 0.0%** (`p99 = 1,999.6 ms`) and TPOT SLO **100.0% → 0.1%** (`p99 = 91.3 ms`).
  - **`salvage`:** Global lowest-CI sorting remains strictly optimal for **deferrable Batch/Async** traffic (`TTFT SLO = 5,000 ms`) once interactive traffic is protected by `GeoCarbon-SLO`.
  - **`closeness`:** Works only for offline batch workloads or intra-continental regional pairs where `RTT(o, r) + t_prefill + t_queue(rho_max) <= SLO_TTFT`.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Pausing/idling a local training cluster (`us-west`) whenever grid CI exceeds `200 gCO2/kWh` to wait for daytime solar troughs, ignoring embodied carbon amortization.
  - **`breaks_at`:** Continuous embodied carbon amortization (`128.4 gCO2/GPU-h`, `16.44 kgCO2/pod-h`) plus idle standby power (`25.6 kW`) causes `114.8 h` of idling over 7d to **increase lifecycle CO₂/Mtok by +78.77%** (0.0447 → 0.0800) and total $/Mtok by **3.01×** ($0.2229 → $0.6721). Exact break-even wait for a 4h job (`360 → 90 gCO2/kWh`) is `t_wait* = 6.25 h`.
  - **`salvage`:** Exact algebraic `EmbodiedOperationalBreakEven` inequality (Theorem 5) accurately identifies short-wait regimes (`t_wait < t_wait*`).
  - **`closeness`:** Pausing is lifecycle-carbon-positive only for short waits strictly below `t_wait*` (e.g., `< 2–4 h` before a massive `>300 gCO2/kWh` drop) or on already-decommissioned/sunk-embodied hardware; spatial shifting (`CarbonShift-HystOpt`) avoids idling GPUs altogether.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CarbonShift-HystOpt` with single-rack `dvfs-energy-pareto/` (`Rack-PD-PowerShift`) and `diloco-demo-comms/` (asynchronous cross-region DiLoCo islands) to test whether partial-pod elastic splitting beats whole-pod migration under regional capacity caps.
- [ ] Extend `GeoCarbon-SLO` with predictive KV-cache warm-migration across intra-continental peers (`us-west` ↔ `us-south`, `no-west` ↔ `eu-central`) for long-context multi-turn sessions.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.3.2:** `[Empirical Note — Promising]` `CarbonShift-HystOpt` (hysteresis-gated online migration paired with 140 GB Int8-Muon delta checkpoints over 100G WAN) cuts 7-day 128-GPU training operational carbon by **39.77%** (-29.37% lifecycle CO₂/Mtok) and elec+mig OPEX by **32.21%** at **1.0226×** offline `OracleDP`, while `GeoCarbon-SLO` cuts 6-region inference CO₂ by **9.94%** at **100.0% p99 TTFT/TPOT SLO** (`energy-carbon-aware-fleet-sched/`).
- **Section 5.3.2:** `[Empirical Note — Not Promising / Falsified]` Myopic un-gated follow-the-sun migration (93 thrashing hops/7d), full 70B FP32 AdamW 10G WAN migration (1,054s/hop, 4.30× OPEX blowup), unconstrained trans-oceanic interactive inference routing (0.0% TTFT SLO, p99=1,999.6ms), and embodied-blind GPU idling (+78.77% lifecycle CO₂/Mtok, 3.01× $/Mtok) are all empirically falsified and machine-checked in Lean 4.36.0 (`energy-carbon-aware-fleet-sched/proofs.lean`).
