# Multi-Datacenter Carbon-Intensity & Grid-Price Aware Elastic Fleet Scheduling (`energy-carbon-aware-fleet-sched/`)

**Wave 17 (Extension Loop 3/5 — 2027+ Silicon & Fabrics)**

## Problem Statement

Prior labs (`dvfs-energy-pareto/`, `async-checkpoint-recovery/`, `diloco-demo-comms/`) optimized single-rack GPU energy and local asynchronous checkpointing. At hyperscale, however, AI fleets span 6 global grid regions (`no-west`, `us-west`, `us-east`, `eu-central`, `us-south`, `ap-east`) experiencing **3×–10× diurnal carbon-intensity (`gCO2/kWh`)** and **wholesale spot electricity price (`$/kWh`)** swings driven by timezone-shifted solar duck curves, multi-day wind fronts, and evening gas ramps.

Shifting elastic training and inference workloads across regions can dramatically cut emissions and energy OPEX — **unless** checkpoint migration WAN overhead, cold-start thrashing, trans-oceanic TTFT SLO violations, or embodied-carbon idling inversions wipe out the gains.

This lab designs, formally proves in **pure Lean 4.36.0 core** (`proofs.lean`, 9 theorems, 0 `sorry`, 0 custom axioms), and empirically verifies **two novel fleet schedulers** alongside **four explicitly falsified dead ends**.

---

## Novel Algorithms

1. **`CarbonShift-HystOpt` (Hysteresis-Gated Online Competitive Migration Scheduler):**
   - Evaluates discounted cumulative scalarized savings $\Delta_t(u \to v)$ over a 4-hour lookahead window using noisy forecasts ($\sigma = 8\%$).
   - Admits migration $u \to v^*$ only when $\Delta_t(u \to v^*) \ge \eta M_{u \to v^*}$ ($\eta = 1.6$) and dwell time $\ge 2\text{ h}$ (emergency override at $3M$), paired with **Int8-Muon compressed delta checkpoints (140 GB over 100G WAN, 35.2 s total stall)**.
   - Never idles GPUs purely to wait for green windows when embodied carbon amortization ($128.4\text{ gCO}_2/\text{GPU-h}$) dominates.
2. **`GeoCarbon-SLO` (RTT-Gated Dual-Class Inference Load Balancer):**
   - Enforces a hard RTT-SLO feasibility filter ($\text{RTT}(o, r) + t_{\text{prefill}} + t_{\text{queue}}^{\text{p99}}(\rho_{\max}) \le 180\text{ ms}$) and strict utilization cap $\rho_r \le 0.82$ for **Interactive** requests, then shifts **Batch/Async** traffic globally into remaining greenest-region headroom.

---

## Headline Quantitative Results (7-Day, 672 Slots @ 15m, `seed=42`)

### 1. Elastic Training Workload Shifting (128-GPU B200-Class Pod, 5 Diurnal Regions)

| Policy | Checkpoint / WAN | Op CO₂ (kg) | Mig CO₂ (kg) | Lifecycle kgCO₂/Mtok | Elec+Mig $/Mtok | Migrations | Downtime (h) | vs OracleDP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `StaticHome(us-east)` | — | 8,244.4 | 0.0 | 0.0592 | $0.0164 | 0 | 0.00 | 1.471× |
| `MyopicGreedy` *(Dead End #1)* | Int8-Muon 100G | 4,787.4 | 212.1 | 0.0419 | $0.0129 | **93** | 0.91 | 1.116× |
| **`CarbonShift-HystOpt`** | **Int8-Muon 100G** | **4,965.9** | **40.4** | **0.0418 (-29.4%)** | **$0.0111 (-32.2%)** | **20** | **0.20** | **1.0226×** |
| `OracleDP` *(Offline Bound)* | Int8-Muon 100G | 4,767.8 | 49.2 | 0.0408 | $0.0109 | 24 | 0.23 | 1.0000× |
| `MyopicGreedy` *(Dead End #2)* | FP32 AdamW 10G | 3,970.2 | **2,250.8** | **0.0537 (+20.1% vs west)** | **$0.0706 (4.30×)** | **93** | **30.33** | — |
| `IdleWaitEmbodiedBlind` *(Dead End #4)* | us-west local | — | 0.0 | **0.0800 (+78.8% vs west)** | **$0.6721 tot (3.01×)** | 0 | 114.8 idle | — |

### 2. Geo-Distributed Inference Routing (6 Regions, 70B-FP8 Interactive + Batch)

| Policy | Fleet kgCO₂/Mtok | Elec $/Mtok | p99 TTFT (ms) | p99 TPOT (ms) | TTFT SLO (≤180ms) | TPOT SLO (≤35ms) | Max ρ | Trans-Oceanic Interactive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NearestRegion` | 0.12117 | $0.05171 | 98.3 | 20.4 | 100.0% | 100.0% | 0.654 | 0.0% |
| `GlobalGreenest` *(Dead End #3)* | 0.09642 | $0.04372 | **1,999.6** | **91.3** | **0.0%** | **0.1%** | 0.985 | **59.8%** |
| **`GeoCarbon-SLO`** | **0.10914 (-9.94%)** | **$0.04691 (-9.27%)** | **174.3** | **26.6** | **100.0%** | **100.0%** | **0.820** | **0.0%** |

---

## Reproduction Commands

```bash
# 1. Machine-check all 9 pure Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean energy-carbon-aware-fleet-sched/proofs.lean

# 2. Run deterministic verification contract (exits 0 on PASS)
python3 energy-carbon-aware-fleet-sched/verify.py

# 3. Run unit, parity, and dead-end falsification test suite
pytest -q energy-carbon-aware-fleet-sched/
```
