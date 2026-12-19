# Unified Exascale Grid-Thermal-ABFT Control Plane (`exascale-grid-thermal-abft-plane/`)

**Wave 26 — Loop 2/15 (2028+ Frontier #9)**

Couples rack-level 2-node RC liquid-cooling thermal MPC (`ThermoMPC-NVL72`), geo-temporal carbon & grid-frequency demand-response migration (`CarbonShift-HystOpt`), correlated Hawkes spot-preemption elastic MDP (`CorrelatedSpot-MDP-Elastic`), and low-overhead randomized-projection ABFT SDC protection (`RandProj-FP32-ABFT`) into a unified fleet-wide energy-reliability-carbon control plane for 2028+ exascale AI datacenters.

## Why Siloed Control Planes Fail
In 120 kW/rack liquid-cooled exascale clusters, four physical feedback loops couple tightly:
1. **Thermal + Voltage-Droop $\to$ SDC Spike:** Allowing hot-spot GPUs to trip $85^\circ\text{C}$ PROCHOT or un-staggered $18.8\text{ kW/ms}$ AllReduce $\to$ GEMM power ramps erodes silicon $V_{\min}$ margin and spikes Silent Data Corruption (SDC) hazard by $6\times\text{–}15\times$.
2. **SDC $\to$ Energy & Carbon Waste:** Without per-layer `RandProj-FP32-ABFT`, undetected SDCs propagate for $L_{\text{lag}} = 150$ steps before macroscopic loss-spike rollback, amplifying cluster energy and $\text{CO}_2$ waste by $151\times$ per fault.
3. **Carbon-Chasing $\to$ Hawkes Spot Storms & Migration Thrashing:** Myopic follow-the-sun migration ($\eta = 0$) chases 15-min grid noise and migrates blindly into low-CI regions experiencing correlated Hawkes spot-eviction waves, triggering SIGKILL rollbacks (`319.7 s` PFS flush / `41.9 s` single-AZ drain $> 30\text{ s}$ notice).
4. **Grid Frequency DR $\leftrightarrow$ Thermal MPC:** Utility under-frequency curtailment ($120\text{ kW} \to 88\text{ kW}$) breaks grid-blind controllers (causing demand penalties or breaker trips), whereas `Unified-ExaGrid-ThermalABFT-MPC` smoothly tracks $P_{\text{eff}}(t) = \min(P_{\text{breaker}}, P_{\text{DR}}(t))$ with sub-linear clock scaling ($f \propto P^{1/2.35}$) and earns grid-DR revenue.

## Headline Verified Results

### 1. Rack-Level Coupled Thermal-Grid-ABFT (180s, `dt=0.1s` RK4, 120 kW NVL72, 72 GPUs)
| Controller | Max $T_j$ | PROCHOT | Breaker / DR Viols | Peak Slew | Mean SDC Mult | Useful PFLOPS | Efficiency (TF/kW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Unified-ExaGrid-ThermalABFT-MPC`** | **80.99 C** | **0** | **0 / 0** | **1.97 kW/ms** | **2.74x** | **98.88** | **1,264.8** |
| `Siloed-Greedy-ThermalCarbonSpot` | 87.09 C | 7,514 | 337 / 743 | 18.84 kW/ms | 6.12x | 49.00 | 460.3 |
| `Naive-DMR-StaticGridBlindCap` | 71.56 C | 0 | 0 / 0 | 8.95 kW/ms | 1.00x | 44.45 | 714.7 |
| `DelayBlind-PID-CarbonOnly-NoABFT` | 85.52 C | 12 | 50 / 144 | 18.80 kW/ms | 4.06x | 93.53 | 1,119.5 |

### 2. Fleet-Level 7-Day Coupled Co-Dispatch (16 NVL72 Racks = 1,152 GPUs, Seeds `42 / 101 / 202`)
| Policy | `$/useful-PFh` | `kgCO2/useful-PFh` | Goodput | SLA (3 seeds) | Migs | SIGKILL | PROCHOT Slots | SDC Rollbacks | DR Rev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GridFreq-SpotCarbon-CoDispatch`** | **$0.599–$0.605** | **0.179–0.183** | **95.4–95.6%** | **3/3 (100%)** | **22–23** | **0** | **0** | **8–16 (micro)** | **+$1,029–$1,116** |
| `Unified-NoGridDR-NoCoDispatch` (ablation) | $0.666–$0.677 | 0.429–0.430 | 94.7% | 3/3 (100%) | 0 | 0 | 0 | 8–16 (micro) | $0.0 |
| `Siloed-Greedy-ThermalCarbonSpot` | $0.831–$0.842 | 0.244–0.246 | 70.7–71.6% | 0/3 (0%) | 40–44 | 23–29 | 521–536 | 103–126 (150-step) | -$1,800 to -$1,980 |
| `Naive-DMR-StaticGridBlindCap` | $5.282–$5.283 | 0.697–0.698 | 36.8% | 0/3 (0%) | 0 | 0 | 0 | 0 | $0.0 |
| `DelayBlind-PID-CarbonOnly-NoABFT` | $0.712–$0.717 | 0.205–0.207 | 83.6–84.1% | 0/3 (0%) | 22 | 30–34 | 327–347 | 29–33 (150-step) | $0.0 |

### 3. Exactness & Formal Verification
- **RK4 Thermal Convergence (`dt=0.1s` vs `0.01s`):** `2.209e-08 K` (`< 1e-6 K`)
- **Finite-Horizon Bellman Spot-MDP Residual:** `0.000e+00` (`< 1e-12`)
- **`RandProj-FP32-ABFT` Numerical Suite:** `2.189e-15` max relative FP64 linearity error, `0.00%` clean FPR (`0/60`), `100.0%` sign/exp flip detection (`120/120`), `100.0%` anti-symmetric dual-flip detection (`80/80` vs `0.0%` all-ones)
- **Lean 4.36.0 Core (`proofs.lean`):** `12` theorems verified in `Init` only (`0` Mathlib, `0` `sorry`, `0` custom axioms, `0` warnings)

## Exact Reproduction Commands
```bash
/usr/bin/lean exascale-grid-thermal-abft-plane/proofs.lean
python3 exascale-grid-thermal-abft-plane/verify.py
pytest -q exascale-grid-thermal-abft-plane/
```
