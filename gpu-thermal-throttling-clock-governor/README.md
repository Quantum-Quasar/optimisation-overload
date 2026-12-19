# `gpu-thermal-throttling-clock-governor` (`SyncGov-ThermalDVFS`)

Closed-Loop Fleet Thermal-Throttling DVFS Clock Governor: predictive RC-thermal power-cap estimation and rack-wide frequency locking to eliminate sawtooth thermal throttling and collective NCCL barrier jitter while minimizing Joules/token and Energy-Delay Product (EDP).

## Technical Overview
- **Physics:** CMOS dynamic power scales cubically ($P(f) = k f^3 + P_{\text{stat}}$), RC thermal equilibrium is $T_{\text{eq}, i} = T_{\text{amb}, i} + R_{\text{th}, i} P_i$, and synchronous collective training waits on the slowest GPU ($\max_i W / f_i$).
- **Algorithm (`SyncGov-ThermalDVFS`):** Predicts the rack-wide thermally sustainable frequency ceiling $f_{\text{safe}}$ from the worst-case GPU's RC parameters (targeting $80.5^\circ\text{C} < T_{\text{throt}} = 83^\circ\text{C}$) and locks all $N$ GPUs synchronously via closed-loop thermal feedback. On H100-SXM5 (`k = 69 W/GHz^3`, `P_stat = 160 W`), the locked clock aligns closely with the analytical EDP optimum $f^* = (2 P_{\text{stat}} / k)^{1/3} = 1.668\text{ GHz}$.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)
10 pure Lean 4 `Init` theorems (`ZERO Mathlib`, `ZERO sorry`, `ZERO custom axioms`):
1. `cubic_power_strictly_monotone` — Strict cubic growth $k f_1^3 < k f_2^3$ for $f_1 < f_2$.
2. `cubic_power_doubling_eightfold` — Exact $8\times$ dynamic power penalty on frequency doubling.
3. `dynamic_energy_per_token_quadratic` — Dynamic Joules/token scales quadratically ($k W f_1^2 < k W f_2^2$).
4. `thermal_steady_state_equilibrium_bound` — Power capping below equilibrium guarantees $T_{\text{eq}} \le T_{\text{limit}}$.
5. `worst_gpu_governs_fleet_thermal_safety` — Worst-case $(T_{\text{amb}}^{\max}, R_{\text{th}}^{\max})$ safety implies rack-wide safety.
6. `locked_frequency_zero_barrier_jitter` — Identical locked frequency yields exact `0` collective barrier jitter.
7. `heterogeneous_frequency_positive_jitter` — Any throttled straggler induces strictly positive barrier jitter.
8. `locked_fleet_saves_power_same_barrier` — Locking fast GPUs to $f_{\min}$ preserves barrier throughput while strictly cutting dynamic power.
9. `edp_global_optimality` — Full algebraic proof of global EDP optimality at $2 P_{\text{stat}} = k (f^*)^3$ via $2 f^3 + (f^*)^3 - 3 f^* f^2 \ge 0$.
10. `sawtooth_throttle_throughput_loss` — Cumulative throughput loss under sawtooth boost/throttle oscillation vs. locked steady state.

## Verified Headline Metrics (`sim.py`, H100-SXM5 Rack)

| Scenario | Method | Tok/s | J/tok | EDP | Jitter % | Throttles | Max Temp |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `16gpu_standard` | `uncapped_boost` | 52,903 | 0.1665 | 3.147 | 21.06% | 34 | 83.53°C |
| `16gpu_standard` | `static_conservative` | 45,511 | 0.1036 | 2.277 | 0.00% | 0 | 63.71°C |
| `16gpu_standard` | `per_gpu_dvfs` | 56,570 | 0.1605 | 2.837 | 17.14% | 19 | 83.21°C |
| `16gpu_standard` | **`syncgov_thermal_dvfs`** | **60,297** | **0.1256** | **2.083** | **0.00%** | **0** | **80.50°C** |
| `64gpu_standard` | `uncapped_boost` | 201,475 | 0.1710 | 0.849 | 25.05% | 53 | 83.53°C |
| `64gpu_standard` | `static_conservative` | 182,044 | 0.1036 | 0.569 | 0.00% | 0 | 63.71°C |
| `64gpu_standard` | `per_gpu_dvfs` | 242,162 | 0.1551 | 0.640 | 15.54% | 1 | 83.21°C |
| `64gpu_standard` | **`syncgov_thermal_dvfs`** | **241,186** | **0.1256** | **0.521** | **0.00%** | **0** | **80.50°C** |
| `64gpu_hot_aisle` | `uncapped_boost` | 181,355 | 0.1770 | 0.976 | 34.27% | 65 | 83.61°C |
| `64gpu_hot_aisle` | `static_conservative` | 182,044 | 0.1036 | 0.569 | 0.00% | 0 | 67.71°C |
| `64gpu_hot_aisle` | `per_gpu_dvfs` | 208,521 | 0.1633 | 0.783 | 24.39% | 19 | 83.28°C |
| `64gpu_hot_aisle` | **`syncgov_thermal_dvfs`** | **229,735** | **0.1200** | **0.522** | **0.00%** | **0** | **80.50°C** |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean gpu-thermal-throttling-clock-governor/proofs.lean
python3 gpu-thermal-throttling-clock-governor/verify.py
python3 -m pytest -q gpu-thermal-throttling-clock-governor/
```
