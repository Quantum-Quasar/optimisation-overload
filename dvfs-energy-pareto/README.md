# `dvfs-energy-pareto/`: SLO-Aware DVFS, Thermal-RC MPC & Disaggregated Rack Power Shifting

Physics-grounded GPU V-f/power modeling, coupled thermal-RC junction-temperature dynamics ($C_{\text{th}} dT/dt = P(f, V, T) - (T - T_{\text{amb}})/R_{\text{th}}$ with exponential subthreshold leakage $P_{\text{leak}}(V, T)$ and $T_{\max} = 83^\circ\text{C}$ PROCHOT cliffs), convex KKT per-operator DVFS (`Op-KKT-DVFS`), disaggregated Prefill/Decode rack power shifting (`Rack-PD-PowerShift` + `MPC-Thermal-DVFS`), and exact "Only Accepted Tokens Count" speculative-decoding energy accounting calibrated to **NVIDIA H100 SXM5 (700 W TDP)** and **NVIDIA B200 SXM (1000 W TDP)**.

## Quickstart & Verification

```bash
# Run full deterministic verification contract (Loop 1 + Loop 2 pytest + Lean 4 proofs + sweeps + claim.json v1)
python3 dvfs-energy-pareto/verify.py

# Run Loop-1 and Loop-2 sweeps individually
python3 dvfs-energy-pareto/run_sweeps.py
python3 dvfs-energy-pareto/run_loop2.py

# Machine-check Lean 4 proofs (pure Lean 4 core, 0 sorry, 0 custom axioms)
lean dvfs-energy-pareto/proofs.lean

# Run pytest suite directly
pytest -q dvfs-energy-pareto/tests/
```

## Architecture & Modules

### Loop 1 (Single-GPU V-f, Queueing DVFS & SpecDec Energy Accounting)
- **`gpu_power_model.py`**: Calibrated convex CMOS $V(f)$, power decomposition, and exact roofline ridge frequency $f_{\text{ridge}}(I) = f_{\max} \cdot (I / I^*_{\text{eff}})$.
- **`dvfs_simulator.py`**: Discrete-event continuous-batching LLM queueing simulator (`max_clock`, `static_power_cap`, `phase_aware_dvfs`, `slo_aware_dvfs`).
- **`specdec_energy.py`**: Exact "Only Accepted Tokens Count" polynomial root $\alpha^*(B, K)$ and DVFS+SpecDec interaction.

### Loop 2 (Coupled Thermal-RC Physics, Novel Research Algorithms & Lean 4 Proofs)
- **`thermal_rc_model.py`**: Coupled RK4 thermal-RC ODE with exponential temperature-dependent leakage $P_{\text{leak}}(V, T) = P_{\text{leak},0}(V) e^{\beta_T(T - T_{\text{ref}})}$, linearized stability criterion $\rho = \beta_T R_{\text{th}} P_{\text{leak}} < 1$, saddle-node thermal runaway bifurcation $R_{\text{th,crit}}$, and receding-horizon **`MPC-Thermal-DVFS`**.
- **`op_kkt_dvfs.py`**: **Novel Method 1 (`Op-KKT-DVFS`)** — exact convex KKT water-filling per-operator frequency scheduler ($f^*_{\text{QKV}}, f^*_{\text{Attn}}, f^*_{\text{FFN}}, f^*_{\text{Norm/Comm}}$) and Fused Block-Level co-optimizer proving the exact PLL switching-latency crossover $\Delta t^*_{\text{switch}}$.
- **`rack_pd_mpc.py`**: **Novel Method 2 (`Rack-PD-PowerShift` + `MPC-Thermal-DVFS`)** — dynamic rack-level power-budget shifting from memory-bound Decode GPUs (`~40.9%` zero-latency headroom) to compute-bound Prefill GPUs under a fixed 10 kW rack cap, coupled with predictive thermal-RC water-filling MPC.
- **`PROOFS.md`** & **`proofs.lean`**: Formal mathematical derivations plus 6 machine-checked theorems in pure Lean 4 core (zero `sorry`, zero custom axioms).

## Key Verified Results

### 1. Loop 1 — Single-GPU Bursty Serving (H100 SXM5, Llama-3-70B-FP8)

| Controller | J / out tok | vs. Max-Clock | Avg Power | p99 TTFT | p99 TPOT | Joint SLO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `max_clock_1980MHz` | `2.9281` | baseline | `428.2 W` | `601.7 ms` | `54.84 ms` | `93.9%` |
| `phase_aware_dvfs` ($\tau=0.75\text{ ms}$) | `2.1933` | **-25.09%** | `320.6 W` | `613.5 ms` | `55.60 ms` | **`93.9%`** |
| `slo_aware_kernel_dvfs` ($\tau=0.05\text{ ms}$) | `2.1036` | **-28.16%** | `307.6 W` | `596.7 ms` | `60.82 ms` | **`93.9%`** |
| `static_pl_350W` (`nvidia-smi -pl 350`) | `2.3787` | `-18.76%` | `346.1 W` | `855.7 ms` | `71.09 ms` | **`9.4%`** (collapse) |

On **B200 SXM (1000 W)**, `slo_aware_dvfs` cuts energy by **29.19%** (`1.8101 -> 1.2817 J/out_tok`) at **99.4% joint SLO**.

### 2. Loop 2 — Novel Method 1 (`Op-KKT-DVFS`) & PLL Switching-Latency Crossover (H100, 70B-FP8)

| Workload | Exact KKT $f^*$ (`QKV / Attn / FFN / Norm`) | KKT Residual | vs. Max-Clock | vs. Uniform DVFS | Crossover $\Delta t^*_{\text{switch}}$ | Naive @ $20\,\mu\text{s}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decode ($B=64$, KV=2048) | `463.8 / 345.0 / 474.0 / 345.0 MHz` | `0.00e+00 W` | **-42.91%** | `-0.46%` | **`1.012 us`** | **Infeasible** |
| Prefill (chunk=512, KV=1024) | `1755.8 / 1767.3 / 1757.8 / 345.0 MHz` | **`1.15e-10 W`** | **-16.41%** | `-0.72%` | **`0.956 us`** | **Infeasible** |

Fused Block-Level `Op-KKT-DVFS` automatically collapses fusion granularity $G^* \in \{4, 2, 1\}$ above $\Delta t^*_{\text{switch}}$, remaining strictly feasible and $\le$ uniform DVFS energy across all $\Delta t_{\text{switch}} \in [0, 250]\,\mu\text{s}$.

### 3. Loop 2 — Novel Method 2 (`Rack-PD-PowerShift` + `MPC-Thermal-DVFS`, 10 kW Racks)

| Rack & Policy | Avg GPU Power | Shifted Power | p99 TTFT | Prefill SLO | Max $T_j$ | PROCHOT Cliffs | J / out tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 10 kW (10P+6D, 8.8 kW GPU cap)** | | | | | | | |
| `static_50_50_partition` | `6713.9 W` | `0.0 W` | `1487.7 ms` | **`27.9%`** (collapse) | `70.48 C` | `0` | `2.2591` |
| `uniform_power_cap` | `7490.9 W` | `0.0 W` | `21.5 ms` | `100.0%` | `77.41 C` | `0` | `2.5206` |
| `rack_pd_powershift` (no MPC) | `7284.8 W` | `+3059.7 W` | `2000.5 ms` | **`60.4%`** (PROCHOT) | **`83.21 C`** | **`60`** (`120.5 gpu-s`) | `2.4512` |
| **`rack_pd_powershift_mpc`** | **`7299.9 W`** | **`+3059.7 W`** | **`5.5 ms`** | **`100.0%`** | **`82.00 C`** | **`0`** (`0.0 gpu-s`) | **`2.4563`** |
| **B200 10 kW GPU Cap (8P+8D)** | | | | | | | |
| `static_50_50_partition` / `uniform` | `9714.1 W` | `0.0 W` | `1614.3 ms` | **`13.3%`** (collapse) | `70.47 C` | `0` | `1.0408` |
| **`rack_pd_powershift_mpc`** | **`9361.7 W`** | **`+2164.7 W`** | **`3.0 ms`** | **`100.0%`** | **`81.86 C`** | **`0`** | **`1.0031`** (`-3.62%`) |

Under bursty prefill, ignoring $P_{\text{leak}}(T)$ underestimates junction temperature by **`3.61 C`**, breaches $83^\circ\text{C}$ (`83.17 C`, `6.25 s` PROCHOT), and degrades prefill throughput by **`4.94%`** vs. coupled `MPC-Thermal-DVFS` (`max_T = 82.49 C`, `0` PROCHOT); saddle-node thermal runaway occurs at $R_{\text{th,crit}} = 0.0894\text{ K/W}$.
