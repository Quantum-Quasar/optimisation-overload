# `dvfs-energy-pareto/`: SLO-Aware DVFS & Speculative-Decoding Energy Accounting

Physics-grounded GPU V-f/power modeling, continuous-batching SLO-aware DVFS simulation, and exact "Only Accepted Tokens Count" speculative-decoding energy accounting calibrated to **NVIDIA H100 SXM5 (700 W TDP)** and **NVIDIA B200 SXM (1000 W TDP)**.

## Quickstart & Verification

```bash
# Run full deterministic verification contract (pytest + sweep parity + claim.json check)
python3 dvfs-energy-pareto/verify.py

# Run all Pareto & SpecDec sweeps and print summary tables
python3 dvfs-energy-pareto/run_sweeps.py

# Run pytest suite directly
pytest -q dvfs-energy-pareto/tests/test_dvfs_pareto.py
```

## Architecture & Modules

- **`gpu_power_model.py`**: Calibrated convex CMOS $V(f)$ and power decomposition ($P_{\text{SM,dyn}} \propto C_{\text{eff}}(\alpha_{\text{clk}} + (1-\alpha_{\text{clk}})u_{\text{SM}})V(f)^2 f$, voltage-dependent leakage + board static power, and decoupled HBM3/3e memory power), plus roofline-coupled prefill/decode/verify step evaluation and exact ridge frequency $f_{\text{ridge}}(I) = f_{\max} \cdot (I / I^*_{\text{eff}})$.
- **`dvfs_simulator.py`**: Deterministic discrete-event continuous-batching LLM queueing simulator with bursty MMPP arrivals, chunked prefill, PLL switching latency ($\tau_{\text{switch}}$), and four controllers:
  1. `max_clock`: Fixed $f_{\max}$ baseline.
  2. `static_power_cap`: Hardware power capping (`nvidia-smi -pl`).
  3. `phase_aware_dvfs`: Boosts SM clock during prefill, tracks $f_{\text{ridge}}(I)$ during memory-bound decode while holding HBM clock at max.
  4. `slo_aware_dvfs`: Jointly enforces waiting-request TTFT slack, active-decode TPOT slack (preventing slowed prefill chunks from stalling active decoders), roofline floor, and switching-cost hysteresis.
- **`specdec_energy.py`**: Exact "Only Accepted Tokens Count" energy accounting dividing total draft + verify energy by $B \cdot E[\tau(\alpha, K)] = B \cdot \frac{1-\alpha^{K+1}}{1-\alpha}$, solving the exact polynomial root $\alpha^*(B, K)$ for energy vs. latency inversion and quantifying the DVFS + SpecDec interaction.

## Key Verified Results

### 1. H100 SXM5 (700 W, Llama-3-70B-FP8, Bursty Workload, SLO: TTFT $\le 420\text{ ms}$, TPOT $\le 65\text{ ms}$)

| Controller | J / out tok | vs. Max-Clock | Avg Power | p99 TTFT | p99 TPOT | Joint SLO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `max_clock_1980MHz` | `2.9281` | baseline | `428.2 W` | `601.7 ms` | `54.84 ms` | `93.9%` |
| `phase_aware_dvfs` ($\tau=0.75\text{ ms}$) | `2.1933` | **-25.09%** | `320.6 W` | `613.5 ms` | `55.60 ms` | **`93.9%`** |
| `slo_aware_kernel_dvfs` ($\tau=0.05\text{ ms}$) | `2.1036` | **-28.16%** | `307.6 W` | `596.7 ms` | `60.82 ms` | **`93.9%`** |
| `static_pl_350W` (`nvidia-smi -pl 350`) | `2.3787` | `-18.76%` | `346.1 W` | `855.7 ms` | `71.09 ms` | **`9.4%`** (collapse) |
| `static_pl_300W` (`nvidia-smi -pl 300`) | `1.9998` | `-31.70%` | `289.2 W` | `1255.8 ms` | `89.17 ms` | **`5.0%`** (collapse) |

On **B200 SXM (1000 W)**, `slo_aware_dvfs` cuts energy by **29.19%** (`1.8101 -> 1.2817 J/out_tok`, `632.7 W -> 447.7 W`) at **99.4% joint SLO** (`p99 TTFT = 170.2 ms < 220 ms`, `p99 TPOT = 36.81 ms < 40 ms`), whereas `static_pl_500W` collapses joint SLO from `100.0% -> 15.6%`.

### 2. Speculative Decoding Energy Inversion $\alpha^*(B, K)$ (H100, 70B-FP8 target / 8B-FP8 draft)

| $(B, K)$ | $R_E$ (Max Clock) | $\alpha^*_{\text{lat}}$ | $\alpha^*_{\text{energy}}$ (Max Clock) | $\alpha^*_{\text{energy}}$ (SD-only DVFS) | $\alpha^*_{\text{energy}}$ (Both DVFS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $(8, 4)$ | `1.63x` | `0.353` | `0.394` | `0.000` | `0.372` |
| $(32, 4)$ | `1.97x` | `0.381` | `0.509` | `0.145` | **`0.529`** |
| $(32, 8)$ | `2.94x` | `0.549` | `0.668` | `0.491` | **`0.723`** |
| $(64, 4)$ | `2.32x` | `0.425` | `0.605` | `0.378` | **`0.709`** (`+0.105`) |
| $(64, 8)$ | `4.14x` | `0.701` | `0.786` | `0.647` | **`0.838`** (`+0.052`) |

At $B=32, K=5$, $\alpha \in (0.434, 0.562)$ forms a **"Speedup-Without-Energy-Savings" dead zone** (e.g., at $\alpha=0.45$, `1.028x` speedup yet `-22.54%` energy savings).
