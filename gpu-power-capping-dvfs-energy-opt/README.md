# `gpu-power-capping-dvfs-energy-opt`

Phase-aware (prefill vs. decode) GPU DVFS frequency & power-cap controller cutting datacenter energy/token by **34–37%** at **<3% latency cost** and **0 TTFT SLO violations**.

## Pathways Tested
- **Algo 1 (`Roofline-Phase-DVFS`)**: Full clock (`1980 MHz`) during compute-bound prefill; analytical roofline-knee clock (`1080+ MHz`) during HBM-bound decode.
- **Algo 2 (`SLO-Slack-PowerCap-DVFS`)**: Adds TTFT SLO-slack prefill trimming (`1782 MHz`) exploiting steep cubic $dP/df$ near $f_{\max}$, plus tighter roofline-knee decode capping (`980+ MHz`).
- **F1 (`MaxFreq-NoDVFS-700W`)**: Static max clock `1980 MHz` / `700 W` TDP baseline.
- **F2 (`Static-PowerCap-320W`)**: Phase-blind static low frequency (`1200 MHz`).
- **F3 (`Naive-PerToken-MicroDVFS`)**: Reactive per-token DVFS thrashing without phase hysteresis.

## Headline Results (400 mixed 70B FP8 requests, 2.15M decode tokens, 700W GPU)
| Pathway | Energy/Token Savings | Latency Overhead | TTFT Overhead | TTFT SLO Violations | Avg Power | DVFS Switches | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `Roofline-Phase-DVFS`** | **34.08%** | **+0.77%** | **+0.01%** | **0 / 400** | 458.0 W | 799 | `[PROMISING]` |
| **Algo 2: `SLO-Slack-PowerCap-DVFS`** | **36.66%** | **+2.72%** | +11.11% | **0 / 400** | **431.6 W** | 800 | `[PROMISING]` |
| F1: `MaxFreq-NoDVFS-700W` | 0.00% | 0.00% | 0.00% | 0 / 400 | 700.0 W | 0 | `[NOT PROMISING]` |
| F2: `Static-PowerCap-320W` | 31.26%* | +11.11% | **+64.94%** | **400 / 400** | 441.5 W | 1 | `[NOT PROMISING]` |
| F3: `Naive-PerToken-MicroDVFS` | 12.11%* | **+11.11%** | +19.99% | 0 / 400 | 553.8 W | **167,490** | `[NOT PROMISING]` |

## Reproduction
```bash
/usr/bin/lean gpu-power-capping-dvfs-energy-opt/proofs.lean
python3 gpu-power-capping-dvfs-energy-opt/verify.py
pytest -q gpu-power-capping-dvfs-energy-opt/
```
