# Dynamic Prefill-to-Decode GPU Pool Ratio Autoscaler

Wave 54 research lab studying dynamic Prefill-to-Decode (P/D) GPU pool partitioning under diurnal prompt-length and output-length regime shifts on a 32-GPU disaggregated serving cluster.

## Problem Statement

LLM serving workloads shift dramatically across the day — from short-prompt, long-output interactive chat ($L_p \approx 512, L_d \approx 520$) to long-context RAG and code analysis ($L_p \approx 15.5\text{K}, L_d \approx 120$). Static P/D splits starve either prefill or decode, colocated GPUs suffer severe prefill-induced ITL stalls, and naive reactive autoscalers thrash GPUs across 12-second KV-drain/reload windows.

## Tested Pathways

- **`MGc-CUSUM-Hysteresis-Autoscaler` (Novel, `[PROMISING]`)**: Pairs a Page-Hinkley/CUSUM workload-shift detector with an exact discrete M/G/c (Allen-Cunneen) SLO-attainment optimizer and a reconfiguration-cost hysteresis + dwell-time gate.
- **`Predictive-Fluid-Proactive-Scaler` (Novel, `[PROMISING]`)**: Uses trend-extrapolated fluid load balance with variance headroom and warm KV-drain handoff.
- **`Static-50-50-Split` (`[NOT PROMISING]`)**: Fixed $N_P = N_D = 16$.
- **`Reactive-QueueDepth-NoHysteresis` (`[NOT PROMISING]`)**: Unguarded queue-utilization switching.
- **`Colocated-Uniform-NoDisagg` (`[NOT PROMISING]`)**: Shared P+D GPUs without disaggregation.

## Headline Quantitative Results (32 GPUs, 240-tick Diurnal Cycle, Seed 42)

| Policy | Goodput (req/s) | SLO Attainment | p95 TTFT | p95 ITL | GPU Migrations |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `MGc-CUSUM-Hysteresis-Autoscaler` | **63.79** | **97.0%** | **516.9 ms** | **29.4 ms** | **55** |
| `Predictive-Fluid-Proactive-Scaler` | 62.43 | 95.0% | 533.4 ms | 33.1 ms | 63 |
| `Reactive-QueueDepth-NoHysteresis` | 59.67 | 90.8% | 539.5 ms | 62.3 ms | 485 |
| `Colocated-Uniform-NoDisagg` | 42.16 | 64.1% | 514.3 ms | 113.2 ms | 0 |
| `Static-50-50-Split` | 38.35 | 58.3% | 9,731.3 ms | 107.6 ms | 0 |

## Reproduction

```bash
python3 prefill-decode-autoscaler-queue/verify.py
pytest -q prefill-decode-autoscaler-queue/tests/
/usr/bin/lean prefill-decode-autoscaler-queue/proofs.lean
```
