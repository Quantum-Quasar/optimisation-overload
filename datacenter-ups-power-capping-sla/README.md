# Datacenter Rack-Level Dynamic Power Capping & Inference TPW Pareto (`datacenter-ups-power-capping-sla`)

## Problem Statement
Modern 128-GPU LLM inference racks (89.6 kW uncapped peak) frequently operate under tighter 56 kW nominal PDU caps and 46 kW utility demand-response / UPS-derate ceilings. Uniform power capping wastes watts on HBM-bound decode GPUs while starving compute-bound prefill GPUs and breaking TTFT SLAs.

## Headline Results
| Scenario | Alg1 `Phase-Aware-KKT` | Alg2 `UPS-Shaved-MPC` | D1 `Uniform-Cap` | D2 `Uncapped-MaxTDP` | D3 `MinFreq-Eco` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bursty API Serving** | 113.35M tok / **3.62 tok/J** / 0 viol | **117.36M tok** / 3.55 tok/J / 0 viol | 110.46M tok / 0 viol | 2.46 tok/J / **60 trips** | **60/60 SLA viol** |
| **Utility DR Derate** | 107.67M tok / **3.63 tok/J** / **0 viol** | **110.43M tok** / 3.56 tok/J / **0 viol** | 105.87M tok / **5 viol** | 2.41 tok/J / **60 trips** | **60/60 SLA viol** |
| **Long-Context Prefill Wave** | 122.05M tok / 3.84 tok/J / 0 viol | **124.41M tok** / **3.85 tok/J** / 0 viol | 116.46M tok / 0 viol | 2.62 tok/J / **60 trips** | **60/60 SLA viol** |

## Reproduction
```bash
/usr/bin/lean datacenter-ups-power-capping-sla/proofs.lean
python3 datacenter-ups-power-capping-sla/verify.py
pytest -q datacenter-ups-power-capping-sla/
```
