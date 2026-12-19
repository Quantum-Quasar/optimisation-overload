# `npu-mobile-int4-kv-offload`

Smartphone/Edge NPU + LPDDR5X heterogeneous prefill/decode splitting with predictive thermal-envelope DVFS throttling control for 7B INT4 LLMs under an 8 GB unified RAM / 16 MB NPU SRAM / $85^\circ\text{C}$ die thermal budget.

## Novel Algorithms
1. **`HeteroSplit-NPU-LPDDR5X`**: Runs compute-bound prefill on the 80 TOPS INT4 NPU systolic array and splits decode into 12 MB double-buffered NPU SRAM tiles with asynchronous LPDDR5X DMA streaming of group-64 INT4 KV pages (`36,864 B/tok`, `3.56x` smaller than FP16).
2. **`ThermalMPC-DVFS`**: 2-node RC thermal network ($T_{\text{die}}, T_{\text{skin}}$) with 2.0 s lookahead MPC OPP selection that smoothly modulates frequency before hitting $T_{\text{crit}}$, exploiting cubic power convexity ($P \propto f^3$) to eliminate emergency OS thermal-trip clamping.

## Headline Results (7B GQA-8, 2048 Prefill + 240 Decode Steps, Warm Handheld Session)
| Policy | Prefill TTFT (ms) | Mean TPOT (ms) | p99 TPOT (ms) | Sustained (tok/s) | Peak Die ($^\circ\text{C}$) | Thermal Violations | Mean Power (W) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HeteroSplit` + `ThermalMPC` (Novel)** | **497.78** | **60.91** | **64.00** | **16.42** | **81.87** | **0** | **9.10** |
| F1: `All-CPU-LPDDR5X-FP16` | 25600.00 | 135.42 | 135.68 | 7.38 | 78.69 | 0 | 6.99 |
| F2: `Reactive-Thermal-Trip-DVFS` | 497.78 | 66.98 | 109.04 | 14.93 | 85.05 | 2 | 9.69 |
| F3: `Naive-Sync-KV-Offload` | 497.78 | 79.39 | 82.21 | 12.60 | 81.89 | 0 | 8.72 |

- **INT4 Group-64 KV Fidelity**: `K_cos = 0.99594`, `V_cos = 0.99611`, attention `L1 err = 0.01673`, output `cos = 0.99635`.
- **Lean 4.36.0 Machine-Checked Proofs**: `9` theorems, `0` sorry, `0` custom axioms.

## Reproduction
```bash
/usr/bin/lean npu-mobile-int4-kv-offload/proofs.lean
python3 npu-mobile-int4-kv-offload/verify.py
pytest -q npu-mobile-int4-kv-offload/
```
