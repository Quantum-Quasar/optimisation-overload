# End-to-End Edge NPU Quantized Inference Simulator (`EdgeNPU-QuantSpecSim`)

End-to-end physics simulator and formal Lean 4 verification suite composing **LPDDR5X bandwidth roofline**, **W4A8/NVFP4 weight quantization**, **INT4 KV-cache compression**, **speculative small-draft verification**, and a **first-order RC thermal DVFS clock governor** across mobile/edge unified-memory NPUs (`8–32 GB`, `5–15 W` TDP).

## Technical Overview

Mobile and edge NPU LLM inference is jointly constrained by three interacting walls:
1. **Unified Memory Capacity (`8–32 GB`):** OS + weights + KV cache + draft model must fit without OOM; at `16K` context on `8 GB` smartphones, `W4A8 + FP16-KV` OOMs while `NVFP4 + INT4-KV` fits cleanly.
2. **LPDDR5X Bandwidth Roofline (`76.8–136.5 GB/s`):** Autoregressive decode reads the entire weight matrix once per token. Speculative small-draft verification (`gamma=4`, `alpha=0.78`, $\tau = 3.23$ accepted tokens/step) amortizes the LPDDR5X weight read by `~3x`.
3. **Thermal TDP Envelope (`5–15 W`):** Under a first-order RC thermal model ($C_{\text{th}} \dot{T} = P - (T - T_{\text{amb}})/R_{\text{th}}$), burst power hits `T_max = 85 C` within `25–90s`. An **adaptive DVFS governor** ($P_{\text{dyn}} \propto f^{2.1}$) preserves `72%–91%` of burst tok/s at steady state, strictly dominating naive burst-and-hard-throttle duty cycling (`45%–72%`).

## Lean 4 Theorem Inventory (`proofs.lean`)

Verified with pure Lean 4 `Init` only (0 external libraries, 0 `sorry`, 0 custom axioms):

1. `unified_memory_feasibility_conservation` — Exact unified-memory sum and headroom conservation.
2. `lpddr5x_bandwidth_roofline_latency_lower_bound` — Roofline step latency obeys `bytes ≤ max(tComp, tMem) * bw`.
3. `quantization_weight_bytes_strict_reduction` — Lowering weight bitwidth strictly reduces LPDDR5X weight traffic.
4. `kv_compression_linear_context_scaling_bound` — Lowering KV bitwidth strictly reduces KV footprint across context length $L$.
5. `speculative_weight_amortization_dominance` — For $\tau \ge 2$ accepted tokens, amortized traffic `B_W + extra < tau * B_W`.
6. `thermal_steady_state_throttling_bound` — Burst power exceeding TDP strictly overshoots $T_{\max}$, forcing throttling.
7. `thermal_governor_safety_invariant` — Capping sustained power `P_gov ≤ P_tdp` guarantees $T_{\text{ss}} \le T_{\max}$.
8. `joules_per_token_energy_efficiency_dominance` — Higher sustained tok/s at equal or lower power strictly lowers Joules/token (`P1 * TPS2 < P2 * TPS1`).
9. `pareto_dominance_edge_config` — Multi-objective Pareto dominance certificate across memory, Joules/token, and perplexity.

## Verified Benchmark Metrics (`sim.py`, `7.5B` LLM, `ctx=8K`, `FP16 PPL=5.45`)

| Edge SoC | Configuration | Mem (GB) | Burst → Sust. tok/s | $t_{\text{throttle}}$ | J/tok | Est. PPL ($\Delta$) |
|---|---|---:|---:|---:|---:|---:|
| **Mobile-8GB-5W** | FP16 / W8A8 (AR) | OOM | — | — | — | — |
| *(76.8 GB/s, 5 W)* | W4A8 + FP16-KV (AR) | 7.13 | 12.1 → 9.4 (77%) | 34.3 s | 0.533 | 5.67 (+0.22) |
| | **NVFP4 + INT4-KV + Spec(g=4) [Ours]** | **6.80** | **35.9 → 26.0 (72%)** | **28.2 s** | **0.192** | **5.60 (+0.15)** |
| | NVFP4 + INT4-KV + NaiveThrottle | 6.80 | 35.9 → 16.0 (45%) | 28.2 s | 0.312 | 5.60 (+0.15) |
| | NVFP4 + INT4-KV + OverSpec(g=8) | 6.80 | 28.4 → 11.4 (40%) | 24.7 s | 0.437 | 5.60 (+0.15) |
| | W2A8 + INT2-KV (Collapsed) | 4.71 | 40.8 → 26.6 (65%) | 21.2 s | 0.188 | 10.28 (+4.83) |
| **Tablet-16GB-10W** | W8A8 + FP16-KV (AR) | 11.31 | 9.7 → 9.4 (97%) | 117.2 s | 1.067 | 5.49 (+0.04) |
| *(102.4 GB/s, 10 W)* | W4A8 + FP16-KV (AR) | 7.93 | 16.6 → 15.4 (93%) | 82.3 s | 0.651 | 5.67 (+0.22) |
| | **NVFP4 + INT4-KV + Spec(g=4) [Ours]** | **7.60** | **49.1 → 42.6 (87%)** | **60.1 s** | **0.235** | **5.60 (+0.15)** |
| | NVFP4 + INT4-KV + NaiveThrottle | 7.60 | 49.1 → 32.0 (65%) | 60.1 s | 0.312 | 5.60 (+0.15) |
| **EdgePC-32GB-15W** | FP16 + FP16-KV (AR) | 19.19 | 7.1 → 7.1 (100%) | $\infty$ | 1.968 | 5.45 (+0.00) |
| *(136.5 GB/s, 15 W)* | W4A8 + FP16-KV (AR) | 8.93 | 22.7 → 21.9 (97%) | 141.2 s | 0.684 | 5.67 (+0.22) |
| | **NVFP4 + INT4-KV + Spec(g=4) [Ours]** | **8.60** | **67.0 → 60.8 (91%)** | **90.7 s** | **0.247** | **5.60 (+0.15)** |
| | NVFP4 + INT4-KV + NaiveThrottle | 8.60 | 67.0 → 48.0 (72%) | 90.7 s | 0.312 | 5.60 (+0.15) |

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
