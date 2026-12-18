# End-to-End Full-Stack LLM Inference Simulator (`e2e-inference-stack-sim`)

> **Wave 13 (Loop 9/10) — Cross-Cutting Synthesis & Adversarial Stress Testing**  
> **Date:** 2026-12-18  
> **Verification:** `python3 e2e-inference-stack-sim/verify.py` (`PASS`, `<10s` CPU) | `pytest e2e-inference-stack-sim/tests` | `/usr/bin/lean e2e-inference-stack-sim/proofs.lean` (8 theorems, 0 `sorry`, 0 custom axioms)

---

## 1. Problem Statement & Grounded Component Composition

Isolated microkernel speedups across an LLM serving stack **do not naively multiply**. This lab synthesizes seven verified `optimisation-overload` labs into a single deterministic discrete-event + roofline rack simulator for **Llama-3.1-70B** and **DeepSeek-V3-671B-MoE** on **8× H100-SXM5** (`4.4 kW` GPU rack cap) and **8× B200-SXM** (`6.0 kW` GPU rack cap) racks across three production workloads:
1. **Short-Prompt Chat** (`512–2048` in, `256–512` out, bursty MMPP arrivals, SLO: TTFT $\le 500\text{ ms}$, TPOT $\le 25\text{ ms}$)
2. **64K–128K Long-Context RAG** (`64K–128K` in with 55% Zipf shared corpus, `128–256` out, SLO: TTFT $\le 6000\text{ ms}$, TPOT $\le 35\text{ ms}$)
3. **Diurnal Prefill/Decode Traffic Shift** (3-phase trace: `32K–64K` RAG $\to$ Chat $\to$ `1K–2K`-output Reasoning)

Every component parameter is grounded in its verified `claim.json`:
- **KV & Attention:** `mla-nsa-attention-lab` (`1,152 B/tok/layer` Absorbed MLA = `4.66×` KV cut vs GQA-8; `1,224 B/tok/layer` Hybrid MLA+NSA) & `kv-eviction-quant-lab` (`KIVI-3b+Quest` `4.21×` capacity, `95.95%` BW cut; `KIVI-2b+Quest` `5.71×`).
- **Disaggregated Serving:** `disaggregated-pd-routing` (exact two-stage layer-wise pipelined KV makespan, `100G Eth = 11 GB/s` vs `400G IB = 45 GB/s`, `0.25 s` elastic drain, transfer-vs-recompute gate).
- **Speculative Decoding:** `speculative-tree-medusa-eagle` (EAGLE-3 dynamic tree $\tau(\alpha, N)$, exact batch crossover $B^*(N)$: `B*(64) = 3.94` H100 / `3.74` B200).
- **Vocab Sampling:** `fused-topp-xgrammar` (`13.00 -> 4.46 us` @ $B=1$, `47.37 -> 8.43 us` @ $B=64$, `99.53%` 1-pass speculative grammar).
- **Energy & Power:** `dvfs-energy-pareto` (H100 `700 W` / B200 `1000 W` V-f model, $f_{\text{ridge}}(I)$, `Op-KKT-DVFS`, `Rack-PD-PowerShift`, upward $\alpha^*$ shift under DVFS).
- **3-Tier KV Storage:** `kv-tiering-cxl-nvme` (`Lookahead-CN-Belady` $\delta^* = \lceil T_{\text{fetch}}/T_{\text{layer}}\rceil$, `TierGate-KV` $p^*_{\text{reuse}} = (T_{\text{write}}+T_{\text{read}})/T_{\text{recompute}}$).

---

## 2. Novel Cross-Layer Algorithm: `OmniServe-Control`

`controller.py::solve_omniserve_control` closes the cross-layer feedback loop across four subsystems without triggering any `COMPOSITION.md` collision:
1. **Batch- & DVFS-Aware Tree Sizing $N^*(B, \alpha, f_D)$:** Evaluates $N \in \{0, 4, 8, 16, 32, 64\}$ strictly below $B^*(N)$ at ridge-clamped $f_D \ge f_{\text{ridge}}(I_D)$ to maximize goodput/Watt without SpecDec+DVFS energy inversion.
2. **SpecDec-Coupled Dynamic PD Ratio $r_{\text{PD}}^*(t)$:** Couples actual SpecDec decode acceleration $\tau(N^*)$ directly into the work ratio $r_{\text{PD}}^*(t) = W_P / (W_P + W_D^{\text{AR}}/\tau(N^*))$ with hysteresis damping ($\delta_{\text{hyst}} = 0.12$) and queue-pressure feedback, shifting lanes toward Prefill as SpecDec accelerates Decode.
3. **Rack-PD-PowerShift:** Conserves the exact rack GPU cap ($n_P P_P + n_D P_D \le P_{\text{rack}}$, `0` violations across all runs) while shifting Decode's ridge-DVFS headroom to boost Prefill frequency $f_P^*$.
4. **Coupled `TierGate-KV` + Transfer-vs-Recompute Gate:** Eliminates unproductive NVMe writes and inverted remote KV fetches.

---

## 3. Headline Quantitative Results (Seed = 42)

### A. 8× B200-SXM | DeepSeek-V3-671B-MoE — 64K–128K RAG & Diurnal Shift

| Stack Configuration | RAG p99 TTFT | RAG SLO% | RAG J/tok | RAG $/1M | Diurnal SLO% | Diurnal Goodput | Diurnal GP/W |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S0_BF16_GQA8_Coloc_Base` | `107,555 ms` | `0.0%` | `419.96` | `$63.98` | `0.0%` | `0.0 tok/s` | `0.000` |
| `S1_Plus_KV_Opt_CP512` | `7,490 ms` | `83.3%` | `23.37` | `$17.70` | `92.7%` | `5,609.4 tok/s` | `1.014` |
| `S2_Plus_Dynamic_PD` | `6,196 ms` | `97.8%` | `19.61` | `$16.28` | `94.5%` | `5,457.0 tok/s` | `0.978` |
| `S3_Plus_EAGLE3` | `6,196 ms` | `97.8%` | `16.50` | `$15.42` | `94.5%` | `6,434.7 tok/s` | `0.981` |
| `S4_Plus_Fused_Sampling` | `6,196 ms` | `97.8%` | `12.82` | `$15.24` | `96.4%` | `7,035.7 tok/s` | `1.072` |
| **`S5_OmniServe_Full_Stack`** | **`5,056 ms`** | **`100.0%`** | **`11.53`** | **`$14.88`** | **`98.8%`** | **`7,120.3 tok/s`** | **`1.404`** |
| `X1_Naive_All_On_Collision` | `125,562 ms` | `3.3%` | `20.37` | `$1,612.11` | `2.4%` | `13.2 tok/s` | `0.003` |
| `X2_SpecDec_DVFS_Inversion` | `6,196 ms` | `14.4%` | `39.09` | `$661.55` | `73.9%` | `721.9 tok/s` | `0.160` |
| `X3_Static_PD_Diurnal` | `41,654 ms` | `8.9%` | `16.51` | `$293.60` | `7.9%` | `86.1 tok/s` | `0.013` |
| `X4_Blocking_100G_GQA_NoMLA` | `40,209 ms` | `6.7%` | `21.04` | `$380.36` | `5.5%` | `55.3 tok/s` | `0.008` |
| `X5_Fixed_N64_HighBatch_B32` | `6,196 ms` | `97.8%` | `12.51` | `$15.90` | `96.4%` | `6,301.3 tok/s` | `0.881` |

### B. 8× H100-SXM5 | Llama-3.1-70B — Short-Prompt Chat

| Stack Configuration | p99 TTFT | p99 TPOT | Joint SLO% | Goodput | J/out_tok | $/1M tok | Goodput/W |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S0_BF16_GQA8_Coloc_Base` | `305.2 ms` | `16.16 ms` | `100.0%` | `3,476.8` | `1.9451` | `$1.018` | `0.854` |
| `S4_Plus_Fused_Sampling` | `282.9 ms` | `2.28 ms` | `100.0%` | `5,116.4` | `0.6517` | `$0.695` | `1.097` |
| **`S5_OmniServe_Full_Stack`** | **`323.3 ms`** | **`2.99 ms`** | **`100.0%`** | **`5,068.9`** | **`0.4278`** | **`$0.697`** | **`1.311`** |
| `X1_Naive_All_On_Collision` | `2,548.0 ms` | `143.11 ms` | `0.0%` | `0.0` | `1.3163` | `$4.295` | `0.000` |
| `X2_SpecDec_DVFS_Inversion` | `282.9 ms` | `6,798.76 ms` | `0.0%` | `0.0` | `20.6259` | `$170.643` | `0.000` |
| `X5_Fixed_N64_HighBatch_B32` | `282.9 ms` | `29.74 ms` | `77.2%` | `1,979.8` | `0.9912` | `$1.801` | `0.391` |

### C. Amdahl Sub-Additive Composition & Bottleneck Migration (64K, $B=8$)
- **8× H100 | Llama-3.1-70B:** Naive multiplicative product = **`21,031.2×`** vs. True composed speedup = **`20.74×`** (ratio `0.0010`); bottleneck migrates `kv_attn_ms -> weight_compute_ms`.
- **8× B200 | DeepSeek-V3-671B-MoE:** Naive multiplicative product = **`6,845.1×`** vs. True composed speedup = **`15.84×`** (ratio `0.0023`); bottleneck migrates across 4 stages: `kv_attn_ms -> launch_sync_ms -> sampling_ms -> tier_net_ms`.

---

## 4. Reproduction Commands

```bash
# 1. Machine-check all 8 Lean 4.36.0 core theorems (0 sorry, 0 axioms)
/usr/bin/lean e2e-inference-stack-sim/proofs.lean

# 2. Run full deterministic verification contract (<10s)
python3 e2e-inference-stack-sim/verify.py

# 3. Run unit, roofline, controller, and collision pytest suite
pytest e2e-inference-stack-sim/tests

# 4. Print full 132-configuration benchmark tables
python3 e2e-inference-stack-sim/benchmarks.py
```
