# Ledger: End-to-End Full-Stack LLM Inference Synthesis (`e2e-inference-stack-sim`)
- **Directory:** `e2e-inference-stack-sim/`
- **Audit Section(s):** `Cross-Cutting Synthesis (Full-Stack LLM Inference: MLA+NSA / KIVI+Quest × Disaggregated PD × EAGLE-3 × Fused Top-p/XGrammar × Op-KKT-DVFS & Rack-PD-PowerShift × KV Tiering)`
- **Verification Contract:** `python3 e2e-inference-stack-sim/verify.py` (`PASS` — 8 Lean 4.36.0 core theorems in `proofs.lean` + 132-config deterministic sweep + 10 pytest tests in `tests/test_e2e_stack.py` + canonical `claim.json` v1)
- **Last Updated:** Loop 9/10 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`OmniServe-Control` Full Stack (`S5_OmniServe_Full_Stack`)** | `[PROMISING]` | **B200 671B-MoE 64K–128K RAG:** `0.0% -> 100.0%` Joint SLO, `36.4×` lower J/tok (`419.96 -> 11.53`), `4.31×` cheaper (`$63.98 -> $14.88/1M`), `0.0 GB` NVMe writes vs `2,040 GB`. **B200 671B-MoE Diurnal:** `0.0% -> 98.8%` SLO, `7,120.3 tok/s`, `1.404 GP/W` (`+31.0%` vs S4). **H100 70B Short Chat:** `100.0%` SLO, `-78.0%` J/tok (`1.945 -> 0.428`), `+53.5%` GP/W (`0.854 -> 1.311`); `0` rack power-cap violations across all 12 scenarios | Exact deterministic sim + Lean 4 verified | Requires coupling SpecDec $\tau(N^*)$ into $r_{\text{PD}}^*(t)$, clamping $f_D \ge f_{\text{ridge}}(I_D)$, and respecting $B \le B^*(N)$ |
| **Amdahl Sub-Additive Composition & Bottleneck-Migration Auditor (`analyze_stack_composition`)** | `[PROMISING]` | Proves naive multiplicative speedup overpredicts true composed speedup by **`432×–1,014×`** (H100 70B 64K $B=8$: `21,031.2×` naive vs `20.74×` true, ratio `0.0010`; B200 671B-MoE: `6,845.1×` naive vs `15.84×` true, ratio `0.0023`); tracks 4-stage migration `kv_attn -> launch_sync -> sampling -> tier_net` | Exact analytical + Lean 4 verified | Applies whenever sequential stages share an unaccelerated or migrating residual floor |
| **Honest SpecDec-vs-DVFS Energy Crossover Audit (`compute_exact_specdec_dvfs_alpha_star`)** | `[PROMISING]` | Comparing SpecDec against ridge-DVFS AR shifts $\alpha^*_{\text{energy}}$ upward by **`+0.2472`** on H100 (`0.4205 -> 0.6677`) and **`+0.2323`** on B200 (`0.4393 -> 0.6715`) at $B=16, N=16$, saturating to `0.990` at $B \ge 32$ | Exact (`<1e-12` bisection + Lean 4 verified) | Speculative verification raises arithmetic intensity $(N+1)\times$, eroding memory-bound DVFS slack |
| **`X1`: Naive "Turn Everything On" Stack (Fixed $N=64$ + Static 4:4 PD + Static 350W/500W Cap + Blocking 100G + Unfiltered NVMe)** | `[NOT PROMISING]` | Collapses H100 70B Joint SLO to **`0.0%`** across all 3 workloads (`TTFT p99 = 2,548 ms` chat / `784s` RAG) and B200 671B-MoE to **`2.4%–3.3%`** (`$371.9–$1,612.1/1M` vs `$0.69–$14.88` OmniServe) | Exact deterministic sim | Uncoordinated stacking triggers 4 simultaneous collisions (C11, C12, power-cap prefill starvation, NVMe spill) |
| **`X2`: High-$N$ SpecDec + Aggressive DVFS Underclocking Below $f_{\text{ridge}}$** | `[NOT PROMISING]` | Triggers catastrophic energy inversion & TPOT blowup: H100 70B Short Chat J/tok explodes **`48.2×`** (`0.428 -> 20.63 J/tok`, `0.0%` SLO, `TPOT p99 = 6,799 ms`); B200 671B-MoE RAG J/tok inverts **`3.39×`** (`11.53 -> 39.09 J/tok`, `14.4%` SLO) | Exact deterministic sim + Lean 4 verified | Crossing below $f_{\text{ridge}}(I_{\text{SD}})$ while verifying $N=64$ draft tokens at $B \ge 32$ turns decode compute-bound |
| **`X3`: Static 4:4 PD Disaggregation Under Diurnal Traffic Shift** | `[NOT PROMISING]` | Collapses Diurnal Joint SLO to **`1.8%`** on H100 70B (`4.5 tok/s` vs `1,290.7` OmniServe) and **`7.9%`** on B200 671B-MoE (`86.1 tok/s` vs `7,120.3` OmniServe — **`82.7×`** goodput collapse) | Exact deterministic sim + Lean 4 verified | Optimal prefill ratio $r^*(t)$ swings from RAG (`~0.85`) to Reasoning (`~0.15`), stranding fixed 4:4 pools |
| **`X4`: Blocking 100G Eth GQA-8 KV Transfer Without MLA** | `[NOT PROMISING]` | Collapses 64K–128K RAG Joint SLO to **`3.3%`** on H100 70B (`TTFT p99 = 61.7s`, `1,132 GB` NVMe writes) and **`6.7%`** on B200 671B (`TTFT p99 = 40.2s` vs `5.06s` OmniServe) | Exact deterministic sim | Uncompressed GQA-8 BF16 (`320 KiB/tok`) serializes multi-GB KV over 11 GB/s 100G Eth |
| **`X5`: Large Fixed $N=64$ SpecDec Tree at High Batch ($B \ge 32$)** | `[NOT PROMISING]` | Regresses H100 70B Short Chat `TPOT p99` **`13.0×`** (`2.28 -> 29.74 ms`), cuts goodput **`-61.3%`** (`5,116 -> 1,980 tok/s`), and inflates J/tok **`+52.1%`** (`0.652 -> 0.991`) | Exact deterministic sim | Exceeds hardware crossover $B^*(64) = 3.74\text{--}3.94$, saturating Tensor Core verification |

## Reusable Verified Primitives (For Other Problems)
- **`OmniServe-Control` Closed-Form Joint Stack Controller (`e2e-inference-stack-sim/controller.py::solve_omniserve_control`)**: Jointly optimizes `(n_P, n_D, N_tree*, f_P*, f_D*, p*_reuse)` with SpecDec-coupled PD ratio $r_{\text{PD}}^*(t) = W_P / (W_P + W_D^{\text{AR}}/\tau(N^*))$, ridge-clamped Decode DVFS, and exact rack power-cap conservation (`0` violations).
- **`Bottleneck-Migration Amdahl Auditor` (`e2e-inference-stack-sim/controller.py::analyze_stack_composition`)**: Decomposes any decode step into 5 physical stages (`weight_compute`, `kv_attn`, `sampling`, `tier_net`, `launch_sync`), reporting exact Amdahl sub-additive ratio vs. naive multiplicative product and stage migration path.
- **Exact SpecDec-vs-DVFS Energy Break-Even Solver (`e2e-inference-stack-sim/controller.py::compute_exact_specdec_dvfs_alpha_star`)**: `<1e-12` bisection root quantifying the exact upward shift in $\alpha^*_{\text{energy}}$ when comparing SpecDec against ridge-DVFS autoregressive decode.
- **Machine-Checked Lean 4 Proof Suite (`e2e-inference-stack-sim/proofs.lean`)**: 8 pure Lean 4.36.0 core theorems (`amdahl_subadditive_composition`, `multi_stage_subadditive_bound`, `bottleneck_migration_dominance`, `rack_pd_power_conservation_general`, `rack_pd_powershift_prefill_headroom_gain`, `specdec_dvfs_energy_inversion_deadzone`, `joint_slo_monotonicity`, `diurnal_static_pd_stranding_bound`) with zero Mathlib, zero `sorry`, and zero custom axioms.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Naive "turn everything on" full-stack deployment (`X1`: Fixed $N=64$ EAGLE-3 + Static 4:4 PD + Static 350W/500W GPU cap + Blocking 100G Eth + Unfiltered NVMe writes).
  - **`breaks_at`:** Joint SLO collapses to `0.0%` on 8× H100 70B across all 3 workloads (`TTFT p99 = 2,548 ms` chat / `784 s` RAG) and `2.4%–3.3%` on 8× B200 671B-MoE Diurnal/RAG (`$371.9–$1,612.1/1M` tok vs `$0.69–$14.88` OmniServe).
  - **`salvage`:** Every individual component remains valuable once coordinated by `OmniServe-Control`'s collision guardrails (`S5` recovers `98.8%–100.0%` SLO).
  - **`closeness`:** Never safe without dynamic PD rebalancing, ridge-clamped PowerShift DVFS, batch-adaptive $N^*(B)$, and pipelined 400G/MLA KV transfer.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Stacking high-$N$ SpecDec ($N=64$) with aggressive Decode SM underclocking (`f_D = 345 MHz < f_ridge`) at high batch ($B \ge 32$, $\alpha = 0.58$) (`X2`).
  - **`breaks_at`:** Below $f_{\text{ridge}}(I_{\text{SD}})$ at $B \ge 32$, verification turns heavily compute-bound: H100 70B Short Chat energy inverts **`48.2×`** (`0.428 -> 20.63 J/tok`, `0.0%` SLO, `TPOT p99 = 6,799 ms`); B200 671B-MoE RAG energy inverts **`3.39×`** (`11.53 -> 39.09 J/tok`, `14.4%` SLO). Even at ridge frequency, honest DVFS-AR comparison shifts $\alpha^*_{\text{energy}}$ up by `+0.232` to `+0.247` at $B=16, N=16$ and to `0.990` at $B \ge 32$.
  - **`salvage`:** `compute_exact_specdec_dvfs_alpha_star` and `f_D >= f_ridge(I_D)` clamping eliminate energy inversion completely.
  - **`closeness`:** SpecDec+DVFS wins simultaneously only at low batch ($B \le 8\text{--}16$), high acceptance ($\alpha > \alpha^*_{\text{DVFS}}$), and strict ridge-clamping.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Static 4:4 Prefill/Decode disaggregation under 3-phase Diurnal Traffic Shift (`X3`).
  - **`breaks_at`:** Diurnal shift swings optimal prefill share $r^*(t)$ from `~0.85` (32K–64K RAG) to `~0.15` (Long-Output Reasoning): Static 4:4 collapses SLO to `1.8%` on H100 70B (`4.5 tok/s` vs `1,290.7` OmniServe) and `7.9%` on B200 671B-MoE (`86.1` vs `7,120.3 tok/s`, **`82.7×`** goodput loss).
  - **`salvage`:** Pure decode isolation and the static stranding bound $\eta(r, r^*) = \min(r/r^*, (1-r)/(1-r^*))$ directly guide `OmniServe-Control`'s hysteresis-damped elastic PD controller.
  - **`closeness`:** Holds only for stationary single-regime workloads; fixed by SpecDec-coupled Dynamic PD (`98.8%` SLO on B200 671B-MoE).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Blocking KV-cache transfer over 100 Gbps Ethernet (`11 GB/s`) with uncompressed GQA-8 BF16 (`320 KiB/tok`) without MLA (`X4`).
  - **`breaks_at`:** At 64K–128K RAG, GQA-8 BF16 KV reaches `21–42 GB/req`, serializing `2–4 s` per stream on 100G Eth and collapsing Joint SLO to `3.3%` (H100 70B, `TTFT p99 = 61.7 s`, `1,132 GB` NVMe spill) and `6.7%` (B200 671B, `TTFT p99 = 40.2 s` vs `5.06 s` OmniServe).
  - **`salvage`:** Disaggregated decode isolation stays intact (`TPOT p99` remains low once KV arrives).
  - **`closeness`:** Revived by MLA (`4.66×` KV cut) + layer-wise pipelining + 400G IB (`100.0%` B200 RAG SLO).

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Deploying a large fixed $N=64$ EAGLE-3 draft tree at high decode batch size $B \ge 32$ (`X5`).
  - **`breaks_at`:** Violates hardware batch crossover $B^*(64) = 3.94$ (H100) / `3.74` (B200): regresses H100 70B Short Chat `TPOT p99` **`13.0×`** (`2.28 -> 29.74 ms`), cuts goodput **`-61.3%`** (`5,116 -> 1,980 tok/s`), and inflates J/tok **`+52.1%`** (`0.652 -> 0.991`).
  - **`salvage`:** Batch-adaptive tree shrinking $N^*(B) \in \{64, 16, 8, 4, 0\}$ preserves full low-batch speedup (`~4.9×` at $B \le 4$) with zero high-batch regression.
  - **`closeness`:** Large $N=64$ trees only win for $B \le 4$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `OmniServe-Control` to **heterogeneous multi-rack pods** (e.g., B200 Prefill racks + H100/H200 Decode racks sharing a datacenter-level power envelope and CXL 3.0 pooled KV fabric).
- [ ] Couple online token-level acceptance predictor $\hat{\alpha}(x)$ into `solve_omniserve_control` for bimodal code/creative workloads.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Synthesis (Full-Stack LLM Inference):** `[Empirical Note — Promising]` End-to-end 8× H100 & 8× B200 discrete-event + roofline synthesis (`e2e-inference-stack-sim/`, `verify.py` PASS, 8 Lean 4.36.0 core theorems in `proofs.lean`) establishes: (1) Isolated component speedups compose **sub-additively** under Amdahl's law (`6,845×–21,031×` naive multiplicative product vs. `15.84×–21.36×` true 64K decode speedup, migrating bottlenecks `kv_attn -> launch_sync -> sampling -> tier_net`); (2) **`OmniServe-Control`** (SpecDec-coupled Dynamic PD + `Rack-PD-PowerShift` + ridge-clamped DVFS + batch-adaptive EAGLE-3 + `TierGate-KV`) achieves **`100.0%` Joint SLO** on B200 671B-MoE 64K–128K RAG (`36.4×` lower J/tok, `4.31×` lower $/1M tok, `0 GB` NVMe writes), **`98.8%` SLO** on Diurnal Shift (`+31.0%` GP/W vs uncoordinated S4), and **`-78.0%` J/tok** on H100 70B Short Chat with `0` rack power-cap violations.
- **Cross-Cutting Synthesis (Destructive Collisions Falsified):** `[Empirical Note — Not Promising / Falsified]` Five uncoordinated full-stack collisions verified to fail catastrophically: naive "turn everything on" (`0.0%–3.3%` SLO), high-$N$ SpecDec + DVFS underclocking below $f_{\text{ridge}}$ (`3.39×–48.2×` energy inversion, $\alpha^*$ shifts `+0.23–0.25` vs DVFS-AR), static 4:4 PD under diurnal shift (`1.8%–7.9%` SLO, `82.7×` goodput collapse), blocking 100G Eth GQA-8 transfer without MLA (`3.3%–6.7%` RAG SLO), and fixed $N=64$ SpecDec at $B \ge 32$ (`13.0×` TPOT regression, `-61.3%` goodput).
