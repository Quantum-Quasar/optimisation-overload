# `rlvr-sandbox-execution-pool-sched`: High-Throughput RLVR Verifier Sandbox Pool Scheduling (`StragglerCut-SandboxPool`)

Wave 26 research lab formalizing and simulating **High-Throughput RLVR Verifier Sandbox Pool Scheduling (`StragglerCut-SandboxPool`)** for heavy-tailed code execution and formal-proof verification pools.

## Architecture Overview

`StragglerCut-SandboxPool` breaks the heavy-tail verification barrier bottleneck in synchronous RLVR (GRPO/PPO) training via three coordinated mechanisms:
1. **Complexity-Ordered LPT Front-Loading:** Uses lightweight static features (AST loop depth / tactic count) to dispatch high-variance slow jobs at $t = 0$ so they overlap with fast jobs rather than protruding past the batch barrier.
2. **Online Adaptive Quantile Timeout Sizing ($T_{\text{adapt}}$):** Tracks the empirical 99th percentile of valid completions across batches (`1.10 * q_0.99`, clipped to `[7.5s, 10.0s]`), preserving `100.0%` of slow-valid complex solutions while truncating Pareto runaway loops (`30s–180s+`).
3. **Speculative Tail-Barrier Straggler Preemption:** Once the queue drains and $\ge 90\%$ of the batch has completed, remaining in-flight stragglers holding up the GPU cluster are preempted at the conditional hazard threshold (`7.6s`).

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`)

10 pure Lean 4 core (`Init`-only, 0 `Mathlib`, 0 `sorry`, 0 custom `axiom`s) theorems verified with `/home/spark/.elan/bin/lean proofs.lean`:

| # | Theorem | Formal Guarantee |
| :--- | :--- | :--- |
| 1 | `makespan_upper_bound_under_timeout_cap` | Graham list-scheduling makespan bound $W (t_{\text{start}} + t_{\text{last}}) \le S_{\text{work}} + (W - 1) T_{\max}$. |
| 2 | `makespan_bound_strictly_tightens_with_cap` | Tighter timeout cap $T_1 < T_2$ strictly tightens the makespan bound for $W \ge 2$. |
| 3 | `worker_utilization_conservation` | Exact worker-time conservation $W M = S_{\text{busy}} + S_{\text{idle}}$ and busy-work lower bound. |
| 4 | `worker_utilization_lower_bound_bp` | Basis-point worker utilization lower bound $(10000 - \epsilon_{\text{bp}}) W M \le 10000 S_{\text{busy}}$. |
| 5 | `heavy_tail_straggler_barrier_reduction` | Exact barrier reduction $M_{\text{fifo}} - M_{\text{cut}} = T_{\text{strag}} - T_{\text{cap}} > 0$. |
| 6 | `lpt_frontloading_dominates_late_straggler` | Front-loading a slow job at $t=0$ strictly beats late FIFO dispatch. |
| 7 | `false_timeout_vs_gpu_idle_crossover` | Exact crossover where GPU-idle savings exceed expected false-timeout reward loss. |
| 8 | `preemption_benefit_monotone_in_gpu_scale` | Larger GPU cluster scale $G_1 < G_2$ strictly increases preemption benefit. |
| 9 | `adaptive_cap_preserves_valid_quantile` | Basis-point valid-job retention lower bound under adaptive quantile sizing. |
| 10 | `e2e_rlvr_step_speedup_and_gpu_util` | Lower verification makespan strictly cuts E2E RLVR step time and raises GPU utilization. |

## Verified Headline Metrics (Seed = 42, $W=32$ Workers, $N=256$ Jobs/Batch, 20 Batches = 5,120 Jobs, $T_{\text{gpu}}=12\text{s}$)

### Primary Regime: Heavy-Tail Pareto $\alpha = 1.35$
| Policy | Mean Makespan | P95 Barrier | Worker Util | False TO | Slow-Valid Ret. | GPU Util | Speedup vs FIFO-30s | Goodput (pass/s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `uncapped_fifo` | `101.42s` | `191.84s` | `27.2%` | `0.00%` | `100.0%` | `10.6%` | `0.37×` | `1.28` |
| `fifo_30s` | `37.73s` | `43.57s` | `51.1%` | `0.00%` | `100.0%` | `24.1%` | `1.00×` | `2.92` |
| `naive_2s_cut` | `8.23s` | `8.65s` | `85.2%` | **`11.51%`** | **`0.0%`** | `59.3%` | `4.59×` | `6.35` *(corrupted)* |
| **`stragglercut_pool`** | **`15.04s`** | **`17.91s`** | **`91.0%`** | **`0.28%`** | **`100.0%`** | **`44.4%`** | **`2.51×`** | **`5.35`** |

### Cross-Regime Tail Sensitivity ($\alpha \in \{1.15, 1.35, 1.75\}$)
- **Extreme tail ($\alpha = 1.15$):** `StragglerCut` = **`15.02s`** (`P95 = 17.90s`, **`2.57×`** vs. `FIFO-30s` `38.61s`, **`8.45×`** vs. `Uncapped` `126.88s`, `91.1%` worker util, `0.28%` false TO).
- **Moderate tail ($\alpha = 1.75$):** `StragglerCut` = **`15.04s`** (`P95 = 17.93s`, **`2.39×`** vs. `FIFO-30s` `35.97s`, **`4.53×`** vs. `Uncapped` `68.08s`, `91.0%` worker util, `0.28%` false TO).

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/rlvr-sandbox-execution-pool-sched
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
