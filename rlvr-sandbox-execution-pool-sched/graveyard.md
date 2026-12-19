# Falsification Graveyard — `rlvr-sandbox-execution-pool-sched`

Rejected naive designs and quantitative failure modes observed during Wave 26 exploration. Do not repeat without changing the exact `breaks_at` mechanism.

## 1. Uncapped Execution (FIFO Queue, No Timeout)
- **`kind`:** `known_barrier`
- **`strategy`:** Run every code/proof verification rollout to natural completion (bounded only by container watchdog `180s`) so zero valid passes are ever falsely timed out (`0.00%` false-timeout rate).
- **`breaks_at`:** Heavy-tailed Pareto runaway loops / tactic blowups (`8%` of jobs, $\alpha \in \{1.15, 1.35, 1.75\}$) dominate the batch barrier: at $\alpha = 1.35$ (`W=32, N=256`), mean makespan explodes to **`101.42s`** (P95 **`191.84s`**), collapsing sandbox pool utilization to **`27.2%`** and GPU cluster utilization to **`10.6%`** (`1.28 pass/s` goodput; **`0.37×`** slower than FIFO-30s). At $\alpha = 1.15$, mean makespan hits **`126.88s`** and GPU utilization collapses to **`8.6%`**.
- **`salvage`:** Useful only as an offline ground-truth oracle for measuring exact false-timeout rates.
- **`closeness`:** Unusable in synchronous RLVR training without an adaptive timeout cap $T_{\text{adapt}}$ and straggler preemption.

## 2. FIFO Static 30s Timeout (Standard Production Pool Baseline)
- **`kind`:** `known_barrier`
- **`strategy`:** Cap every container at a generous static `30.0s` timeout and dispatch jobs in arrival (FIFO) order.
- **`breaks_at`:** Even with a `30s` cap, FIFO dispatches runaway jobs uniformly across the batch—including near the end of the queue—creating a guaranteed `30s+` tail barrier on nearly every batch: at $\alpha = 1.35$, mean makespan is **`37.73s`** (P95 **`43.57s`**), sandbox worker utilization drops to **`51.1%`** (nearly half of CPU workers sit idle waiting on 1–2 late stragglers!), and GPU utilization stalls at **`24.1%`** (`2.92 pass/s` goodput).
- **`salvage`:** Preserves `100.0%` of slow-valid complex solutions (`0.00%` false timeout).
- **`closeness`:** Replaced by `StragglerCut-SandboxPool` (LPT front-loading + adaptive `~8.5s` quantile cap + speculative tail preemption), which cuts mean makespan **`2.51×`** (`37.73s` $\to$ `15.04s`), P95 **`2.43×`** (`43.57s` $\to$ `17.91s`), lifts worker util to **`91.0%`**, and lifts GPU util to **`44.4%`** with only `0.28%` false timeouts.

## 3. Naive 2s Hard-Cut (Aggressive Static Timeout)
- **`kind`:** `counterexample` / `regime_inversion`
- **`strategy`:** Slash batch barrier latency by enforcing an aggressive static `2.0s` timeout on all verification jobs.
- **`breaks_at`:** Achieves fast makespan (`8.23s`), **but kills `100.0%` of all slow-valid complex solutions (`0.0%` slow-valid retention)** and creates an **`11.51%` overall false-timeout rate** across all ground-truth passing rollouts—systematically zeroing out rewards on multi-step DP/graph algorithms and deep Lean proofs and collapsing GRPO policy quality on hard reasoning problems.
- **`salvage`:** Demonstrates the lower bound on fast-path verification latency (`~8s`).
- **`closeness`:** Revives only by raising the cap to the online `99th` percentile of valid completions (`T_adapt ≈ 8.2–8.5s`) and pairing it with LPT front-loading so slow-valid jobs finish inside the parallel compute window (`100.0%` slow-valid retention, `0.28%` overall false-timeout rate).

## 4. Tight 96th-Percentile Adaptive Quantile Cap Without Slow-Tail Margin
- **`kind`:** `false_step`
- **`strategy`:** Set online adaptive timeout to `1.15 * q_0.96(valid_runtimes)` across all completed valid jobs.
- **`breaks_at`:** Because `~80%` of jobs are fast (`< 1.95s`) and `~12%` are slow-valid (`2.2s–7.8s`), the 96th percentile of the combined mixture lands at `~4.8s` (midway through the slow-valid distribution), yielding `cur_cap ≈ 5.5s` and spiking false timeouts to **`4.55%`** (`16×` worse than `q_0.99 * 1.10`).
- **`salvage`:** The online quantile-tracking framework itself is sound and converges within 1–2 batches.
- **`closeness`:** Fixed by using `q_0.99 * 1.10` (clipped to `[7.5s, 10.0s]`), dropping false timeouts from **`4.55%` $\to$ `0.28%`** while preserving **`100.0%`** of slow-valid complex solutions.
