# Agentic Tool-Graph Critical-Path Scheduling, Speculative Prefetch, Semantic Caching & Retry Backoff Bounds

- **Audit Section:** Section 4.13
- **Verification Command:** `python3 tool-graph-parallel-sched/verify.py && pytest -q tool-graph-parallel-sched/tests/test_suite.py`
- **Status:** `PASS` (30 verified claims in ~0.36s; 9 pytest checks in ~0.24s)

## Architecture

- `workloads.py`: Deterministic seeded latency samplers (`deterministic`, `lognormal`, shifted `pareto`/Lomax heavy-tail, `correlated_burst` Gilbert-Elliott) and DAG builders for `chain`, asymmetric `fan_out_map_reduce`, `diamond`, and `conditional_branch` topologies.
- `scheduler.py`: Discrete-event DAG scheduler comparing `sequential_react`, `static_llmcompiler_fifo`, and `cp_heft` (HEFT upward-rank critical-path priority) under concurrency caps $C$ and token-bucket rate limits $R$; multi-request queueing simulator for `no_spec`, `blind_spec`, and `gated_spec`; closed-form Graham bounds, asymmetric fan-out FIFO vs. CP-HEFT makespan, exact break-even prefetch confidence $p^*$, and queue stability threshold $p_{\text{stab}}(\rho)$.
- `semantic_cache.py`: Zipfian hypersphere embedding workload generator with paraphrase noise, cluster near-neighbors, and Poisson state mutations; evaluates `no_cache`, `exact_ttl`, and cosine-threshold sweeps $\theta \in [0.78, 0.95]$; verifies the cascading DAG silent-error law $P_{\text{DAG-err}} = 1 - (1 - \epsilon)^M$.
- `retry_hedging.py`: Discrete-time transient 429/503 outage simulator with overload goodput degradation $g(u) = \max(0, 1 - c(u-1))$; closed-form metastable retry-storm fixed-point solver; retry-budget stability proof $u_{\max} = (1+b)\rho_0 < 1$; tail-at-scale $p_{95}$ hedged-request simulator and exact survival function $S_{\text{hedged}}(t) = S(t) S(t - t_{\text{hedge}})$.
- `verify.py`: Deterministic end-to-end verifier checking all 30 metrics in `claim.json`.
- `tests/test_suite.py`: Pytest unit and analytical-vs-empirical parity tests.

## Core Analytical Bounds & Verified Results

1. **Critical-Path (CP-HEFT) vs. ReAct & Naive FIFO**
   - On an asymmetric fan-out map-reduce DAG ($k=6$ short 100 ms tools placed ahead of 1 slow 600 ms straggler, $C=3$, 200 ms LLM plan/reduce): `sequential_react` = `1600 ms`, `static_llmcompiler_fifo` = `1200 ms`, `cp_heft` = `1000 ms` (**1.60x** vs. ReAct, **1.20x** end-to-end / **1.333x** tool-stage vs. FIFO, exact match to closed-form bound).
   - On a stochastic heavy-tail Pareto diamond DAG ($C=2$, 500 trials): `cp_heft` achieves **1.23x** speedup over ReAct and dominates FIFO on both mean and $p_{99}$ using only expected upward ranks.
2. **Confidence- & Headroom-Gated Speculative Tool Prefetch**
   - Exact break-even confidence balancing overlap savings $\Delta T_{\text{hit}}$, API cost $c_{\text{tool}}$, latency value $\lambda$, and contention delay $D_{\text{contend}}$:
     $$p^* = \frac{c_{\text{tool}} + \lambda D_{\text{contend}}}{\lambda \Delta T_{\text{hit}} + c_{\text{tool}} + \lambda D_{\text{contend}}}$$
   - Exact rate-limited queue stability boundary under base utilization $\rho = \lambda_0 / R$:
     $$p > p_{\text{stab}}(\rho) = \max\left(0,\, 2 - \frac{1}{\rho}\right)$$
   - At $\rho = 0.40, p = 0.85 \ge p^* = 0.3636$: `gated_spec` delivers **1.44x** mean latency speedup (`984.9 ms -> 686.1 ms`) and positive net utility (`+$0.0268/req`).
   - Under tight rate-limit caps ($\rho = 0.85, p = 0.60 < p_{\text{stab}} = 0.8235$): `blind_spec` pushes $\rho_{\text{eff}} = 1.188 > 1$, causing a **14.78x** mean (**16.17x** $p_{99}$) queue blowup, whereas `gated_spec` cleanly abstains.
3. **Semantic Tool-Result Caching & Cascading Error Law**
   - Across an $M$-tool DAG with per-call false-positive/staleness error $\epsilon(\theta)$, end-to-end silent failure compounds as $P_{\text{DAG-err}} = 1 - (1 - \epsilon)^M$.
   - Tuned `semantic_0.92` + TTL achieves **84.3% hit rate** (+20.7 pp over `exact_ttl` at 63.6%), **1.5% DAG error**, **5.66x** mean tool speedup, and **2.80x** effective DAG speedup (vs. **1.94x** for `exact_ttl`).
   - Loose `semantic_0.78` reaches 91.7% apparent hit rate but **23.3% FP collisions**, compounding to **78.0% empirical DAG failure** (analytical 80.0%) and a **1.30x net latency regression** vs. no cache once rework is included.
4. **Metastable Retry Storms, Retry Budgets & Tail-at-Scale Hedging**
   - Under overload goodput degradation $g(u) = \max(0, 1 - c(u-1))$ ($\rho_0 = 0.75, K = 5, c = 0.40$), exact fixed-point analysis reveals an unstable tipping point at $u_{\text{crit}} = 1.691$ and a total-collapse metastable storm at $u^* = 4.50$ ($g = 0$).
   - After a 4 s transient 429/503 outage, both `fixed_unjittered` (`post_g = 0.010`) and unbudgeted `exp_backoff_full_jitter` (`post_g = 0.025`) remain permanently trapped in the storm. Adding a strict retry budget $b = 0.15$ bounds $u_{\max} = (1+b)\rho_0 = 0.8625 < 1$, mathematically eliminating the metastable equilibrium (`post_g = 0.732`, `93.2%` overall success).
   - Budgeted tail-at-scale `hedged_p95` on Pareto ($\alpha = 1.8$) tools cuts $p_{99}$ latency **2.13x** (`1549.1 ms -> 726.3 ms`, matching analytical `727.1 ms` within 0.1%) at only **+5.13%** extra load.
