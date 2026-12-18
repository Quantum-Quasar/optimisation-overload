# Mathematical Analysis & Machine-Checked Proofs (`heterogeneous-gpu-fleet-serving/`)

All 8 core theorems below are formalized and machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in `heterogeneous-gpu-fleet-serving/proofs.lean` (`lean heterogeneous-gpu-fleet-serving/proofs.lean`).

---

## 1. Non-Uniform vs. Uniform Pipeline-Parallel Layer Partitioning (`HeteroPP-DP`)

Consider a $K$-stage heterogeneous pipeline across ordered GPU tiers with per-layer execution times $c_1, \dots, c_K > 0$ (service rates $\mu_k = 1/c_k$), inter-stage activation communication + kernel overhead $\tau_k^{\text{comm}} \ge 0$, and VRAM layer caps $M_k^{\max} \ge 1$. For a model of $L$ layers ($L = 80$ for Llama-3.1-70B-FP8):

### Theorem 1 (`uniform_pp_straggler_dominance`) — Straggler Bottleneck of Uniform-PP
Under uniform partitioning ($l_k = l = L/K > 0$) across a fast stage ($c_{\text{fast}}$) and slow stage ($c_{\text{slow}} > c_{\text{fast}}$), the steady-state microbatch interval is strictly governed by the slowest stage:
$$\max(l c_{\text{fast}}, l c_{\text{slow}}) = l c_{\text{slow}}$$
wasting exactly $l(c_{\text{slow}} - c_{\text{fast}}) > 0$ time units per microbatch on the fast GPU (idle fraction $1 - c_{\text{fast}}/c_{\text{slow}}$). For `B200 + H100 + L40S` (`6000 / 2512 / 648 GB/s` effective decode BW), the fast B200 wastes **88.2%** of its cycles waiting on L40S.

### Theorem 2 (`nonuniform_pp_strict_dominance`) — Strict Dominance of Non-Uniform Rebalancing
Shifting layers off the slow stage ($l_s < l_u$) onto the fast stage ($l_f > l_u$, $l_f + l_s = 2l_u$) such that $l_f c_{\text{fast}} < l_u c_{\text{slow}}$ strictly reduces the bottleneck latency:
$$\max(l_f c_{\text{fast}}, l_s c_{\text{slow}}) < l_u c_{\text{slow}}.$$
In the continuous relaxation without communication overhead, setting $l_k^* = L \cdot \frac{\mu_k}{\sum_{j=1}^K \mu_j}$ equalizes all stage times to $T_{\text{opt}} = L / \sum_{j=1}^K \mu_j$, yielding the exact theoretical speedup over uniform splitting:
$$\frac{T_{\text{unif}}}{T_{\text{opt}}} = \frac{(L/K)/\mu_{\min}}{L / \sum_{j=1}^K \mu_j} = \frac{\bar{\mu}}{\mu_{\min}}.$$
For `B200 + H100 + L40S`, $\bar{\mu}/\mu_{\min} = 3053/648 = 4.71\times$; exact discrete `HeteroPP-DP` (53/22/5 layers) achieves **4.45×** throughput speedup (`40.893 ms -> 9.187 ms`).

### Theorem 8 (`heteropp_capacity_feasibility_monotonicity`) — Global Discrete Exactness of `HeteroPP-DP`
Define the per-stage hostable layer capacity at target bottleneck time $T$:
$$l_k(T) = \min\!\left(M_k^{\max},\, \left\lfloor \frac{T - \tau_k^{\text{comm}}}{c_k} \right\rfloor\right).$$
Because $T_1 \le T_2 \implies (T_1 - \tau_k^{\text{comm}})/c_k \le (T_2 - \tau_k^{\text{comm}})/c_k$, $l_k(T)$ is monotonically non-decreasing in $T$, and therefore $\Phi(T) = \sum_{k=1}^K l_k(T)$ is monotonically non-decreasing in $T$. Thus parametric binary search on $T$ finds the exact global discrete minimax optimum $T^* = \inf \{ T : \Phi(T) \ge L \land \forall k,\, l_k(T) \ge 1 \}$ in $O(K \log(L \max_k c_k / \varepsilon))$ time, achieving **0 optimality gap** vs. exhaustive integer enumeration.

---

## 2. Heterogeneous Disaggregated PD Specialization (`HeteroPD-MILP-Flow`)

### Theorem 3 (`hetero_pd_comparative_advantage_gain`) — Ricardo Comparative Advantage
Let Tier 1 and Tier 2 have Prefill and Decode service rates $(p_1, d_1)$ and $(p_2, d_2)$ respectively. Whenever Tier 1 holds a comparative advantage in Prefill over Tier 2,
$$\frac{p_1}{d_1} > \frac{p_2}{d_2} \iff p_1 d_2 > p_2 d_1,$$
assigning Tier 1 to Prefill and Tier 2 to Decode strictly dominates the swapped assignment with exact positive capacity surplus $p_1 d_2 - p_2 d_1 > 0$.
In our 2026 production fleet:
- **B200 / H100** have high FLOPs-to-BW ridge points (`~281–295 tok/step`) and high raw TFLOPS (`2475 / 1088` effective), holding strict comparative advantage in **64K Long-Context Prefill** (`<7s` vs `21–42s` on L40S/A100).
- **Depreciated A100-80GB (`TP=4`)** has a low FLOPs-to-BW ratio (`153 FLOPs/byte`) and the highest effective memory bandwidth per dollar (`1,390 GB/s/$` effective, `895 tok/s/$` at 50 ms TPOT SLO), holding strict comparative advantage in **Decode**.

### Theorem 4 (`slo_feasible_fleet_throughput_additivity`) — Additive Goodput & Strict Goodput-per-Dollar Gain
Combining a frontier pool $(G_1, C_1)$ with a disjoint SLO-feasible depreciated pool $(G_2, C_2)$ yields exact additive throughput $G_1 + G_2$ at hourly cost $C_1 + C_2$. Whenever the depreciated pool delivers higher goodput-per-dollar ($G_2 / C_2 > G_1 / C_1 \iff G_1 C_2 < G_2 C_1$), the combined fleet strictly improves fleet-wide goodput-per-dollar:
$$\frac{G_1 + G_2}{C_1 + C_2} > \frac{G_1}{C_1} \iff G_1(C_1 + C_2) < (G_1 + G_2)C_1.$$

### Theorem 5 (`hetero_fleet_cost_per_token_dominance`) — Cost-per-Token Dominance over Homogeneous-Only
If a heterogeneous PD fleet delivers throughput $G_{\text{het}} \ge G_{\text{hom}} > 0$ at strictly lower hourly cost $C_{\text{het}} < C_{\text{hom}}$, then cost-per-token strictly decreases:
$$\frac{C_{\text{het}}}{G_{\text{het}}} < \frac{C_{\text{hom}}}{G_{\text{hom}}} \iff C_{\text{het}} G_{\text{hom}} < C_{\text{hom}} G_{\text{het}}.$$
Empirically on mixed production traffic (Short Chat + 4K Reasoning + 64K RAG), `HeteroPD-MILP-Flow` achieves `$1.599/1M tok` vs. `$2.435/1M tok` (Homogeneous H100-Only, **-34.3%**) and `$2.179/1M tok` (Homogeneous B200-Only, **-26.6%**).

---

## 3. Formal Falsification of Routing & Interconnect Dead Ends

### Theorem 6 (`round_robin_hetero_queue_instability`) — Instability of Naive Round-Robin
Sending equal arrival rate $r$ to a fast replica ($\mu_{\text{fast}}$) and slow replica ($\mu_{\text{slow}} < \mu_{\text{fast}}$) creates a strict instability zone whenever:
$$\mu_{\text{slow}} < r \le \frac{\mu_{\text{fast}} + \mu_{\text{slow}}}{2}.$$
Even though aggregate capacity strictly covers total demand ($2r \le \mu_{\text{fast}} + \mu_{\text{slow}}$) and the fast replica has positive spare capacity ($\mu_{\text{fast}} - r > 0$), the slow replica operates at utilization $\rho_{\text{slow}} = r / \mu_{\text{slow}} > 1$, causing unbounded queue growth. In discrete-event simulation, this inflates TTFT p99 by **10.65×** (`1,692.7 ms -> 18,022.8 ms`).

### Theorem 7 (`kv_transfer_ttft_slo_violation`) — Cross-Tier KV Serialization Barrier
For a prompt of length $S$ with KV footprint $V_{\text{KV}}(S)$ transferred from prefill tier $t_P$ to decode tier $t_D$ over bottleneck NIC bandwidth $B_{\text{link}} = \min(B_{t_P}, B_{t_D})$, blocking transfer adds $t_{\text{KV}} = V_{\text{KV}}(S)/B_{\text{link}} + \tau_{\text{setup}}$. Whenever
$$t_{\text{prefill}} + t_{\text{KV}} > \text{SLO}_{\text{TTFT}},$$
every link-oblivious cross-tier dispatch strictly violates TTFT SLO even at zero queueing wait ($t_{\text{wait}} = 0$). Under BF16 KV at 16K context over 100G Eth (`11.5 GB/s`), blocking transfers add `~460 ms` + NIC serialization queueing, collapsing SLO from `81.1%` (`KVFlow-Router` pipelined 400G IB) down to `37.1%`.

---

## 4. Operating Regimes & `breaks_at` Boundaries

- **`HeteroPP-DP` breaks_at**: When the fastest GPU lacks sufficient VRAM to hold its proportional share $l_k^* = L \cdot \mu_k / \sum_j \mu_j$ (forcing $l_k = M_k^{\max}$ and pushing overflow layers back onto slower stages), or when $K$ stages cross ultra-low-bandwidth WAN links where activation latency $\tau_k^{\text{comm}}$ dominates compute.
- **`HeteroPD-MILP-Flow` breaks_at**: When TPOT SLO is tighter than the base weight-read latency of depreciated tiers (e.g., `TPOT SLO < 28 ms` on `A100 TP=2` for 70B FP8 forces either `A100 TP=4` or frontier `B200/H100` decode), or when inter-tier NIC bandwidth falls below `100G Eth` without layer-wise KV pipelining on `>=16K` BF16 KV prompts.
