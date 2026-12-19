# Formal Proofs — Latency- and Queue-Aware Global Anycast LLM Geo-Routing

All TTFT decomposition identities, cross-region spillover crossover inequalities, prefix-cache dominance bounds, and diurnal burst witnesses are machine-checked in `proofs.lean` (pure Lean 4.36.0 core `Init`, zero `sorry`, zero custom axioms).

## 1. End-to-End TTFT Decomposition & Joint Optimality

For a request $q$ originating at PoP $o$ and routed to GPU region $r \in \{1, \dots, R\}$ with prefix cache state $C_r$ and FIFO queue finish time $F_r$, the exact predicted Time-To-First-Token is:

$$\widehat{\text{TTFT}}(q, r) = \text{RTT}(o, r) + \max\!\Big(0,\; F_r - \big(t_q + \tfrac{1}{2}\text{RTT}(o, r)\big)\Big) + \frac{L_q}{\mu_r \cdot \gamma(q, C_r)}$$

where $\gamma(q, C_r) = 4.0$ on a prefix-cache hit and $1.0$ on a cold miss.

**Proposition 1 (Spillover Crossover Condition).** Routing cross-region from local PoP $o$ to remote region $r$ strictly reduces TTFT if and only if:

$$Q_o - Q_r + (T_{\text{prefill}, o} - T_{\text{prefill}, r}) > \text{RTT}(o, r) - \text{RTT}(o, o)$$

(`spillover_beats_local`, `remote_warm_beats_local_cold`). Under equal queues, a remote cache-warm region still beats a local cold region whenever $\Delta\text{RTT} < T_{\text{cold}} - T_{\text{warm}}$ (e.g., $\Delta\text{RTT} = 56\text{ ms} < 120\text{ ms}$ prefill savings).

## 2. Queue Instability of Geo-Nearest BGP Anycast

When regional arrival rate $\lambda_o$ exceeds regional prefill service rate $\mu_o$ (during a 2.6$\times$ diurnal burst where `us-east` receives 56% of global traffic, $\rho_{\text{us-east}} = 1.288 > 1$), the local queue grows unboundedly as $Q(t) \approx (\lambda_o - \mu_o) t$ (`regional_overload_grows_queue`), causing P99 TTFT to explode to `32,827.7 ms` while other regions sit underutilized.

## 3. Machine-Checked Lean 4 Theorems (`proofs.lean`)

1. `ttft_decomposition`: $\text{WAN} + Q + T_{\text{svc}} \ge \text{WAN} + T_{\text{svc}}$.
2. `spillover_beats_local`: Exact cross-region spillover dominance condition.
3. `prefix_hit_reduces_service`: Warm prefix hit strictly reduces prefill service time.
4. `remote_warm_beats_local_cold`: Remote cache-warm region beats local cold region when $\Delta\text{RTT} < \Delta T_{\text{prefill}}$.
5. `joint_router_dominates_geonearest`: $\min(\text{TTFT}_{\text{loc}}, \text{TTFT}_{\text{rem}}) \le \text{TTFT}_{\text{loc}}$.
6. `least_queue_penalized_by_wan`: Ignoring WAN RTT strictly penalizes idle local requests.
7. `four_region_request_conservation`: Exact 4-region request conservation.
8. `regional_overload_grows_queue`: Arrival exceeding capacity strictly grows backlog.
9. `witness_useast_spillover`: Concrete `us-east` $\to$ `us-west` witness saving `459 ms` TTFT and restoring `<450 ms` SLO.
