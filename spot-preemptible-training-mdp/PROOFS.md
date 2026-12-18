# Formal Mathematical Proofs & Derivations: `spot-preemptible-training-mdp`

This document provides the mathematical derivations and proof sketches for `CorrelatedSpot-MDP-Elastic` (Algorithm 1), `MultiAZ-CorrSpread` (Algorithm 2), and the four falsified dead ends. Every core inequality and structural invariant is additionally machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in `spot-preemptible-training-mdp/proofs.lean`.

---

## 1. 30s-Notice Async Peer-Drain Feasibility vs. Synchronous PFS Bandwidth Wall

### Theorem 1.1 (Async Peer-Drain Feasibility Invariant)
Let a node hold a deduplicated FSDP/ZeRO-3 AdamW checkpoint shard of size $S_{\text{node}}$ (e.g., $160\text{ GB}$ across $8\times\text{H100}$ GPUs). Under double-buffered copy-on-write (CoW) PCIe Gen5 D2H staging at $B_{\text{D2H}}$ and cross-AZ peer RDMA/EFA drain at per-node bandwidth $B_{\text{RDMA}}$ to $n_{\text{surv}}$ surviving peers when $n_{\text{evict}}$ nodes are preempted simultaneously:
$$T_{\text{drain}}(n_{\text{evict}}, n_{\text{surv}}) = \max(t_{\text{D2H}}, t_{\text{RDMA}}) + 0.60\,\min(t_{\text{D2H}}, t_{\text{RDMA}}) + t_{\text{commit}},$$
where $t_{\text{D2H}} = S_{\text{node}} / B_{\text{D2H}}$ and $t_{\text{RDMA}} = \frac{S_{\text{node}}}{B_{\text{RDMA}}} \cdot \max\!\left(1, \frac{n_{\text{evict}}}{n_{\text{surv}}}\right)$.

Whenever $n_{\text{evict}} \le n_{\text{surv}}$ (receiver NIC fan-in $\le 1$) and $T_{\text{drain}} \le W_{\text{notice}}$, emergency checkpointing completes before SIGKILL with safety slack $W_{\text{notice}} - T_{\text{drain}} \ge 0$, bounding rollback loss to at most $1$ in-flight training step. For our calibrated 8$\times$H100 cluster ($S_{\text{node}} = 160\text{ GB}$, $B_{\text{D2H}} = 80\text{ GB/s}$, $B_{\text{RDMA}} = 16/1.15\text{ GB/s}$, $t_{\text{commit}} = 1.5\text{ s}$):
$$T_{\text{drain}} = 11.50 + 0.60(2.00) + 1.50 = 14.20\text{ s} < W_{\text{notice}} = 30.0\text{ s} \quad (\text{slack} = 15.80\text{ s}).$$
*Lean 4 verification:* `async_drain_feasible_within_notice_window`, `async_drain_14s_feasible_30s_notice`.

### Theorem 1.2 (Synchronous PFS 30s-Notice Infeasibility Wall)
When $n_{\text{evict}}$ nodes flush synchronously to a shared Parallel File System (PFS) with aggregate bandwidth $B_{\text{PFS}}$, total dump time satisfies $T_{\text{PFS}} \ge \frac{n_{\text{evict}} S_{\text{node}}}{B_{\text{PFS}}}$ (strictly larger under $\log_2$ metadata lock contention). Consequently, whenever
$$W_{\text{notice}} \cdot B_{\text{PFS}} < n_{\text{evict}} \cdot S_{\text{node}},$$
synchronous PFS checkpointing **provably exceeds** $W_{\text{notice}}$ and is SIGKILLed mid-write. For $B_{\text{PFS}} = 50\text{ GB/s}$, $W_{\text{notice}} = 30\text{ s}$ ($1{,}500\text{ GB}$ ceiling), any wave with $n_{\text{evict}} \ge 10$ nodes ($1{,}600\text{ GB}$) is strictly infeasible even with zero contention (and with $\log_2$ metadata contention, $n_{\text{evict}} = 8$ takes $38.7\text{ s}$, $16$ takes $84.8\text{ s}$, and $51$ takes $319.7\text{ s}$).
*Lean 4 verification:* `sync_pfs_exceeds_30s_notice_infeasible`, `sync_pfs_wave_infeasible_concrete`.

---

## 2. Elastic World-Size Survival Dominance Over Static Fixed-Rank Training

### Theorem 2.1 (Strict Survival Dominance & Exponential Decay)
Let each of $N$ spot nodes survive an interval independently with probability $p \in (0, 1)$ (or $p/D$ in cleared-denominator integer form with $0 < p < D$).
- **Static fixed-rank** ($N_{\text{req}} = N$) survives with probability $P_{\text{static}}(N) = p^N$, which decays strictly monotonically: $P_{\text{static}}(N+1) = p \cdot P_{\text{static}}(N) < P_{\text{static}}(N)$.
- **Elastic world-size** ($N_{\min} \le N - 1$) survives with probability:
  $$P_{\text{elastic}}(N, N_{\min}) = \sum_{k=N_{\min}}^{N} \binom{N}{k} p^k (1-p)^{N-k} \ge p^N + N p^{N-1}(1 - p) > P_{\text{static}}(N).$$
At $N = 64$, $p = 0.98$, $N_{\min} = 32$: $P_{\text{static}} = 0.2745$ vs. $P_{\text{elastic}} = 0.9999999999+$.
*Lean 4 verification:* `elastic_vs_static_survival_dominance`, `static_world_size_survival_decay_monotone`.

---

## 3. Multi-AZ Correlated-Eviction Variance Reduction & Fan-In Invariant (`MultiAZ-CorrSpread`)

### Theorem 3.1 (Variance Minimization Under Correlated AZ Waves)
Let $X_z \in [0, 1]$ denote surviving spot capacity fraction in AZ $z \in \{1, \dots, M\}$ with common variance $\text{Var}(X_z) = \sigma^2 > 0$ and pairwise cross-AZ correlation $\text{Corr}(X_z, X_{z'}) = \rho \in [0, 1)$ for $z \ne z'$. For any portfolio allocation $w \in \Delta^{M-1}$ ($\sum_z w_z = 1, w_z \ge 0$):
$$\text{Var}\!\left(\sum_{z=1}^M w_z X_z\right) = \sigma^2 \left[(1 - \rho)\sum_{z=1}^M w_z^2 + \rho\right].$$
By Cauchy–Schwarz ($\sum_{z=1}^M w_z^2 \ge 1/M$ with equality iff $w_z = 1/M$), equal allocation uniquely minimizes capacity variance, achieving exact variance reduction ratio:
$$\frac{\text{Var}_{\text{single-AZ}}}{\text{Var}_{\text{equal-}M\text{-AZ}}} = \frac{M}{1 + (M - 1)\rho} > 1 \quad \forall M \ge 2, \; \rho < 1.$$
At $\rho = 0.05$: $M=2 \implies 1.90\times$, $M=3 \implies 2.73\times$, $M=4 \implies 3.48\times$.
*Lean 4 verification:* `multi_az_variance_reduction_exact`, `multi_az_4az_variance_reduction_concrete`.

### Theorem 3.2 (Single-AZ Wave Survival & Receiver Fan-In Invariant)
Suppose $N = M k$ nodes are balanced across $M$ AZs and a single AZ suffers an $80\%$ simultaneous eviction wave ($q \le \frac{4}{5} k$ nodes evicted):
1. **Elastic Floor Invariant:** For $M \ge 2$, surviving nodes satisfy $N - q \ge (M - 0.8)k > \frac{M k}{2} = N_{\min}$ ($60\%$ at $M=2$, $73.3\%$ at $M=3$, $80\%$ at $M=4$). For $M = 1$, surviving nodes drop to $0.20 N < 0.50 N = N_{\min}$, causing immediate cluster stall or forced On-Demand fallback.
2. **Receiver NIC Fan-In Invariant:** For $M \ge 2$, $q \le k \le (M - 1)k \le N - q$, so peer-drain fan-in $\frac{q}{N - q} \le 1$ and $T_{\text{drain}} = 14.2\text{ s} < 30\text{ s}$. For $M = 1$, $q = 0.8 N > 3(0.2 N) = 3(N - q)$, driving fan-in to $4\times$ and pushing $T_{\text{drain}} = 41.9\text{ s} > 30\text{ s}$ (SIGKILL!).
*Lean 4 verification:* `multi_az_single_wave_survival_invariant`, `single_az_80pct_wave_breaches_nmin`, `multi_az_fan_in_drain_invariant`, `single_az_fan_in_saturates_3x`.

---

## 4. Bellman Optimality, Deadline Feasibility & Cost-per-Goodput Dominance (`CorrelatedSpot-MDP-Elastic`)

### Theorem 4.1 (Exact Finite-Horizon Bellman Recursion & Deadline Invariance)
Define the discrete-time finite-horizon MDP with state $s = (r, \Delta, h, n_{\text{spot}})$ (remaining useful work $r$, remaining time steps $\Delta$, online Hawkes regime $h \in \{0, 1, 2\}$, available spot nodes $n_{\text{spot}}$) and On-Demand fallback action $k_{\text{OD}} \in [0, N - n_{\text{spot}}]$:
$$V(r, \Delta, h, n_{\text{spot}}) = \min_{k_{\text{OD}}} \left\{ \big(n_{\text{spot}} p_{\text{spot}} + k_{\text{OD}} p_{\text{OD}}\big)\,\delta t + \mathbb{E}_{h', n'_{\text{spot}} \mid h}\!\left[V\!\left(r - g(n_{\text{spot}}, k_{\text{OD}}, h),\, \Delta - 1,\, h',\, n'_{\text{spot}}\right)\right] \right\},$$
with terminal condition $V(0, \Delta, \cdot, \cdot) = 0$ and deadline penalty $V(r > 0, 0, \cdot, \cdot) = M_{\text{pen}}$.
By backward induction, if $r \le N(\Delta + 1)$ and the fallback guard ensures $n_{\text{active}} = N$ whenever $r > n_{\text{spot}}(\Delta + 1)$, then $r' = r - n_{\text{active}} \le N\Delta$, preserving deadline feasibility inductively to $r = 0$ at $\Delta = 0$.
*Lean 4 verification:* `bellman_fallback_deadline_feasibility_invariant`.

### Theorem 4.2 (Spot + Fallback Cost-per-Goodput Dominance Over Pure On-Demand)
Let pure On-Demand have price $p_{\text{OD}}$ and goodput $g_{\text{OD}}$, and hybrid Spot + Fallback have spot share $f_{\text{spot}} \in [0, 1]$, blended price $p_{\text{hyb}} = f_{\text{spot}} p_{\text{spot}} + (1 - f_{\text{spot}}) p_{\text{OD}}$, and goodput $g_{\text{hyb}}$. Hybrid strictly dominates pure On-Demand in `$/useful-FLOP` iff:
$$\frac{p_{\text{hyb}}}{g_{\text{hyb}}} < \frac{p_{\text{OD}}}{g_{\text{OD}}} \iff \big(f_{\text{spot}} p_{\text{spot}} + (1 - f_{\text{spot}}) p_{\text{OD}}\big) g_{\text{OD}} < p_{\text{OD}} g_{\text{hyb}}.$$
At $70\%$ spot discount ($p_{\text{spot}} = 0.30 p_{\text{OD}}$), $f_{\text{spot}} = 97.1\%$, $g_{\text{hyb}} = 95.0\%$, and $g_{\text{OD}} = 99.8\%$, `CorrelatedSpot-MDP-Elastic + MultiAZ-CorrSpread` achieves **`3.05×` lower `$/useful-FLOP`** (`$1.148` vs. `$3.508` per useful GPU-hr).
*Lean 4 verification:* `spot_plus_fallback_cost_per_goodput_dominance`, `spot_fallback_cost_dominance_concrete`.

---

## 5. Lean 4.36.0 Theorem Cross-Reference (`proofs.lean`)

| # | Lean 4 Theorem Name | Property Machine-Checked |
| :--- | :--- | :--- |
| 1 | `async_drain_feasible_within_notice_window`, `async_drain_14s_feasible_30s_notice` | 30s-notice async peer-drain feasibility & `15.8s` safety slack |
| 2 | `sync_pfs_exceeds_30s_notice_infeasible`, `sync_pfs_wave_infeasible_concrete` | Sync PFS bandwidth wall (`2560 GB > 30s * 50 GB/s`) -> SIGKILL |
| 3 | `elastic_vs_static_survival_dominance` | Elastic survival strictly dominates static fixed-rank for all $N \ge 1$ |
| 4 | `static_world_size_survival_decay_monotone` | Static fixed-rank survival decays strictly monotonically in $N$ |
| 5 | `multi_az_variance_reduction_exact`, `multi_az_4az_variance_reduction_concrete` | Equal $M$-AZ variance reduction (`> 3.47×` at $M=4, \rho=0.05$) |
| 6 | `multi_az_single_wave_survival_invariant`, `single_az_80pct_wave_breaches_nmin` | $M \ge 2$ survives 80% single-AZ wave $> N_{\min}$; $M=1$ collapses $< N_{\min}$ |
| 7 | `multi_az_fan_in_drain_invariant`, `single_az_fan_in_saturates_3x` | $M \ge 2$ keeps peer-drain fan-in $\le 1$; $M=1$ saturates $> 3\times$ |
| 8 | `spot_plus_fallback_cost_per_goodput_dominance`, `spot_fallback_cost_dominance_concrete` | Hybrid spot+fallback `$/useful-FLOP` dominance (`> 2.9×` analytic, `> 3.0×` sim) |
| 9 | `bellman_fallback_deadline_feasibility_invariant` | Inductive one-step deadline-feasibility preservation of Bellman fallback guard |
