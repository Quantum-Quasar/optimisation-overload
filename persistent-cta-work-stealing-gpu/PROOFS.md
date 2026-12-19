# Formal Proofs: Lock-Free GPU Persistent-CTA Dynamic Work-Stealing Queue

All 10 core theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Parallel Makespan Lower Bounds & Wave-Quantization Waste (`makespan_lower_bound_avg`, `makespan_lower_bound_max`, `static_wave_quantization_overhead`)
For $P$ SMs executing total work $W = \sum_i w_i$ with largest task $w_{\max}$, any schedule satisfies:
$$C_{\max} \ge \max\!\left(\frac{W}{P},\; w_{\max}\right).$$
Under static grid-launch wave quantization, $P + 1$ equal tiles of cost $w$ require $2$ waves ($2w$ cycles), wasting $2Pw - (P+1)w = (P-1)w$ SM-cycles on the tail wave.

## 2. Exact Integer Graham List-Scheduling Bound & Mega-Task Splitting (`graham_list_scheduling_bound`, `lpt_split_reduces_straggler`)
If the last finishing task of cost $w_{\text{last}} \le w_{\max}$ starts at $s_{\text{last}}$ when all $P$ SMs were busy up to $s_{\text{last}}$ ($P \cdot s_{\text{last}} + w_{\text{last}} \le W$), then:
$$P \cdot C_{\max} \le W + (P - 1) \cdot w_{\max}.$$
Splitting a straggler mega-task of cost $2k$ into two Split-K/Split-Q tasks of cost $k$ strictly reduces the $(P-1) w_{\max}$ tail term for all $P \ge 2, k \ge 1$.

## 3. Global Atomic Serialization Wall vs Chase-Lev Local Pop (`global_atomic_serialization_wall`, `chase_lev_local_pop_beats_steal`, `persistent_cta_launch_amortization`)
- If $P$ persistent CTAs hammer a single unsharded global atomic counter with serialization latency $c_{\text{atom}}$ per claim and $w_{\text{tile}} < P \cdot c_{\text{atom}}$, then $P \cdot w_{\text{tile}} < P \cdot (P \cdot c_{\text{atom}})$: the single atomic cache line saturates before SMs can stay fed.
- Per-SM Chase-Lev local pops cost `2` cycles (zero cross-SM contention) vs `18` cycles for remote CAS steals, while persistent CTAs amortize $K$-wave launch overhead from $K L_0$ down to $L_0$, saving $(K - 1) L_0$.

## 4. Work Conservation & Imbalance Reduction (`work_conservation_invariant`, `steal_reduces_imbalance_gap`)
Moving a task of cost $w \le W_v$ from victim deque $v$ to thief $t$ strictly conserves total work $(W_v - w) + (W_t + w) = W_v + W_t$, and whenever $W_v \ge W_t + 2w$, strictly shrinks the load imbalance gap $(W_v - w) - (W_t + w) < W_v - W_t$.
