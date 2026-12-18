# Mathematical Proofs & Complexity Analysis: `sub100us-cpo-moe-pd`

All 10 core theorems below (plus the concrete $14\times$ energy dominance corollary) are machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms) in `sub100us-cpo-moe-pd/proofs.lean`, verified via:
```bash
/usr/bin/lean sub100us-cpo-moe-pd/proofs.lean
```

## 1. Guard-Band Amortization & F1 Collapse Boundary

Let $t_g = t_{\text{sw}} + 2\delta_{\text{skew}} + \delta_{\text{prop}} > 0$ be the synchronous optical circuit switching guard band (nominally $t_g = 0.5 + 0.2 + 0.3 = 1.0\,\mu\text{s}$ for silicon-photonic MZI fast-OCS + CPO) and $t_{\text{slot}} > 0$ be the optical slot payload duration. The useful link goodput fraction is:
$$\eta(t_{\text{slot}}, t_g) = \frac{t_{\text{slot}}}{t_g + t_{\text{slot}}}, \qquad \text{Guard-Band Overhead} = \frac{t_g}{t_g + t_{\text{slot}}}.$$

### Theorem 1 (`guard_band_efficiency_lower_bound`)
For any integer $k \ge 1$, if $t_{\text{slot}} \ge k \cdot t_g$, then:
$$k \cdot (t_g + t_{\text{slot}}) \le (k + 1) \cdot t_{\text{slot}} \iff \eta(t_{\text{slot}}, t_g) \ge \frac{k}{k+1}.$$
*Consequence:* Enforcing $t_{\text{slot}} \ge 10\,t_g = 10\,\mu\text{s}$ guarantees $\eta \ge 10/11 = 90.9\%$; at $t_{\text{slot}} = 20\,\mu\text{s}$, $\eta = 95.2\%$; at $t_{\text{slot}} = 50\,\mu\text{s}$, $\eta = 98.0\%$.

### Theorem 2 (`sub1us_guard_band_overhead_exceeds_half` — Dead End F1 Certificate)
Whenever $t_{\text{slot}} < t_g$ (e.g., per-token $<1\,\mu\text{s}$ switching at $t_{\text{slot}} \in \{0.2, 0.5, 0.8\}\,\mu\text{s}$ with $t_g = 1.0\,\mu\text{s}$):
$$t_g + t_{\text{slot}} < 2\,t_g \quad\text{and}\quad 2\,t_{\text{slot}} < t_g + t_{\text{slot}},$$
so guard-band overhead strictly exceeds $50\%$ ($55.6\%\text{–}83.3\%$) and useful link goodput collapses strictly below $50\%$ ($16.7\%\text{–}44.4\%$).

### Theorem 3 (`guard_band_efficiency_strictly_monotone`)
For any $t_g > 0$ and $t_1 < t_2$, $t_1 (t_g + t_2) < t_2 (t_g + t_1)$, proving that aggregating tokens into microbatch/layer-tile slots strictly improves optical link efficiency.

## 2. Contention-Free Birkhoff-von Neumann Slot Scheduling (`SlotSync-CPO-MoE`)

Let $D \in \mathbb{R}_{\ge 0}^{P \times P}$ be the pod-to-pod MoE All-to-All demand matrix with maximum row/column load $R_{\max} = \max\left(\max_i \sum_j D_{ij},\; \max_j \sum_i D_{ij}\right)$. Padding $D$ to a doubly-uniform matrix $M \ge D$ with all row and column sums equal to $R_{\max}$ yields a Birkhoff-von Neumann decomposition:
$$M = \sum_{k=1}^{K} w_k \Pi_k, \qquad \sum_{k=1}^{K} w_k = R_{\max}, \qquad w_k > 0,$$
where each $\Pi_k$ is a permutation matrix corresponding to an injective bijection $\pi_k : \mathrm{Fin}\,P \to \mathrm{Fin}\,P$.

### Theorem 4 (`birkhoff_matching_contention_freedom`)
For every slot $k$ configured as an injective matching $\pi_k : \mathrm{Fin}\,P \to \mathrm{Fin}\,P$, any two distinct source pods $i \ne j$ satisfy $\pi_k(i) \ne \pi_k(j)$. Therefore, in a bufferless passive optical core, strictly **0 optical collisions** and **0 packet drops** occur per slot—contrast with unscheduled Optical Burst Switching (**Dead End F2**), where independent Poisson/Bernoulli arrivals at load $\rho$ under Zipf($\alpha$) suffer drop rate:
$$p_{\text{drop}} = 1 - \frac{1}{P\rho}\sum_{j=1}^{P}\left(1 - e^{-P\rho p_j}\right),$$
yielding $46.9\%\text{–}74.0\%$ drops across 1K–64K GPUs ($58.01\%$ Monte Carlo / $58.24\%$ analytical at $P=64, \alpha=1.2, \rho=0.70$).

### Theorem 5 (`birkhoff_slot_schedule_makespan_bound`)
In bandwidth-normalized time units where payload makespan is $R_{\max}/B_{\text{pod}}$, a $K$-slot schedule completes in $T_{\text{total}} = R_{\max}/B_{\text{pod}} + K \cdot t_g$. Merging tiny tail matchings to reduce active configurations $K_1 < K_2$ strictly reduces makespan by $(K_2 - K_1) \cdot t_g > 0$.

### Theorem 6 (`zipf_uniform_tdma_underutilization` — Dead End F3 Certificate)
Under skew-blind uniform round-robin TDMA across $P$ slots where each slot must be sized to the hottest pair $W_{\max}$ to avoid overflow, total allocated capacity per pod is $P \cdot W_{\max}$ to serve total demand $S$. Whenever Zipfian MoE skew satisfies $5 S \le P \cdot W_{\max}$, useful slot utilization is at most $20\%$ and wasted optical slot capacity satisfies:
$$4 (P \cdot W_{\max}) \le 5 (P \cdot W_{\max} - S) \iff \text{Wasted Fraction} \ge 80\%.$$
Empirically at $P=64, \alpha=1.2$, uniform TDMA wastes $94.6\%$ of optical slots ($5.4\%$ utilization), inflating makespan $17.14\times$ over `SlotSync-CPO-MoE` ($3,017.5\,\mu\text{s}$ vs $176.0\,\mu\text{s}$).

## 3. Spine-Free CPO + Fast-OCS Energy & Switch-Count Dominance (Dead End F4)

### Theorem 7 (`cpo_vs_electrical_3tier_energy_dominance` + `cpo_14x_energy_dominance_concrete`)
Let $E_{\text{cpo}} = e_{\text{cpo}} + e_{\text{ocs}} = 3.2 + 0.8 = 4.0\text{ pJ/bit}$ and 3-tier electrical Clos energy $E_{\text{elec}} = 5 e_{\text{sw}} + 4 e_{\text{plug}} + e_{\text{dac}} = 5(4.5) + 4(8.0) + 2.0 = 56.5\text{ pJ/bit}$. Because $14 \times 40 = 560 \le 565$ (in tenths of pJ/bit), for every positive traffic volume $V > 0$, CPO + Fast-OCS achieves at least a **$14\times$** exact total energy reduction ($14.125\times$ exact in FP64; $0.42\text{ MW}$ vs $5.92\text{ MW}$ full-bisection at 64K GPUs).

### Theorem 8 (`electrical_spine_switch_elimination`)
Replacing a 3-tier electrical Clos (`leaf_sw + agg_sw + spine_sw`, totaling `5,120` 51.2T switches at 64K GPUs) with direct pod-to-pod fast-OCS eliminates all electrical spine and aggregation switches (`0` electrical spine switches remaining), strictly saving `agg_sw + spine_sw` active power-hungry switch ASICs.

## 4. Layer-Wise Disaggregated PD KV Pipeline (`OptiPipe-PD`)

### Theorem 9 (`optipipe_pd_layerwise_hiding`)
For an $L$-layer transformer ($L \ge 2$) streaming layer-wise KV caches over a direct fast-OCS circuit with setup guard band $t_g$ and per-layer KV transfer time $t_{\text{kv}} = V_{\text{KV},\text{layer}} / B_{\text{cpo}}$, whenever the **Layer-Wise Optical Hiding Condition** $t_{\text{kv}} \le t_{\text{comp}}$ holds, all $L - 1$ intermediate layer transfers are 100% hidden behind prefill compute. Exposed TTFT stall drops from bulk transfer $t_g + L \cdot t_{\text{kv}}$ to $t_g + t_{\text{kv}}$, strictly saving $(L - 1) \cdot t_{\text{kv}} > 0$ (e.g., $63.2\times$ reduction at 32K context, $L=64$: $81.0\,\mu\text{s}$ vs $5,121.0\,\mu\text{s}$).

### Theorem 10 (`optipipe_pd_beats_mems_ocs_setup`)
Whenever $t_{g,\text{fast}} + t_{\text{kv}} < T_{\text{mems}}$ (e.g., $1.0 + 80.0 = 81.0\,\mu\text{s} < 10{,}000\,\mu\text{s}$), `OptiPipe-PD` strictly dominates slow MEMS-OCS on exposed TTFT stall regardless of MEMS payload transfer duration ($186.7\times$ lower stall at 32K context).

### Exact `breaks_at` Boundary of `OptiPipe-PD`
When prefill compute per layer drops below $t_{\text{kv}}$ (e.g., high prefix-cache hit rate migrating full 32K KV while computing only a few new tokens: $t_{\text{comp}} = 20\,\mu\text{s} < t_{\text{kv}} = 80\,\mu\text{s}$), pipeline hiding breaks and exposes $(L - 1)(t_{\text{kv}} - t_{\text{comp}}) = 63 \times 60 = 3,780\,\mu\text{s}$ additional stall (total $3,861.0\,\mu\text{s}$, $47.67\times$ degradation vs hidden regime).
