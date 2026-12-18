# Mathematical Proofs & Crossover Analysis (`memory-centric-pim-hbm4-sim`)

All core algebraic, crossover, thermal-feasibility, pin-traffic, and energy-dominance theorems below are machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in [`proofs.lean`](proofs.lean).

---

## 1. HBM4 Base-Die Roofline & Thermal-Feasible Bandwidth

Consider an $N_s$-stack HBM4 package (nominal $N_s = 8$, `2048-bit` external interface per stack at $2.0\text{ TB/s/stack} \Rightarrow BW_{\text{pin}} = 16.0\text{ TB/s}$) with custom logic base dies providing bank-internal bandwidth $BW_{\text{int}} = \alpha_{\text{int}} \cdot BW_{\text{pin}}$ ($\alpha_{\text{int}} \in [4, 8]$), aggregate base-die compute $F_{\text{pim}}$, per-stack static power $P_{\text{static}}$, and strict stack thermal ceiling $P_{\text{TDP}}$ ($15\text{–}25\text{ W/stack}$ so stacked DRAM junction temperature obeys $T_j \le 85^\circ\text{C}$).

For an operator with arithmetic intensity $I = W / D$ (FLOP/byte), running at aggregate internal bandwidth $BW$ draws aggregate dynamic power
$$P_{\text{dyn}}(BW, I) = BW \cdot \left(e_{\text{bank}} + e_{\text{mac,pim}} \cdot I\right)$$
where $1\text{ pJ/B} \times 1\text{ TB/s} = 1\text{ W}$ and $1\text{ pJ/FLOP} \times 1\text{ TFLOP/s} = 1\text{ W}$.

### Theorem 1 — Thermal-Feasible Bandwidth & TDP Invariance (`thermal_tdp_feasibility_invariant`, `thermal_throttle_bandwidth_cap`)
The maximum aggregate PIM bandwidth that simultaneously respects bank-internal bandwidth, base-die MAC compute, and stack TDP is:
$$BW_{\text{pim}}^{\text{th}}(I) = \min\!\left(BW_{\text{int}}, \;\frac{F_{\text{pim}}}{I}, \;\frac{N_s (P_{\text{TDP}} - P_{\text{static}})}{e_{\text{bank}} + e_{\text{mac,pim}} \cdot I}\right).$$
- **Feasibility Invariance:** Any operating point with $BW \le BW_{\text{pim}}^{\text{th}}(I)$ satisfies $P_{\text{static}} + \frac{BW}{N_s}(e_{\text{bank}} + e_{\text{mac,pim}} I) \le P_{\text{TDP}}$ identically (`thermal_tdp_feasibility_invariant`).
- **Thermal Cap Below Raw Peak:** Whenever $e_{\text{bank}} \cdot BW_{\text{int}} > N_s (P_{\text{TDP}} - P_{\text{static}})$, raw all-bank peak bandwidth is thermally unreachable without PROCHOT throttling (`thermal_throttle_bandwidth_cap`). For nominal Rubin-HBM4-PIM ($\alpha_{\text{int}} = 6\times \Rightarrow BW_{\text{int}} = 96.0\text{ TB/s}$, $P_{\text{TDP}} = 20\text{ W/stack}$, $P_{\text{static}} = 3\text{ W/stack}$, $e_{\text{bank}} = 1.8\text{ pJ/B}$, $e_{\text{mac,pim}} = 0.25\text{ pJ/FLOP}$), even at $I = 1\text{ FLOP/B}$, $BW_{\text{pim}}^{\text{th}}(1) = 136 / 2.05 = 66.34\text{ TB/s} < 96.0\text{ TB/s}$.

---

## 2. Exact Batch-Size Crossover $B^*$ & MoE Extension

### Theorem 2 — Exact Dense Batch-Size Crossover (`exact_batch_crossover_iff`, `batch_crossover_monotonicity`)
For a weight-stationary dense GEMM with weight storage $b_w$ bytes/param ($b_w = 2.0$ FP16, $0.53125$ INT4 group-128) and batch size $B$, the arithmetic intensity is $I_{\text{dense}}(B) = \frac{2B}{b_w}$. Neglecting fixed launch/reduction overhead, thermally-gated HBM4-PIM beats GPU external pin bandwidth ($BW_{\text{pim}}^{\text{th}}(I) > BW_{\text{pin}}$) if and only if $I < I^*$, where:
$$I^* = \min\!\left(\frac{F_{\text{pim}}}{BW_{\text{pin}}}, \;\frac{P_{\text{dyn,max}} - e_{\text{bank}} BW_{\text{pin}}}{e_{\text{mac,pim}} BW_{\text{pin}}}\right), \qquad B^*_{\text{dense}} = \frac{b_w \cdot I^*}{2}.$$
- On Rubin-HBM4-PIM ($F_{\text{pim}} = 256\text{ TFLOP/s}$ FP16, $BW_{\text{pin}} = 16\text{ TB/s}$):
  - **FP16:** $I^*_{\text{FP16}} = 16.0\text{ FLOP/B} \implies B^*_{\text{dense,FP16}} = 16$.
  - **INT4:** $I^*_{\text{INT4}} = 18.4\text{ FLOP/B} \implies B^*_{\text{dense,INT4}} = 4.89$ (so dense INT4 GEMMs cross over to GPU at $B \ge 5$).
- **Monotonicity:** Once $2 B \cdot BW_{\text{pin}} \ge b_w \cdot F_{\text{pim}}$, every larger batch $B_2 \ge B_1$ remains strictly GPU-favorable (`batch_crossover_monotonicity`).

### Corollary 2.1 — MoE Routed-Expert Crossover Extension
For an MoE layer with $E$ routed experts and top-$k$ activation under balanced routing, the expected number of distinct active experts across batch $B$ is $E_{\text{active}}(B) = E\big(1 - (1 - k/E)^B\big)$, yielding effective per-expert batch size:
$$B_{\text{eff}}(B) = \frac{B \cdot k}{E_{\text{active}}(B)}.$$
Because $B_{\text{eff}}(B) \ll B$ for $B < E/k$, routed MoE experts stay memory-bound on HBM4-PIM far past dense $B^*_{\text{dense}}$ (for 671B-MoE with $E=256, k=8$, $B_{\text{eff}}(64) \approx 2.31$, extending full-step Pure-PIM $B^*(1\text{K})$ from `18` on 70B Dense to `299` on 671B-MoE FP16).

### Theorem 3 — Large-Batch / Prefill Compute-Bound Regression (`large_batch_compute_bound_regression`)
When $B$ (or prefill prompt length $L_{\text{prefill}}$) pushes both PIM and GPU into compute-bound regimes and $F_{\text{gpu}} \ge k \cdot F_{\text{pim}}$, offloading to PIM incurs at least a $k$-fold latency regression: $k \cdot T_{\text{gpu}} \le T_{\text{pim}}$. For Rubin GPU ($3600\text{ TFLOP/s}$) vs Rubin-HBM4-PIM ($256\text{ TFLOP/s}$), $k = 14.06\times$ (empirically `13.91×` slower at $L_{\text{prefill}} = 2048$).

---

## 3. Hybrid Dispatch Dominance & Context-Length Crossover $L^*(B)$

### Theorem 4 — Hybrid Dominance (`hybrid_dispatch_dominates_pure_regimes`)
For a decode layer decomposed into dense projections/FFN ($o_1$, $I_1 \propto B$) and KV-cache attention ($o_2$, batch-independent $I_2 = 2 g_{\text{GQA}} / b_{kv} = 8.0\text{ FLOP/B}$ for GQA-8 FP16):
$$T_{\text{hybrid}} = \min(T_{\text{gpu},1}, T_{\text{pim},1}) + \min(T_{\text{gpu},2}, T_{\text{pim},2}) \le \min(T_{\text{pure-gpu}}, T_{\text{pure-pim}}),$$
with **strict** dominance over BOTH Pure-GPU and Pure-PIM whenever $B > B^*_{\text{dense}}$ (so $T_{\text{gpu},1} < T_{\text{pim},1}$) and $I_2 < I^*$ (so $T_{\text{pim},2} < T_{\text{gpu},2}$).

### Theorem 5 — Context-Length Crossover Monotonicity (`context_length_crossover_monotonicity`)
At fixed $B > B^*_{\text{dense}}$, Pure-PIM pays a fixed dense-projection penalty $\Delta_{\text{proj}}(B) > 0$ while saving $\delta_{\text{kv}}(B) > 0$ per token of KV context. Pure-PIM overtakes Pure-GPU at:
$$L^*(B) = \left\lceil \frac{\Delta_{\text{proj}}(B)}{\delta_{\text{kv}}(B)} \right\rceil,$$
and the advantage grows strictly monotonically for all $L \ge L^*(B)$.

---

## 4. `BankTileStream-PIM` Exactness & Pin-Traffic Dominance

### Theorem 6 — Online Tile-Max Streaming Exactness & Pin-Traffic Bound (`online_tile_streaming_pin_traffic_dominance`)
Partitioning KV indices $\{1,\dots,L\}$ into disjoint bank tiles $\mathcal{T}_{s,b}$ across $N_s$ stacks, each bank computes $(m_{s,b}, \ell_{s,b}, \tilde{o}_{s,b})$ where $\tilde{o}_{s,b} = \sum_{j \in \mathcal{T}_{s,b}} \exp(s_j - m_{s,b}) v_j$. Merging tiles via $m_{\text{new}} = \max(m_A, m_B)$ and scaling by $\exp(m_A - m_{\text{new}}), \exp(m_B - m_{\text{new}})$ is **algebraically identical** to full-sequence softmax attention (exact FP64 parity `<1e-12`, immune to FP16 `exp` overflow under $\pm 12\sigma$ outliers). Each stack sends only $(m_s, \ell_s, \tilde{o}_s) \in \mathbb{R}^{d_h + 2}$ across HBM4 pins, yielding pin traffic $N_s (d_h + 2)$ vs $O(L)$ naive score transfer — strictly smaller whenever $N_s (d_h + 2) < L$ (saving $L - N_s(d_h + 2) > 0$ words/head; `15.8×` at $L=16\text{K}$ and `126.0×` at $L=128\text{K}$).

---

## 5. Energy-per-Token Dominance (`energy_per_token_dominance_memory_bound`)

In memory-bound decode, data movement dominates compute: $e_{\text{pim,byte}} = 1.8\text{ pJ/B} \ll e_{\text{gpu,byte}} = 28.0\text{ pJ/B}$ (`15.6×` lower). Whenever $(e_{\text{gpu,byte}} - e_{\text{pim,byte}}) D > (e_{\text{pim,mac}} - e_{\text{gpu,mac}}) W$, HBM4-PIM strictly dominates GPU in energy per token (empirically `4.2×–9.9×` lower mJ/token in memory-bound decode).

---

## Lean 4 Verification Mapping

| Mathematical Claim | Lean 4 Declaration in `proofs.lean` |
| :--- | :--- |
| Bank-internal $\alpha\times$ speedup bound | `MemoryCentricPimHbm4.bank_internal_bandwidth_speedup_bound` |
| Exact dense batch crossover $B^*$ & monotonicity | `exact_batch_crossover_iff`, `batch_crossover_monotonicity` |
| Large-batch / prefill $k\times$ compute regression | `large_batch_compute_bound_regression` |
| Thermal TDP feasibility invariance ($T_j \le 85^\circ\text{C}$) | `thermal_tdp_feasibility_invariant` |
| Raw all-bank BW thermal unreachability | `thermal_throttle_bandwidth_cap` |
| Energy-per-token dominance in memory-bound decode | `energy_per_token_dominance_memory_bound` |
| Hybrid `RooflineDispatch-HBM4-PIM` strict dominance | `hybrid_dispatch_dominates_pure_regimes` |
| `BankTileStream-PIM` pin-traffic dominance | `online_tile_streaming_pin_traffic_dominance` |
| Context-length crossover $L^*(B)$ monotonicity | `context_length_crossover_monotonicity` |
