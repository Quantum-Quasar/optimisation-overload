# Proofs: End-to-End Hardware-to-API $/1M-Token Roofline TCO Model

## 1. Exact 3-Year Hardware-to-API Cost Decomposition

For an $N$-GPU node amortized over $T_{3y} = 3 \times 365 \times 24 = 26{,}280$ hours at effective billable utilization $u_{\text{eff}} \in (0,1]$:
$$C_{\text{hr}} = \underbrace{\frac{\text{CapEx}}{T_{3y} u_{\text{eff}}}}_{\text{CapEx}_{\text{hr}}} + \underbrace{\frac{P_{\text{IT}} \cdot \text{PUE} \cdot c_{\text{kWh}}}{u_{\text{eff}}}}_{\text{Power}_{\text{hr}}} + \underbrace{\frac{P_{\text{IT}} \cdot c_{\text{colo}}}{u_{\text{eff}}}}_{\text{Colo}_{\text{hr}}}.$$

## 2. Coupled Roofline + KV-Cache Concurrency Model

Given weight format $q_w \in \{\text{BF16}, \text{FP8}, \text{FP4}\}$ and KV format $q_{\text{kv}} \in \{\text{BF16}, \text{FP8}\}$:
1. **KV-cache concurrency ceiling:**
   $$B_{\max}(q_w, q_{\text{kv}}) = \left\lfloor \frac{0.88 \, \text{HBM}_{\text{node}} - W_{\text{bytes}}(q_w)}{\text{KV}_{\text{bytes/tok}}(q_{\text{kv}}) \cdot (L_{\text{in}} + L_{\text{out}})} \right\rfloor.$$
2. **Decode roofline step latency:**
   $$t_{\text{step}}(B) = \max\!\left(\frac{2 P_{\text{active}} B}{\text{FLOPS}_{\text{eff}}(q_w)},\; \frac{W_{\text{active}}(q_w) + B \cdot \text{KV}_{\text{avg}}(q_{\text{kv}})}{\text{BW}_{\text{eff}}}\right) + t_{\text{comm}} \le \text{TPOT}_{\text{SLO}}.$$
3. **Blended \$/1M-token TCO:**
   $$\text{Cost}_{\text{1M}} = \frac{L_{\text{in}}}{L_{\text{in}}+L_{\text{out}}} \frac{C_{\text{sec}}}{\text{TPS}_P}\cdot 10^6 + \frac{L_{\text{out}}}{L_{\text{in}}+L_{\text{out}}} \frac{C_{\text{sec}}}{\text{TPS}_D}\cdot 10^6.$$

## 3. Why `Disaggregated-PD-Quant-TCO-Planner` Beats Colocated Serving

Colocated serving suffers prefill-decode interference (lower effective MFU and HBM bandwidth efficiency plus higher inter-batch comm jitter). Disaggregating prefill and decode pools with exact node ratio $r_{P:D} = \frac{L_{\text{in}}/\text{TPS}_P}{L_{\text{in}}/\text{TPS}_P + L_{\text{out}}/\text{TPS}_D}$ eliminates interference and increases both $\text{TPS}_P$ and $\text{TPS}_D$, strictly lowering blended \$/1M-token TCO.

## 4. Machine-Checked Lean 4 Theorems (`proofs.lean`)

Verified via `/usr/bin/lean llm-cost-per-token-roofline-tco/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms):
1. `three_year_hours_exact`
2. `roofline_le_both_bounds`
3. `fp8_kv_doubles_concurrency`
4. `omitting_opex_understates_tco`
5. `higher_pue_raises_power_cost`
6. `fp4_cuts_weight_bytes_4x`
7. `higher_tps_lowers_unit_cost`
8. `total_tco_monotone`
9. `disaggregated_pool_conservation`
10. `peak_flops_overstates_50pct_mfu`
