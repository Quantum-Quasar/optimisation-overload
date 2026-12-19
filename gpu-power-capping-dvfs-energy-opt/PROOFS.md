# Mathematical Proofs: `gpu-power-capping-dvfs-energy-opt`

All roofline memory-bound invariance, DVFS power monotonicity, energy/token savings, and transition amortization theorems are machine-checked in Lean 4.36.0 (`proofs.lean`, pure `Init`, 0 `sorry`, 0 custom axioms).

## 1. Phase-Aware Roofline Knee & HBM-Bound Latency Invariance
For an H100/B200-class GPU with peak FP8 compute $C(f) = C_{\max} \cdot (f / f_{\max})$ and fixed HBM3e bandwidth $B_{\text{HBM}}$ (independent of SM frequency $f$):
1. **Prefill (compute-bound, $AI \gg AI_{\text{ridge}}$):** $t_{\text{prefill}}(f) \propto 1/f$. Static low-frequency power capping violates TTFT SLOs (`static_cap_prefill_slo_violation`).
2. **Decode (HBM-bound, $AI \ll AI_{\text{ridge}}$):** Step latency is $\max(t_{\text{comp}}(f), t_{\text{mem}})$. Whenever $f \ge f_{\text{knee}} = f_{\max} \cdot (AI / AI_{\text{ridge}})$, we have $t_{\text{comp}}(f) \le t_{\text{mem}}$ and therefore $\max(t_{\text{comp}}(f), t_{\text{mem}}) = t_{\text{mem}}$ (`roofline_mem_bound_invariance`).
3. **Super-linear DVFS power drop:** Dynamic SM power scales as $(f/f_{\max})^\gamma$ ($\gamma \in [2.3, 3.0]$), strictly reducing power and decode energy (`cubic_dvfs_strict_power_reduction`, `decode_energy_strict_reduction`) while meeting the $\ge 25\%$ energy savings and $<3\%$ latency overhead bounds (`quarter_energy_savings_bound`, `three_percent_latency_envelope`).

## 2. Phase-Boundary Transition Amortization
Switching P-states only at prefill/decode phase boundaries (`2` switches per request) strictly dominates reactive per-token DVFS thrashing (`n_tok` switches) whenever $n_{\text{tok}} > 2$ (`phase_switch_amortization`).
