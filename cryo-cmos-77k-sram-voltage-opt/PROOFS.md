# Mathematical Proofs & Formal Guarantees: `cryo-cmos-77k-sram-voltage-opt`

All 10 core structural theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Carnot & Practical Refrigeration Wall-Plug Bounds
For cold-stage temperature $T < T_{\text{amb}} = 300\,\text{K}$ and practical cryocooler Carnot efficiency $\eta_{\text{cryo}} \in (0,1)$:
$$\text{COP}_{\text{Carnot}}(T) = \frac{T}{T_{\text{amb}} - T}, \qquad \text{COP}_{\text{real}}(T) = \eta_{\text{cryo}}\,\text{COP}_{\text{Carnot}}(T), \qquad M_{\text{wall}}(T) = 1 + \frac{1}{\text{COP}_{\text{real}}(T)}.$$
At $T = 77\,\text{K}$ and $\eta_{\text{cryo}} = 0.28$:
- $\text{COP}_{\text{Carnot}}(77\,\text{K}) = 77/223 \approx 0.3453$ ($M_{\text{ideal}} = 3.896\times$).
- $\text{COP}_{\text{real}}(77\,\text{K}) \approx 0.0967$ ($M_{\text{real}} = 11.342\times$).
- Ideal Carnot budgeting underestimates actual wall-plug power by $M_{\text{real}}/M_{\text{ideal}} = 2.91\times$ (`carnot_underestimation_lower_bound`).

## 2. Cryo-CMOS Wall-Plug Breakeven Theorem
Let $E_{\text{die},T}$ be on-die energy per MAC plus amortized cryostat parasitic heat leak $P_{\text{par}}/\text{TMAC/s}$, and $M_{\text{wall}}(T)$ the refrigeration wall-plug multiplier. Operating at $77\,\text{K}$ strictly beats $300\,\text{K}$ liquid-cooled CMOS on wall-plug energy iff:
$$M_{\text{wall}}(77\,\text{K}) \cdot E_{\text{die},77} < M_{\text{wall}}(300\,\text{K}) \cdot E_{\text{die},300} \iff \text{COP}_{\text{real}}(77\,\text{K}) > \text{COP}^* = \frac{1}{\frac{E_{\text{wall},300}}{E_{\text{die},77} + P_{\text{par}}/\text{TMAC}_{77}} - 1}.$$
For our dual-rail Vt-retuned 77K design (`Algo1`), $\text{COP}^* = 0.0722 < 0.0967 = \text{COP}_{\text{real}}(77\,\text{K})$, certifying a **23.63%** wall-plug energy reduction ($561.85$ vs $735.70\,\text{fJ/MAC}$) alongside a $1.62\times$ throughput gain ($147.38$ vs $90.84\,\text{TMAC/s}$).

## 3. Dual-Rail Decoupling & Parasitic Floor
- **Dual-rail dominance (`dual_rail_energy_dominance`, `dual_rail_strict_savings`):** Decoupling $V_{dd,\text{tensor}}$ from $V_{dd,\text{sram}}$ prevents the 6T SRAM stability floor ($V_{\min,\text{sram}}$) from locking tensor-core dynamic energy $C_t V_t^2$.
- **Parasitic cryostat floor (`parasitic_heat_leak_floor`):** Because cryostat thermal conduction/radiation adds constant $P_{\text{par}} = 4.5\,\text{W}$ at 77K, pushing $V_{dd,\text{tensor}}$ into deep subthreshold ($0.145\,\text{V}$) collapses frequency ($1.07\,\text{TMAC/s}$) and drives wall-plug energy to $47,810\,\text{fJ/MAC}$ ($65\times$ worse than 300K).

## 4. Machine-Checked Lean 4 Theorems (`proofs.lean`)
1. `carnot_lift_monotone`
2. `practical_cop_lt_carnot`
3. `wall_plug_exceeds_die_power`
4. `dual_rail_energy_dominance`
5. `dual_rail_strict_savings`
6. `cryo_breakeven_requires_die_savings`
7. `sram_vmin_monotone`
8. `parasitic_heat_leak_floor`
9. `carnot_underestimation_lower_bound`
10. `pareto_wall_energy_throughput_dominance`
