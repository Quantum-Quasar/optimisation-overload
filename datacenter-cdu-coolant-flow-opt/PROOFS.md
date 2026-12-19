# Proofs: Direct-to-Chip Liquid-Cooling CDU Flow & Supply-Temperature Co-Optimization

## 1. Coupled Thermal-Hydraulic Model

For an AI liquid-cooled rack with IT heat load $P_{\text{IT}}(t)$, CDU coolant mass flow $\dot{m}(t)$, and supply temperature $T_{\text{sup}}(t)$:

1. **Cold-plate thermal resistance** (turbulent Gnielinski/Dittus-Boelter scaling):
   $$R_{\text{cp}}(\dot{m}) = R_0 + R_{\text{conv}} \dot{m}^{-\alpha}, \quad \alpha = 0.8.$$
2. **Exact analytical junction-temperature ODE integration** over interval $\Delta t$:
   $$C_{\text{pkg}} \frac{dT_j}{dt} = P_{\text{IT}} - \frac{T_j - \left(T_{\text{sup}} + \frac{P_{\text{IT}}}{2 \dot{m} c_p}\right)}{R_{\text{cp}}(\dot{m})}.$$
   With equilibrium $T_{\text{eq}} = T_{\text{sup}} + \frac{P_{\text{IT}}}{2\dot{m}c_p} + P_{\text{IT}} R_{\text{cp}}(\dot{m})$ and time constant $\tau = C_{\text{pkg}} R_{\text{cp}}(\dot{m})$:
   $$T_j(t+\Delta t) = T_{\text{eq}} + \bigl(T_j(t) - T_{\text{eq}}\bigr)e^{-\Delta t/\tau}.$$
3. **Cubic Pump Affinity Law & Chiller Lift**:
   $$P_{\text{pump}}(\dot{m}) = k_p \dot{m}^3, \qquad P_{\text{chiller}}(T_{\text{sup}}, P_{\text{IT}}) \text{ is strictly decreasing in } T_{\text{sup}}.$$

## 2. Optimality of `Coupled-KKT-FlowTemp-CoOpt` (Exact 1D Reduction)

Because $P_{\text{chiller}}(T_{\text{sup}}, P_{\text{IT}})$ is monotonically non-increasing in $T_{\text{sup}}$ while $P_{\text{pump}}(\dot{m})$ is independent of $T_{\text{sup}}$, for any fixed flow $\dot{m}$ the optimal feasible supply temperature lies on the active upper thermal boundary:
$$T_{\text{sup}}^*(\dot{m}) = \min\!\left(T_{\text{sup},\max},\; T_{\max} - \delta - \frac{P_{\text{IT}}}{2\dot{m}c_p} - P_{\text{IT}} R_{\text{cp}}(\dot{m})\right).$$
This eliminates $T_{\text{sup}}$ analytically and reduces 2D co-optimization to a 1D search over $\dot{m} \in [\dot{m}_{\min}, \dot{m}_{\max}]$.

## 3. Thermal-Inertia Advantage of `MPC-ThermalInertia-Feedforward`

During a transient load step from $T_j(t) < T_{\max}$, the exact 1-step dynamic constraint
$$T_{\text{eq}}(\dot{m}, T_{\text{sup}}) \le \frac{(T_{\max} - \delta_{\text{dyn}}) - T_j(t) e^{-\Delta t/\tau}}{1 - e^{-\Delta t/\tau}}$$
strictly relaxes $T_{\text{eq}}$ above the steady-state limit $T_{\max} - \delta$ whenever $T_j(t) < T_{\max} - \delta_{\text{dyn}}$, allowing the rack to absorb short GEMM/MoE bursts in $C_{\text{pkg}}$ without paying cubic $\dot{m}^3$ pump spikes or dropping $T_{\text{sup}}$ out of free-cooling economizer mode.

## 4. Machine-Checked Lean 4 Theorems (`proofs.lean`)

Verified via `/usr/bin/lean datacenter-cdu-coolant-flow-opt/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms):
1. `pump_affinity_double_flow_8x`
2. `pump_halving_saves_7_8ths`
3. `pump_power_strictly_monotone`
4. `lower_cooling_lowers_total_power`
5. `facility_power_ge_it_power`
6. `max_feasible_supply_temp_bound`
7. `smaller_margin_expands_tsup_headroom`
8. `free_cooling_zero_mechanical_lift`
9. `economizer_cuts_chiller_overhead_5x`
10. `two_step_cooling_monotone`
