# Ledger: 77K Cryo-CMOS SRAM & Tensor-Core Near-Threshold Voltage Scaling
- **Directory:** `cryo-cmos-77k-sram-voltage-opt/`
- **Audit Section(s):** `Wave 43`
- **Verification Contract:** `python3 cryo-cmos-77k-sram-voltage-opt/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `DualRail-CryoNTV-CoOpt` | `[PROMISING]` | `561.85 fJ/MAC` wall-plug (`-23.63%` vs 300K `735.70 fJ/MAC`), `147.38 TMAC/s` (`1.62x`) | Deterministic FP64 + 10 Lean 4 theorems | Requires cryo-retuned $V_{th}=0.15\text{V}$, dual-rail $V_{dd,t}=0.418\text{V}$ / $V_{dd,s}=0.400\text{V}$, and $\text{COP}_{\text{real}} > 0.0722$ |
| `COP-Pareto-ThermalIsoPower-Allocator` | `[PROMISING]` | `128`-point strictly monotonic Pareto frontier; exact $\text{COP}^*=0.0722$ breakeven | Deterministic FP64 + Lean 4 | Certifies exact temperature/voltage crossover across `77K–300K` |
| `SingleRail-77K-StdVt` | `[NOT PROMISING]` | `1156.94 fJ/MAC` wall-plug (`+57.26%` worse than 300K) | Deterministic FP64 | Unretuned $V_{th}=0.37\text{V}$ + $0.55\text{V}$ SRAM lock cannot overcome `11.34x` cooling multiplier |
| `SubThreshold-OverScale` | `[NOT PROMISING]` | `47810.19 fJ/MAC` (`65.0x` worse), `1.07 TMAC/s` | Deterministic FP64 | Deep subthreshold (`0.145V`) delay collapse lets `4.5W` cryostat parasitic leak dominate |
| `Naive-Carnot-COP-Budgeting` | `[NOT PROMISING]` | `2.91x` wall-power underestimation (`28.44W` vs `82.80W`) | Exact analytical + Lean 4 | Practical cryocoolers reach `~28%` of Carnot, not `100%` |

## Reusable Verified Primitives (For Other Problems)
- **`CryoWallPlugBreakevenBound`**: Exact condition $\text{COP}_{\text{real}}(T) > \text{COP}^* = (E_{\text{wall},300}/E_{\text{die+par},T} - 1)^{-1}$ (`simulator.py::algo2_cop_pareto_frontier`, `proofs.lean::cryo_breakeven_requires_die_savings`).
- **`DualRailQuadraticEnergyDominance`**: Machine-checked proof that decoupling tensor $V_{dd,t}$ from SRAM $V_{\min}$ strictly reduces dynamic energy (`proofs.lean::dual_rail_energy_dominance`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `SingleRail-77K-StdVt` — cool standard 300K-Vt CMOS to 77K on a single supply rail clamped to unassisted 6T SRAM $V_{\min}=0.55\text{V}$.
  - **`breaks_at`:** On-die energy drops, but `11.34x` practical 77K cryocooler overhead pushes wall-plug energy to `1156.94 fJ/MAC` vs `735.70 fJ/MAC` at 300K (`+57.26%` regression).
  - **`salvage`:** Steepened subthreshold swing (`22 mV/dec`) and `2.1x` mobility boost remain valid at 77K.
  - **`closeness`:** Revived immediately by process-retuning $V_{th} \to 0.15\text{V}$ + dual-rail SRAM assist (`Algo1`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `SubThreshold-OverScale` — push $V_{dd,\text{tensor}}$ below $V_{th}$ (`0.145V`) to minimize $C V^2$ dynamic energy.
  - **`breaks_at`:** Exponential subthreshold delay collapse drops throughput to `1.07 TMAC/s`, so `4.5W` cryostat parasitic heat leak explodes wall-plug energy to `47810.19 fJ/MAC`.
  - **`salvage`:** Minimum-energy point exists strictly above $V_{th}$ (`0.418V`) where dynamic energy balances parasitic amortization.
  - **`closeness`:** Only viable if cryostat parasitic heat leak drops below `<0.05W` per die (wafer-scale multi-chip cryostat).
- **`kind`:** `false_step`
  - **`strategy`:** `Naive-Carnot-COP-Budgeting` — size 77K datacenter cooling using ideal Carnot COP (`0.3453`).
  - **`breaks_at`:** Underestimates actual wall-plug power by `2.91x` (`28.44W` vs `82.80W`) at realistic $\eta_{\text{cryo}}=0.28$.
  - **`salvage`:** Carnot COP remains a valid thermodynamic upper bound (`proofs.lean::practical_cop_lt_carnot`).
  - **`closeness`:** Always multiply Carnot COP by measured plant $\eta_{\text{cryo}} \in [0.25, 0.35]$ for LN2 systems.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend dual-rail 77K model to 3D-stacked HBM/cryo-DRAM refresh elimination (1000x longer retention at 77K).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 43 (`cryo-cmos-77k-sram-voltage-opt`):** `[Empirical Note — Promising / Mixed]` 77K Cryo-CMOS beats liquid-cooled 300K CMOS by `23.63%` wall-plug fJ/MAC (`561.85` vs `735.70`) and `1.62x` throughput **only** with cryo-retuned $V_{th}$ and dual-rail SRAM decoupling; cooling stock 300K CMOS to 77K regresses wall-plug efficiency by `+57.26%`.
