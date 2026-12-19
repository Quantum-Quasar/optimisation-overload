# Formal Proofs & Derivations: `in-package-optical-io-serdes`

All 10 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean` (energy expressed in exact integer femtojoules/bit, `1000 fJ/bit = 1.0 pJ/bit`).

## 1. Sub-1 pJ/bit Threshold & Reach Crossover
- In-package WDM MRM optics achieves `660 fJ/bit < 1000 fJ/bit` (`adaptive_mrm_is_sub_1pj`), beating 224G copper DSP at 1.5 m (`8800 fJ/bit`) by `> 13x` (`optical_beats_copper_1_5m_over_13x`) and front-panel pluggable OSFP (`14230 fJ/bit`) at 15 m by `> 21x` (`optical_beats_pluggable_osfp_over_21x`).
- Conversely, at 0.08 m intra-tray reach, passive copper (`420 fJ/bit`) beats fixed-bias CPO (`940 fJ/bit`) by `> 2x` (`passive_copper_beats_cpo_at_8cm_over_2x`).

## 2. Exact Hybrid Pareto Dominance
On any multi-tier 1024-GPU fabric spanning both sub-crossover short reaches ($E_{\text{Cu}} < E_{\text{Opt}}$) and long reaches ($E_{\text{Opt}} < E_{\text{Cu}}$), the per-tier Pareto hybrid (`min(eCu, eOpt)`) strictly dominates both pure-copper and pure-optical designs (`pareto_hybrid_dominates_both_pure`, `hybrid_strictly_beats_pure_on_mixed_reaches`), saving `> 194 kW` of I/O power across a 1024-GPU domain vs pluggable OSFP (`domain_1024gpu_saves_over_194kw_vs_osfp`).
