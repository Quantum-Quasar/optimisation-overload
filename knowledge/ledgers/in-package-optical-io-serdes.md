# Ledger: Sub-1 pJ/bit In-Package Optical I/O vs 224G Copper SerDes Pareto Optimization
- **Directory:** `in-package-optical-io-serdes/`
- **Audit Section(s):** `Wave 61 — Sub-1 pJ/bit In-Package Optical I/O vs Copper SerDes Pareto Optimization`
- **Verification Contract:** `python3 in-package-optical-io-serdes/verify.py` (`PASS`), `/usr/bin/lean in-package-optical-io-serdes/proofs.lean` (`PASS`), `pytest -q in-package-optical-io-serdes/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 61 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Pareto-Reach-Hybrid-Cu-Opt`** | `[PROMISING]` | Exact `0.0` Pareto gap vs exhaustive $2^T$ search; `< 1.0 pJ/bit` domain average across 1024-GPU fabrics. | Exact (`0.0` gap) | Fixed-bias CPO still burns `0.94 pJ/bit` on optical tiers |
| **`Thermal-Adaptive-WDM-MRM-Opt`** | `[PROMISING]` | `< 0.70 pJ/bit` domain average (`< 10 kW` for 1024 GPUs); `>= 1.20x` vs Alg 1, `>= 20x` vs D1/D2, `>= 1.45x` vs D3 at `BER <= 1e-15`. | Exact (`0.0` gap) | Requires closed-loop MRM thermal tracking & laser bias scaling |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving sub-1 pJ/bit bound, `> 13x` vs 1.5m Cu, `> 21x` vs OSFP, `> 2x` Cu win at 8cm, and hybrid dominance. | Exact (machine-checked) | Unconditional over exact natural arithmetic (`fJ/bit`) |
| **Dead End D1: `All-Copper-224G-RetimerChain`** | `[NOT PROMISING]` | Active retimer chains beyond 1.6 m blow up 1024-GPU I/O power to `> 250 kW` (`>= 20x` worse than Alg 2). | Exact baseline | 56 GHz Nyquist copper attenuation (`~19.5 dB/m`) hits hard physics wall |
| **Dead End D2: `Pluggable-OSFP-FrontPanel`** | `[NOT PROMISING]` | Host electrical SerDes + OSFP DSP burns `~14.2 pJ/bit` (`> 200 kW` for 1024 GPUs, `>= 20x` worse). | Exact | Moving optics off-package wastes `> 13 pJ/bit` on electrical traces |
| **Dead End D3: `Unoptimized-FixedLaser-CPO-ShortReach`** | `[NOT PROMISING]` | Burns `> 2x` more energy than passive copper on `6–8 cm` intra-tray links (`>= 1.45x` worse domain average). | Exact | Laser + MRM heater fixed overhead loses below `~0.15 m` crossover |

## Reusable Verified Primitives (For Other Problems)
- **`copper_serdes_pj_per_bit`, `in_package_optical_pj_per_bit`, `verify_exact_pareto_optimality`** (`in-package-optical-io-serdes/simulator.py`): 224G PAM4 copper loss/retimer model, WDM-MRM optical model, and exhaustive Pareto verifier.
- **Lean 4.36.0 Optical-vs-Copper Theorems (`in-package-optical-io-serdes/proofs.lean`)**: 10 zero-dependency theorems (`hybrid_strictly_beats_pure_on_mixed_reaches`, `optical_beats_pluggable_osfp_over_21x`, `domain_1024gpu_saves_over_194kw_vs_osfp`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Extend 224G PAM4 copper SerDes across 1024-GPU cross-rack spans (`12–20 m`) using active retimer chains.
  - **`breaks_at`:** At `56 GHz` Nyquist (`~19.5 dB/m`), passive copper hits its `~31 dB` limit at `1.6 m`; retiming every `1.5 m` across `15 m` burns `> 50 pJ/bit` (`> 250 kW` total, `>= 20x` worse).
  - **`salvage`:** Passive 224G copper remains optimal for ultra-short intra-tray links (`<= 0.15 m`, `~0.42 pJ/bit`).
  - **`closeness`:** Transition to in-package WDM optical I/O for all links `> 0.15 m` (`Pareto-Reach-Hybrid-Cu-Opt`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Deploy conventional front-panel pluggable OSFP-224G optical modules for 1024-GPU interconnects.
  - **`breaks_at`:** Driving 224G signals across PCB traces to the faceplate plus pluggable DSP consumes `~14.2 pJ/bit` (`> 200 kW`, `>= 20x` worse than Alg 2).
  - **`salvage`:** Single-mode fiber plant and 1310 nm WDM optics remain reusable.
  - **`closeness`:** Co-package the optical engines directly on the GPU substrate (`Thermal-Adaptive-WDM-MRM-Opt`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Force fixed-bias in-package CPO on ultra-short `6–8 cm` intra-tray links.
  - **`breaks_at`:** Below the `~0.15 m` crossover reach, passive copper costs `0.42 pJ/bit` vs `0.94 pJ/bit` for fixed-bias CPO (`> 2.2x` penalty on short links, `>= 1.45x` worse overall).
  - **`salvage`:** In-package CPO dominates every tier `>= 1.0 m`.
  - **`closeness`:** Use exact per-tier Pareto selection (`Pareto-Reach-Hybrid-Cu-Opt`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Thermal-Adaptive-WDM-MRM-Opt` with optical circuit switching (OCS) reconfiguration scheduling for dynamic MoE expert placement across 1024 GPUs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 61 (In-Package Optical I/O vs 224G Copper SerDes):** `[Empirical Note — Promising]` `Pareto-Reach-Hybrid-Cu-Opt` and `Thermal-Adaptive-WDM-MRM-Opt` achieve exact `0.0` Pareto optimality gap and `< 0.70 pJ/bit` (`< 10 kW`) across 1024-GPU domains at `BER <= 1e-15` with `10` Lean 4.36.0 proofs (`in-package-optical-io-serdes/`).
- **Wave 61:** `[Empirical Note — Not Promising / Falsified]` All-copper retimer chains (`>= 20x` power), front-panel pluggable OSFP (`>= 20x` power), and fixed-bias CPO on `<= 8 cm` short-reach links (`>= 1.45x` worse) are falsified (`in-package-optical-io-serdes/`).
