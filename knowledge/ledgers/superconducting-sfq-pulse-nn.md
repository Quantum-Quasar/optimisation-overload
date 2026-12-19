# Ledger: Superconducting SFQ / AQFP Pulse-Stream Neural Inference with JJ Jitter Bounds
- **Directory:** `superconducting-sfq-pulse-nn/`
- **Audit Section(s):** `Wave 43`
- **Verification Contract:** `python3 superconducting-sfq-pulse-nn/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `JitterBounded-AQFP-PulseMAC-Scheduler` | `[PROMISING]` | `21.82 fJ/MAC` wall-plug (`2.52x` better than 300K CMOS `55.0 fJ/MAC`), `BER < 1e-15`, `512.0 GMAC/s` | Deterministic FP64 + 10 Lean 4 theorems | Requires adiabatic AQFP (`12 zJ/JJ`), retimed jitter compliance, and on-chip weight reuse $R \ge 610$ |
| `CryoWallPlug-SFQ-vs-CMOS-Pareto-Router` | `[PROMISING]` | `7`-point strictly monotonic Pareto frontier; exact minimum reuse threshold $R^* = 610$ | Deterministic FP64 + Lean 4 | Quantifies exact 4.2K cryocooler (`449.59x`) + I/O heat-leak crossover vs 300K CMOS |
| `StaticBiased-RSFQ-4K` | `[NOT PROMISING]` | `16,991.70 fJ/MAC` wall-plug (`308.94x` worse than CMOS) | Deterministic FP64 | `22x` static DC bias resistor dissipation amplified by `449.59x` 4.2K cooling |
| `Overclocked-50GHz-D64-NoRetime` | `[NOT PROMISING]` | `BER = 0.0017` (`> 1.7e6x` above $10^{-9}$ cap) | Exact erfc + Lean 4 | $\sqrt{64} \cdot 0.35\,\text{ps}$ JJ jitter collapses 10 ps half-period margin |
| `OffChip-WeightStream-R1` | `[NOT PROMISING]` | `28,781.51 fJ/MAC` (`523.3x` worse than CMOS) | Exact analytical + Lean 4 | Unamortized 300K$\to$4.2K I/O heat leak (`64 fJ/weight` $\times 449.59$) swamps compute |

## Reusable Verified Primitives (For Other Problems)
- **`Cryo4KIoReuseBreakeven`**: Exact minimum weight-reuse factor $R^* = \lceil E_{\text{IO},4\text{K}} / (E_{\text{CMOS}}/M_{4\text{K}} - E_{\text{comp},4\text{K}}) \rceil$ (`simulator.py::algo2_wall_plug_pareto_and_reuse_bound`, `proofs.lean::io_reuse_amortization_bound`).
- **`JosephsonJitterDepthEnvelope`**: $\sigma_{\text{tot}}(D) = \sigma_{\text{JJ}}\sqrt{D}$ timing-margin BER gate (`simulator.py::timing_ber`, `proofs.lean::jitter_variance_monotone_in_depth`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `StaticBiased-RSFQ-4K` — run classic resistive-bias RSFQ pulse-stream MACs at 4.2K.
  - **`breaks_at`:** Static DC bias resistors (`22x` dynamic) multiplied by `449.59x` 4.2K cryocooler overhead push wall-plug energy to `16,991.70 fJ/MAC` (`308.94x` worse than 300K CMOS).
  - **`salvage`:** JJ flux-quantum switching remains valid; only the resistive bias network fails.
  - **`closeness`:** Switching to zero-static-bias ERSFQ or adiabatic AQFP (`Algo1`) cuts wall-plug energy by `779x`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Overclocked-50GHz-D64-NoRetime` — clock SFQ logic at 50 GHz across 64 unretimed JJ stages.
  - **`breaks_at`:** Timing-slip BER hits `0.0017` vs `1e-9` cap because $\sigma_{\text{tot}} = 2.8\,\text{ps}$ eats the `8.2 ps` post-skew half-period margin.
  - **`salvage`:** 50 GHz SFQ works only with fine-grained pipelining ($D \le 4$) and ultra-low clock skew ($< 0.5\,\text{ps}$).
  - **`closeness`:** Retiming to $D \le 32$ at $4\text{--}15\,\text{GHz}$ restores `BER < 1e-15`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `OffChip-WeightStream-R1` — stream neural weights from 300K DRAM into the 4.2K cryostat per MAC (`R=1`).
  - **`breaks_at`:** 4.2K I/O heat load (`64 fJ/weight` $\times 449.59$) burns `28,781.51 fJ/MAC` wall-plug (`523.3x` worse than 300K CMOS).
  - **`salvage`:** AQFP compute core itself burns `< 1 fJ/MAC` wall-plug.
  - **`closeness`:** Requires on-chip cryogenic weight storage (e.g., superconducting MRAM/JJ-RAM or batch reuse $R \ge 610$, `Algo2`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Co-design AQFP compute with 77K cryo-CMOS intermediate cache stage (two-stage thermal bridge) to cut $R^*$ by $10\times$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 43 (`superconducting-sfq-pulse-nn`):** `[Empirical Note — Promising / Conditional]` Adiabatic AQFP pulse-stream inference beats 300K 3nm CMOS by `2.52x` on facility wall-plug energy (`21.82` vs `55.0 fJ/MAC`) even after `449.59x` 4.2K cryocooling — **strictly** conditional on zero static bias (ruling out RSFQ, `308.94x` worse) and weight reuse $R \ge 610$ (ruling out 300K-DRAM streaming, `523.3x` worse).
