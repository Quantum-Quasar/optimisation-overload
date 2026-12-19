# Ledger: CFG Distillation + Interval-Limited CFG (2x NFE Reduction)
- **Directory:** `diffusion-cfg-distill-half-nfe/`
- **Audit Section(s):** `Wave 69 — CFG Distillation + Interval-Limited CFG (2x NFE Reduction)`
- **Verification Contract:** `python3 diffusion-cfg-distill-half-nfe/verify.py` (`PASS`), `/usr/bin/lean diffusion-cfg-distill-half-nfe/proofs.lean` (`PASS`), `pytest -q diffusion-cfg-distill-half-nfe/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 69 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`IntervalCFG-MidNoise-Gate`** | `[PROMISING]` | `1.33x` NFE reduction (`S + active` vs `2S`) with **lower** FID than full-schedule CFG and `>= 96%` mode accuracy. | Exact at `w=1.0` (`<1e-13`) | Eliminates low-noise variance collapse without any retraining |
| **`CFG-GuidanceDistill-wEmbed`** | `[PROMISING]` | **Exact `2.00x`** NFE reduction (`S` vs `2S`) with zero FID degradation (`FID <= Full-CFG`) and `>= 96%` mode accuracy. | Exact at `w=1.0` (`<1e-13`) | Requires lightweight guidance distillation of the interval-CFG teacher |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact `2x` NFE cut, interval ordering, and `4x` error penalty of step halving. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `FullSchedule-DualPass-CFG`** | `[NOT PROMISING]` | `1.00x` speedup (`2S` NFEs) and worse FID than interval-limited CFG. | Exact baseline | Low-noise guidance (`t < 0.25`) over-contracts sample variance |
| **Dead End D2: `DropCFG-w1-SinglePass`** | `[NOT PROMISING]` | Spikes FID by `> 2.5x` and drops mode accuracy below `85%`. | Lossy | Imperfect conditional score cannot separate classes without guidance |
| **Dead End D3: `NaiveHalfSteps-DualCFG`** | `[NOT PROMISING]` | Higher FID than `CFG-GuidanceDistill-wEmbed` at matched or lower NFE. | Lossy | Coarse ODE step size inflates global truncation error quadratically |

## Reusable Verified Primitives (For Other Problems)
- **`_exact_gmm_eps` + `_gaussian_fid`** (`diffusion-cfg-distill-half-nfe/simulator.py`): Analytic multi-class VP-schedule GMM score oracle and closed-form Gaussian Fréchet Distance evaluator.
- **Lean 4.36.0 CFG NFE Theorems (`diffusion-cfg-distill-half-nfe/proofs.lean`)**: 10 zero-dependency theorems (`distilled_exact_half_nfe`, `interval_strictly_beats_full`, `naive_half_steps_quadruples_error`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Drop Classifier-Free Guidance (`w=1.0`) to halve NFE without distillation.
  - **`breaks_at`:** Under realistic conditional score leakage (`0.35`), unguided sampling degrades FID by `> 2.5x` and drops class mode accuracy below `85%`.
  - **`salvage`:** Single-pass `1 NFE/step` execution is valid when the guided score is distilled into a `w`-conditioned student.
  - **`closeness`:** Distill the interval-CFG teacher into a single-pass student (`CFG-GuidanceDistill-wEmbed`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Keep dual-pass CFG and cut sampling steps drastically to match single-pass NFE budget.
  - **`breaks_at`:** Reducing steps multiplies step size $\Delta t$, inflating quadratic discretization error (`(2*dt)^2 = 4*dt^2`) and degrading FID above distilled CFG.
  - **`salvage`:** Dual-pass CFG is unnecessary outside `t in [0.35, 0.91]` even without distillation.
  - **`closeness`:** Use `IntervalCFG-MidNoise-Gate` (training-free `1.33x`) or `CFG-GuidanceDistill-wEmbed` (`2.00x`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CFG-GuidanceDistill-wEmbed` with 1-to-4-step Consistency distillation (`robot-diffusion-policy-ddim-100hz/`) for single-pass few-step generation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 69 (Diffusion CFG Distillation + Interval CFG):** `[Empirical Note — Promising]` `IntervalCFG-MidNoise-Gate` (`1.33x` training-free NFE cut) and `CFG-GuidanceDistill-wEmbed` (exact `2.00x` NFE cut) achieve zero FID degradation (strictly improving over full-schedule CFG) with `10` Lean 4.36.0 proofs (`diffusion-cfg-distill-half-nfe/`).
- **Wave 69:** `[Empirical Note — Not Promising / Falsified]` Dropping CFG (`> 2.5x` worse FID) and naive coarse-step dual-pass CFG are falsified (`diffusion-cfg-distill-half-nfe/`).
