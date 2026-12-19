# Ledger: PI Feedback Bias Controller for Auxiliary-Loss-Free MoE Routing
- **Directory:** `moe-aux-loss-free-capacity-ctrl/`
- **Audit Section(s):** `Wave 65 — PI Feedback Bias Controller for Auxiliary-Loss-Free MoE Routing`
- **Verification Contract:** `python3 moe-aux-loss-free-capacity-ctrl/verify.py` (`PASS`), `/usr/bin/lean moe-aux-loss-free-capacity-ctrl/proofs.lean` (`PASS`), `pytest -q moe-aux-loss-free-capacity-ctrl/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 65 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`AuxLossFree-PI-BiasCtrl`** | `[PROMISING]` | `0.0` aux-loss gradient interference, `<= 1.30x` steady-state overload under sustained `+1.8..2.2` logit shift. | Exact gating (`< 1e-13`) | Integral state eliminates steady-state offset under step shifts |
| **`AntiWindup-Damped-PI-BiasCtrl`** | `[PROMISING]` | `0.0` aux grad, `<= 1.30x` steady-state overload, `0` dead experts, settles in `<= 15` steps (`>= 1.8x` tighter than P-only D2, `>= 3x` tighter than greedy D3). | Exact gating (`< 1e-13`) | Conditional anti-windup + derivative damping prevents overshoot and chattering |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `0` aux-grad interference, PI zero-error equilibrium, and anti-windup bounds. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Static-AuxLoss-GradientInterference`** | `[NOT PROMISING]` | Injects `> 0.05` router gradient interference while still suffering `>= 1.50x` steady-state overload. | Lossy (corrupts LM grad) | Couples load balancing directly into LM loss gradients |
| **Dead End D2: `Proportional-Only-NoIntegral-Bias`** | `[NOT PROMISING]` | Permanent steady-state offset (`>= 2.20x` overload) under sustained domain shift (`Ki = 0`). | Exact gating | Violates Internal Model Principle for step disturbances |
| **Dead End D3: `Uncontrolled-Greedy-TopK`** | `[NOT PROMISING]` | Catastrophic `>= 3.50x` expert overload under distribution shift. | Exact gating | No feedback mechanism against hot-expert runaway |

## Reusable Verified Primitives (For Other Problems)
- **`_simulate_controller` & `verify_zero_aux_grad_and_gating_parity`** (`moe-aux-loss-free-capacity-ctrl/simulator.py`): Anti-windup PI/PID bias controller for auxiliary-loss-free MoE routing.
- **Lean 4.36.0 Control Theorems (`moe-aux-loss-free-capacity-ctrl/proofs.lean`)**: `aux_loss_free_zero_grad_interference`, `pi_equilibrium_forces_zero_error`, `antiwindup_clamp_bounded`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Apply Switch/GShard static auxiliary load-balancing loss to router probabilities.
  - **`breaks_at`:** Injects `> 0.05` continuous router gradient interference (degrading LM perplexity) while still leaving `>= 1.50x` overload under sudden `+1.8..2.2` logit shifts.
  - **`salvage`:** Per-expert load-fraction telemetry `counts / target_load` directly drives PI error feedback.
  - **`closeness`:** Decouple load balancing from gradients by applying PI bias only to top-`k` selection scores.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Use proportional-only feedback bias (`Ki = 0`, `b = Kp * err`) without integral action.
  - **`breaks_at`:** Under a sustained step shift `+delta`, equilibrium `b* = Kp * e*` requires permanent error `e* != 0`, leaving `>= 2.20x` steady-state overload.
  - **`salvage`:** Proportional term provides fast immediate transient response.
  - **`closeness`:** Add a bounded integral accumulator (`Ki > 0`) with anti-windup clamping (`AntiWindup-Damped-PI-BiasCtrl`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Uncontrolled greedy top-`k` routing with zero bias and zero aux loss.
  - **`breaks_at`:** Sudden domain shift causes `>= 3.50x` peak/steady expert overload, stalling EP All-to-All and BCSR waves.
  - **`salvage`:** Unbiased `softmax(logits[selected])` gating weights are preserved verbatim in Alg 1 & Alg 2.
  - **`closeness`:** Add anti-windup PI selection bias (`AntiWindup-Damped-PI-BiasCtrl`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AntiWindup-Damped-PI-BiasCtrl` with `Dynamic-Tile-SplitK-BCSR-GEMM` (`moe-dropless-megablocks-bcsr/`) to guarantee bounded tail latency under real-time serving domain shifts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 65 (Auxiliary-Loss-Free PI Capacity Controller):** `[Empirical Note — Promising]` `AuxLossFree-PI-BiasCtrl` and `AntiWindup-Damped-PI-BiasCtrl` achieve `0.0` auxiliary-loss gradient interference, `<= 1.30x` steady-state overload under sustained distribution shifts, `0` dead experts, and `10` Lean 4.36.0 proofs (`moe-aux-loss-free-capacity-ctrl/`).
- **Wave 65:** `[Empirical Note — Not Promising / Falsified]` Static auxiliary loss (`> 0.05` grad interference, `>= 1.50x` overload), proportional-only bias (`>= 2.20x` steady offset), and uncontrolled greedy top-`k` (`>= 3.50x` collapse) are falsified (`moe-aux-loss-free-capacity-ctrl/`).
