# Ledger: VLA Action-Chunking Horizon & Temporal Ensembling Latency vs Tracking Error
- **Directory:** `vla-action-chunking-horizon-opt/`
- **Audit Section(s):** `Wave 79 — VLA Action-Chunking Horizon & Temporal Ensembling Latency vs Tracking Error`
- **Verification Contract:** `python3 vla-action-chunking-horizon-opt/verify.py` (`PASS`), `/usr/bin/lean vla-action-chunking-horizon-opt/proofs.lean` (`PASS`), `pytest -q vla-action-chunking-horizon-opt/` (`7 passed`)
- **Last Updated:** Loop 1 / Wave 79 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`RecedingHorizon-LatComp-ExpEnsemble`** | `[PROMISING]` | `~4.0x` fewer VLM calls (`S=4, H=16`), `0` real-time stalls, lower action jerk, `>1.8x` lower tracking RMSE than D2/D3. | Deterministic closed-loop | Fixed stride `S=4` still queries frequently during calm free-space motion |
| **`AdaptiveHorizon-DriftTriggered`** | `[PROMISING]` | `>=5.0x` fewer VLM calls (`S in [4, 10]`), `0` real-time stalls, triggers early replanning on contact innovation. | Deterministic closed-loop | Requires calibrated tracking-innovation threshold $\delta$ |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `4x` call reduction, D1 stall infeasibility, and adaptive call dominance. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `SingleStep-H1-NoChunking`** | `[NOT PROMISING]` | `>=100` deadline stalls over 200 ticks when $\tau_{\text{inf}}=4 > S=1$. | Deterministic | Real-time infeasible whenever VLM latency exceeds control period |
| **Dead End D2: `OpenLoop-H32-NoOverlap`** | `[NOT PROMISING]` | `>1.8x` higher tracking RMSE under contact disturbances with zero overlap smoothing. | Deterministic | Uncorrected open-loop drift accumulates linearly over 32 ticks |
| **Dead End D3: `Uncompensated-Latency-Chunking`** | `[NOT PROMISING]` | `>1.8x` higher tracking RMSE due to systematic 4-tick phase lag. | Deterministic | Executing `chunk[t - t_arrive]` applies actions computed for stale state $x_{t-\tau}$ |

## Reusable Verified Primitives (For Other Problems)
- **`simulate_vla_controller`** (`vla-action-chunking-horizon-opt/simulator.py`): Latency-compensated exponential temporal ensembling + innovation-triggered adaptive replanning loop.
- **Lean 4.36.0 Chunking Theorems (`vla-action-chunking-horizon-opt/proofs.lean`)**: 10 zero-dependency theorems (`single_step_d1_stalls_at_tau4`, `latency_horizon_conservation`, `adaptive_horizon_beats_fixed_stride4`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Query VLA single-step ($S=1, H=1$) at 50 Hz with 80 ms ($\tau_{\text{inf}}=4$) inference latency.
  - **`breaks_at`:** Real-time feasibility requires $\tau_{\text{inf}} \le S$ (proven in `single_step_d1_stalls_at_tau4`); at $S=1, \tau_{\text{inf}}=4$, `>=100/200` ticks stall waiting for in-flight inference.
  - **`salvage`:** Action chunking with $S \ge \tau_{\text{inf}}$ eliminates all deadline stalls.
  - **`closeness`:** Use `RecedingHorizon-LatComp-ExpEnsemble` ($S=4, H=16$).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Apply action chunking + temporal ensembling without discarding the first $\tau_{\text{inf}}$ stale actions.
  - **`breaks_at`:** At $\tau_{\text{inf}}=4$ ticks (80 ms), uncompensated indexing induces a 4-tick phase lag that inflates tracking RMSE by `>1.8x`.
  - **`salvage`:** Ensembling weights and chunking horizon remain valid; only the index offset changes from `t - t_arrive` to `t - t_obs`.
  - **`closeness`:** Enable `compensate_latency=True` (`RecedingHorizon-LatComp-ExpEnsemble`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AdaptiveHorizon-DriftTriggered` with `DDIM-100Hz-Policy` (`robot-diffusion-policy-ddim-100hz/`) for high-frequency bimanual manipulation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 79 (VLA Action-Chunking Horizon & Ensembling):** `[Empirical Note — Promising]` `RecedingHorizon-LatComp-ExpEnsemble` (`4.0x` call reduction) and `AdaptiveHorizon-DriftTriggered` (`>=5.0x` call reduction) achieve `0` real-time stalls, `>1.8x` lower RMSE than open-loop/uncompensated baselines, and `10` Lean 4.36.0 proofs (`vla-action-chunking-horizon-opt/`).
- **Wave 79:** `[Empirical Note — Not Promising / Falsified]` Single-step $H=1$ querying (`>=100` deadline stalls), open-loop $H=32$ (`>1.8x` RMSE), and latency-uncompensated chunking (`>1.8x` RMSE) are falsified (`vla-action-chunking-horizon-opt/`).
