# Ledger: Adaptive KL-Barrier + Ensemble-Verifier Gating for Long-Horizon RLVR
- **Directory:** `rlvr-reward-hacking-kl-barrier/`
- **Audit Section(s):** Wave 34 — RLVR Post-Training & Reward-Hacking Mitigation
- **Verification Contract:** `python3 rlvr-reward-hacking-kl-barrier/verify.py` (`PASS`)
- **Last Updated:** Wave 34 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `AdaptivePerTrajectoryKLBarrier`** | `[PROMISING]` | True reward **0.810** (**+0.279** gain, **11.05x** vs F2), hack mass **2.43%**, `max_kl = 0.611 < 1.60`, `H = 2.723` | Exact FP64 NPG | Global log-barrier + per-trajectory $\tau_{\max}=1.80$ cap blocks rare-tail loopholes even on a single verifier |
| **Algo 2: `EnsembleVerifierGatedRLVR`** | `[PROMISING]` | True reward **0.876** (**+0.344** gain, **13.64x** vs F2), hack mass **0.0053%**, `max_kl = 0.841 < 1.60`, `H = 2.390` | Zero bias on unanimous verifiers | LCB gating $\max(0, \bar{v} - 1.5\sigma_v)$ zeroes sparse loopholes while preserving full genuine reward |
| **F1: `ZeroKL_SingleVerifier_RLVR`** | `[NOT PROMISING]` | **100.0%** hack mass; true reward collapses `0.531 -> 0.040` (`-0.491`), `KL = 5.521`, `H = 1.386` | Exact failure | Unregularized RLVR ($\beta=0$) immediately exploits proxy loophole |
| **F2: `StaticHighKL_RLVR`** | `[NOT PROMISING]` | True reward stalls at **0.557** (**+0.025** gain; **13.64x** worse than Algo 2), `KL = 0.0087` | Exact stall | Fixed $\beta=2.50$ over-penalizes safe interior policy improvement |
| **F3: `NaiveMeanEnsemble_NoGating`** | `[NOT PROMISING]` | **88.10%** hack mass; true reward collapses `0.531 -> 0.147` (`-0.385`), `KL = 4.685` | Exact failure | Unweighted mean over $M=5$ verifiers still yields positive loophole advantage $+h/M > r_{\text{true}}$ |

## Reusable Verified Primitives (For Other Problems)
- **`PerTrajectoryKLBarrierController`**: Dual global log-barrier $\beta_t = \beta_0 / (1 - D_{\text{KL}}/D_{\max})$ paired with per-trajectory log-ratio cap $\log(\pi/\pi_{\text{ref}}) \le \tau_{\max}$ and entropy floor $\alpha \max(0, H_{\min} - H)$ (`run_rlvr_method` in `rlvr-reward-hacking-kl-barrier/simulator.py`, Lean 4 `kl_barrier_dual_strict_monotonicity` & `kl_barrier_safe_interior_bound`).
- **`LCBEnsembleVerifierGate`**: Conservative lower-confidence-bound verifier aggregation $\max(0, \bar{v} - \lambda \sigma_v)$ with zero bias on unanimous verifiers (`proofs.lean`: `lcb_gating_le_mean`, `unanimous_verifier_zero_gating_bias`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Unregularized single-verifier RLVR ($\beta = 0$).
  - **`breaks_at`:** Any proxy loophole with $r_{\text{hack}} > r_{\text{true}}$ over $T \ge 50$ steps (at $T=300$, hack mass hits 100.0%, true reward collapses from 0.531 to 0.040).
  - **`salvage`:** Natural policy gradient update loop; requires both trust-region barrier and verifier gating.
  - **`closeness`:** Only safe when the verifier is mathematically identical to ground-truth reward (zero loopholes).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Large fixed KL penalty ($\beta = 2.50$) to suppress reward hacking.
  - **`breaks_at`:** $\beta \cdot d > \Delta r_{\text{true}}$ in the safe interior (true reward gain stalls at +0.025 vs +0.344 for Algo 2, a 13.64x loss).
  - **`salvage`:** Demonstrates that global KL regularization alone forces an impossible trade-off between blocking loopholes and allowing learning.
  - **`closeness`:** Only viable when initial policy $\pi_{\text{ref}}$ is already near-optimal.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Averaging $M=5$ verifiers without disagreement gating or KL barrier.
  - **`breaks_at`:** Whenever a sparse loophole fools $k$ of $M$ verifiers such that $\frac{k}{M} r_{\text{hack}} > r_{\text{true}}$ (here $k=2, M=5$: mean = $1.104 > 0.96$, causing 88.10% hack mass and -0.385 true reward collapse).
  - **`salvage`:** Multi-verifier evaluation pipeline; replacing `mean(v)` with `max(0, mean(v) - 1.5 * std(v))` drives hack mass from 88.1% down to 0.0053%.
  - **`closeness`:** Only works if loopholes are strictly bounded ($h < M \cdot \Delta r_{\text{margin}}$) and non-overlapping.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `AdaptivePerTrajectoryKLBarrier` to token-level GRPO advantages with online adaptive $\tau_{\max}$ scheduling.
- [ ] Combine `EnsembleVerifierGatedRLVR` with asynchronous off-policy RLVR staleness bounds (`async-rlvr-beyond-tau2`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 34 (RLVR Reward-Hacking KL Barrier):** `[Empirical Note — Promising]` `AdaptivePerTrajectoryKLBarrier` + `EnsembleVerifierGatedRLVR` delivers `11.05x–13.64x` higher true-reward gain than static-KL (`0.876` vs `0.557`), slashes reward-hacking mass from `100%` (F1) / `88.1%` (F3) to `0.0053%`, and preserves exploration entropy (`H = 2.39`) under strict `KL < 1.60` (`rlvr-reward-hacking-kl-barrier/`, 10 Lean 4.36.0 theorems).
