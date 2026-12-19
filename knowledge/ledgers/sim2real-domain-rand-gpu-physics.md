# Ledger: Batched GPU Rigid/Soft-Body Physics Rollout & Adaptive DR-MDP Curriculum (10,000x Parallel)
- **Directory:** `sim2real-domain-rand-gpu-physics/`
- **Audit Section(s):** `Wave 48 — Batched GPU Rigid/Soft-Body Physics Rollout & Adaptive Domain-Randomization Curriculum (DR-MDP)`
- **Verification Contract:** `python3 sim2real-domain-rand-gpu-physics/verify.py` (`PASS`)
- **Last Updated:** Wave 48 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`BatchedXPBD-GPU`** (Branchless SoA-Batched XPBD Rigid/Soft Solver) | `[PROMISING]` | **`552.7 M env-steps/s`** (**`34.6x`** vs F3 `16.0 M/s`), **`0.810`** OOD transfer, **`0.00e+00`** FP64 solver parity | **Yes** (`0.00e+00` pos & vel diff vs scalar XPBD; 8 Lean 4 theorems) | Breaks on wildly heterogeneous deformable meshes (>500 dynamic contacts/env) needing dynamic island splitting |
| **`RegretDR-Curriculum`** (Regret-Guided Contextual DR-MDP with Entropy Floor) | `[PROMISING]` | **`0.764`** worst-decile CVaR-10% (**`2.05x`** vs F1 `0.372`, **`+12.6%`** vs Algo 1 `0.637`), **`0.809`** OOD transfer, **`34.2%`** lower grad variance vs F1 (`0.2339` vs `0.3553`) | **Yes** (entropy floor guarantees full support; Lean Theorem 5) | Requires real-world target physics to lie inside the parameterized DR support $\Xi$ |
| **`Naive-Wide-UDR`** (F1) | `[NOT PROMISING]` | `0.561` OOD transfer, `0.372` CVaR-10% (`2.05x` worse), `0.3553` grad variance | Yes | Wastes 40% of rollouts on physically unsolvable corner regimes (`regret_curriculum_strictly_beats_udr_frontier_mass`) |
| **`Zero-DR-Nominal`** (F2) | `[NOT PROMISING]` | `0.980` nominal but `0.153` OOD transfer (`5.29x` worse) & `0.119` CVaR-10% | Yes | Zero rollout coverage on shifted real-world physics (`zero_dr_zero_ood_coverage`) |
| **`Unbatched-AoS-HostSync`** (F3) | `[NOT PROMISING]` | `16.0 M env-steps/s` (`34.6x` slower), `0.192` OOD transfer | Yes | Uncoalesced AoS stride + per-step PCIe host sync starves GPU SMs (`soa_batched_beats_aos_sync_step_time`) |

## Reusable Verified Primitives (For Other Problems)
- **`xpbd_step_batched_soa` (`sim2real-domain-rand-gpu-physics/simulator.py`)**: Exact branchless SoA-vectorized XPBD rigid/soft-body contact solver (`0.00e+00` FP64 parity, unconditionally division-safe across $\alpha \ge 0$).
- **`soa_batched_beats_aos_sync_step_time` & `xpbd_compliance_denominator_pos` (`sim2real-domain-rand-gpu-physics/proofs.lean`)**: Machine-checked Lean 4.36.0 GPU batching and XPBD compliance-safety certificates.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Static Uniform Domain Randomization across the entire wide physics hypercube (`Naive-Wide-UDR`).
  - **`breaks_at`:** When `40%` of the wide hypercube consists of physically unsolvable corner cases, PPO/actor-critic gradient variance rises to `0.3553` (`+52%` vs `RegretDR`), stalling OOD transfer at `0.561` and worst-decile CVaR at `0.372`.
  - **`salvage`:** Uniform sampling remains useful *only* as the `10%` anti-forgetting entropy floor inside `RegretDR-Curriculum`.
  - **`closeness`:** Competitive only when the DR range is hand-tuned tightly around feasible dynamics (`<5%` infeasible volume) and training compute is unbounded.
- **`kind`:** `counterexample`
  - **`strategy`:** Training strictly on nominal physics parameters (`Zero-DR-Nominal`) to maximize nominal reward convergence speed.
  - **`breaks_at`:** Reaches `0.980` nominal success but drops `5.29x` to `0.153` OOD sim2real transfer (`0.119` CVaR-10%) under real-world friction/compliance shifts.
  - **`salvage`:** Nominal physics rollouts provide a clean warm-start initialization for round 0 of `RegretDR-Curriculum`.
  - **`closeness`:** Only viable when real-world plant identification matches simulation within `<2%` parameter error.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Per-environment sequential AoS physics stepping with per-step host-device synchronization (`Unbatched-AoS-HostSync`).
  - **`breaks_at`:** At $N = 10{,}000$ envs, per-env launch overhead + `18 us` host sync + `3.2x` uncoalesced AoS bandwidth caps throughput at `16.0 M env-steps/s` (`34.6x` slower than `BatchedXPBD-GPU`), starving policy updates (`0.192` OOD success).
  - **`salvage`:** Scalar XPBD contact math is identical (`0.00e+00` diff) once transposed to SoA and fused across the rollout horizon.
  - **`closeness`:** Only tolerable for small-scale CPU debugging ($N \le 32$ environments).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `BatchedXPBD-GPU` with FP16/BF16 warm-started contact impulses (keeping FP32 accumulation for compliance denominators) to push past `1B env-steps/s` on Blackwell.
- [ ] Pair `RegretDR-Curriculum` with online real-to-sim system-identification updates from deployed robots.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 48 (Batched GPU Physics & Adaptive DR-MDP):** `[Empirical Note — Promising]` `BatchedXPBD-GPU` + `RegretDR-Curriculum` achieves `552.7 M env-steps/s` at $N=10{,}000$ (`34.6x` vs unbatched AoS+sync, `0.00e+00` FP64 solver parity), boosts worst-decile CVaR-10% sim2real transfer `2.05x` vs naive wide UDR (`0.764` vs `0.372`), achieves `0.809` OOD transfer (`5.29x` vs Zero-DR), and cuts gradient variance `34.2%` (8 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Wide UDR stalls CVaR at `0.372`, Zero-DR collapses to `0.153` OOD, and unbatched AoS+sync throttles throughput `34.6x`.
