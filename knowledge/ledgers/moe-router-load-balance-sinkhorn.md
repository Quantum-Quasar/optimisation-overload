# Ledger: Loss-Free Bias-Updated & Sinkhorn-Knopp Optimal-Transport MoE Routing
- **Directory:** `moe-router-load-balance-sinkhorn/`
- **Audit Section(s):** Wave 37 — MoE Routing Load Balance (Loss-Free Bias PID + Log-Domain Sinkhorn OT)
- **Verification Contract:** `python3 moe-router-load-balance-sinkhorn/verify.py` (`PASS`)
- **Last Updated:** Wave 37 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `LossFreeBiasPIDRouter`** | `[PROMISING]` | **0.00%** dropped tokens, **1.1172x** max/mean load, **0.7976** affinity, **0.0** aux grad interference | Exact zero-drop & zero grad interference | Decouples biased selection (`s+b`) from unperturbed gating (`sigmoid(s)`); zero-sum projection prevents bias drift |
| **Algo 2: `SinkhornOTTopKRouter`** | `[PROMISING]` | **0.00%** dropped tokens, **1.0000x** exact balance, **1.55e-11** marginal err, **0.7991** affinity, valid at $\tau=0.02$ | Exact capacity balance & $<10^{-10}$ OT marginals | Log-domain LSE Sinkhorn with dual gauge fixing `(u+c, v-c)` prevents FP64 overflow and achieves exact Birkhoff marginals |
| **F1: `NaiveTopKHardCapacity`** | `[NOT PROMISING]` | **41.31%** dropped token-slots (`846/2048` dropped) at $C_f = 1.0$ | Exact drop count | Zero slack at $C_f=1.0$; Zipfian hot experts saturate immediately |
| **F2: `HeavyAuxLossRouter`** | `[NOT PROMISING]` | **1.5311** L2 logit gradient interference; affinity drops to **0.7406** | Exact distortion | Auxiliary gradient perturbs router logits directly, flattening gating weights |
| **F3: `UnstabilizedLinearSinkhorn`** | `[NOT PROMISING]` | **NaN/Inf** numerical collapse (`numerical_valid = False`) at $\tau = 0.02$ | Numerical failure | `exp(S/tau)` overflows FP64 whenever $\max|S|/\tau > 709$ |

## Reusable Verified Primitives (For Other Problems)
- **`ZeroSumLossFreeBiasPID`**: Online PI expert-bias update with zero-sum projection (`b <- b - mean(b)`) preserving exact pairwise logit margins while keeping auxiliary gradient interference strictly `0.0`. Lives in `moe-router-load-balance-sinkhorn/simulator.py` (`route_loss_free_bias_pid`) and `proofs.lean` (`bias_shift_invariance_margin`, `zero_aux_gradient_interference`).
- **`LogDomainSinkhornGaugeFixedOT`**: Overflow-immune log-domain Sinkhorn-Knopp solver with dual shift gauge fixing (`mean(v) = 0`) and capacity-respecting top-$k$ repair guaranteeing 0 dropped tokens and `1.0000x` load balance. Lives in `simulator.py` (`route_sinkhorn_ot_topk`) and `proofs.lean` (`birkhoff_doubly_stochastic_total_mass`, `sinkhorn_dual_shift_invariance`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** F1 — Hard-capacity top-$k$ routing (`C_f = 1.0`) without load-balancing bias or optimal transport.
  - **`breaks_at`:** Any Zipfian logit skew $\ge 1.5$ at $C_f = 1.0$ (drops `41.31%` of slots at skew $= 3.0, E = 16$).
  - **`salvage`:** Pigeonhole bound `N * k - E * cap` provides an exact lower bound on drops when capacity is under-provisioned.
  - **`closeness`:** Only avoids drops when $C_f \ge \text{max\_load}/\text{mean\_load}$ (wasting $>3\times$ padded expert compute/memory).
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Balancing MoE experts via high-weight auxiliary loss ($\alpha = 0.5$) backpropagated into router logits.
  - **`breaks_at`:** $\alpha \ge 0.1$ under skewed routing: injects `1.5311` per-token L2 logit interference and degrades gating-weighted affinity from `0.7991` to `0.7406`.
  - **`salvage`:** Load-count histogram $f_j$ is reusable as a feedback signal if moved out of the differentiable loss into a non-differentiable bias update (Algo 1).
  - **`closeness`:** Tolerable only at tiny $\alpha \le 0.001$ on nearly uniform token distributions where imbalance is already mild.
- **`kind`:** `counterexample`
  - **`strategy`:** F3 — Linear-domain Sinkhorn-Knopp scaling $P = \exp(S/\tau)$ without log-sum-exp stabilization.
  - **`breaks_at`:** $\max|S|/\tau > 709$ in IEEE-754 FP64 (immediate `NaN`/`Inf` at $\tau = 0.02$, logit scale $20.0$).
  - **`salvage`:** Identical mathematical fixed point to log-domain Sinkhorn whenever $\max|S|/\tau \ll 50$.
  - **`closeness`:** Only safe for soft temperatures ($\tau \ge 1.0$) with bounded logits ($|S| \le 10$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `LogDomainSinkhornGaugeFixedOT` into a persistent warp-specialized Triton kernel for $E \le 256$ expert parallelism all-to-all dispatch.
- [ ] Compose `LossFreeBiasPIDRouter` with elastic hot-expert migration (`elastic-ep-moe-hot-expert-mig/`) under non-stationary domain shifts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 37 (MoE Load-Balance Routing):** `[Empirical Note — Promising]` `LossFreeBiasPIDRouter` and `SinkhornOTTopKRouter` eliminate the `41.31%` token drop rate of hard-capacity top-$k$ (`F1`) and the `1.5311` L2 gradient interference of heavy auxiliary losses (`F2`), achieving `0.00%` drops, `1.0000x–1.1172x` max/mean load, `1.55e-11` OT marginal parity, and sharp-temperature stability at $\tau=0.02$ (`moe-router-load-balance-sinkhorn/`, 10 Lean 4.36.0 theorems).
