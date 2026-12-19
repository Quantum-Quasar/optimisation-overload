# Ledger: Native Multi-Token Prediction (MTP) Auxiliary Head Self-Speculation Co-Design
- **Directory:** `multi-token-prediction-mtp-heads/`
- **Audit Section(s):** `Sec 4.3 / Sec 5.2`
- **Verification Contract:** `python3 multi-token-prediction-mtp-heads/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Adaptive-Confidence-MTP-Gate` | `[PROMISING]` | `1.72x` net decode speedup, `29.58%` lifetime TCO reduction, `34.6%` wasted verify (down from `52.5%` at $D=3$) at `7.2%` train FLOPs overhead | Yes (`TVD = 0`, exact rejection sampling) | Truncates active depth $d \le 2$ whenever survival falls below $(t_{\text{draft}} + t_{\text{ver}}) / t_{\text{base}}$ |
| `MTP-CoDesign-Pareto-D2` | `[PROMISING]` | Global static Pareto optimum across $D \in \{0..4\}$: `1.70x` speedup (`E[tau]=2.18`), `29.07%` TCO reduction, `7.2%` train overhead | Yes (`TVD = 0`) | Captures steep $k=1,2$ survival gains before exponential decay + linear verification cost invert efficiency |
| `NoMTP-Standard-AR-D0` | `[NOT PROMISING]` | `1.00x` speedup, `0.00%` TCO reduction (`12.00 ms/tok`) | Yes | Leaves HBM-bandwidth decode bottleneck completely unexploited |
| `DeepMTP-Static-D4` | `[NOT PROMISING]` | `14.4%` train FLOPs overhead, `63.2%` wasted verify, `1.58x` speedup, `23.86%` TCO savings (worse than $D=1$) | Yes | Marginal depth-3/4 survival ($S_3, S_4$) fails to cover linear `1.70 ms`/head verification cost |
| `Ungated-Static-D3-Mixed` | `[NOT PROMISING]` | `10.8%` train FLOPs overhead, `52.5%` wasted verify, `28.24%` TCO savings (dominated by $D=2$) | Yes | Verifying depth-3 unconditionally on high-entropy tokens wastes compute |

## Reusable Verified Primitives (For Other Problems)
- **Marginal Survival Break-Even Gate (`Adaptive-Confidence-MTP-Gate`, Lean: `mtp_speedup_crossover`, `confidence_gate_reduces_step_cost`)**: Exact runtime depth gate $S_k \ge (t_{\text{draft}} + t_{\text{ver}}) / t_{\text{base}}$ applicable to Medusa, EAGLE, and native MTP self-speculation.
- **Train-Serve Lifetime TCO Co-Design Evaluator (`MTPCoDesignSim.pareto_sweep_static`, Lean: `tco_amortization_threshold`)**: Jointly weighs pretraining FLOPs overhead against serving speedup amortization.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `DeepMTP-Static-D4` — Jointly training and verifying $D=4$ sequential MTP heads.
  - **`breaks_at`:** Depth $D \ge 4$ on mixed-entropy workloads where $S_4 < (t_{\text{draft}} + t_{\text{ver}}) / t_{\text{base}} \approx 0.142$ (`63.2%` wasted verify, `1.58x` speedup vs `1.72x` for gated $D=2$, `14.4%` training FLOPs penalty).
  - **`salvage`:** First two heads ($D=1, 2$) provide `>90%` of achievable speedup at half the training overhead.
  - **`closeness`:** Viable only for ultra-low-entropy boilerplate/code completion where $p_3, p_4 > 0.75$ continuously.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Ungated-Static-D3-Mixed` — Always verifying all $D=3$ MTP heads regardless of token entropy.
  - **`breaks_at`:** Workloads with $\ge 20\%$ high-entropy creative/math tokens (`52.5%` wasted verification tokens, `10.8%` train overhead, lower TCO savings `28.24%` vs `29.58%`).
  - **`salvage`:** Depth-3 head remains useful solely when gated selectively on low-entropy code spans.
  - **`closeness`:** Competitive only on pure code-completion serving with zero high-entropy chat traffic.
- **`kind`:** `known_barrier`
  - **`strategy`:** `NoMTP-Standard-AR-D0` — Autoregressive decoding without MTP auxiliary heads.
  - **`breaks_at`:** Low-to-moderate batch sizes ($B \le 32$) where decode is strictly HBM-bandwidth bound (`1.00x` vs `1.72x`).
  - **`salvage`:** Zero training overhead (`0.0%`) serves as exact baseline reference.
  - **`closeness`:** Preferable only for throwaway experimental models that will never be served at scale.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Co-design tree-structured top-2 branching on $D=2$ MTP heads (4-node verification tree) to lift acceptance on chat tokens without adding $D=3,4$ training FLOPs.
- [ ] Compose `Adaptive-Confidence-MTP-Gate` with `speculative-prefill-chunk-overlap/` so chunked prefill steps dynamically throttle MTP depth under tight ITL SLOs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.3 / 5.2:** `[Empirical Note — Promising]` Native MTP co-design (`multi-token-prediction-mtp-heads/`) proves $D^*=2$ is the static Pareto optimum (`1.70x` speedup, `29.07%` lifetime TCO reduction at `+7.2%` train FLOPs), and adding runtime marginal-survival confidence gating (`Adaptive-Confidence-MTP-Gate`) lifts speedup to `1.72x` (`29.58%` TCO savings) while slashing wasted verify tokens to `34.6%`.
- **Section 4.3:** `[Empirical Note — Not Promising / Falsified]` Deep static $D=4$ MTP (`14.4%` train overhead, `63.2%` wasted verify, `1.58x` speedup) and ungated $D=3$ (`52.5%` wasted verify) are falsified on mixed-entropy serving workloads.
