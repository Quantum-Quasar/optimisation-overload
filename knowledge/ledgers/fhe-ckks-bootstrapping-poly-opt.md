# Ledger: CKKS FHE Minimax Polynomial Approximation & Bootstrapping Minimization
- **Directory:** `fhe-ckks-bootstrapping-poly-opt/`
- **Audit Section(s):** Wave 49 — Private & Encrypted Inference (CKKS FHE)
- **Verification Contract:** `python3 fhe-ckks-bootstrapping-poly-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 49 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `CompositeMinimaxBSGSEvaluator`** | `[PROMISING]` | ReLU `L_inf=0.01682` (depth 7, eff deg 28); GELU `L_inf=0.00350` (depth 4 vs 11); Softmax `L_inf=0.00011` (`relL2=0.00020`, depth 14) | Bounded FP64 parity | Composite odd minimax sign + Chebyshev PS-BSGS + $2^r$-squaring Goldschmidt cuts depth logarithmically while preserving accuracy |
| **Algo 2: `DPBootstrapLevelScheduler`** | `[PROMISING]` | **5** bootstraps vs **12** for F2 (**2.40x** boot reduction, **2.27x** FHE cost speedup: `996.0` vs `2256.0`; **2.14x** vs F1) | Exact DP minimum | Packs multiple Transformer layers within $L_{\text{avail}}=14$ instead of resetting levels after every activation |
| **F1: `MonomialTaylorHornerEval`** | `[NOT PROMISING]` | GELU `L_inf=71.44` on `[-4, 4]`; depth `11` forces `2136.0` FHE cost (**2.14x** slower) | Fails accuracy | Maclaurin tail explodes outside `[-2, 2]` and Horner's linear depth forces per-layer bootstrapping |
| **F2: `GreedyPerLayerBootstrap`** | `[NOT PROMISING]` | **12** bootstraps (**2.40x** waste); FHE cost `2256.0` (**2.27x** overhead) | Exact schedule | Wastes unused CKKS levels whenever $L_{\text{avail}} \ge 2 \cdot \ell_{\text{layer}}$ |
| **F3: `UnscaledSoftmaxHighDegreePoly`** | `[NOT PROMISING]` | Softmax `L_inf=0.6890`, `relL2=1.4269` (**142.7%** error) | Fails accuracy | Direct monomial $\exp$ on `[-8, 0]` suffers alternating-sign overshoot without $2^r$ range reduction |

## Reusable Verified Primitives (For Other Problems)
- **`CompositeMinimaxSignAndBSGS`**: 3-stage odd degree-3 minimax sign evaluator + Chebyshev Paterson-Stockmeyer BSGS depth/mult scheduler (`algo1_composite_minimax_relu`, `eval_chebyshev_bsgs` in `fhe-ckks-bootstrapping-poly-opt/simulator.py`, Lean 4 `composite_sign_beats_horner_mults`, `bsgs_mults_le_monomial`).
- **`RangeReducedGoldschmidtSoftmax`**: $2^r$-squaring exponential + Goldschmidt reciprocal (`algo1_range_reduced_softmax`, Lean 4 `repeated_square_pow_two`).
- **`DPBootstrapLevelPacker`**: Exact $O(n^2)$ DP level-budget partitioner (`algo2_dp_bootstrap_scheduler`, Lean 4 `dp_packing_strictly_beats_per_layer_12`, `fhe_cost_strictly_lower_with_fewer_bootstraps`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Approximating GELU via degree-11 Maclaurin/Taylor monomial series evaluated with Horner's method.
  - **`breaks_at`:** $|x| > 2.5$ (on $[-4, 4]$, `L_inf` explodes to `71.44`, and Horner depth `11` inflates 12-layer FHE cost by `2.14x`).
  - **`salvage`:** Horner's method is still simple for degree $\le 3$ linear/quadratic polynomials.
  - **`closeness`:** Only viable if activations are strictly clipped to $[-1, 1]$ and evaluated via BSGS rather than Horner.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Inserting a CKKS bootstrap immediately after every nonlinear activation layer.
  - **`breaks_at`:** $L_{\text{avail}} \ge 2 \cdot \ell_{\text{layer}}$ (at $L_{\text{avail}} = 14, \ell_{\text{layer}} = 6$, wastes 7 redundant bootstraps across 12 layers, `2.27x` total cost overhead).
  - **`salvage`:** Trivial $O(1)$ scheduling logic; valid upper bound on bootstrap count.
  - **`closeness`:** Only matches DP optimality when a single layer consumes $> L_{\text{avail}} / 2$ levels.
- **`kind`:** `counterexample`
  - **`strategy`:** F3 — Evaluating $\exp(z)$ directly with a single monomial polynomial on $[-8, 0]$ for encrypted Softmax.
  - **`breaks_at`:** $|z| > 3$ (on $[-8, 0]$, alternating-sign tail overshoot drives Softmax `L_inf=0.6890` and `relL2=1.4269`).
  - **`salvage`:** Low-degree polynomial $\exp$ is accurate once range-reduced to $[-0.5, 0]$ via $z / 2^r$ and $r$ squarings.
  - **`closeness`:** Only usable if attention logits are tightly clamped to $[-2, 0]$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `DPBootstrapLevelScheduler` to 2D slot-packing rotation minimization (BSGS baby-step hoisting across QKV heads).
- [ ] Compose `CompositeMinimaxBSGSEvaluator` with SIMD batching over $N=2^{15}$ CKKS slots for amortized per-token encrypted latency.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 49 (CKKS FHE Polynomial & Bootstrapping Optimization):** `[Empirical Note — Promising]` `CompositeMinimaxBSGSEvaluator` + `DPBootstrapLevelScheduler` achieves `L_inf=0.00350` GELU (depth 4) and `L_inf=0.00011` Softmax (depth 14) while cutting 12-layer CKKS bootstraps `2.40x` (`5` vs `12`) and total FHE cost `2.27x` vs greedy per-layer bootstrapping (`fhe-ckks-bootstrapping-poly-opt/`, 10 Lean 4.36.0 theorems).
