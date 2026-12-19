# Graveyard: Rejected Naive Designs (`speculative-draft-tree-adaptive-depth`)

All failure modes below were reproduced deterministically in `sim.py` on 1× H100-SXM5 80GB (70B FP8 target + 1.5B FP8 draft head, ridge point $N_{\text{ridge}} = 214.3$ verified tokens/step) and formalized in `proofs.lean`.

## 1. Static Wide Draft Tree (`depth=4, fanout=3, K=32` — Static Medusa/EAGLE-style Tree)
- **Failure Mode (`hardware_wall` / `regime_inversion`):** Verifying `K = 32` candidate nodes per sequence is nearly free at `B = 1..4` (`3.08x..3.24x` speedup at `alpha = 0.7`), but multiplies verification tokens by `32×`, slamming into the H100 FP8 compute ridge point (`B * K > 214.3`) by `B = 8`.
- **Exact `breaks_at`:**
  - `B >= 16` at low confidence (`alpha = 0.3`): inverts below Autoregressive decoding (`0.96x`, collapsing to `0.15x` at `B = 128`).
  - `B >= 32` at typical confidence (`alpha = 0.7`): inverts to `0.76x` vs AR (`0.41x` at `B = 64`, `0.23x` at `B = 128`), and `0.73x -> 0.22x` on the mixed-entropy dynamic trace (`B = 32..128`).
- **Why Rejected:** Any static wide tree without batch-aware fan-out contraction becomes a severe throughput regression in multi-user serving.

## 2. Fixed-Depth Chain Speculative Decoding (`gamma = 5, K = 6`)
- **Failure Mode (`regime_inversion`):** Ignores both batch-size compute saturation (`B * 6 > N_ridge` for `B >= 36`) and local draft entropy. Pays `5` sequential draft steps + `6×` verification tokens even when confidence is low (`alpha = 0.3`) or batch size is large (`B >= 64`).
- **Exact `breaks_at`:**
  - `B >= 64` at `alpha = 0.3`: inverts below AR (`0.76x`, dropping to `0.45x` at `B = 128`).
  - `B >= 128` at `alpha = 0.5..0.7` and on the mixed-entropy trace: inverts below AR (`0.61x` at `alpha = 0.5`, `0.92x` at `alpha = 0.7`, `0.94x` on mixed-entropy trace).
  - At `B = 1, alpha = 0.7`: leaves `-0.77x` speedup on the table (`2.55x` vs `3.32x` for `AdaptTree-SpecDec`) because a width-1 chain under-utilizes the HBM-bound verification plateau.
- **Why Rejected:** Simultaneously sub-optimal at `B = 1` (too narrow) and regressive at `B >= 64..128` (too deep).

## 3. Entropy-Only Adaptive Depth (Ignoring Batch Size `B`)
- **Failure Mode (`false_step`):** Adjusting depth/fan-out solely from draft entropy `H` (e.g., expanding to `gamma = 6, K = 40` whenever `alpha >= 0.7`) works well at `B = 1` (`3.32x`), but triggers catastrophic compute-bound verification stalls at `B = 32..128` whenever high-confidence boilerplate spans occur in a large batch (`B * 40 = 1280..5120 >> 214.3` -> `0.20x..0.70x` slowdown).
- **Exact `breaks_at`:** `B >= 16` on high-confidence spans (`alpha >= 0.7`), where `B * K = 640 > 3 * N_ridge`.
- **Why Rejected:** Optimal speculation geometry is jointly determined by `(H, B)` — confidence gating without batch-roofline awareness reproduces the static wide-tree collapse on easy prompts.

## 4. Batch-Only Static Depth Schedule (Ignoring Draft Entropy `H`)
- **Failure Mode (`overhead_exceeds_gain`):** Sizing `K` purely as `floor(N_ridge / B)` without entropy gating wastes draft latency and verification compute on high-entropy spans (`alpha = 0.28..0.35`, where `E_acc < 0.5` tokens) and under-speculates on easy high-confidence spans (`alpha = 0.85..0.92`).
- **Exact `breaks_at`:** On the mixed-entropy dynamic trace at `B = 1..16`, failing to modulate `(gamma, fanout)` with entropy loses `0.35x..0.55x` speedup relative to `AdaptTree-SpecDec` (`3.49x` at `B = 1`, `2.87x` at `B = 16`) and triggers `< 1.0x` regressions when `alpha <= 0.15` at high batch (`B = 256`).
- **Why Rejected:** Both batch-roofline gating AND entropy-based confidence gating are required to achieve Pareto dominance across all `(B, alpha)` regimes.
