# Ledger: EAGLE-3 Multi-Layer Hidden-Feature Fusion Draft Head Acceptance-Rate vs Latency
- **Directory:** `speculative-eagle3-feature-fuse/`
- **Audit Section(s):** `Wave 76 — EAGLE-3 Multi-Layer Hidden-Feature Fusion Draft Head Acceptance-Rate vs Latency`
- **Verification Contract:** `python3 speculative-eagle3-feature-fuse/verify.py` (`PASS`), `/usr/bin/lean speculative-eagle3-feature-fuse/proofs.lean` (`PASS`), `pytest -q speculative-eagle3-feature-fuse/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 76 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`EAGLE3-TriLayer-Fuse-Head`** | `[PROMISING]` | `2.49x` net speedup (`tau = 3.46`, `draft = 0.72 ms`): `+38.3%` vs EAGLE-1 (D1), `2.18x` vs AllLayer-Concat (D2). | Exact (`TVD = 2.5e-17`) | 3 spaced layers capture syntactic+semantic+lexical cues at `< 5%` draft cost |
| **`Entropy-Adaptive-EAGLE3-Depth`** | `[PROMISING]` | `2.70x` net speedup (`tau = 3.66`, `K = 5.50`), `1.45x` on high-entropy spans (`+43.6%` vs D3 `K = 12`). | Exact (`TVD = 2.5e-17`) | Stops drafting at marginal break-even depth, eliminating high-entropy tail waste |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving lossless rejection mass, `> 26x` width gap, and tail-step waste. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `TopLayer-Only-EAGLE1`** | `[NOT PROMISING]` | `1.80x` speedup (`tau = 2.41`), `-33.3%` slower than `Entropy-Adaptive-EAGLE3-Depth`. | Exact baseline | Top hidden state alone loses early syntactic/semantic draft accuracy |
| **Dead End D2: `AllLayer-Concat-DraftHead`** | `[NOT PROMISING]` | `1.14x` overall speedup, `0.58x` **net slowdown** on high-entropy spans (`draft = 4.95 ms/step`). | Exact baseline | `[80d -> d]` projection weight-load overhead wipes out `+0.015` alpha gain |
| **Dead End D3: `Fixed-Deep-Draft-K12`** | `[NOT PROMISING]` | `2.37x` overall, collapses to `1.01x` on high-entropy spans. | Exact baseline | Tail steps `5–12` add pure latency when survival probability `< 4%` |

## Reusable Verified Primitives (For Other Problems)
- **`verify_lossless_rejection_parity` & `choose_adaptive_k`** (`speculative-eagle3-feature-fuse/simulator.py`): Exact FP64 lossless rejection-sampling TVD checker and marginal break-even draft-depth optimizer.
- **Lean 4.36.0 Speculative Fusion Theorems (`speculative-eagle3-feature-fuse/proofs.lean`)**: 10 zero-dependency theorems (`lossless_rejection_exact_mass`, `alllayer_80_exceeds_26x_trilayer`, `wasted_tail_steps_add_pure_latency`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `gap`
  - **`strategy`:** Dead End D1 — Condition draft head strictly on final target layer `h_L` (EAGLE-1).
  - **`breaks_at`:** Multi-step drafting (`K >= 4`) on code and reasoning workloads where low/mid-layer features boost `alpha` by `+0.15–0.17` (`tau` stalls at `2.41` vs `3.46`, `1.80x` vs `2.49x`).
  - **`salvage`:** Ultra-low draft step latency (`0.61 ms`) and zero extra KV/feature tap plumbing.
  - **`closeness`:** Tap 3 spaced layers `{2, L/2, L-2}` into a fused `[3d -> d]` projection (`EAGLE3-TriLayer-Fuse-Head`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Concatenate hidden states from all `L = 80` target layers into `[80d -> d]`.
  - **`breaks_at`:** Any deep model (`L >= 32`) where projection HBM read scales linearly with `L` (`4.95 ms/step` at `L = 80`, collapsing speedup to `1.14x` and `0.58x` on high-entropy spans).
  - **`salvage`:** Confirms diminishing returns beyond 3 well-spaced layers (`+0.015` alpha).
  - **`closeness`:** Restrict feature fusion to 3 spaced layers (`EAGLE3-TriLayer-Fuse-Head`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Use fixed deep drafting `K = 12` across all prompt entropies.
  - **`breaks_at`:** High-entropy creative/dialogue spans (`alpha <= 0.45`), where `0.44^5 = 1.6%` survival collapses speedup to `1.01x`.
  - **`salvage`:** Deep drafting (`K = 8–12`) pays off on deterministic boilerplate/code spans (`alpha >= 0.87`).
  - **`closeness`:** Gate draft depth dynamically by online entropy/acceptance break-even (`Entropy-Adaptive-EAGLE3-Depth`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Entropy-Adaptive-EAGLE3-Depth` with tree-structured verification masks (`token-tree-attention-mask-pack/`) to branch top-2 draft continuations on medium-entropy tokens.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 76 (EAGLE-3 Multi-Layer Feature Fusion):** `[Empirical Note — Promising]` `EAGLE3-TriLayer-Fuse-Head` (`2.49x`) and `Entropy-Adaptive-EAGLE3-Depth` (`2.70x` overall, `1.45x` high-entropy, lossless `TVD = 2.5e-17`) beat EAGLE-1 (`1.80x`) and AllLayer-Concat (`1.14x`), with `10` Lean 4.36.0 proofs (`speculative-eagle3-feature-fuse/`).
- **Wave 76:** `[Empirical Note — Not Promising / Falsified]` `TopLayer-Only-EAGLE1` (`1.80x`), `AllLayer-Concat-DraftHead` (`0.58x` high-entropy slowdown), and `Fixed-Deep-Draft-K12` (`1.01x` high-entropy) are falsified (`speculative-eagle3-feature-fuse/`).
