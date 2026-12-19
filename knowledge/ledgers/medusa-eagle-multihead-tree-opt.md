# Ledger: Optimal EAGLE-3 Multi-Head Tree Topology & Dynamic Draft-Depth Controller
- **Directory:** `medusa-eagle-multihead-tree-opt/`
- **Audit Section(s):** `Sec 4.4 (Wave 33 — Optimal EAGLE-3 Tree Topology & Roofline-Aware Dynamic Draft-Depth Controller)`
- **Verification Contract:** `python3 medusa-eagle-multihead-tree-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 33 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Eagle3-Roofline-OptTree`** | `[PROMISING]` | `E[tau] = 4.2225` at `M=32, D=6` (`+26.72%` vs `kAry3` `3.3322`, `+38.56%` vs `IndepHeads` `3.0474`); lossless verification `max TVD = 2.131e-16` | Exact (`TVD < 1e-14`, Lean Theorems 1–4) | Requires calibrated per-depth/rank acceptance profile `p(d, r)` |
| **`Roofline-DynDepth-Ctrl`** | `[PROMISING]` | B200 70B FP8 (`L=4096`): `4.01x` AR (`B=1, M*=64`), `3.37x` AR (`B=32, M*=12`), `2.94x` AR / `5.52x` vs Static64 (`B=128, M*=4`), `2.97x` AR / `6.49x` vs Static64 (`B=256, M*=4`), exact `M*=0` fallback (`B=512, L=256`); H100 `4.19x` (`B=1`), `5.35x` vs Static64 (`B=128`) | Exact roofline optimum (Lean Theorems 5–8) | Assumes accurate online estimation of active batch `B` and context length `L` |
| **`Static-FullTree-HighBatch`** | `[NOT PROMISING]` | Regresses below pure AR at `B=32` (`0.98x`), collapsing to `0.53x` AR at `B=128` and `0.46x` AR at `B=256` on B200 (`0.56x` at `B=128` on H100) | Exact roofline counterexample (Lean Theorem 7) | Compute-bound verification FLOPs scale as `B * (1 + M)` while `E[tau]` saturates |
| **`Uniform-Complete-kAry-Tree`** | `[NOT PROMISING]` | `E[tau] = 3.3322` at `M=32` (`-21.08%` vs `OptTree`) | Exact tree evaluation | Wastes node budget on low-probability deep right siblings under Zipfian rank decay |
| **`Naive-Independent-Head-Draft`** | `[NOT PROMISING]` | `E[tau] = 3.0474` at `M=32` (`-27.83%` vs EAGLE-3) | Exact (Lean Theorem 9) | Independent heads lack token/feature conditioning at depth `d >= 2` |

## Reusable Verified Primitives (For Other Problems)
- **`PrefixProduct-OptTree-Builder` (`simulator.py:build_optimal_eagle_tree`, Lean Theorems 1–2):** $O(M \log(MK))$ exact max-heap tree builder guaranteed to return the globally optimal prefix-closed draft tree for any monotone acceptance profile.
- **`Roofline-DynDepth-Controller` (`simulator.py:roofline_dynamic_controller`, Lean Theorems 5–8):** Closed-form batch-size roofline controller smoothly contracting $(M^*, D^*) \to (0, 0)$ with guaranteed non-regression vs pure AR.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Static-FullTree-HighBatch` — deploying a fixed large speculative tree (`M=64, D=6`) across all serving batch sizes.
  - **`breaks_at`:** On B200 (70B FP8, `L=4096`), crosses below `1.0x` AR by `B=32` (`0.98x`) and collapses to `0.53x` AR at `B=128` and `0.46x` AR at `B=256` (`0.56x` AR on H100 at `B=128`), because verification FLOPs scale linearly with `B * (1 + M)` once compute-bound while `E[tau] = 4.61 << 65`.
  - **`salvage`:** `M=64` remains optimal at `B=1..4` (`4.01x–4.03x` AR); wrap it inside `Roofline-DynDepth-Ctrl` to contract `M*` smoothly as `B` rises.
  - **`closeness`:** Viable only in strictly memory-bound low-batch regimes (`B * (1 + M) <= ridge_ai`).
- **`kind`:** `false_step`
  - **`strategy`:** `Uniform-Complete-kAry-Tree` — allocating draft tree nodes symmetrically (`k=3`) via breadth-first expansion.
  - **`breaks_at`:** Under Zipfian sibling acceptance (`alpha=1.65`), symmetric expansion spends $>50\%$ of its `M=32` budget on low-probability branches, dropping `E[tau]` from `4.2225` to `3.3322` (`-21.08%`).
  - **`salvage`:** BFS tree attention mask encoding is reusable; replace node selection with `PrefixProduct-OptTree-Builder`.
  - **`closeness`:** Optimal only under perfectly uniform sibling probabilities (`alpha = 0`), which does not occur in language models.
- **`kind`:** `known_barrier`
  - **`strategy`:** `Naive-Independent-Head-Draft` — Medusa-style parallel independent heads without autoregressive feature conditioning.
  - **`breaks_at`:** Unconditioned depth decay (`0.72^(d-1)`) caps `E[tau]` at `3.0474` for `M=32` (`-27.83%` vs EAGLE-3 feature-conditioned drafting).
  - **`salvage`:** Independent heads incur zero sequential draft-step latency; useful only at `D <= 2` when draft-head latency dominates verify time.
  - **`closeness`:** Competitive only when draft-step latency exceeds `~30%` of target verify latency and `D <= 2`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Couple `Roofline-DynDepth-Ctrl` with `constrained-fsm-grammar-mask-zero/` so tree branching shrinks automatically on deterministic FSM states where `|A(s)| = 1`.
- [ ] Compose with `continuous-batching-slo-edf-sched/` to adapt `M*` jointly with TPOT SLO slack.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4:** `[Empirical Note — Promising]` `Eagle3-Roofline-OptTree` + `Roofline-DynDepth-Ctrl` (`medusa-eagle-multihead-tree-opt/`, 9 Lean 4.36.0 core theorems, `max TVD = 2.131e-16`) lift `M=32` expected accepted tokens `+26.72%` vs uniform 3-ary trees (`4.2225` vs `3.3322`) and `+38.56%` vs independent heads (`3.0474`), sustaining `4.01x` AR at `B=1` and `2.97x` AR (`6.49x` vs static `M=64`) at `B=256` on B200 with exact `M*=0` compute-bound fallback.
- **Section 4.4:** `[Empirical Note — Not Promising / Falsified]` Static `M=64` speculative trees regress below pure AR by `B=32` (`0.98x`) and collapse to `0.46x` AR at `B=256` on B200 (`0.56x` at `B=128` on H100); uniform $k$-ary trees and independent unconditioned heads lose `21.08%–27.83%` expected tokens at `M=32`.
