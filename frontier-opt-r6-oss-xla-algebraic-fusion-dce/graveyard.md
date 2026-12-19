# Graveyard: Rejected & Failed HLO Optimization Designs

All failure modes below are deterministically verified by `sim.py` and `verify.py`.

---

## 1. `Unfused-Eager-HLO` (No Algebraic Simplification, No DCE, No MOF)
- **Design:** Launch one GPU kernel per HLO op, writing every intermediate tensor (`t1`, `t2`, `r1`, `r2`, `H`, `gate`, `up`, `b_exp`, `dead1`, `dead2`) to HBM and reading it back.
- **Failure Mode:** Massive memory-bandwidth wall: `3.98×–6.67×` excess HBM traffic and `6–9×` excess kernel launches.
- **Quantitative Breakdown (`sim.py`):**
  - `SwiGLU-LayoutChurn-MOF`: `10.00 MB` HBM traffic, `9` kernels vs **`1.50 MB` (`6.67×` reduction), `1` kernel** under full XLA pipeline.
  - `BcastPushdown-DualHead`: `6.01 MB` HBM traffic, `6` kernels vs **`1.51 MB` (`3.98×` reduction), `1` kernel**.
  - `3Way-MOF-DCE-Transpose`: `8.50 MB` HBM traffic, `8` kernels vs **`2.00 MB` (`4.25×` reduction), `1` kernel**.

## 2. `Algebraic-Only-No-MOF` (Running AlgebraicSimplifier + DCE Without Multi-Output Fusion)
- **Design:** Eliminate inverse transposes, chained reshapes, and dead code, but leave the shared producer (`H -> gate, up` or `P -> c1, c2, c3`) unfused across separate HBM kernels.
- **Failure Mode:** Shared producer `Y` still suffers `(K + 1) * Y` HBM write-then-read round-trips (`multi_output_fusion_hbm_savings` in `proofs.lean`), leaving `2.0×–4.0×` additional HBM reduction on the table!
- **Quantitative Breakdown (`sim.py`):**
  - `SwiGLU-LayoutChurn-MOF`: stalls at `6.00 MB` (`4.00×` worse than `1.50 MB` with MOF).
  - `BcastPushdown-DualHead`: stalls at `4.04 MB` (`2.68×` worse than `1.51 MB` with MOF).
  - `3Way-MOF-DCE-Transpose`: stalls at `4.00 MB` (`2.00×` worse than `2.00 MB` with MOF).

## 3. `Naive-FixedPoint-Rewrite-Without-UseCount` (Rewriting Dead Nodes Without Termination Guard)
- **Design:** In `AlgebraicSimplifier`, rewrite consumers of an identity `T(T(X))` to point to `X`, leave the orphaned `T` node in `graph.nodes`, and unconditionally set `changed = True`.
- **Failure Mode:** Infinite compiler loop on the very first identity-transpose cancellation because the orphaned node remains in the IR list and re-triggers on every pass!
- **Fix:** Return rewritten use-count from `_rewrite_uses` and set `changed = True` only when `use_count > 0`, followed by `HloDCE` to prune orphaned nodes.

## 4. `Post-Broadcast-Unary-Compute` (Skipping Broadcast Pushdown)
- **Design:** Materialize `Broadcast(bias, repeats=64)` before computing `silu` and `scale`.
- **Failure Mode:** Executes `64×` redundant transcendental `silu` + `scale` operations (`262,144` ops vs `4,096` ops) and inflates intermediate HBM traffic (`broadcast_pushdown_savings` in `proofs.lean`).
