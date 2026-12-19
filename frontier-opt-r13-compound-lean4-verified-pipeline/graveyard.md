# Graveyard — Compiler Optimization Pitfalls & Rejected Rewrites

All three failure modes below are deterministically reproduced by `sim.probe_graveyard_failures()` and verified in `verify.py` and `test_verified_pipeline.py`.

## G1. `[NOT PROMISING]` Unsound IEEE-754 Floating-Point Reassociation (`(a + b) + c -> a + (b + c)`)
- **Failure Mechanism:** Algebraic ring laws (associativity, distributivity) hold exactly over `Int` and fixed-point arithmetic (proven in `proofs.lean`), but FAIL silently in IEEE-754 floating point due to rounding absorption. Reassociating `((1e16 + -1e16) + 1.0)` into `(1e16 + (-1e16 + 1.0))` absorbs `1.0` into `-1e16` before cancellation.
- **Measured Breakage (`sim.probe_graveyard_failures()`):**
  - `(1e16 + -1e16) + 1.0 = 1.0`
  - `1e16 + (-1e16 + 1.0) = 0.0` — **100% catastrophic cancellation error (`abs_err = 1.0`)**.

## G2. `[NOT PROMISING]` Suboptimal Phase Ordering (Strength Reduction BEFORE Distributive Factoring)
- **Failure Mechanism:** Running `pass2_strengthReduce` before `pass3_factor` converts `(x * 4) + (y * 4)` into `(shl x 2) + (shl y 2)`, destroying the syntactic `Mul` pattern needed by distributive factoring and leaving two separate shifts + an add (`cost = 3`). Running `pass3_factor` FIRST yields `(x + y) * 4`, which `pass2_strengthReduce` then lowers to a single `shl (x + y) 2` (`cost = 2`).
- **Measured Breakage (`(x * 4) + (y * 4)`):**
  - Optimal order (`Factor → StrengthReduce`): **cost = 2**.
  - Bad order (`StrengthReduce → Factor`): **cost = 3** (**1.50× cost overhead**).
- **Formal Counterpart:** `phase_order_factor_before_strength_reduce_wins` (Theorem 22) in `proofs.lean`.

## G3. `[NOT PROMISING]` Unverified Heuristic Pattern Rewrites (Missing Side-Condition Guard)
- **Failure Mechanism:** Handwritten compiler heuristics without machine-checked soundness proofs routinely drop guard conditions (e.g., factoring `a * c + b * d -> (a + b) * c` without enforcing `c = d`). Because the rewrite compiles and runs fast, it introduces silent wrong-code miscompilations.
- **Measured Breakage (`env = [5, 7, 3, 11]`):**
  - True value `5 * 3 + 7 * 11 = 92`.
  - Unverified rewrite `(5 + 7) * 3 = 36` — **silent error of `56` (60.9% wrong)**.
- **Formal Counterpart:** `pass3_sound` (Theorem 5) in `proofs.lean` refuses to compile unless `c1 = c2` (or `a = b`) is explicitly checked and substituted.
