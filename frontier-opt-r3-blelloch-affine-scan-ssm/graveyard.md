# Graveyard: Failed & Rejected Designs for Parallel Affine Recurrence Scans

All failure modes below are quantitatively verified in `sim.py` (`probe_graveyard_failures()`) and checked by `verify.py` / `test_blelloch_affine_scan.py`.

---

## G1: Naive Hillis-Steele Parallel Prefix Scan (`O(T log T)` Work Explosion)
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Parallelize `h_t = a_t h_{t-1} + b_t` using the simpler Hillis-Steele doubling scan (`T * log2(T) - (T - 1)` total associative combines).
- **Breaks at:** `T = 65,536` (`log2 T = 16`). Hillis-Steele executes **`983,041`** associative combines vs Blelloch's **`131,070`** (**`7.50x` more work**, **`851,971` redundant combines = `86.7%` wasted compute**), causing severe memory-bandwidth saturation on matrix-valued DeltaNet states (`blelloch_beats_hillis_steele_work`).
- **Salvage:** Only suitable inside a single 32-thread GPU warp (`T <= 32`) where warp-shuffle latency dominates total work.

## G2: Sequential `O(T)` Recurrence on Long-Context Sequences (`T = 65,536`)
- **Kind:** `hardware_wall`
- **Strategy:** Execute `h_t = a_t h_{t-1} + b_t` sequentially step-by-step to keep total work at `T - 1`.
- **Breaks at:** `T = 65,536`. Enforces a **`65,535`-step serial dependency chain** (impossible to parallelize across GPU SMs during prefill/training), whereas Blelloch reduces parallel depth by **`2,048.0x`** (`65,535 → 32` steps) while staying strictly `O(T)` work-efficient (`blelloch_span_beats_sequential`).
- **Salvage:** Optimal only for single-token autoregressive decode (`T = 1` per step).

## G3: Treating Affine Composition as Commutative in Blelloch Down-Sweep
- **Kind:** `counterexample`
- **Strategy:** Apply `combine(old_left, parent_prefix)` instead of `combine(parent_prefix, old_left)` during Blelloch down-sweep (copying a commutative sum-scan template directly to affine recurrences).
- **Breaks at:** Any `T >= 4` with non-constant `a_t` (`affine_compose_non_commutative`). On `T = 16`, reversed operand order produces a catastrophic **`4.683` max abs error** vs exact Blelloch's **`1.78e-15`**.
- **Salvage:** Strictly preserve chronological order `combine(left, right) = right ∘ left = (r.a * l.a, r.a * l.b + r.b)` in both up-sweep and down-sweep (`combine_assoc`).

## G4: Unbounded Decay (`a_t > 1.0`) in Long-Context Prefix Scans
- **Kind:** `known_barrier`
- **Strategy:** Run parallel prefix scan on unconstrained affine weights `a_t = 1.05 > 1.0` without log-space stabilization or contraction constraint (`||A_t|| <= 1`).
- **Breaks at:** `T = 16,384` (`1.05^{16384} > 10^{347} > 1.8 \times 10^{308}` FP64 max), overflowing to `inf`/`NaN` in the up-sweep root reduction.
- **Salvage:** Enforce contractive decay (`a_t ∈ (0, 1)` for GLA, Householder-like `A_t = I - beta_t k_t k_t^T` with `||k_t||_2 = 1, beta_t ∈ (0, 1)` for DeltaNet) so prefix products remain bounded and achieve `<1e-12` exactness.
