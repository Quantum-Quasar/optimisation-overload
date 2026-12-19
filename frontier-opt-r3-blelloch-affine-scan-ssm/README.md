# `frontier-opt-r3-blelloch-affine-scan-ssm`

**Work-Efficient Blelloch Parallel Prefix Scan** for non-commutative affine linear-attention / GLA (`h_t = a_t h_{t-1} + b_t`) and matrix-valued DeltaNet (`S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t v_t k_t^T`) recurrences: cuts parallel depth from `O(T)` to `O(log T)` (`2,048x` at `64K`) while doing only `2*(T-1)` total work (`7.50x` less work than Hillis-Steele at `64K`).

## Formal Lean 4 Proof Corpus (`proofs.lean`)

**12 public theorems** machine-checked in pure Lean 4 `Init` (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `affine_compose_assoc` — Exact associativity `(f3 ∘ f2) ∘ f1 = f3 ∘ (f2 ∘ f1)`.
2. `affine_compose_left_id` — Left identity `(1, 0) ∘ f = f`.
3. `affine_compose_right_id` — Right identity `f ∘ (1, 0) = f`.
4. `affine_apply_compose` — Exact action homomorphism `apply (g ∘ f) h = apply g (apply f h)`.
5. `affine_apply_id` — Identity action `apply (1, 0) h = h`.
6. `combine_assoc` — Chronological scan operator `combine x y = y ∘ x` is associative.
7. `fold_affine_eq_sequential_recurrence` — Induction proof that associative monoid fold equals sequential recurrence `h_t = a_t h_{t-1} + b_t`.
8. `affine_compose_non_commutative` — Non-commutativity witness justifying strict operand ordering in down-sweep.
9. `blelloch_work_le_2T` — Blelloch work `2 * (T - 1) ≤ 2 * T`.
10. `blelloch_beats_hillis_steele_work` — `2 * (2^k - 1) < 2^k * k - (2^k - 1)` for ALL `k ≥ 3` (`T ≥ 8`).
11. `blelloch_work_64k_gt_7x_less_than_hs` — Exact `T = 65,536`: `131,070` vs `983,041` (`> 7x` less work).
12. `blelloch_span_beats_sequential` — Parallel depth `2 * k < 2^k - 1` for ALL `k ≥ 3` (`T ≥ 8`).

## Verified Metrics (`sim.py` / `verify.py`, seed `20261218`)

### Scalar GLA Sweep (`T = 64..65536`, `D = 16`, FP64)

| `T` | Hillis-Steele Work | Blelloch Work | Work Reduction | Redundant Ops Eliminated | Span Reduction vs Seq | Blelloch Max Err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 321 | 126 | 2.55x | 195 | 5.2x | 1.22e-15 |
| 256 | 1,793 | 510 | 3.52x | 1,283 | 15.9x | 1.78e-15 |
| 1,024 | 9,217 | 2,046 | 4.50x | 7,171 | 51.1x | 2.66e-15 |
| 4,096 | 45,057 | 8,190 | 5.50x | 36,867 | 170.6x | 2.66e-15 |
| 16,384 | 212,993 | 32,766 | 6.50x | 180,227 | 585.1x | 2.66e-15 |
| **65,536** | **983,041** | **131,070** | **7.50x** | **851,971** | **2,048.0x** | **3.55e-15** |

- **Matrix-Valued DeltaNet (`T = 1024`, `8×8` contractions):** Exact max error **`1.50e-15`** (`< 1e-12`), **`4.50x`** less work than Hillis-Steele (`2,046` vs `9,217`).

## Reproduction

```bash
/home/spark/.elan/bin/lean frontier-opt-r3-blelloch-affine-scan-ssm/proofs.lean
python3 frontier-opt-r3-blelloch-affine-scan-ssm/verify.py
python3 -m pytest -q frontier-opt-r3-blelloch-affine-scan-ssm/test_blelloch_affine_scan.py
```
