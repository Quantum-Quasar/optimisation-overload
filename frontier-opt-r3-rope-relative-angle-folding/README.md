# `frontier-opt-r3-rope-relative-angle-folding`

Exact formalization and implementation of **RoPE Relative-Angle Folding** ($(R_m q)^T (R_n k) = q^T R_{n-m} k$) paired with **Cancellation-Free Reinsch–Chebyshev 2-Term Trig-Recurrence Elimination** (pure FMA, zero transcendental calls after step 1).

## Verified Headline Metrics (`d = 128`, `h = 64`, seed `2026`)

| Sequence Length `S` | Naive `sin/cos` Calls | Reinsch–Chebyshev Calls | Transcendental Reduction | Reinsch FP64 Max Err | Textbook Cheb FP64 Err | Accuracy Gain | FP32 Un-Anchored Drift |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 256 | 32,768 | **128** | **256×** (`-99.609%`) | `2.65e-14` | `3.46e-12` | **130×** | `2.00e-03` |
| 1,024 | 131,072 | **128** | **1,024×** (`-99.902%`) | `1.11e-13` | `5.52e-11` | **496×** | `3.15e-02` |
| 4,096 | 524,288 | **128** | **4,096×** (`-99.976%`) | `4.78e-13` | `7.94e-10` | **1,661×** | `4.36e-01` |

- **Full Attention Parity (`128×128`, unrotated `K`):** `max_err = 1.23e-13` (`< 1e-12`) vs naive dual-rotation RoPE.
- **Zero-Recompute Prefix Shift (`+512` offset):** `max_err = 5.39e-13` (`< 1e-12`) with **0 KV re-rotations** vs `25,165,824` re-rotation FLOPs (32 heads, `P=2048`).
- **Long-Context Decode (`S = 4096`):** `max_err = 2.77e-12`, eliminating `1,572,864` KV-write rotation FLOPs per head.

## Lean 4 Formal Theorem Inventory (`proofs.lean`, pure `Init` only)

15 verified theorems (13 main theorems + 2 helper theorems; 0 `sorry`, 0 custom axioms, 0 Mathlib):
1. `rot2d_transpose_mul_self_eq_id` — $R_\theta^T R_\theta = I$ on the unit circle.
2. `rot2d_mul_transpose_eq_id` — $R_\theta R_\theta^T = I$.
3. `rot2d_det_eq_one` — $\det(R_\theta) = 1$ ($SO(2)$).
4. `rot2d_norm_sq_invariance` — $\|R_\theta x\|_2^2 = \|x\|_2^2$.
5. `rot2d_group_composition_diff` — $R_m^T R_n = R_{n-m}$.
6. `rope_inner_product_relative_folding` — $(R_m q)^T (R_n k) = q^T (R_{n-m} k)$ (via `matVec_adjoint`, `matVec_assoc`).
7. `rope_shift_invariance` — $(R_{m+\Delta} q)^T (R_{n+\Delta} k) = (R_m q)^T (R_n k)$.
8. `chebyshev_cos_recurrence_exact` — $\cos((m+1)\theta) = 2\cos(\theta)\cos(m\theta) - \cos((m-1)\theta)$.
9. `chebyshev_sin_recurrence_exact` — $\sin((m+1)\theta) = 2\cos(\theta)\sin(m\theta) - \sin((m-1)\theta)$.
10. `chebyshev_unit_circle_step_preserved` — Brahmagupta–Fibonacci exact unit-circle preservation.
11. `chebyshev_transcendental_reduction` — $2h < 2Sh$ eliminating $2h(S-1)$ transcendental calls.
12. `prefix_shift_rerotation_elimination` — `0` vs `6 P h` FLOPs on prefix offset shift.
13. `reinsch_chebyshev_equivalence` — Exact equivalence of cancellation-free Reinsch–Chebyshev difference form.

## Reproduction

```bash
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
