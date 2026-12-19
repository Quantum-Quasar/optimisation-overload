# Ledger: Lean 4 Formal Error-Bound Certificates for Quantized Integer Dot-Product Accumulation
- **Directory:** `formal-lean4-quant-dot-error/`
- **Audit Section(s):** `Wave 80 — Lean 4 Formal Error-Bound Certificates for Quantized Integer Dot-Product Accumulation`
- **Verification Contract:** `python3 formal-lean4-quant-dot-error/verify.py` (`PASS`), `/usr/bin/lean formal-lean4-quant-dot-error/proofs.lean` (`PASS`), `pytest -q formal-lean4-quant-dot-error/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 80 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Certified-BlockScaled-DotBound`** | `[PROMISING]` | `100%` certificate soundness (`0` violations), `0` INT32 overflows, and `2.17x` tighter certified error bound vs global D2 on `+/-12sigma` outliers (`11.56` vs `25.12`). | Exact deterministic upper bound | Block size `B = 32` symmetric INT8 with INT32 accumulation (`n <= 131072`) |
| **`OutlierSplit-ExactAccum-Certifier`** | `[PROMISING]` | `100%` sound and `3.70x` tighter certified error bound vs global D2 (`6.78` vs `25.12`, `1.70x` tighter than Alg1) on `+/-12sigma` outliers by isolating top-8 channels. | Exact deterministic upper bound | Requires top-`k` (`k = 8`) outlier index extraction |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `12` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `List`-inductive `n`-element dot-product error soundness, INT32 safety up to `n = 131072`, and INT16 overflow at `n = 3`. | Exact (machine-checked) | Unconditional over exact `Int`/`Nat` arithmetic |
| **Dead End D1: `Uncertified-INT16-Accumulator`** | `[NOT PROMISING]` | Silently wraps around on signed INT16 overflow (`err = 5,160,981.7` on sign-aligned `n = 512`), breaking at `n = 3` worst-case (`48,387 > 32,767`). | Exact 16-bit wraparound model | INT8xINT8 accumulation in 16-bit registers |
| **Dead End D2: `Naive-PerTensor-GlobalBound`** | `[NOT PROMISING]` | Sound, but `2.17x–3.70x` looser (`25.12` vs `11.56 / 6.78`) under `+/-12sigma` activation outliers. | Exact baseline | Single global scale inflated by extreme outlier coordinates |
| **Dead End D3: `Heuristic-SqrtN-UnsoundBound`** | `[NOT PROMISING]` | Falsified as a worst-case bound: actual error (`49,173.7`) exceeds claimed `sqrt(n)` bound (`2,274.9`) by `21.6x` on sign-aligned vectors. | Unsound heuristic | Independence/zero-mean assumption fails under sign-aligned rounding |

## Reusable Verified Primitives (For Other Problems)
- **`_eval_block_scaled_int8` & `_eval_outlier_split_cert`** (`formal-lean4-quant-dot-error/simulator.py`): Sound deterministic error certifiers for block-scaled and outlier-split quantized dot products.
- **Lean 4.36.0 Quantized Accumulation Theorems (`formal-lean4-quant-dot-error/proofs.lean`)**: 12 zero-dependency theorems (`dot_product_error_inductive_bound`, `outlier_exact_channel_zero_error`, `int32_accum_safe_for_int8_131072`, `int16_accum_overflow_witness_n3`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Accumulate signed INT8xINT8 dot products in a 16-bit signed (`INT16`) register.
  - **`breaks_at`:** Worst-case overflow occurs at `n = 3` (`3 * 127^2 = 48,387 > 32,767`); on `Adversarial_SignAligned_d512`, silent wraparound causes `5,160,981.7` absolute error.
  - **`salvage`:** Signed `INT16` accumulation remains provably overflow-free for signed `INT4xINT4` up to `n = 512` (`512 * 49 = 25,088 <= 32,767`, Theorem 10).
  - **`closeness`:** Use signed `INT32` accumulation (provably safe for INT8xINT8 up to `n = 131,072`, Theorem 8).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Apply single global per-tensor INT8 scaling across vectors containing `+/-12sigma` activation outliers.
  - **`breaks_at`:** Four `+/-12sigma` coordinates inflate `scale_x` by `~4x–10x`, inflating the certified error bound to `25.12` (`2.17x–3.70x` worse than block-scaled / outlier-split).
  - **`salvage`:** Per-tensor global scaling remains competitive only on bounded uniform/Gaussian vectors without outliers.
  - **`closeness`:** Partition into `B = 32` blocks (`Certified-BlockScaled-DotBound`) or isolate top-8 outliers (`OutlierSplit-ExactAccum-Certifier`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Use heuristic `sqrt(n)` independent-rounding error estimates as worst-case safety certificates.
  - **`breaks_at`:** On `Adversarial_SignAligned_d512`, coherent rounding offsets accumulate linearly (`O(n)`), producing `49,173.7` error vs `2,274.9` claimed bound (`21.6x` soundness violation).
  - **`salvage`:** `sqrt(n)` scaling is valid only as a probabilistic expectation under i.i.d. stochastic rounding.
  - **`closeness`:** Replace with the deterministic `List`-inductive bilinear certificate proved in `dot_product_error_inductive_bound`.
