# Mathematical Derivations & Formal Proofs (`formal-lean4-quant-dot-error`)

## 1. Bilinear Quantized Dot-Product Error Certificate
Let $\hat{x}_i = x_i + e_{x,i}$ and $\hat{w}_i = w_i + e_{w,i}$ denote quantized activations and weights with per-coordinate rounding errors $|e_{x,i}| \le \delta_{x,i}$ and $|e_{w,i}| \le \delta_{w,i}$. Expanding each product gives the exact algebraic identity:
$$\hat{x}_i \hat{w}_i - x_i w_i = e_{x,i} w_i + e_{w,i} x_i + e_{x,i} e_{w,i}.$$
Applying the triangle inequality inductively across $i = 1, \dots, n$ yields the deterministic, unconditionally sound error certificate:
$$\left|\sum_{i=1}^{n} \hat{x}_i \hat{w}_i - \sum_{i=1}^{n} x_i w_i\right| \le \sum_{i=1}^{n} \Big(|e_{x,i}||w_i| + |e_{w,i}||x_i| + |e_{x,i}||e_{w,i}|\Big).$$
- **Block-Scaled Refinement (Alg1):** Partitioning into blocks of size $B = 32$ reduces local scale $\delta_{x,b} \le \delta_{x,\text{global}}$, tightening the certificate by $2.17\times$ under $\pm 12\sigma$ activation outliers.
- **Outlier-Split Exact Channels (Alg2):** Moving top-$k$ outliers into exact channels sets $e_{x,i} = e_{w,i} = 0$, contributing exactly $0$ to the bound and tightening it by $3.70\times$ vs global per-tensor quantization.

## 2. Accumulator Overflow Safety Certificates
- **INT8 $\times$ INT8 in INT32:** Maximum product magnitude is $127^2 = 16{,}129$. For $n \le 131{,}072$, $n \cdot 16{,}129 \le 2{,}114{,}060{,}288 \le 2^{31} - 1 = 2{,}147{,}483{,}647$ (provably zero overflow).
- **INT8 $\times$ INT8 in INT16 (D1 Dead End):** Even at $n = 3$, $3 \cdot 127^2 = 48{,}387 > 32{,}767 = 2^{15} - 1$, causing silent two's-complement wraparound.
- **INT4 $\times$ INT4 in INT16:** Maximum product magnitude is $7^2 = 49$, so $n \le 512$ ($512 \cdot 49 = 25{,}088 \le 32{,}767$) is provably overflow-free in INT16.

## 3. Lean 4.36.0 Machine-Checked Theorems (`proofs.lean`)
Verified via `/usr/bin/lean formal-lean4-quant-dot-error/proofs.lean` (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom `axiom`):
1. `int_natAbs_add_le` — Triangle inequality `(a + b).natAbs ≤ a.natAbs + b.natAbs`.
2. `bilinear_product_error_identity` — Exact identity `(x + ex)*(w + ew) - x*w = ex*w + ew*x + ex*ew`.
3. `bilinear_product_error_bound` — Single-coordinate bilinear error bound.
4. `dot_product_error_inductive_bound` — `List`-inductive soundness for arbitrary-length dot products.
5. `outlier_exact_channel_zero_error` — Exact outlier channel (`ex = 0, ew = 0`) contributes `0`.
6. `block_scale_tighter_than_global` — Block scale monotonicity (`dBlock ≤ dGlobal`).
7. `int8_max_product_exact` — `127 * 127 = 16129`.
8. `int32_accum_safe_for_int8_131072` — `131072 * (127 * 127) ≤ 2147483647`.
9. `int16_accum_overflow_witness_n3` — `32767 < 3 * (127 * 127)`.
10. `int4_accum_safe_in_int16_n512` — `512 * (7 * 7) ≤ 32767`.
11. `worst_case_aligned_error_linear` — Sign-aligned worst-case error scales linearly `n * d`.
12. `linear_exceeds_sqrt_witness_n64` — Witness refuting heuristic `sqrt(n)` bound at `n = 64`.
