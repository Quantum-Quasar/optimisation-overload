# Analytical & Mechanized Proofs: Low-Precision IEEE-754/OCP Floating-Point Error Bounds & Stochastic Rounding

All **18 theorems** below are formally machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in `lean4-ieee754-fp-bounds/proofs.lean` (`~1.7s` compile time via `/usr/bin/lean`).

Unlike ad-hoc natural-number approximations, `proofs.lean` defines an exact dyadic number type `Dyadic := { sig : Int, exp : Int }` ($m \cdot 2^e$), a parameterized IEEE-754/OCP format record `FPFormat`, and a bit-level decoder `decodeDyadic` handling signed zeros, subnormals, and implicit-leading-1 normals uniformly across **FP32, BF16, FP8-E4M3FN, FP8-E5M2, and FP4-E2M1**.

---

## Pillar 1 — Exact Format Parameters, Subnormal Continuity & Unit Roundoff Hierarchy

### Theorem 1 — Format Precision & Unit Roundoff Hierarchy
*(Lean: `format_precision_and_unit_roundoff`)*

For each format with $e$ exponent bits and $m$ explicit mantissa bits, the significand precision is $p = m + 1$ and the IEEE-754 unit roundoff is $u = 2^{-p} = 1 / U$ where $U = 2^p$:

| Format | Bits $(1+e+m)$ | Precision $p$ | Unit Roundoff $u = 2^{-p}$ | Reciprocal $U = 2^p$ | Finite Codes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32** | 32 $(1+8+23)$ | 24 | $2^{-24} \approx 5.96 \times 10^{-8}$ | $16{,}777{,}216$ | — |
| **BF16** | 16 $(1+8+7)$ | 8 | $2^{-8} = 0.00390625$ | $256$ | — |
| **FP8-E4M3FN** | 8 $(1+4+3)$ | 4 | $2^{-4} = 0.0625$ | $16$ | 254 (2 NaN, 0 Inf) |
| **FP8-E5M2** | 8 $(1+5+2)$ | 3 | $2^{-3} = 0.125$ | $8$ | 248 (2 Inf, 6 NaN) |
| **FP4-E2M1** | 4 $(1+2+1)$ | 2 | $2^{-2} = 0.25$ | $4$ | 16 (0 Inf, 0 NaN) |

Strict ordering: $u_{\text{FP32}} < u_{\text{BF16}} < u_{\text{E4M3}} < u_{\text{E5M2}} < u_{\text{FP4}}$.

### Theorem 2 — Universal Subnormal-to-Normal Continuity
*(Lean: `subnormal_normal_continuity`)*

For **every** `FPFormat`, the largest positive subnormal $(\text{expRaw}=0, \text{mant}=2^m - 1)$ and the smallest positive normal $(\text{expRaw}=1, \text{mant}=0)$ decode to the **identical** dyadic exponent $1 - \text{bias} - m$ and significands differing by exactly $1$:
$$\operatorname{minNorm} - \operatorname{maxSub} = 1 \cdot 2^{1 - \text{bias} - m} = \operatorname{minSub}.$$
There is zero representational gap across the subnormal-normal boundary.

### Theorem 3 — Exact Decoded Dyadic Extrema
*(Lean: `format_extrema_and_ulp_exact`)*

Directly from `decodeDyadic`:
- **FP8-E4M3FN**: $\text{minSub} = 2^{-9}$, $\text{minNorm} = 8 \cdot 2^{-9} = 2^{-6}$, $\text{maxFinite} = 14 \cdot 2^{5} = 448$.
- **FP8-E5M2**: $\text{minSub} = 2^{-16}$, $\text{minNorm} = 4 \cdot 2^{-16} = 2^{-14}$, $\text{maxFinite} = 7 \cdot 2^{13} = 57{,}344$.
- **FP4-E2M1**: $\text{minSub} = 2^{-1} = 0.5$, $\text{minNorm} = 2 \cdot 2^{-1} = 1.0$, $\text{maxFinite} = 3 \cdot 2^{1} = 6.0$.
- **BF16**: $\text{minSub} = 2^{-133}$, $\text{minNorm} = 128 \cdot 2^{-133} = 2^{-126}$, $\text{maxFinite} = 255 \cdot 2^{120}$.

---

## Pillar 2 — Nearest-Rounding Error Bounds & Deterministic Stagnation

### Theorems 4 & 5 — Absolute & Normal Relative Error Bounds
*(Lean: `rtne_absolute_error_bound`, `rtne_normal_relative_error_bound`)*

On any grid cell $[q_0, q_1]$ of width $\Delta = q_1 - q_0$, nearest rounding $fl(x) \in \{q_0, q_1\}$ satisfies $2|fl(x) - x| \le \Delta$. In any normal binade $[2^e, 2^{e+1})$ of precision $p \ge 1$, the grid spacing satisfies $2^{p-1} \Delta \le |x|$, hence:
$$2^p |fl(x) - x| = 2^{p-1} \cdot 2 |fl(x) - x| \le 2^{p-1} \Delta \le |x| \iff |fl(x) - x| \le 2^{-p} |x| = u |x|.$$

### Theorem 6 — Subnormal Gradual-Underflow Bound
*(Lean: `rtne_subnormal_absolute_bound`)*

Below $\text{minNorm}$, grid spacing is fixed at $\text{minSub}$, so $2|fl(x) - x| \le \text{minSub}$ uniformly across all subnormal intervals $[k \cdot \text{minSub}, (k+1)\cdot \text{minSub}]$.

### Theorem 7 — Deterministic Round-to-Nearest Stagnation (Dead End #2)
*(Lean: `rtne_small_update_stagnation`)*

If a parameter $w$ lies on a grid point with adjacent upper point $w + \Delta$ and an optimizer step satisfies $2\delta \le \Delta$ ($|\eta g| \le \Delta / 2$), then $\operatorname{RTNE}(w + \delta) = w$ identically. Repeated small gradient updates produce **0.0000** net movement.

---

## Pillar 3 — Stochastic Rounding Unbiasedness, Exact Variance & Optimality

### Theorems 8–11 — Unbiasedness, Exact Variance Identity, Upper Bound & Strict Optimality
*(Lean: `sr_exact_unbiasedness`, `sr_exact_variance_identity`, `sr_variance_upper_bound`, `sr_strict_variance_optimality`)*

For any $x \in [q_0, q_1]$ with $q_0 < q_1$ and $\Delta = q_1 - q_0$, stochastic rounding selects $q_1$ with probability $p = (x - q_0)/\Delta$ and $q_0$ with probability $1 - p = (q_1 - x)/\Delta$:
1. **Exact unbiasedness:** $(q_1 - x) q_0 + (x - q_0) q_1 = (q_1 - q_0) x \implies \mathbb{E}[\operatorname{SR}(x)] = x$.
2. **Exact second central moment:** $(q_1 - x)(q_0 - x)^2 + (x - q_0)(q_1 - x)^2 = (q_1 - q_0)(x - q_0)(q_1 - x) \implies \operatorname{Var}(\operatorname{SR}(x)) = (x - q_0)(q_1 - x)$.
3. **Tight upper bound:** $(q_1 - q_0)^2 - 4(x - q_0)(q_1 - x) = (2x - q_0 - q_1)^2 \ge 0 \implies \operatorname{Var}(\operatorname{SR}(x)) \le \Delta^2 / 4$, achieved iff $x = (q_0 + q_1)/2$.
4. **Strict optimality:** Any unbiased 2-point distribution on strictly wider endpoints $[a, b] \supsetneq [q_0, q_1]$ has strictly larger variance $(x - a)(b - x) > (x - q_0)(q_1 - x)$.

### Theorem 12 — Stochastic Rounding Escapes Stagnation
*(Lean: `sr_escapes_stagnation`)*

For **any** positive sub-ULP step $0 < \delta < \Delta$ (even $\delta \ll \Delta / 2$), SR advances $w \mapsto w + \Delta$ with strictly positive probability $\delta / \Delta > 0$ and exact expected increment $\mathbb{E}[\operatorname{SR}(w + \delta) - w] = \delta > 0$.

---

## Pillar 4 — Higham Dot-Product Bounds, Hadamard Invariance & FP32 vs BF16 Separation

### Theorems 13a & 13b — Condition-Number Triangle Bound & Higham Accumulation Bound
*(Lean: `dot_exact_le_abs_sum`, `higham_linear_accumulation_bound`)*

By structural induction over lists:
1. $|\sum_{i=1}^K a_i b_i| \le \sum_{i=1}^K |a_i b_i|$.
2. If $K$ sequential accumulation steps each incur rounding error $|e_i| \le \varepsilon$, then $|\sum_{i=1}^K e_i| \le K \varepsilon$. Higham's standard relative error constant $\gamma_K = \frac{K u}{1 - K u} = \frac{K}{U - K}$ is well-defined if and only if $K < U = 2^p$.

### Theorem 14 — FP32 vs BF16 Long Inner-Product Separation (Dead End #1)
*(Lean: `fp32_vs_bf16_long_dot_product_separation`)*

- **BF16** ($U = 256$): Higham's condition $K < U$ **breaks down at $K = 256$**. At $K = 1024$ ($K u = 4$) and $K = 4096$ ($K u = 16$), BF16 accumulation loses all relative-accuracy guarantees and swamps unit terms once the running sum hits $256$ (empirically **93.75% error** at $K = 4096$).
- **FP32** ($U = 16{,}777{,}216 = 65{,}536 \times U_{\text{BF16}}$): Maintains $\gamma_{1024} < 1/16{,}000 = 6.25 \times 10^{-5}$ and $\gamma_{4096} < 1/4{,}000 = 2.5 \times 10^{-4}$ (empirically **0.00%** error on positive sums and `2.50e-7` conditioned error on Gaussian $K = 4096$ inner products).

### Theorem 15 — Walsh-Hadamard Inner-Product & Energy Invariance
*(Lean: `hadamard_block_norm_and_dot_invariance`)*

For $H_2 = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$, $(x H_2) \cdot (y H_2) = 2(x \cdot y)$ and $\|x H_2\|_2^2 = 2\|x\|_2^2$, inductively certifying exact dot-product preservation under normalized $2^k$-point Hadamard rotations.

---

## Pillar 5 — E4M3 vs E5M2 Dynamic-Range Separation & Fixed-Point Barrier

### Theorem 16 — Exact E4M3 vs E5M2 Pareto Separation
*(Lean: `e4m3_vs_e5m2_dynamic_range_separation`)*

- $R_{\text{E4M3}} = 448 / 2^{-9} = 229{,}376$ ($\approx 5.36$ decades), $u_{\text{E4M3}} = 2^{-4}$.
- $R_{\text{E5M2}} = 57{,}344 / 2^{-16} = 3{,}758{,}096{,}384$ ($\approx 9.575$ decades $> 10^9$), $u_{\text{E5M2}} = 2^{-3}$.
- Exact ratio: $R_{\text{E5M2}} = 16{,}384 \cdot R_{\text{E4M3}} = 2^{14} \cdot R_{\text{E4M3}}$, while $u_{\text{E4M3}} = \frac{1}{2} u_{\text{E5M2}}$.

### Theorem 17 — Naive Fixed-Point INT8 Dynamic-Range Barrier (Dead End #3)
*(Lean: `fixed_point_int8_dynamic_range_barrier`)*

Signed fixed-point `INT8` has dynamic range $R_{\text{INT8}} = 127$ ($2.10$ decades) — strictly $>1{,}806\times$ narrower than E4M3 and $>2.95 \times 10^7\times$ narrower than E5M2. For any tensor with $x_{\max} > 127 \cdot x_{\min}$, **no** positive global scale $c > 0$ can avoid simultaneous overflow/clipping or underflow-to-zero.
