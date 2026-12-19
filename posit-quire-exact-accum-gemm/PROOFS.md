# Formal Proofs: Posit-8/16 + Quire Exact Fused Dot-Product Accumulation

All 10 core theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `posit-quire-exact-accum-gemm/proofs.lean`.

## 1. Tapered Precision Advantage & Tail Collapse
For a Posit$(N, es)$ with $\text{useed} = 2^{2^{es}}$, a value $x$ with $\lfloor \log_2 |x| \rfloor = e$ has regime $k = \lfloor e / 2^{es} \rfloor$ and regime length $r(k) = k+2$ ($k \ge 0$) or $|k|+1$ ($k < 0$). The available fraction bits are:
$$f(N, es, e) = \max\bigl(0,\; N - 1 - r(k) - es\bigr).$$
- **Theorem 1–3 (`posit16_es2_dynamic_range`, `posit16_golden_zone_beats_fp16`, `posit8_golden_zone_beats_fp8`)**: Near $|x| \in [1, 2^{2^{es}})$ ($k=0, r=2$), Posit(16, 2) provides `11` fraction bits (strictly beating IEEE FP16's `10`), and Posit(8, 1) provides `4` fraction bits (strictly beating OCP FP8 E4M3's `3`).
- **Theorem 4 (`posit8_outlier_tail_zero_frac`)**: At $|x| = 256 = 2^8$ ($k=4, r=6$), Posit(8, 1) collapses to `8 - 1 - 6 - 1 = 0` fraction bits, explaining why unscaled Posit(8, 1) fails catastrophically on $\pm 12\sigma$ Transformer outliers (Dead End D2).

## 2. Exact Quire Width Sufficiency & Cancellation Invariance
- **Theorem 5–6 (`quire256_width_sufficiency`, `quire128_width_sufficiency`)**: Every product of two Posit(16, 2) numbers is an exact dyadic rational in $[2^{-112}, 2^{+112}]$, requiring $224$ fixed-point value bits plus $32$ sign/carry bits $= 256$ bits total. Similarly, Posit(8, 1) products span $[2^{-24}, 2^{+24}]$ ($48$ bits) plus $80$ carry/sign bits $= 128$ bits.
- **Theorem 7–8 (`quire_exact_cancellation`, `quire_exact_associativity`)**: Because Quire accumulation is exact integer addition over scaled dyadics, $(M + r) + (-M) = r$ and $(a + b) + c = a + (b + c)$ hold identically, eliminating both catastrophic cancellation and parallel reduction ordering drift.
- **Theorem 9–10 (`layernorm_var_nonneg_pair`, `quire256_carry_capacity`)**: Exact integer accumulation preserves the Cauchy-Schwarz non-negativity invariant $d\sum x_i^2 - (\sum x_i)^2 \ge 0$ (preventing negative-variance NaN crashes in single-pass LayerNorm), and the 31 carry guard bits support $> 2 \times 10^9$ exact FMAs without overflow.
