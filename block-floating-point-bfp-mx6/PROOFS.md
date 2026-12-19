# Formal Proofs: Shared-Exponent Block Floating Point (MX6 / BFP-12) Systolic Array Pareto

All 10 theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `block-floating-point-bfp-mx6/proofs.lean`.

## 1. Exponent Factoring & Memory Footprint
- **Theorem 1 (`shared_exp_dot_factoring`)**: Sharing exponents $s_a = 2^{e_a}$ and $s_b = 2^{e_b}$ across a block factors the dot product into a pure integer inner product times a single shared shift: $\sum_i (s_a x_i)(s_b y_i) = (s_a s_b)\sum_i x_i y_i$.
- **Theorem 2–4 (`mx6_memory_footprint_beats_fp8`, `mx6_memory_savings_ratio`, `bfp12_memory_footprint_beats_fp16`)**: MX6 ($B=32$, 6-bit mantissas + 8-bit E8M0) uses `200` bits/block (`6.25` bits/elem), saving exactly `7/32 = 21.875%` memory vs FP8 (`256` bits/block). BFP-12 ($B=16$) uses `200` bits/block (`12.5` bits/elem), saving `21.875%` vs FP16 (`256` bits/block).

## 2. Shifter Amortization, Outlier Underflow & 4nm CMOS Pareto
- **Theorem 5 (`shared_exp_shifter_amortization`)**: Replacing per-lane alignment shifters with one shared block shifter reduces alignment hardware by $B\times$ ($16\times$ for BFP-12, $32\times$ for MX6).
- **Theorem 6–9 (`bfp_energy_ordering`, `mx6_vs_fp8_energy_gain`, `bfp12_vs_fp16_energy_gain`, `perlane_mx6_hardware_wall`)**: Formalizes the 4nm CMOS energy ordering (`0.09 < 0.14 < 0.24 < 0.25 < 0.32 < 0.62 pJ/MAC`), proving MX6-Shared achieves `> 1.78x` TOPS/W over FP8, BFP-12 achieves `> 1.93x` TOPS/W over FP16, while PerLane MX6 (Dead End D2) hits a hardware wall (`< 1.05x`).
- **Theorem 10 (`outlier_exponent_shift_underflow`)**: In unrotated 6-bit BFP, a single $16\times$ outlier shifts the shared exponent by 4 bits, leaving only `6 - 1 - 4 = 1` magnitude bit for $1\sigma$ elements (Dead End D1).
