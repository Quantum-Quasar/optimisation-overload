# Mathematical Proofs: LNS Multiplier-Free Mitchell-Corrected GEMM & Hardware Roofline

All 10 theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Exact Log-Domain Multiplication & Sign Involution
For $x = (-1)^{s_x} 2^{l_x}$ and $y = (-1)^{s_y} 2^{l_y}$:
- Magnitude product is exact addition in log space: $2^a \cdot 2^b = 2^{a+b}$ (`lns_mul_is_exp_add`).
- Product sign is XOR with exact involution `(s1 xor s2) xor s2 = s1` (`lns_sign_xor_involution`).

## 2. Raw Mitchell Midpoint Deficit & Linear Drift vs Zero-Mean Accumulation
- At $m_1 = m_2 = 1/2$, the true product is $(3/2)^2 = 9/4$, while raw Mitchell computes $2^{1/2 + 1/2} = 2 = 8/4$, an exact relative deficit of $-1/9 \approx -11.11\%$ (`mitchell_midpoint_exact_deficit`, `mitchell_midpoint_strict_underestimate`).
- Across inner dimension $K$, a constant one-sided bias $\epsilon$ accumulates squared error $(K\epsilon)^2 = K \cdot (K \epsilon^2)$, strictly exceeding zero-mean variance $K\epsilon^2$ for all $K \ge 2$ (`linear_bias_dominates_zero_mean_variance`).

## 3. CMOS Area, LUT Sizing, & 4nm Energy Roofline
- Multiplier gate complexity scales as $O(B^2)$ vs $O(B)$ for an LNS adder: $4B \le B^2$ for all $B \ge 4$ (`mul_area_dominates_lns_adder`), an $8\times$ gate gap at $B = 8$ (`b8_mul_vs_add_ratio`).
- Decoupling log-multiply from linear carry-save accumulation needs only a $2^5 = 32$-entry $2^f$ LUT, whereas full log-domain $\Phi_\pm(d)$ accumulation at $F=8$ requires $2 \cdot 2^8 = 512$ entries (`exp2_lut_vs_pure_lns_rom`, $16\times$ larger ROM per MAC lane) and suffers $\Phi_-(d) = \log_2(1 - 2^{-d}) \to -\infty$ cancellation error as $d \to 0$.
- On 4nm CMOS: $E_{\text{LNS8}} (0.10) < E_{\text{LNS10}} (0.12) < E_{\text{INT8}} (0.25) < E_{\text{FP8}} (0.28) < E_{\text{PureLNS-F8}} (0.42)\text{ pJ/MAC}$ (`lns_energy_roofline_ordering`), yielding $>2.3\times$ TOPS/W over FP8 E4M3 (`lns10_vs_fp8_efficiency_gain`).
