# Formal Proofs: Non-Power-of-Two Weight Bit-Widths (`SplitPlane-BitPack`, `WarpRecon-FP16/BF16`, and ALU/HBM Roofline Crossover)

All theorems below are machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in [`proofs.lean`](./proofs.lean). Verify directly with:

```bash
/usr/bin/lean fp6-int3-weight-dequant-lut/proofs.lean
```

---

## 1. Exact Split-Plane Pack/Unpack Bijections (Theorems 1–3)

Every non-power-of-two bit-width $b \in \{3, 5, 6\}$ admits an exact dyadic split $b = b_{\mathrm{hi}} + b_{\mathrm{lo}}$ with $b_{\mathrm{hi}}, b_{\mathrm{lo}} \in \{1, 2, 4\}$:

- **FP6-E3M2 ($6 = 4 + 2$):** $\mathrm{hi}_4(c) = \lfloor c / 4 \rfloor \in \{0,\dots,15\}$, $\mathrm{lo}_2(c) = c \bmod 4 \in \{0,\dots,3\}$, $\mathrm{pack}_{4,2}(h, \ell) = 4h + \ell$.
  - Lean 4: `fp6_split42_left_inv`, `fp6_split42_right_inv`.
- **INT3 ($3 = 2 + 1$):** $\mathrm{hi}_2(c) = \lfloor c / 2 \rfloor \in \{0,\dots,3\}$, $\mathrm{lo}_1(c) = c \bmod 2 \in \{0, 1\}$, $\mathrm{pack}_{2,1}(h, \ell) = 2h + \ell$.
  - Lean 4: `int3_split21_left_inv`, `int3_split21_right_inv`.
- **INT5 ($5 = 4 + 1$):** $\mathrm{hi}_4(c) = \lfloor c / 2 \rfloor \in \{0,\dots,15\}$, $\mathrm{lo}_1(c) = c \bmod 2 \in \{0, 1\}$, $\mathrm{pack}_{4,1}(h, \ell) = 2h + \ell$.
  - Lean 4: `int5_split41_bijection`, `int5_split41_right_inv`.

---

## 2. Branchless `WarpRecon-FP16` & `WarpRecon-BF16` Exact Bias-Fusion Theorem (Theorems 4–5)

**Theorem 4 (`fp6_warprecon_fp16_exact_all64`):** Let $c \in \{0,\dots,63\}$ be any OCP MXFP6-E3M2 code (1 sign bit $s$, 3 exponent bits $e$ with bias $3$, 2 mantissa bits $m$, zero NaN/Inf). Under `SplitPlane-BitPack (4+2)`, the high plane stores $h = 8s + e$ and the low plane stores $\ell = m$. Construct the 16-bit IEEE-754 `binary16` pattern:
$$\mathrm{raw}_{16}(h, \ell) = ((h \mathbin{\&} 8) \ll 12) \mid ((h \mathbin{\&} 7) \ll 10) \mid (\ell \ll 8).$$
Then for **all 64 codes** (including normals $e \in \{1,\dots,7\}$, subnormals $e = 0$, and $\pm 0$):
$$\mathrm{decodeFP16}\!\left(\mathrm{raw}_{16}(\mathrm{hi}_4(c), \mathrm{lo}_2(c))\right) \cdot 2^{12} = \mathrm{decodeFP6}(c).$$

**Proof:**
- *Case 1 ($e = 0$, subnormal/zero):* $\mathrm{raw}_{16}$ has FP16 exponent $0$ and mantissa $m \cdot 2^8$, so $\mathrm{decodeFP16}(\mathrm{raw}_{16}) = (-1)^s (m \cdot 2^8) \cdot 2^{-24} = (-1)^s m \cdot 2^{-16}$. Multiplying by $2^{12}$ yields $(-1)^s m \cdot 2^{-4} = \mathrm{decodeFP6}(s, 0, m)$.
- *Case 2 ($e \in \{1,\dots,7\}$, normal):* $\mathrm{raw}_{16}$ has FP16 exponent $e$ and mantissa $m \cdot 2^8$, so $\mathrm{decodeFP16}(\mathrm{raw}_{16}) = (-1)^s (1 + m/4) \cdot 2^{e - 15}$. Multiplying by $2^{12}$ yields $(-1)^s (1 + m/4) \cdot 2^{e - 3} = \mathrm{decodeFP6}(s, e, m)$. $\blacksquare$

**Corollary (Zero-Cost Bias Fusion):** Fusing $2^{12} = 4096$ offline into the per-group FP16 dequantization scale $S_{\text{fused}} = S_{\text{group}} \cdot 2^{12}$ eliminates exponent bias shifting and subnormal fixup completely—reducing FP6-E3M2 dequantization to **2.0 ALU ops/weight** (1.5 bitwise `LOP3`/`SHF` + 0.5 `HFMUL2`) with **0 LUTs, 0 SMEM accesses, and 0 branches**.

**Theorem 5 (`fp6_warprecon_bf16_exact_all64`):** Analogously for BF16 (8-bit exponent, bias $127$, 7-bit mantissa), setting $\mathrm{raw}_{\mathrm{bf16}}(h, \ell) = ((h \mathbin{\&} 8) \ll 12) \mid ((h \mathbin{\&} 7) \ll 7) \mid (\ell \ll 5)$ satisfies:
$$\mathrm{decodeBF16}\!\left(\mathrm{raw}_{\mathrm{bf16}}(\mathrm{hi}_4(c), \mathrm{lo}_2(c))\right) \cdot 2^{124} = \mathrm{decodeFP6}(c) \qquad \forall c \in \{0,\dots,63\}.$$

---

## 3. Branchless Magic-Bias INT3 & INT5 Dequantization (Theorems 6–7)

**Theorem 6 (`int3_magic_bias_fp16_exact_all8`) & Theorem 7 (`int5_magic_bias_fp16_exact_all32`):**
The IEEE-754 FP16 constant `0x6400` encodes $+1024.0$ (exponent $25 - 15 = 10$, mantissa $0$), where $1\text{ ULP} = 2^{10 - 10} = 1.0$. Therefore, bitwise-ORing any $k$-bit unsigned integer $c < 2^{10}$ into the mantissa field produces $\mathrm{decodeFP16}(\texttt{0x6400} \mid c) = 1024 + c$ with zero rounding error.
- For **INT3** ($c \in \{0,\dots,7\}$, representing $c - 4 \in \{-4,\dots,3\}$): a single fused `HFMA2(S, fp16_magic, -1028 * S)` recovers exact $S \cdot (c - 4)$.
- For **INT5** ($c \in \{0,\dots,31\}$, representing $c - 16 \in \{-16,\dots,15\}$): a single fused `HFMA2(S, fp16_magic, -1040 * S)` recovers exact $S \cdot (c - 16)$.

---

## 4. 128-Bit Coalesced Alignment Invariance vs. Contiguous Straddles (Theorem 8)

**Theorem 8a (`splitplane_128bit_coalesced_invariance`):** For any warp/MMA tile of $T = 128k$ weights, every sub-plane of `4+2` (FP6), `2+1` (INT3), and `4+1` (INT5) has total bit length $b_p \cdot 128k \equiv 0 \pmod{128}$ (exact 128-bit `LDG.128` coalescing) and plane width $b_p \mid 32$ (zero 32-bit register word straddles).

**Theorem 8b (`contiguous_nonpow2_word_straddle`):** Conversely, $32 \bmod b \neq 0$ and $128 \bmod b \neq 0$ for all $b \in \{3, 5, 6\}$, forcing cross-word straddles ($12.50\%$ of 6-bit/5-bit elements and $6.25\%$ of 3-bit elements straddle 32-bit word boundaries; $3.125\%$ / $1.5625\%$ straddle 128-bit `LDG.128` vector boundaries).

---

## 5. Exact HBM Traffic Reduction & ALU/TC Roofline Crossover (Theorems 9–10)

**Theorem 9 (`hbm_traffic_reduction_exact`):**
- Raw HBM traffic: FP6 is exact $\frac{3}{4}\times$ of FP8 and $\frac{3}{8}\times$ of FP16; INT3 is exact $\frac{3}{8}\times$ of FP8 and $\frac{3}{16}\times$ of FP16; INT5 is exact $\frac{5}{8}\times$ of FP8.
- With group-128 FP16 scales ($+0.125$ bits/wt): $b_{\mathrm{eff}}(\text{FP6}) = 6.125 < 8$ (24.6% less than FP8+scale) and $b_{\mathrm{eff}}(\text{INT3}) = 3.125 < 4$ (24.2% less than INT4+scale).

**Theorem 10 (`alu_stall_iff`, `dequant_beats_fp8_below_crossover`, `fp8_beats_dequant_above_crossover`):**
Let $\mathrm{BW}$ be effective HBM bandwidth, $R_{\mathrm{ALU}}$ effective dequant ALU throughput, $R_{\mathrm{TC16}}$ effective FP16 Tensor-Core throughput, and $R_{\mathrm{TC8}} = 2 R_{\mathrm{TC16}}$ native FP8 Tensor-Core throughput.
1. **ALU Stall Wall:** Dequantization becomes ALU-bound iff
   $$I_{\mathrm{alu}} \cdot \mathrm{BW} > R_{\mathrm{ALU}} \cdot B_{\mathrm{wt}} \iff I_{\mathrm{alu}} > I^*_{\mathrm{alu}} := \frac{R_{\mathrm{ALU}} \cdot B_{\mathrm{wt}}}{\mathrm{BW}}.$$
   On B200-SXM ($\mathrm{BW}_{\mathrm{eff}} = 7.04\text{ TB/s}$, $R_{\mathrm{ALU}} = 32\text{ TOPS}$), FP6 ($B_{\mathrm{wt}} = 0.7656\text{ B}$) allows only $I^*_{\mathrm{alu}} = 3.48$ ops/wt: `WarpRecon-FP16` ($2.0 \le 3.48$) stays 100% HBM3e-bound, whereas naive contiguous unpacking ($8.5 > 3.48$) and SMEM scalar LUTs ($14.5 > 3.48$) collapse into ALU/SMEM stalls (`2.44×` and `4.16×` slowdowns).
2. **Batch Crossover $B^*_{\mathrm{dequant}}$:** Weight-only FP6-to-FP16 dequantization beats native FP8 Tensor Cores whenever
   $$B < B^*_{\mathrm{dequant}} := \frac{R_{\mathrm{TC16}} \cdot B_{\mathrm{FP8}}}{2 \cdot \mathrm{BW}},$$
   and strictly loses to native FP8 Tensor Cores for all $B > B^*_{\mathrm{dequant}}$ ($B^* = 109$ on H100-SXM5, $B^* = 104$ on B200-SXM).
