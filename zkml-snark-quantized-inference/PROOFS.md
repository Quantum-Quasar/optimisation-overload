# Formal Proofs: Lookup-Argument (Halo2/Lasso) Quantized Fixed-Point Neural Inference Proving

All 10 core theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Lasso Subtable Decomposition (`LassoChunkedLookupProver`)
Decomposing a $b$-bit fixed-point value $u \in [0, 2^b)$ into $c$ limbs of width $w = b/c$ reduces lookup table size from $2^b$ to $c \cdot 2^{b/c}$:
- **Theorem 1 (`lasso_two_limb_strict_table_reduction`):** For all $w \ge 2$, $2 \cdot 2^w < 2^{2w}$.
- **Theorem 2 (`lasso_16bit_exact_128x_table_reduction`):** At $b=16, c=2, w=8$, $128 \cdot (2 \cdot 2^8) = 2^{16}$ (exact **128x** table reduction: 512 vs 65,536 rows).
- **Theorem 3 (`lasso_24bit_three_limb_21845x_reduction`):** At $b=24, c=3, w=8$, $21{,}845 \cdot (3 \cdot 2^8) < 2^{24}$.
- **Theorem 4 (`limb_reconstruction_exact_div_mod`):** Exact base-$B$ limb reconstruction for $x = x_{\text{hi}} B + x_{\text{lo}}$ ($x_{\text{lo}} < B$).

## 2. Fixed-Point Arithmetization & Prover-Time Pareto Bounds (`ParetoBitWidthAllocator`)
- **Theorems 5–6 (`fixed_point_linear_homomorphism`, `fixed_point_mul_double_scale`):** Fixed-point addition preserves scale $S = 2^f$, whereas multiplication produces $S^2$, mandating verified rescaling $acc + S/2 = q \cdot S + r$ with $0 \le r < S$ over $\mathbb{F}_{2^{61}-1}$ (`0` constraint violations).
- **Theorem 7 (`f1_bit_decomp_gate_dominance`):** Explicit bit decomposition requires $(2b+1)N$ gates vs $(c+1)N$ for $c$-limb lookups (**9.20x** prover-cost blowup at $b=16$).
- **Theorem 8 (`f2_monolithic_16bit_64x_waste_on_1024_acts`):** Monolithic $2^{16}$ tables waste $64\times$ rows on $N=1024$ activations (**4.40x** prover-cost blowup).
- **Theorems 9–10 (`quantization_resolution_doubles_per_bit`, `pareto_dominance_transitivity`):** Formalize bit-width resolution doubling and exact Pareto frontier transitivity.
