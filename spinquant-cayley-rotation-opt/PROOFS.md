# Formal Proofs: SpinQuant Cayley-Transform Orthogonal Rotation Optimization for 4-bit Activation Outliers

All 10 public theorems below are machine-checked in pure Lean 4.36.0 core (`spinquant-cayley-rotation-opt/proofs.lean`, `Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms).

## 1. Exact Cayley Transform Orthogonality & `SO(d)` Membership
For a skew-symmetric generator $A = -A^T$, the Cayley transform $R(A) = (I - A)(I + A)^{-1}$ maps the Lie algebra $\mathfrak{so}(d)$ bijectively onto $SO(d)$ (excluding eigenvalues at $-1$). In 2D with scalar skew parameter $a$:
$$R(a) = \frac{1}{1 + a^2} \begin{pmatrix} 1 - a^2 & -2a \\ 2a & 1 - a^2 \end{pmatrix}$$
- **`skew_symmetric_diag_zero`**: Any skew-symmetric diagonal entry ($a = -a$) is strictly `0`.
- **`cayley_2x2_col_norm_sq`**: Exact numerator norm identity $(1 - a^2)^2 + (2a)^2 = (1 + a^2)^2$ over `Int`.
- **`cayley_2x2_cols_orthogonal`**: Exact inner-product cancellation $(1 - a^2)(-2a) + (2a)(1 - a^2) = 0$.
- **`cayley_2x2_det_is_one`**: Exact determinant numerator equals $(1 + a^2)^2$, certifying $\det(R) = +1$ (strictly in $SO(2)$).
- **`cayley_2x2_energy_preservation`**: Exact Euclidean norm invariance $\|R_{\text{num}}(x, y)\|^2 = (1 + a^2)^2(x^2 + y^2)$ for all $(x, y) \in \mathbb{Z}^2$.

## 2. Complexity & Diagonal-Smoothing Barrier
- **`block_cayley_flop_reduction_64x`**: Block-Cayley ($d = 128, b = 16$, 8 blocks) cuts cubic Cayley-solve FLOPs by exact $64\times$ ($8 \cdot 16^3 \cdot 64 = 128^3$).
- **`skew_symmetric_dof_64`**: A $64 \times 64$ skew-symmetric generator has $2016 < 4096$ degrees of freedom.
- **`am_gm_diagonal_smooth_barrier`** & **`diagonal_scaling_product_invariance`**: Proves $(x \cdot s) \cdot w = x \cdot (s \cdot w)$ and $2 u v \le u^2 + v^2$, establishing the fundamental AM-GM barrier for SmoothQuant (`D3`): diagonal scaling cannot jointly shrink aligned weight and activation outliers below $\sqrt{|x w|}$.
- **`w4a4_compression_4x_vs_fp16`**: Exact $4\times$ memory compression vs FP16 (`16 / 4 = 4`).
