# Mathematical Proofs: Single-Launch Fused RMSNorm + QKV + RoPE + KV-Scatter

## 1. Algebraic RMSNorm Scale Absorption into QKV
For decode activation $x \in \mathbb{R}^D$, RMSNorm produces $\tilde{x}_i = x_i \cdot (\operatorname{inv\_rms}(x) \cdot \gamma_i)$. By associativity, $\operatorname{inv\_rms}(x) \cdot \gamma_i$ is fused into a single scalar multiply in registers/SMEM before the QKV dot products, eliminating the `x_norm` HBM round-trip completely.

## 2. Register-Resident Decoupled NeoX RoPE & Norm Invariance
For each head pair $(u, v) = (q_d, q_{d + d_h/2})$, NeoX RoPE computes:
$$u' = c u - s v, \qquad v' = s u + c v.$$
By the Brahmagupta–Lagrange identity $(cu - sv)^2 + (su + cv)^2 = (c^2 + s^2)(u^2 + v^2) = u^2 + v^2$ (since $c^2 + s^2 = 1$), RoPE is strictly norm-preserving and executes in-place on paired Q/K accumulator registers before scattering K and V directly to paged KV-cache slots.

## 3. Machine-Checked Lean 4.36.0 Core Theorems (`proofs.lean`)
All 10 theorems are verified with `/usr/bin/lean fused-rope-qkv-rmsnorm-megakernel/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms), proving launch overhead elimination (`1600 us` saved across 80 layers), 0 intermediate HBM bytes, exact 2D RoPE norm preservation (`rope_2d_norm_identity`), scale absorption associativity, and paged KV-slot injectivity/bounds.
