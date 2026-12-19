# Mathematical Proofs & Derivations: `formal-smt-tensor-shape-verifier`

All core theorems below are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `formal-smt-tensor-shape-verifier/proofs.lean`.

## 1. Symbolic Broadcast & Shape Algebra (`Interval-Affine-SMT-ShapeVerifier`)
For positive symbolic tensor dimensions $d_1, d_2 \in \mathbb{N}^+$ governed by affine relations ($D = 64 H$), NumPy/PyTorch broadcast compatibility is defined as:
$$\text{BroadcastCompat}(d_1, d_2) \iff (d_1 = d_2) \lor (d_1 = 1) \lor (d_2 = 1)$$
- **Lean 4:** `broadcast_compat_refl`, `broadcast_compat_symm`, `broadcast_compat_one_left`, `broadcast_dim_one_left` ($\max(1, d) = d$ for $d \ge 1$).
- **Contraction & Reshape Conservation (`matmul_inner_dim_soundness`, `reshape_volume_conservation`):** Matrix multiplication requires exact inner-dimension equality $k_1 = k_2$, and head-splitting reshape preserves total tensor volume $P \cdot (H \cdot d_h) = (P \cdot H) \cdot d_h$ across all dynamic $(B, S, H)$.

## 2. Exact Strided Memory-Aliasing & GCD Lattice Disjointness (`Strided-Polyhedral-AliasVerifier`)
An in-place mutation on view $V_{\text{target}}$ while reading views $\{V_r\}$ is memory-safe iff $V_{\text{target}}$ is **injective** (no internal self-aliasing) and **pairwise disjoint** from every $V_r$:
- **Bounding-Interval Disjointness (`disjoint_interval_no_alias`):** If $V_1 \subseteq [a_1, b_1]$ and $V_2 \subseteq [a_2, b_2]$ with $b_1 < a_2$, then $V_1 \cap V_2 = \emptyset$.
- **1D Positive-Stride Injectivity (`strided_1d_injective`):** For $s > 0$, $\text{off} + s \cdot i = \text{off} + s \cdot j \implies i = j$ (zero self-aliasing).
- **Zero-Stride Self-Aliasing Witness (`zero_stride_self_alias`):** For $s = 0$, distinct logical indices $0 \neq 1$ collide at the exact same address $\text{off}$.
- **GCD / Bézout Lattice Disjointness (`gcd_lattice_disjoint_no_alias`):** If $g \mid s_1$ and $g \mid s_2$ (i.e., $s_1 \bmod g = s_2 \bmod g = 0$) while $o_1 \bmod g \neq o_2 \bmod g$, then:
  $$\forall i, j \in \mathbb{N},\quad o_1 + s_1 i \neq o_2 + s_2 j$$
  This proves zero aliasing for interleaved even/odd (`offset 0, stride 2` vs `offset 1, stride 2`) and strided-channel views sharing the same `storage_id` without any buffer copy.
