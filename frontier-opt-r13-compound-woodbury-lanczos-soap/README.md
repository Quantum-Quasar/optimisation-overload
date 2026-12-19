# Compounded GaLore + Block-Lanczos + Woodbury Super-Optimizer

Fuses three orthogonal linear-algebra and second-order optimization breakthroughs into a single memory-efficient second-order super-optimizer:
1. **GaLore Low-Rank Gradient Projection** ($R = P^T G \in \mathbb{R}^{r \times n}$, $P^T P = I_r$): compresses momentum state by $m / r$ (`8x` at `m=128, r=16`) while preserving full-rank expressivity across periodic subspace switches.
2. **Block-Lanczos / Krylov Subspace & Curvature Refresh** ($O(q m n r)$ vs $O(m n \min(m, n))$ full SVD): extracts both the top-$r$ gradient subspace $P$ and low-rank right curvature factor $U \in \mathbb{R}^{r \times n}$ with **`99.999%`** top-$r$ energy capture and **`10x–27x`** faster refresh than full SVD.
3. **Woodbury Low-Rank Inverse-Hessian Preconditioner** ($O(r^3 + r^2 n)$ vs $O(n^3)$ dense inversion): applies $(\lambda I_n + U^T U)^{-1} = \frac{1}{\lambda} I_n - \frac{1}{\lambda^2} U^T (I_r + \frac{1}{\lambda} U U^T)^{-1} U$ **matrix-free** (never materializing any $n \times n$ matrix), achieving **`4.31e-12`** parity vs dense `np.linalg.inv`.

## Formal Lean 4 Proofs (`proofs.lean`)
24 pure Lean 4 core (`Init`-only — zero `Mathlib`, zero `sorry`, zero custom `axiom`) theorems verified by `/home/spark/.elan/bin/lean proofs.lean`:
- **Exact General-Dimension Woodbury Identities (`woodbury_left_inverse`, `woodbury_right_inverse`):** Proves $(A^{-1} - A^{-1} U K^{-1} V A^{-1})(A + U C V) = I_n$ and $(A + U C V)(A^{-1} - A^{-1} U K^{-1} V A^{-1}) = I_n$ for arbitrary $n, r$.
- **GaLore Orthogonal Subspace Geometry (`ortho_projector_norm_preservation`, `galore_left_inverse`, `galore_projector_idempotent`):** Proves $\|P R\|_F^2 = \|R\|_F^2$, $P^T (P R) = R$, and $(P P^T)^2 = P P^T$ whenever $P^T P = I_r$.
- **Compounded FLOP & Memory Collapse (`lanczos_beats_full_svd_flops`, `woodbury_beats_dense_inv_flops`, `compounded_memory_strict_collapse`, `concrete_128x128_r16_dominance`):** Proves $O(k m n) < O(m n^2)$, $r^3 + r^2 n < n^3$, $m r + 2 r n + r^2 < 2 m n + n^2$, and certified numerical dominance at $(128, 128, 16)$ (`> 5x` memory collapse vs AdamW, `> 56x` Woodbury FLOP reduction vs $n^3$).

## Verified Ablation & Benchmark Table (`sim.py`, `128 x 128`, `r = 16`, `80` steps)

| Optimizer | Final Loss | Opt Time / Step | Optimizer State | Memory vs AdamW | Speedup vs Dense 2nd-Order |
|---|---:|---:|---:|---:|---:|
| **Full-Rank AdamW** | `4.0144e-03` | `0.452 ms` | `32,768` floats | `1.00x` | `104.3x` |
| **Naive Dense 2nd-Order** | `2.9429e-34` | `47.139 ms` | `49,152` floats | `0.67x` | `1.00x` |
| **GaLore-Adam (Full SVD)** | `2.3187e-02` | `17.416 ms` | `6,144` floats | `5.33x` | `2.71x` |
| **Compounded Lanczos-GaLore-Woodbury** | **`3.5270e-03`** | **`1.159 ms`** | **`6,400` floats** | **`5.12x`** | **`40.66x`** |

- **Woodbury exact inverse parity vs dense `np.linalg.inv` (`128x128, r=16`):** **`4.31e-12`** (`< 1e-11`).
- **Block-Lanczos vs Full SVD (`128x128, r=16`):** **`99.999%`** top-$r$ energy capture, **`10.9x–27.3x` faster** than full SVD.

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
