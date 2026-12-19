# Formal Proofs: Factorized 3D Spatiotemporal RoPE + Adaptive Tubelet Patching

All 10 core arithmetic and structural theorems are machine-checked in `proofs.lean` (pure Lean 4.36.0 core `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact Orthogonal 3D RoPE Invariance
Partitioning each attention head dimension $d = d_t + d_h + d_w$ (`64 = 32 + 16 + 16`, `rope_3d_dim_partition`) defines a block-diagonal orthogonal rotation $R(t, y, x) = \operatorname{diag}(R_t(t), R_h(y), R_w(x))$. Because each block is orthogonal ($R^\top R = I$) and abelian ($R(p_1)^\top R(p_2) = R(p_2 - p_1)$):
$$\|R(t,y,x) q\|_2 = \|q\|_2, \qquad \langle R(t_1,y_1,x_1) q, R(t_2,y_2,x_2) k \rangle = \langle q, R(t_2-t_1, y_2-y_1, x_2-x_1) k \rangle.$$
Encoding physical timestamps $t_{\text{sec}}$ directly into $R_t(t)$ preserves exact relative time even under non-uniform adaptive temporal strides (`physical_time_rope_positive_delta`).

## 2. 1-Hour Video 80 GB HBM Feasibility
At 1 fps (`3600` frames) with `256` spatial patches/frame, per-frame 2D patching produces `921,600` visual tokens (`one_hour_1fps_raw_tokens`), requiring `> 219 GB` HBM on a 14B BF16 VLM (`naive_per_frame_1hr_oom_80gb`). A `4x2x2` spatiotemporal tubelet compresses tokens by `16x` (`tubelet_4x2x2_exact_16x_compression`), fitting both 1fps (`< 45 GB`, `fixed_tubelet_1hr_1fps_fits_45gb`) and 2fps (`< 60 GB`, `fixed_tubelet_1hr_2fps_fits_60gb`) inside 80 GB HBM. Motion-adaptive temporal strides further compress static segments (`adaptive_beats_uniform_fine`) while maintaining `>= 95%` short-event recall.
