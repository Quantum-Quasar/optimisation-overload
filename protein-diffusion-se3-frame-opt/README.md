# `protein-diffusion-se3-frame-opt/`

Fused SE(3)-equivariant frame-attention & invariant-point-attention (IPA) kernels for de novo protein backbone diffusion generation (Wave 48–49).

## Problem Statement
De novo protein backbone diffusion (FrameDiff / RFdiffusion / AF3-style IPA) couples scalar attention with 3D rigid-frame point distances $\|T_i(q_i^{(p)}) - T_j(k_j^{(p)})\|_2^2$. Naive IPA implementations materialize a 5D pairwise displacement tensor `(H, N, N, P, 3)` in HBM, capping arithmetic intensity at `~2.3 FLOP/B` and bottlenecking generation at $N \ge 512$ residues. Furthermore, naive Euler updates on $\mathrm{SO}(3)$ drift off the rotation manifold and uncentered FP16 norm expansions overflow under global translations.

## Pathways Tested
1. **`Fused-FlashIPA-SRAM` (`[PROMISING]`)**: Centroid-centered Euclidean norm expansion inside an online-softmax tiled SRAM kernel eliminating the 5D HBM tensor. Exact FP64 parity (`8.44e-15` scalar, `1.73e-14` point) and SE(3) equivariance (`2.71e-14`), delivering `24.41x` B200 speedup at $N=1024$ (`24.4x` HBM reduction, AI `2.3 -> 53.2 FLOP/B`) and `25.64x` at $N=2048$.
2. **`LocalFrame-Cayley-BlockSparse-IPA` (`[PROMISING]`)**: Exact $k$-NN spatial graph with relative-frame transforms $T_{ij} = T_i^{-1} T_j$ and closed-form Cayley $\mathrm{SO}(3)$ retraction. Exact parity vs. masked dense IPA (`5.77e-15`), exact $\mathrm{SO}(3)$ orthogonality over 100 steps (`5.89e-15`), and `192.6x` ($N=1024$) to `384.6x` ($N=2048$) B200 roofline speedup at $k=32$.
3. **`Unfused-Dense-IPA-HBM` (`[NOT PROMISING]`)**: Materializes `(H, N, N, P, 3)` in HBM; bandwidth-starved at `2.3 FLOP/B` (`24.4x`–`25.6x` slower than fused SRAM).
4. **`Naive-Euler-SO3-Update` (`[NOT PROMISING]`)**: Unprojected $R' = R(I + \eta\Omega)$ drifts to `6.99` Frobenius orthogonality error and `10.21` determinant error over 100 diffusion steps.
5. **`FP16-Unscaled-Coord-IPA` (`[NOT PROMISING]`)**: Uncentered FP16 coordinate squaring overflows IEEE FP16 (`65504`) on `100%` of entries at global translation $t_0 = 500\,\text{\AA}$.

## Reproduction
```bash
/usr/bin/lean protein-diffusion-se3-frame-opt/proofs.lean
python3 protein-diffusion-se3-frame-opt/verify.py
pytest -q protein-diffusion-se3-frame-opt/
```
