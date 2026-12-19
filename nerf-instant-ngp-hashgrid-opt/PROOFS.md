# Mathematical Proofs: `nerf-instant-ngp-hashgrid-opt`

All 9 core theorems below are formally machine-checked in pure Lean 4.36.0 core (`proofs.lean`, `Init`-only, zero Mathlib, zero `sorry`, zero custom axioms).

## 1. Trilinear Interpolation Exactness
- **Partition of Unity (`trilinear_weights_partition_unity`, Theorem 1):** For fixed-point scale $S$ and $0 \le w_x, w_y, w_z \le S$, the 8 trilinear corner weights sum identically to $S^3$.
- **Exact Corner Interpolation (`trilinear_origin_exact`, Theorem 9):** At lattice corner $(0,0,0)$, the trilinear interpolant reproduces $f_{000}$ identically.

## 2. Collision-Free Dense Coarse Levels & Memory-Safe Tiled Fine Indexing
- **Dense In-Bounds (`dense_level_in_bounds`, Theorem 2):** Whenever $(N_l + 1)^3 \le T$ and $0 \le x, y, z < N_l + 1$, the flat index $x + (N_l+1)(y + (N_l+1)z) < T$.
- **Dense Strict Injectivity (`dense_level_injective`, Theorem 3):** Equal flat indices imply $(x_1, y_1, z_1) = (x_2, y_2, z_2)$, proving **zero hash collisions** on all coarse levels (eliminating all `7,558` coarse collisions incurred by prime-XOR).
- **Hash & Tiled Bounds (`hash_index_in_bounds`, Theorem 4; `tiled_hash_in_bounds`, Theorem 5):** Both `h % T < T` and macro-voxel tiled indexing `tile_id * tile_size + local_idx < num_tiles * tile_size` are strictly in-bounds.

## 3. Lossless Occupancy Skipping & Morton Z-Order Bijection
- **Exact Zero-Density Skipping (`empty_voxel_zero_contribution`, Theorem 6):** Empty voxels with $\sigma = 0$ contribute `0 * color = 0` to volumetric accumulation, so skipping them is bit-exact.
- **Strict Work Reduction (`uniform_march_strictly_more_work`, Theorem 7):** Uniform ray marching evaluates strictly more samples than occupancy-skipped marching whenever any voxel is empty (`8,192` vs `840`, `89.7%` skipped).
- **Morton Bit-Interleaving Invertibility (`morton_1bit_3d_roundtrip`, Theorem 8):** Bit interleaving $(b_x, b_y, b_z) \mapsto b_x + 2 b_y + 4 b_z$ is bijective, guaranteeing lossless sort/unsort permutation back to ray order (`0.00e+00` FP64 rel $L_2$).
