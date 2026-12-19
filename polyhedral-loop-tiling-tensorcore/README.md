# Polyhedral Loop-Nest Tiling & Bank-Conflict-Free Swizzled Shared-Memory Layout Synthesis

Jointly optimizes Tensor Core polyhedral tile shapes $(B_M, B_N, B_K)$, multi-stage SMEM pipelining, and bijective GF(2) XOR shared-memory swizzling (`SWIZZLE_128B` / `SWIZZLE_64B`) for irregular GEMM and implicit-GEMM Conv shapes on Hopper SM90 (`132` SMs, `228 KB` SMEM, `32` SMEM banks).

## Novel Algorithms & Falsified Baselines
- **Novel 1 — `PolyTile-ILP-Swizzle`**: Exhaustive polyhedral tile + pipeline-stage + conflict-free XOR swizzle co-synthesis over the valid MMA tile lattice.
- **Novel 2 — `WaveFit-SwizzleFast`**: Polynomial-time analytical wave-efficiency & padding scorer pruning the lattice to `<= 4` evaluations while matching `PolyTile-ILP-Swizzle` with `0.00%` optimality gap.
- **Dead End D1 — `Fixed-128x128-NoSwizzle`**: Fixed `(128, 128, 64)` tile with unswizzled row-major SMEM (`8-way` bank conflicts + irregular padding/wave underfill).
- **Dead End D2 — `Pad16-NoTMA`**: Classic `+16B` row padding without XOR swizzle (breaks 128B TMA bulk alignment and inflates SMEM footprint).
- **Dead End D3 — `MaxTile-IgnoreWaves`**: Greedy `(128, 256, 64)` arithmetic-intensity maximizer ignoring SM wave quantization on irregular shapes.

## Headline Results (`H100-SM90`, 5 Irregular GEMM/Conv Shapes)

| Shape | `PolyTile-ILP-Swizzle` Tile | vs D1 (`Fixed128`) | vs D2 (`Pad16`) | vs D3 (`MaxTile`) | `WaveFit` Gap |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Irreg-GEMM-317x513x1024` | `(32, 64, 32, s=6)` | `2.78x` | `1.44x` | `4.24x` | `0.00%` |
| `Conv-ViT-197x384x576` | `(32, 32, 32, s=6)` | `4.32x` | `1.44x` | `6.70x` | `0.00%` |
| `TallSkinny-77x4096x2048` | `(64, 64, 32, s=6)` | `2.03x` | `1.44x` | `3.08x` | `0.00%` |
| `GQA-Proj-513x192x4096` | `(32, 32, 32, s=6)` | `4.05x` | `1.45x` | `6.10x` | `0.00%` |
| `MoE-Expert-149x1536x2048` | `(32, 64, 32, s=6)` | `2.72x` | `1.45x` | `4.12x` | `0.00%` |

## Reproduction
```bash
/usr/bin/lean polyhedral-loop-tiling-tensorcore/proofs.lean
python3 polyhedral-loop-tiling-tensorcore/verify.py
pytest -q polyhedral-loop-tiling-tensorcore/
```
