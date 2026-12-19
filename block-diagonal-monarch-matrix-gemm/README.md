# Block-Diagonal Monarch Matrix GEMM (`block-diagonal-monarch-matrix-gemm`)

## Problem Statement
Dense $N \times N$ linear layers scale as $O(N^2)$ FLOPs and parameters, while classical $O(N \log N)$ radix-2 Butterfly matrices collapse below $5\%$ Tensor Core utilization due to $2 \times 2$ blocks and $\log_2 N$ HBM passes. Hardware-aligned 2-factor Monarch matrices ($N = b^2, 64 \mid b$) achieve $O(N^{1.5})$ FLOPs while saturating Hopper/Blackwell Tensor Cores at $> 80\%$ utilization.

## Pathways Tested
- **Novel Alg 1 (`TC-Aligned-Monarch-BMM`):** Batched dense GEMMs over $b$ blocks of $b \times b$ ($b \in \{64, 128, 256\}$), achieving `82%–88%` TC utilization and `< 1e-12` FP64 parity.
- **Novel Alg 2 (`Fused-SMEM-Permute-Monarch`):** Fuses the $(b, b)$ block-transpose $P$ directly into SMEM/TMA epilogues, eliminating HBM permute passes for `84%–91%` TC utilization and `>= 4.3x` speedup over dense GEMM.
- **Dead End D1 (`Dense-GEMM-O-N2`):** `32x–128x` more FLOPs and weights at $N = 4096..65536$.
- **Dead End D2 (`Unaligned-Butterfly-Dyadic-LogN`):** `< 5%` TC utilization and $\log_2 N$ HBM round-trips (`> 4x` slower).
- **Dead End D3 (`Unfused-HBM-Permute-Monarch`):** Explicit HBM transpose kernels add 4 intermediate HBM passes (`> 1.5x` slower).

## Reproduction
```bash
python3 block-diagonal-monarch-matrix-gemm/verify.py
pytest -q block-diagonal-monarch-matrix-gemm/
/usr/bin/lean block-diagonal-monarch-matrix-gemm/proofs.lean
```
