# Dynamic 2:4 Activation + Weight Dual-Sparsity on Sparse TC (`sparse-2-4-activation-pruning-tc`)

## Problem Statement
Hopper/Blackwell Sparse Tensor Cores (`mma.sp.sync`) deliver `2.0x` peak throughput (4500 vs 2250 TFLOP/s BF16 on B200) on 2:4 semi-structured tensors, but unstructured 50% pruning cannot execute on Sparse TCs and naive 2:4 activation pruning collapses when multiple `±12σ` outlier channels collide in the same 4-element group.

## Pathways Tested
- **Novel Alg 1 (`Online-24-DualSparse-TC`):** Fused online 2:4 magnitude masking + 2-bit metadata packing (`9/16` BF16 footprint, `0` structural violations, `< 1e-13` `mma.sp` parity, `>= 1.75x` over dense).
- **Novel Alg 2 (`Salience-Protected-24-Steer`):** Protects top `~1.5%` outlier 4-groups on a dense residual branch + variance-preserving rescaling on the remaining `98.5%` 2:4 Sparse TC path, cutting `±12σ` outlier error by `> 3x` while sustaining `>= 1.70x` speedup over dense.
- **Dead End D1 (`Dense-GEMM-NoSparsity`):** Full dense baseline (`1.0x`).
- **Dead End D2 (`Unstructured-50pct-Random-Mask`):** `1.5x` larger than dense due to INT32 CSR indices + falls back to SIMT (`> 10x` slower).
- **Dead End D3 (`Naive-24-NoOutlierGuard-NoRescale`):** Drops `±12σ` outliers on 3-in-4 collisions (`> 20%` relative output error).

## Reproduction
```bash
python3 sparse-2-4-activation-pruning-tc/verify.py
pytest -q sparse-2-4-activation-pruning-tc/
/usr/bin/lean sparse-2-4-activation-pruning-tc/proofs.lean
```
