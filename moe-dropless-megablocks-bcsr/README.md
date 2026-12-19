# Dropless MegaBlocks BCSR Grouped GEMM (`moe-dropless-megablocks-bcsr`)

Eliminates the classic MoE capacity-factor trade-off between **token dropping** (`CF=1.0`) and **dense padding waste** (`CF=2.5+`) via Block-Compressed Sparse Row (BCSR) grouped GEMMs and adaptive tile-height Split-K scheduling.

## Pathways Tested
- **Novel Alg 1 (`Dropless-BCSR-BlockSparse-GEMM`):** Fixed `128x128` BCSR grouped GEMM — 0% token drops, `< 1e-13` FP64 parity.
- **Novel Alg 2 (`Dynamic-Tile-SplitK-BCSR-GEMM`):** Adaptive tile height `B in {32, 64, 128}` + Split-K load balancing — cuts fine-grained tail padding and SM wave quantization (`>= 1.8x` faster than D2, `>= 4.0x` faster than D3, 0% drops).
- **Dead End D1 (`Static-Capacity-CF1.0-TokenDrop`):** Drops `20–40%` of tokens under Zipfian skew, causing severe FP64 output error (`> 0.5`).
- **Dead End D2 (`Overprovisioned-CF2.5-DensePad`):** Wastes `>= 55%` of GEMM FLOPs and HBM bandwidth on zero-padded slots.
- **Dead End D3 (`Unpacked-Scalar-CSR-Loop`):** Loses Tensor Core MMA efficiency (`>= 4.0x` slower).

## Reproduction
```bash
python3 moe-dropless-megablocks-bcsr/verify.py
/usr/bin/lean moe-dropless-megablocks-bcsr/proofs.lean
pytest -q moe-dropless-megablocks-bcsr/
```
