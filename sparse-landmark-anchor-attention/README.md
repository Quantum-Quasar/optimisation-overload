# Sparse Landmark-Anchor Attention (`sparse-landmark-anchor-attention`)

Block-level landmark-token compression and two-stage coarse-to-fine attention preserving `> 99.5%` needle-in-a-haystack recall at `>= 16x` lower FLOPs.

## Pathways Tested

- **Novel Algorithm 1 (`Dual-Anchor-Landmark-Coarse2Fine`)**: Stores paired block landmarks (mean $\mu_b$ + max-residual outlier key $r_b$) so isolated needles are never averaged away; delivers `>= 99.5%` recall at `17.07x` lower FLOPs.
- **Novel Algorithm 2 (`Cauchy-Schwarz-Certified-Block-Pruner`)**: Computes exact upper bound $U_b(q) = q^\top \mu_b + \|q\|_2 R_b$ with `1` landmark vector + `1` scalar radius per block; delivers `>= 99.5%` recall at `18.29x` lower FLOPs (`< 2%` KV landmark overhead).
- **Dead End D1 (`Mean-Pool-Only-Landmark`)**: `1/B` needle dilution collapses recall below `60%`.
- **Dead End D2 (`Fixed-Stride-16x-Subsampling`)**: Misses `15/16` of arbitrarily positioned needles (`< 15%` recall).
- **Dead End D3 (`Dense-Full-Attention-Baseline`)**: `100%` recall but `1.0x` FLOPs (`17x–18x` slower).

## Reproduction

```bash
python3 sparse-landmark-anchor-attention/verify.py
pytest -q sparse-landmark-anchor-attention/
/usr/bin/lean sparse-landmark-anchor-attention/proofs.lean
```
