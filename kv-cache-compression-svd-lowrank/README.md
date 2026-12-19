# Online Incremental SVD Low-Rank KV-Cache Compression

Wave 54 research lab evaluating streaming Brand-SVD low-rank KV-cache compression during long-context decode ($L=2048, D=128, B=64$) under mid-sequence semantic subspace drift, paired with fused projection attention.

## Tested Pathways

- **`Incremental-BrandSVD-FusedProj` (Novel, `[PROMISING]`)**: Streaming block Brand-SVD with energy-bounded rank selection ($r=24$) and fused subspace attention $(q U_K) C_K^\top$ / $(w C_V) U_V^\top$ (zero $L \times D$ materialization).
- **`Residual-Protected-Oja-LowRank` (Novel, `[PROMISING]`)**: Keeps the most recent $W=64$ tokens dense while compressing the historical prefix via streaming Brand-SVD + fused projection.
- **`Full-Recompute-SVD-PerBlock` (`[NOT PROMISING]`)**: Recomputes full $O(L D^2)$ SVD every block — $7.12\times$ FLOP blowup.
- **`Static-Prefill-Basis-NoUpdate` (`[NOT PROMISING]`)**: Freezes initial prefill PCA basis — collapses under mid-sequence subspace drift.
- **`Naive-Decompress-Before-Attn` (`[NOT PROMISING]`)**: Materializes decompressed $L \times D$ $K, V$ in HBM before attention — uses $2.20\times$ *more* HBM traffic than uncompressed KV.

## Headline Quantitative Results ($L=2048, D=128, r=24$, Seed 42)

| Method | Compression | HBM Savings | Compress MFLOPs | K Rel Frob Err | Attn Out L2 Err |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Incremental-BrandSVD-FusedProj` | **5.02x** | **80.1%** | **311.2** | **0.0814** | **0.1285** |
| `Residual-Protected-Oja-LowRank` | 4.45x | 77.5% | 299.0 | 0.0802 | 0.1294 |
| `Full-Recompute-SVD-PerBlock` | 5.02x | 80.1% | 2,214.6 | 0.0800 | 0.1261 |
| `Static-Prefill-Basis-NoUpdate` | 5.02x | 80.1% | 41.9 | 0.2296 | 0.3836 |
| `Naive-Decompress-Before-Attn` | 5.02x | -119.9% | 311.2 | 0.0814 | 0.1285 |

## Reproduction

```bash
python3 kv-cache-compression-svd-lowrank/verify.py
pytest -q kv-cache-compression-svd-lowrank/tests/
/usr/bin/lean kv-cache-compression-svd-lowrank/proofs.lean
```
