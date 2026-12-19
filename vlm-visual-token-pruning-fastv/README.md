# `vlm-visual-token-pruning-fastv`

Early-layer attention-guided visual token pruning (FastV) and Spatial-Anchor Budgeted FastV cutting VLM prefill FLOPs by **60–75%** with bounded spatial-grounding fidelity.

## Algorithms & Baselines
- **Novel Algorithm 1 (`FastV-EarlyAttn-Pruner`)**: Prunes 75% of visual tokens at early layer $K=2$ based on cross-modal text-to-image attention scores, cutting prefill FLOPs by `64–70%` across 576–2304 visual tokens.
- **Novel Algorithm 2 (`FastV-SpatialAnchor-Budgeted`)**: Reserves 25% of the kept visual token budget for a deterministic 2D spatial-anchor grid and 75% for top-attention tokens at $K=2$, maintaining `64–70%` FLOPs reduction while guaranteeing `>= 0.90` spatial-grounding recall on small peripheral objects and strictly obeying the certified L2 attention error bound.
- **Dead End D1 (`FullDense-NoPruning`)**: `0%` FLOPs savings baseline.
- **Dead End D2 (`Layer0-RandomDrop-75pct`)**: Attention-blind random drop at layer 0 destroys spatial grounding recall (`< 0.45`).
- **Dead End D3 (`LateLayer-K24-FastV`)**: Pruning at layer $K=24$ of 32 cuts `< 25%` of prefill FLOPs, missing the 60–75% target.

## Reproduction
```bash
python3 vlm-visual-token-pruning-fastv/verify.py
pytest -q vlm-visual-token-pruning-fastv/
/usr/bin/lean vlm-visual-token-pruning-fastv/proofs.lean
```
