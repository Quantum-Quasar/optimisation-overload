# Compact Bitmask-Packed Tree-Attention Verification Kernel

Zero-padding 64-bit word-packed ancestor bitmask attention kernel supporting arbitrary 64–256 node speculative decoding trees (Medusa, EAGLE, Lookahead tries).

## Pathways Tested
- **Novel 1 (`BitPack64-TreeAttn`)**: Packs causal ancestor masks into `ceil(N / 64) <= 4` `uint64` words/node with `ctz` bit-skipping; achieves **>= 16x** mask memory reduction, **>= 4x** fewer MACs, **0%** padding waste, and `< 1e-13` FP64 parity.
- **Novel 2 (`TopoDFS-WarpBlockPack`)**: DFS pre-order node permutation + warp-level common-ancestor (`AND`) hoisting; cuts effective KV loads by **> 45%** vs BFS bitmask layout with `< 1e-13` FP64 parity.
- **Dead End D1 (`Dense-N2-Padded-Mask`)**: Power-of-2 dense FP16 additive $-\infty$ mask wastes `16x+` memory and `75%–95%` of MACs.
- **Dead End D2 (`Fixed-Fanout-Balanced-Pad`)**: Padding unbalanced trees to uniform $k$-ary balanced trees wastes `> 60%–80%` of node slots.
- **Dead End D3 (`Naive-BFS-Bitmask-Divergent`)**: BFS level-order bitmasks fragment warps across unrelated subtrees, inflating SIMT divergence and KV loads.

## Reproduction
```bash
/usr/bin/lean token-tree-attention-mask-pack/proofs.lean
python3 token-tree-attention-mask-pack/verify.py
pytest -q token-tree-attention-mask-pack/
```
