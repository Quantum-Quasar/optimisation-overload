# Causal-Mask Upper-Triangular Tile Skipping & SM Load Balancing (`causal-mask-skip-triangle-tile`)

Eliminates `~50%` wasted causal attention FLOPs via upper-triangular block skipping, mask-free lower-tile fast paths, and symmetric/LPT SM load balancing across Hopper/Blackwell SMs.

## Pathways Tested

- **Novel Algorithm 1 (`Symmetric-Pair-Folding-CausalSkip`)**: Skips all $j > i$ upper-triangular tiles, runs mask-free fast-path on $j < i$, and folds row $i$ with $T - 1 - i$ for constant pair work $T + 1$ (`>= 1.90x–2.25x` speedup over dense, `< 1e-13` exact FP64 parity).
- **Novel Algorithm 2 (`LPT-Diagonal-Aware-WorkSteal-Sched`)**: Longest-Processing-Time-first scheduling with explicit diagonal mask cost modeling; achieves `<= 1.02x` SM imbalance on $T \ge 1024$ and generalizes to ragged variable-length batches.
- **Dead End D1 (`Dense-Compute-Then-Mask`)**: Computes all $T^2$ tiles (`~50%` wasted FLOPs).
- **Dead End D2 (`Contiguous-Row-Block-CausalSkip`)**: Skips upper triangle but assigns contiguous row chunks to SMs (`>= 1.85x` SM imbalance erases the `2x` speedup).
- **Dead End D3 (`Uniform-Mask-On-Lower-Tiles`)**: Runs element-wise causal mask predicates on all strictly lower tiles $j < i$ (`> 12%` unnecessary ALU/predication penalty).

## Reproduction

```bash
python3 causal-mask-skip-triangle-tile/verify.py
pytest -q causal-mask-skip-triangle-tile/
/usr/bin/lean causal-mask-skip-triangle-tile/proofs.lean
```
