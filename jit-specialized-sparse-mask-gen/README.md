# `jit-specialized-sparse-mask-gen`

Runtime JIT-specialized block-sparse attention mask compilation for structured `Causal`, `DocumentPacked`, `SlidingWindow+Sink`, and `SpeculativeTree` patterns with `0.0%` warp branch divergence and exact FP64 parity.

## Problem & Algorithms
- **Novel Algorithm 1 (`JIT-TriState-BlockCSR`)**: Runtime JIT tri-state `{EMPTY, FULL, PARTIAL}` tile compiler emitting separate homogeneous warp queues for branchless `FULL` tiles and inline-predicated `PARTIAL` tiles (`0.0%` warp divergence, `0.00e+00` FP64 parity).
- **Novel Algorithm 2 (`Interval-RLE-SparseJIT`)**: Compresses contiguous horizontal `FULL` runs into `(start_col, end_col)` intervals, shrinking metadata `4.7x–51.8x` below Block-CSR (`692–3,994 B`) and `27,370x–106,017x` below dense HBM masks.
- **Falsified Dead Ends**:
  - `D1` (`Dense-Elementwise-Mask`): Evaluates all `T x T` tiles with per-element masking (`2.84x–20.91x` slower).
  - `D2` (`Mixed-Warp-BlockSparse`): Mixes `FULL` and `PARTIAL` tiles in the same warp loop (`1.32x` slower).
  - `D3` (`Materialized-Bitmask-HBM-Load`): Streams `256 MiB` dense `O(N^2)` HBM mask (`1.49x–4.61x` slower).

## Headline Results
| Pattern | RLE vs D1 | RLE vs D2 | RLE vs D3 | RLE Metadata (vs CSR / vs D3) |
| :--- | :---: | :---: | :---: | :---: |
| `Causal-16K` | `2.88x` | `1.32x` | `1.50x` | `2,560 B` (`51.8x` / `104,858x`) |
| `DocumentPacked-16K` | `18.86x` | `1.32x` | `4.25x` | `2,532 B` (`8.3x` / `106,017x`) |
| `SlidingWindow+Sink-16K` | `20.91x` | `1.32x` | `4.61x` | `3,994 B` (`4.7x` / `67,210x`) |
| `SpeculativeTree-4K+256` | `2.84x` | `1.32x` | `1.49x` | `692 B` (`14.0x` / `27,370x`) |

## Reproduction
```bash
/usr/bin/lean jit-specialized-sparse-mask-gen/proofs.lean
python3 jit-specialized-sparse-mask-gen/verify.py
pytest -q jit-specialized-sparse-mask-gen/
```
