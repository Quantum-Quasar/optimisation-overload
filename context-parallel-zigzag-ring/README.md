# Zigzag Ring Attention: Load-Balanced Causal Chunk Pairing for 2x Bubble Elimination

## Problem Statement
Standard Ring Attention shards a sequence of length $S$ contiguously across $P$ context-parallel ranks. Under causal masking, rank $P-1$ computes $(2P-1)/P \to 2\times$ the mean causal attention FLOPs while rank $0$ computes only $1/P$, idling up to $49.2\%$ of cluster compute behind ring barriers.

## Pathways Tested
- **Novel A1 (`Zigzag-Symmetric-Chunk-Pairing`)**: Splits $S$ into $2P$ chunks and assigns rank $r$ the symmetric pair $(r, 2P-1-r)$, guaranteeing identical causal work on every rank (`1.00x` imbalance, `0.0%` bubble) and exact FP64 online-LSE attention parity (`5.55e-16` max error).
- **Novel A2 (`Zigzag-DoubleBuf-Overlap-Ring`)**: Overlaps asynchronous P2P KV ring hops with balanced Zigzag causal tiles (`0.0 ms` exposed comm for $128\text{K}\text{–}1\text{M}$ contexts), achieving `1.88x–1.97x` speedup over contiguous Ring Attention and `2.00x` over unmasked Ring Attention.
- **Dead End D1 (`Contiguous-Causal-Ring`)**: Naive contiguous sharding suffers `1.875x–1.969x` imbalance (`46.7%–49.2%` cluster bubble).
- **Dead End D2 (`Unmasked-Full-Ring-Then-Mask`)**: Eliminates imbalance by computing the full $S \times S$ matrix then masking, wasting `2.00x` FLOPs.
- **Dead End D3 (`Interleaved-Stride-Token-Split`)**: Strided $t \bmod P$ token assignment breaks FlashAttention contiguous tiling and memory coalescing (`1.92x` effective slowdown).

## Headline Quantitative Results
| Workload | `A2_ZigzagDoubleBuf` Step / Bubble | `D1_ContiguousRing` Step (Bubble / Slowdown) | `D2_UnmaskedFull` Step (Slowdown) | `D3_StridedSplit` Step (Slowdown) |
| :--- | :--- | :--- | :--- | :--- |
| **128K (CP=8)** | `78.19 ms` / `0.0%` | `146.60 ms` (`46.67%` / `1.88x`) | `156.38 ms` (`2.00x`) | `150.36 ms` (`1.92x`) |
| **512K (CP=16)** | `625.50 ms` / `0.0%` | `1211.91 ms` (`48.39%` / `1.94x`) | `1251.00 ms` (`2.00x`) | `1202.89 ms` (`1.92x`) |
| **1M (CP=32)** | `1251.00 ms` / `0.0%` | `2462.91 ms` (`49.21%` / `1.97x`) | `2502.00 ms` (`2.00x`) | `2405.77 ms` (`1.92x`) |

## Reproduction
```bash
/usr/bin/lean context-parallel-zigzag-ring/proofs.lean
python3 context-parallel-zigzag-ring/verify.py
pytest -q context-parallel-zigzag-ring/
```
