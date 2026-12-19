# `pipeline-1f1b-interleaved-mem`

Exact memory-bubble trade-off simulator and dynamic-programming load balancer across GPipe, 1F1B, and $v$-chunk Interleaved 1F1B under heterogeneous stage compute times.

## Pathways Tested
- **Novel Algorithm 1 (`DP-Balanced-1F1B`)**: Exact painter's-partition DP layer balancing paired with 1F1B (`>= 2.0x` lower peak activation memory than GPipe).
- **Novel Algorithm 2 (`Hetero-DP-Interleaved-1F1B`)**: Exact DP layer-to-chunk load balancing paired with $v$-chunk Interleaved 1F1B, beating `DP-Balanced-1F1B` on bubble fraction and makespan, beating naive uniform Interleaved 1F1B (D2) by `>= 1.18x`, and avoiding the over-chunked P2P comm wall (D3).
- **Dead End D1 (`GPipe-AllForward-AllBackward`)**: $O(M)$ activation memory (`>= 2.0x–4.0x` higher peak memory).
- **Dead End D2 (`Naive-Uniform-Interleaved-Hetero`)**: Uniform layer counts create a heavy bottleneck stage (`>= 1.18x` slower makespan).
- **Dead End D3 (`OverChunked-Interleaved-CommWall`)**: Excessive virtual chunks ($v=8$) quadruple P2P handoffs and slow makespan.

## Reproduction
```bash
python3 pipeline-1f1b-interleaved-mem/verify.py
pytest -q pipeline-1f1b-interleaved-mem/
/usr/bin/lean pipeline-1f1b-interleaved-mem/proofs.lean
```
