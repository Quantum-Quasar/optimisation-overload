# Lookahead / Jacobi Parallel Decoding (Zero Draft Model)

Draft-model-free parallel decoding using N-gram pools harvested from Jacobi lookahead trajectories, prefix-trie candidate deduplication, and entropy-gated dynamic window sizing.

## Pathways Tested
- **AR-Baseline**: Sequential greedy autoregressive decoding (1 token/step).
- **Novel 1 (`JacobiPool-Lookahead`)**: Online N-gram pool + parallel verification of $G$ candidates alongside a $W$-step lookahead window; achieves **>= 2.0x lossless speedup** (0 token mismatches) on structured code.
- **Novel 2 (`AdaptiveWindow-TrieLookahead`)**: Prefix-trie deduplication of candidate N-grams + EMA acceptance-gated $(W, G)$ sizing; strictly beats fixed `JacobiPool-Lookahead` on mixed code/prose workloads with fewer verification tokens.
- **Dead End D1 (`Pure-Jacobi-NoPool`)**: Vanilla Jacobi iteration without an N-gram pool stalls at `< 1.25x` speedup due to sequential causal dependencies.
- **Dead End D2 (`Unbounded-Oversized-Pool`)**: Verifying $G=128$ unpruned N-grams blows past the GPU roofline ridge point, collapsing throughput.
- **Dead End D3 (`Lossy-EarlyAccept-Threshold`)**: Accepting speculative tokens at $p \ge 0.70$ without exact prefix verification breaks lossless exactness (`> 10%` mismatches).

## Reproduction
```bash
/usr/bin/lean lookahead-jacobi-parallel-decode/proofs.lean
python3 lookahead-jacobi-parallel-decode/verify.py
pytest -q lookahead-jacobi-parallel-decode/
```
