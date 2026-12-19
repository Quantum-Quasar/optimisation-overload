# Hardware L2-Cache Persistence Window (`cudaAccessPolicyWindow`) Sizing & Hot-Prefix KV Pinning

## Problem Statement
During batched LLM decode with shared system prompts or RAG prefixes (`B = 32–64`), the same prefix KV pages are read $B$ times per decode step across all active requests. Under default `cudaAccessPropertyNormal` (LRU), streaming private suffix KV and GEMV weights evict the shared prefix from GPU L2 (`50 MiB` H100 / `126 MiB` B200) on every step, forcing repeated HBM reads.

## Novel Algorithms
1. **`OptWin-PrefixPin`:** Computes the exact safe persisting L2 window $W^* = \min(P_{\text{prefix}}, W_{\max}, C_{\text{L2}} - W_{\text{wt}})$, pins hot shared prefix KV with `cudaAccessPropertyPersisting`, and marks cold suffix KV as `cudaAccessPropertyStreaming` so streaming reads never evict persisted prefix blocks or starve GEMV weight tiles.
2. **`MultiTenant-HitRatio-Partition`:** When shared prefix KV exceeds $W^*$, ranks prefix pages by Zipfian attention/reuse density (sinks + shared instructions) and sets exact fractional `hitRatio = W* / P_prefix`, preventing intra-window set-associative thrashing while outperforming uniform `OptWin-PrefixPin`.

## Falsified Dead-End Baselines
- **D1 (`Unpinned-LRU-StreamThrash`):** Default LRU suffers `< 15%` prefix hit rate once working set exceeds L2.
- **D2 (`Greedy-MaxPersist-Starvation`):** Pinning `95%` of L2 at `hitRatio = 1.0` starves GEMV weight tiles (`> 1.30x` HBM re-fetch penalty) and thrashes (`<= 25%` hit rate) on oversized prefixes.
- **D3 (`Static-Uniform-HitRatio-0.5`):** Blind `0.5` `hitRatio` across hot + cold KV wastes persisting capacity on single-use private suffixes.

## Reproduction
```bash
/usr/bin/lean l2-cache-persistence-kv-pinning/proofs.lean
python3 l2-cache-persistence-kv-pinning/verify.py
pytest -q l2-cache-persistence-kv-pinning/
```
