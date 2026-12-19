# Content-Addressable Blake3/XXH3 KV-Page Deduplication & Copy-on-Write Page Tables

## Problem Statement
Multi-user RAG and agentic LLM serving (`B = 64–128` concurrent users) duplicates identical system prompts, tool schemas, and retrieved RAG chunks across every user's KV cache, wasting `60–88%` of GPU HBM capacity and redundant prefill compute.

## Novel Algorithms
1. **`ChainedHash-CoW-KVPageTable`:** Deduplicates 16-token KV pages via 128-bit chained prefix hashing (`H_i = Hash(H_{i-1} || page_tokens)`) + exact token verification + reference-counted Copy-on-Write (CoW) page tables (`0` cross-user corruption, `< 1e-13` FP64 attention parity).
2. **`PositionAgnostic-RAGBlock-CoW`:** Stores pre-RoPE KV pages indexed by standalone chunk content hash `Hash(chunk_tokens)` with on-the-fly RoPE rotation at decode time, deduplicating identical RAG documents placed at *different* sequence offsets across users (`>= 5.0x` total KV HBM dedup, `>= 1.35x` fewer physical pages than prefix-only chaining, exact `< 1e-13` FP64 parity).

## Falsified Dead-End Baselines
- **D1 (`NoDedup-PerRequest-PagedKV`):** Allocates independent KV pages per user (`1.00x`, `0%` HBM savings).
- **D2 (`NoCoW-InPlace-SharedWrite-Corrupt`):** Mutates shared pages in-place without CoW, silently corrupting `B - 1` concurrent users.
- **D3 (`Short32Bit-Hash-NoVerify-Collision`):** Unverified 32-bit hashing hits the birthday-paradox wall (`P_coll > 39.3%` at 65,536 pages).

## Reproduction
```bash
/usr/bin/lean kv-cache-dedup-content-hash-page/proofs.lean
python3 kv-cache-dedup-content-hash-page/verify.py
pytest -q kv-cache-dedup-content-hash-page/
```
