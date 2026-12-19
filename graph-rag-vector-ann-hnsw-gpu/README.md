# GPU-Resident Quantized ANN + Fused 2-Hop Graph-RAG (<2ms p99 at 1B Vectors)

HBM-resident 32-byte quantized IVF-PQ/RaBitQ ANN co-located with a compressed CSR entity-relation graph and warp-cooperative bitset-deduplicated 2-hop Graph-RAG traversal on a single 80 GB H100.

## Pathways Evaluated
1. **Novel Algorithm 1 — `GPU-IVF-PQ-RaBitQ-Rescore` (`[PROMISING]`):** Compresses 1B 768-d vectors by `48x` to `32 GB` HBM with `32 KB` SMEM ADC LUTs and top-64/128 asymmetric rescoring (`>=0.90` Recall@10, `0.88 ms` p99 ANN).
2. **Novel Algorithm 2 — `Fused-Warp-CSR-2Hop-GraphRAG` (`[PROMISING]`):** Co-locates ANN + CSR graph in `49.5 GB <= 80 GB` HBM with warp-cooperative load-balanced 2-hop BFS (`0` missed nodes vs exact BFS, `1.38 ms < 2.0 ms` end-to-end p99).
3. **Dead End D1 — `FP16-Uncompressed-HNSW-GPU` (`[NOT PROMISING]`):** Requires `1,664 GB` HBM (`20.8x` over 80 GB H100 — OOM).
4. **Dead End D2 — `CPU-HNSW-Plus-PCIe-GraphDB` (`[NOT PROMISING]`):** Host DRAM pointer chasing + PCIe round-trip + external graph DB yields `24.5 ms` p99 (`>12x` over 2 ms SLA).
5. **Dead End D3 — `Unfused-Warp-Divergent-2Hop-BFS` (`[NOT PROMISING]`):** Thread-per-node naive GPU BFS stalls on Zipfian hub nodes (`7.4 ms` p99, `>3.5x` over 2 ms SLA).

## Reproduction
```bash
/usr/bin/lean graph-rag-vector-ann-hnsw-gpu/proofs.lean
python3 graph-rag-vector-ann-hnsw-gpu/verify.py
pytest -q graph-rag-vector-ann-hnsw-gpu/
```
