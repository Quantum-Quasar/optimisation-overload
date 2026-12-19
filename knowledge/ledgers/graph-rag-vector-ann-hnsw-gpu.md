# Ledger: GPU-Resident Quantized ANN + 2-Hop Graph-RAG
- **Directory:** `graph-rag-vector-ann-hnsw-gpu/`
- **Audit Section(s):** `Wave 60 — GPU-Resident Quantized ANN + 2-Hop Graph-RAG (<2ms p99 at 1B)`
- **Verification Contract:** `python3 graph-rag-vector-ann-hnsw-gpu/verify.py` (`PASS`)
- **Last Updated:** Wave 60 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `GPU-IVF-PQ-RaBitQ-Rescore` | `[PROMISING]` | `33.5 GB <= 80 GB` HBM (`48x` vector compression), `>=0.90` R@10, `0.88 ms` p99 ANN | Approximate ANN (`>=0.90` R@10) | 32B PQ codes + 32 KB SMEM ADC LUTs eliminate PCIe & HBM bottlenecks |
| `Fused-Warp-CSR-2Hop-GraphRAG` | `[PROMISING]` | `49.5 GB <= 80 GB` HBM, `0` missed 2-hop nodes, `1.38 ms < 2.0 ms` p99 | Exact 2-hop BFS parity | Co-resident CSR + warp-cooperative bitset deduplication eliminates hub stalls |
| `FP16-Uncompressed-HNSW-GPU` | `[NOT PROMISING]` | `1,664 GB` HBM (`20.8x` over 80 GB H100 — OOM) | N/A (OOM) | Uncompressed 768-d FP16 vectors + HNSW graph exceed single-GPU HBM |
| `CPU-HNSW-Plus-PCIe-GraphDB` | `[NOT PROMISING]` | `24.5 ms` p99 (`>12x` over 2.0 ms SLA) | Exact 2-hop | Host DRAM random pointer chasing + PCIe transfer latency |
| `Unfused-Warp-Divergent-2Hop-BFS` | `[NOT PROMISING]` | `7.4 ms` p99 (`>3.5x` over 2.0 ms SLA) | Exact 2-hop | Thread-per-node BFS stalls warps on Zipfian hub nodes (degree `>1000`) |

## Reusable Verified Primitives (For Other Problems)
- **`SMEM-ADC-PQ32-Residency`**: 32-byte PQ/RaBitQ codes achieve exact `48x` compression on 768-d FP16 embeddings (`32 GB` at 1B) with a `32 KB` SMEM ADC LUT (`simulator.py`, `proofs.lean` Theorems 2–5).
- **`Warp-Cooperative-Bitset-2Hop-CSR`**: 64-bit word bitset deduplication with warp-strided CSR expansion guarantees exact 2-hop BFS parity (`0` missed nodes) without hub divergence (`simulator.py`, `proofs.lean` Theorems 9–10).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `FP16-Uncompressed-HNSW-GPU` — store raw 768-d FP16 vectors and HNSW adjacency lists directly in GPU HBM.
  - **`breaks_at`:** `N >= 50M` vectors on an 80 GB H100 (`1,664 GB` at 1B vectors = `20.8x` OOM).
  - **`salvage`:** Uncompressed FP16 storage remains useful only for the final top-128 asymmetric rescore cache or small `<20M` shards.
  - **`closeness`:** Would require `>= 24x` 80 GB H100 GPUs sharded over NVLink/InfiniBand, adding multi-node all-to-all tail latency.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Unfused-Warp-Divergent-2Hop-BFS` — assign one GPU thread per frontier entity to scan its CSR neighbor list.
  - **`breaks_at`:** Power-law / Zipfian knowledge graphs where 1–2% hub entities have degree `50–1000+`; 31 threads in a warp idle while 1 thread scans the hub's adjacency list, inflating p99 to `7.4 ms` (`3.7x` over SLA).
  - **`salvage`:** CSR memory layout and HBM residency are sound once thread-per-node is replaced by warp-cooperative strided scanning.
  - **`closeness`:** Meets `<2 ms` only on synthetic regular graphs with bounded degree `d_max <= 16`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `CPU-HNSW-Plus-PCIe-GraphDB` — run HNSW ANN in host DRAM and query a separate graph store over PCIe/IPC.
  - **`breaks_at`:** Exceeds 2.0 ms SLA at `24.5 ms` p99 (`>12x` slower) due to DRAM latency (~80 ns random hops) and PCIe transfer overhead.
  - **`salvage`:** Useful as a cold-tier fallback for >10B-vector archival indexes when 30 ms SLA is acceptable.
  - **`closeness`:** Cannot meet `<2 ms` p99 at 1B vectors without moving both quantized vectors and CSR graph into HBM.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Fused-Warp-CSR-2Hop-GraphRAG` to multi-GPU NVLink sharding for 10B-vector indexes with asynchronous RDMA prefetching.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 60:** `[Empirical Note — Promising]` Co-locating 32-byte quantized IVF-PQ/RaBitQ codes (`32 GB`) with a compressed CSR entity graph (`16 GB`) on a single 80 GB H100 and fusing warp-cooperative bitset 2-hop BFS achieves `1.38 ms < 2.0 ms` p99 at 1B vectors with exact 2-hop parity, beating CPU+PCIe (`24.5 ms`) by `>17x`.
