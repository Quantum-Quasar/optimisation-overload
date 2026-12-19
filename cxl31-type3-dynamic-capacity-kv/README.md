# CXL 3.1 Type-3 Dynamic Capacity Device (DCD) Hot-Add KV-Cache Extent Allocation

**Lab:** `cxl31-type3-dynamic-capacity-kv` (Wave 71 — Next-Gen Memory & Storage Fabrics)

## Problem Statement
Long-context multi-tenant LLM inference (32K–256K tokens) routinely exceeds local HBM capacity and exhibits severe cross-host load skew. CXL 3.1 Type-3 Dynamic Capacity Devices (DCDs) allow 4+ hosts to pool 2 TiB+ of memory over PCIe Gen6 x8 (64 GB/s, 256B flits), but naive on-demand extent hot-add stalls decode on FM-API mailbox latency, static partitioning triggers OOM recomputation storms under skew, and writable shared extents trigger `BI-Snp` back-invalidation storms.

## Pathways Tested
- **Novel Alg 1 (`DCD-Watermark-PreAlloc-Extent`):** Predictive high/low watermark pre-allocation of 256 MiB aligned extent slabs with zero-copy page-table remapping.
- **Novel Alg 2 (`CXL31-SharedRO-PrefixExtent-Coalesce`):** Immutable CXL 3.1 Shared Read-Only (`G-FAM`/RO) prefix extents + 256B-flit-aligned slab compaction + watermark pre-allocation.
- **Dead End D1 (`Sync-OnDemand-FineExtent-4MB`):** Synchronous 4 MiB extent hot-add on page fault.
- **Dead End D2 (`Static-Equal-Host-Partition`):** Static 512 GiB/host partition without DCD hot-add.
- **Dead End D3 (`Coherent-RW-Shared-NoROLock`):** Mutable CXL.cache/mem RW shared prefix extents without RO lock.

## Reproduction Commands
```bash
/usr/bin/lean cxl31-type3-dynamic-capacity-kv/proofs.lean
python3 cxl31-type3-dynamic-capacity-kv/verify.py
pytest -q cxl31-type3-dynamic-capacity-kv/
```
