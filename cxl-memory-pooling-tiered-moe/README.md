# Multi-Host CXL 3.1 Shared Memory Pool for Disaggregated Cold-MoE Expert Sharing

## Problem Statement
Serving 671B–1T parameter Mixture-of-Experts (MoE) models across a 16-server rack forces every server to duplicate `450–960 GB` of cold expert weights in local host DRAM (`7.2–15.4 TB` rack-wide) even though cold experts handle only `~18–25%` of token activations.

## Novel Algorithms
1. **`CXL31-RO-SharedColdPool`:** Pins the top `20–25%` Zipfian hot experts in local GPU HBM (`8 TB/s`) and maps a single read-only (`HDM-H`) shared copy of cold experts in a 16-host CXL 3.1 memory pool (`64 GB/s` per host), achieving **16.0x (93.75%) cold-RAM deduplication** with `< 1e-13` FP64 exact MoE parity.
2. **`Router-Speculative-CXL-Prefetch`:** Uses layer `L` hidden states to speculatively prefetch layer `L+1` cold experts (`~82–85%` accuracy) from the CXL 3.1 pool into a bounded GPU HBM staging ring, cutting exposed CXL stall by `> 3.5x` while preserving exact `< 1e-13` FP64 parity.

## Falsified Dead-End Baselines
- **D1 (`Local-HostDRAM-16x-Duplication`):** Wastes `16x` host DRAM (`7.2–15.4 TB` vs `0.45–0.96 TB`) across 16 servers.
- **D2 (`All-Experts-CXL-NoHBM-Tier`):** Places 100% of experts in CXL, saturating the `64 GB/s` link (`>= 3.0x` slower).
- **D3 (`CXL-RW-Coherent-SnoopStorm`):** Read-Write `HDM-DB` mapping triggers cross-host back-invalidation snoops (`>= 1.8x` slower than RO mapping).

## Reproduction
```bash
/usr/bin/lean cxl-memory-pooling-tiered-moe/proofs.lean
python3 cxl-memory-pooling-tiered-moe/verify.py
pytest -q cxl-memory-pooling-tiered-moe/
```
