# `fsdp2-dtensor-per-param-shard`

FSDP2 per-parameter `DTensor` dim-0 sharding eliminating legacy `FlatParameter` memory fragmentation and enabling zero-copy mixed-precision AllGather communication.

## Pathways Tested
- **Novel Algorithm 1 (`PerParam-DTensor-Dim0-Shard`)**: Individual dim-0 `DTensor` sharding per parameter tensor, eliminating `FlatParameter` padding/fragmentation and frozen-parameter optimizer waste.
- **Novel Algorithm 2 (`ZeroCopy-MP-AllGather-Prefetch`)**: Fuses FP32-to-BF16 cast directly into the NCCL AllGather ring buffer (1 layer buffer instead of 2–3) with 1-layer-ahead compute-comm prefetch overlap.
- **Dead End D1 (`FSDP1-Monolithic-FlatParam`)**: Legacy 1D `FlatParameter` buffer suffering allocator fragmentation, frozen-parameter optimizer bloat, and 3x staging buffers.
- **Dead End D2 (`Unsharded-DDP-Replication`)**: Full FP32 weight + AdamW replication on every GPU (`>= 6x` peak HBM blowup).
- **Dead End D3 (`Sync-PerParam-NoPrefetch`)**: Per-parameter sharding without async prefetch overlap (`>= 1.25x` slower step time).

## Reproduction
```bash
python3 fsdp2-dtensor-per-param-shard/verify.py
pytest -q fsdp2-dtensor-per-param-shard/
/usr/bin/lean fsdp2-dtensor-per-param-shard/proofs.lean
```
