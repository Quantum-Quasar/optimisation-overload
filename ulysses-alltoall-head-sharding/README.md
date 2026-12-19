# DeepSpeed-Ulysses All-to-All Overlap & GQA Head-Sharding (`ulysses-alltoall-head-sharding`)

Optimizes DeepSpeed-Ulysses sequence-to-head All-to-All communication under Grouped-Query Attention (GQA) and micro-chunk compute-communication pipelining.

## Pathways Tested

- **Novel Algorithm 1 (`GQA-Unreplicated-Multicast-Ulysses`)**: Transmits only unique $H_{kv}$ heads across All-to-All and expands KV views locally in SRAM/HBM; cuts KV All-to-All bytes by exact `8.0x` vs D1 (`2.0x–4.0x` vs D2) and total All-to-All bytes by `43.75%` with `< 1e-13` FP64 parity.
- **Novel Algorithm 2 (`MicroChunk-Pipelined-Ulysses-Overlap`)**: Adds 4-chunk head-group double-buffering across CUDA/NCCL streams, hiding `>= 60%` of All-to-All latency behind FlashAttention compute.
- **Dead End D1 (`Naive-PreReplicated-GQA-Ulysses`)**: Replicates $H_{kv} \to H_q$ before All-to-All (`8x` inflated KV bytes).
- **Dead End D2 (`Sync-Bulk-AllToAll-NoOverlap`)**: Synchronous All-to-All -> Attention -> All-to-All (`0%` comm overlap).
- **Dead End D3 (`Ulysses-Over-P-Exceeds-Hq`)**: Pure Ulysses with $P = 2 H_q$ forces `50%` dummy head padding.

## Reproduction

```bash
python3 ulysses-alltoall-head-sharding/verify.py
pytest -q ulysses-alltoall-head-sharding/
/usr/bin/lean ulysses-alltoall-head-sharding/proofs.lean
```
