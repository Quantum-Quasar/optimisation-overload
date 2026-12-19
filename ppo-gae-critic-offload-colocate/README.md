# `ppo-gae-critic-offload-colocate`

**Wave 68 Research Lab:** Colocated vs disaggregated Actor/Critic/Ref/RM GPU memory-swapping schedule maximizing RLHF/RLVR step throughput without OOM.

## Problem Statement
On-policy PPO/RLVR training requires four large models (Actor, Critic, Reference, Reward Model) plus two optimizer-state shards and rollout KV cache. Keeping all four resident causes immediate HBM OOM, whereas statically disaggregating GPUs into 4 pools creates severe synchronous phase bubbles.

## Tested Pathways
- **Novel Algorithm 1 (`Hybrid-Colocate-AsyncSwap`):** Phase-aware full-cluster colocation with double-buffered async PCIe/C2C prefetch overlapping next-phase loads with current-phase compute.
- **Novel Algorithm 2 (`Elastic-Split-Colocate-Prefetch`):** Pins shared frozen base weights in HBM (swapping only compact adapter/head deltas for Ref/RM) and overlaps layer-wise optimizer-state streaming with GAE/backward compute.
- **Dead End D1 (`Naive-AllResident-Colocate`):** Pins all 4 models + optimizer states + KV + activations in HBM — immediate OOM on 70B–120B clusters.
- **Dead End D2 (`Static-Disaggregated-4Pool`):** Static 4-pool GPU partition — wastes >50% of GPU-seconds in synchronous PPO phase bubbles (and OOMs on 70B H100 due to reduced DP sharding).
- **Dead End D3 (`Sync-StopTheWorld-Offload`):** Colocated with blocking full-model PCIe swap barriers — exposed swap stall degrades step throughput by >= 1.35x vs Alg 2.

## Reproduction
```bash
python3 ppo-gae-critic-offload-colocate/verify.py
/usr/bin/lean ppo-gae-critic-offload-colocate/proofs.lean
pytest -q ppo-gae-critic-offload-colocate/
```
