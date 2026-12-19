# 3D V-Cache L3 Capacity Partitioning for Hot MoE Expert Weight Pinning

**Lab:** `l3-vcache-3d-stack-moe-lookup` (Wave 71 — Next-Gen Memory & Storage Fabrics)

## Problem Statement
Sparse Mixture-of-Experts (MoE) decode exhibits strongly skewed Zipfian expert routing ($\alpha \in [1.2, 1.4]$), where the hottest 20–35% of experts absorb 75–90% of token lookups. Modern 3D V-Cache CPUs/APUs provide 768 MiB of 3D-stacked L3 at 1.6 TB/s (`8x` DDR5 DRAM), yet standard unpartitioned LRU caches suffer severe streaming thrash from cold experts, over-pinning 16/16 ways starves activations/KV, and random placement triggers cross-CCD Infinity Fabric hops.

## Pathways Tested
- **Novel Alg 1 (`WayPartition-ZipfHot-Pin`):** Hardware 12/16-way L3 partitioning pinning Zipf-hot experts while reserving 4 ways for cold experts and activations.
- **Novel Alg 2 (`TSV-Aware-Hysteresis-SplitPin-Prefetch`):** 13/16-way hysteresis-guarded hot-expert pinning + CCD-local NUMA affinity (`0%` cross-CCD hops) + Non-Temporal (`NT`) cold-expert loads (`0%` L3 pollution) + next-layer router prefetch.
- **Dead End D1 (`Unpartitioned-LRU-CacheThrash`):** Standard unpartitioned LRU L3 cache suffering streaming eviction thrash.
- **Dead End D2 (`OverPin-AllWays-ActivationStarve`):** Pinning 16/16 ways to experts, leaving 0 ways for activations/KV.
- **Dead End D3 (`CrossCCD-Random-ExpertPlacement`):** Pinning hot experts without CCD affinity (`87.5%` remote CCD hops).

## Reproduction Commands
```bash
/usr/bin/lean l3-vcache-3d-stack-moe-lookup/proofs.lean
python3 l3-vcache-3d-stack-moe-lookup/verify.py
pytest -q l3-vcache-3d-stack-moe-lookup/
```
