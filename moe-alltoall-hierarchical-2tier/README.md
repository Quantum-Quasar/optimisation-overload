# Two-Tier NVLink + InfiniBand Deduplicated MoE All-to-All (`moe-alltoall-hierarchical-2tier`)

Exploits the `18x` bandwidth asymmetry between NVLink 4.0 (`900 GB/s`) and NDR InfiniBand (`50 GB/s`) by deduplicating cross-node token dispatch and performing local intra-node weighted combine before returning 1 reduced vector per remote node, cutting cross-node IB traffic by up to `8.0x` with `< 1e-13` FP64 parity.

## Pathways Tested
- **Novel Alg 1 (`Hierarchical-2Tier-Dedup-A2A`):** Exact FP64 2-tier IB dedup + NVLink fanout/combine (up to `8.0x` IB cut).
- **Novel Alg 2 (`Node-Affinity-Aware-2Tier-A2A`):** Top-`M` node-limited routing + 2-tier dedup (`>= 3.5x–8.0x` IB cut, `>= 3.0x` faster than D1, `>= 1.8x` faster than D2, `>= 2.5x` faster than D3).
- **Dead End D1 (`Flat-Pairwise-IB-AllToAll`):** Sends/returns `k` redundant copies over IB (`>= 3.0x` slower).
- **Dead End D2 (`Uncombined-Return-AllToAll`):** Skips local NVLink combine on return (`up to 4.5x` more IB traffic than 2-tier).
- **Dead End D3 (`AllGather-AllNodes-Broadcast`):** Broadcasts every token to all `N_nodes - 1` remote nodes (`>= 2.5x` slower).

## Reproduction
```bash
python3 moe-alltoall-hierarchical-2tier/verify.py
/usr/bin/lean moe-alltoall-hierarchical-2tier/proofs.lean
pytest -q moe-alltoall-hierarchical-2tier/
```
