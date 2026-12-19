# `chiplet-cache-coherent-noc-mesh` — Coherent 2D Torus/Mesh NoC Snoop Filtering & Deadlock-Free VC Allocation

## Problem Statement
Scaling multi-die AI accelerators to 16–64 coherent chiplets hits two structural NoC walls: (1) $O(N)$ broadcast snoop traffic saturates bisection bandwidth, and (2) 2D torus wrap-around rings combined with MESI `REQ -> FWD -> RESP` dependencies create Channel Dependency Graph (CDG) deadlocks when VCs are shared.

## Algorithms & Baselines Tested
- **Novel Algorithm 1 (`Bloom-CoarseDir-SnoopFilter`):** Home-node directory with 32-bit Bloom-filter snoop pruning (0 false negatives) + 3 protocol VCs on a 2D mesh. Cuts snoop traffic by `> 5x` on 64 chiplets with 0 deadlocks.
- **Novel Algorithm 2 (`Dally-Dateline-ProtocolVC-Alloc`):** Adds 2D torus wrap-around + 2-VC Dally dateline escape routing (6 VCs total) on top of Alg 1. Provably acyclic CDG (0 deadlocks), `>= 1.20x` faster miss latency than Alg 1, and `>= 3.0x–7.0x` fewer flits than broadcast baselines.
- **Dead End D1 (`Broadcast-AllChiplet-Snoop`):** Broadcasts every miss to all $N-1$ chiplets (`>= 3.0x–7.0x` flit amplification).
- **Dead End D2 (`SingleVC-SharedProtocol-Torus`):** Single shared VC across torus wrap-around & protocol classes — **provably deadlocks** (explicit CDG cycle detected).
- **Dead End D3 (`NonTorus-Mesh-XY-NoFilter`):** Plain 2D mesh XY without torus wrap-around or snoop filter (`>= 1.5x–3.0x` higher miss latency).

## Reproduction
```bash
python3 chiplet-cache-coherent-noc-mesh/verify.py
/usr/bin/lean chiplet-cache-coherent-noc-mesh/proofs.lean
pytest -q chiplet-cache-coherent-noc-mesh/
```
