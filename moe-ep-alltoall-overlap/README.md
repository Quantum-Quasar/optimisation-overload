# MoE Expert Parallelism Load Balancing & DeepEP All-to-All Overlap (`moe-ep-alltoall-overlap/`)

Algorithmic and systems simulation lab for fine-grained Mixture-of-Experts (MoE) routing, load balancing, redundant hot-expert replication (EPLB), and NVLink + RDMA All-to-All communication overlap (DeepEP / DualPipe style).

## Files
- `routing_sim.py`: Fine-grained MoE ($E \in \{64, 256\}$, top-$k \in \{2, 6, 8\}$) simulator comparing hard capacity factors ($C \in \{1.0, 1.25, 1.5, 2.0\}$), auxiliary-loss load balancing, DeepSeek-V3 auxiliary-loss-free dynamic bias routing, node-limited routing ($M_{\text{nodes}}$), and EPLB hot-expert replication with exact output parity verification.
- `deepep_overlap.py`: Roofline and two-microbatch ping-pong overlap simulator modeling H100 SXM5 intra-node NVLink (900 GB/s bidir) vs. inter-node 400 Gbps NDR InfiniBand/RoCE RDMA, hierarchical node-deduplicated relay, FP8 Dispatch + BF16 Combine precision/bandwidth trade-offs, and straggler tail amplification across $EP \in \{8, 16, 32, 64\}$.
- `run_benchmarks.py`: Executes all deterministic sweeps and writes `results.json`.
- `verify.py`: Fast (<5s), deterministic 8-test verification suite enforcing exactness invariants and threshold claims.
- `claim.json`: Machine-readable verification contract (`knowledge/SCHEMA.md`).

## Quick Reproduction
```bash
# Fast deterministic verification suite (~4s, 8/8 checks)
python3 moe-ep-alltoall-overlap/verify.py

# Full benchmark sweep + results.json (~16s)
python3 moe-ep-alltoall-overlap/run_benchmarks.py
```

## Key Verified Results

| Mechanism / Regime | Key Quantitative Finding | Exactness / Parity |
| :--- | :--- | :--- |
| **Aux-Loss-Free Dynamic Bias** ($\gamma=0.02$, $E=64, k=6$) | Cuts Zipf imbalance `3.67x -> 1.27x` with `0.0%` token drops & `0.000` gradient cosine conflict (`task_loss=2.7414` unchanged) | Approximate (alters routing selection; unbiased gates) |
| **Node-Limited Routing** ($E=256, k=8$) | `0` violations (`max_nodes <= M`); at $EP=64$, $M=4$ cuts remote RDMA nodes `-30.1%` (`5.01 -> 3.50`) at `95.21%` affinity mass retention | Approximate (hard node cap) |
| **EPLB Serving Replication** ($E=256, EP=32$) | `+12.5%` HBM (+32 slots) collapses GPU imbalance `4.71x -> 1.00x` (Zipf) and `6.05x -> 1.00x` (Domain Shift); `+25%` HBM recovers `2.29x–4.82x` straggler slowdown across $EP \in \{8..64\}$ | **Bit-exact** (`0.00e+00` max abs err) |
| **DeepEP Ping-Pong + Hier Relay + FP8 Disp + $M$-Limit** | `1.31x` ($EP=8$), `3.09x` ($EP=16$), **`4.20x`** ($EP=32$, `50.8%` MFU), **`3.12x`** ($EP=64$, `33.3%` MFU) over Blocking Flat BF16 | Approximate (FP8 Dispatch `0.02358` rel L2 vs FP32) |
| **Graveyard: Hard $C=1.0$** | Drops `36.21%` (Zipf) to `58.93%` (Domain Shift) of slots (`43.75%–55.62%` top-1 drops) | Approximate (destructive drop) |
| **Graveyard: High $\alpha_{\text{aux}} \in [1, 5]$** | Gradient conflict `cos = -0.908 to -0.926`, degrades task loss `+0.261` to `+0.491` nats, purity `89.7% -> 70.0%` | Approximate |
| **Graveyard: Large Bias $\gamma \ge 0.5$** | Bang-bang oscillation: `5.7x` higher step-to-step L1 load swing (`1.425` vs `0.248`), imbalance rebounds `1.65x -> 4.83x` | Approximate |
