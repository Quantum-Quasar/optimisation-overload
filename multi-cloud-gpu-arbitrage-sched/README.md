# Multi-Cloud GPU Arbitrage & Egress-Aware Placement MDP (`multi-cloud-gpu-arbitrage-sched/`)

Cross-cloud spot/reserved GPU arbitrage and egress-aware workload placement MDP minimizing total cost per million tokens across AWS, GCP, and NeoCloud.

## Pathways Tested
1. **Novel Algorithm 1 (`EgressAware-Hysteresis-MDP`)**: Exact finite-horizon Bellman DP (`\$0.11373/1M tok`, `0` migrations) and online switching-cost hysteresis policy (`\$0.12214/1M tok`, `10` migrations, **42.03% cheaper** than F1).
2. **Novel Algorithm 2 (`ReservedBase-SpotBurst-Portfolio`)**: Convex Newsvendor reserved base (`R* = 12` SLA-guaranteed zero-egress GPUs) + stateless multi-cloud spot burst (`\$0.17067/1M tok`, **53.66% cheaper** than F2 and **19.00% cheaper** than F1).
3. **Falsified Dead End F1 (`Greedy-CheapestSpot-Chasing`)**: Zero-hysteresis spot chasing triggers `66` weekly migrations and burns `51.12%` of total spend on egress (`\$0.21069/1M tok`).
4. **Falsified Dead End F2 (`Static-SingleCloud-ReservedPeak`)**: Peak-provisioned single-cloud reserved fleet wastes `40.04%` idle GPU-hours (`\$0.36831/1M tok`).

## Headline Verified Results (`168h` trace, `76,152M` tokens, `seed=20261218`)
| Pathway | Cost (\$/1M tok) | Weekly Migrations | Idle / Egress Waste | Savings vs Dead End |
| :--- | :---: | :---: | :---: | :---: |
| **Algo 1a: `EgressAware-Bellman-MDP` (Exact)** | **`\$0.11373`** | `0` | `0.00%` egress | **46.02% vs F1** |
| **Algo 1b: `EgressAware-Online-Hysteresis`** | **`\$0.12214`** | `10` | Low hysteresis | **42.03% vs F1** |
| **Algo 2: `ReservedBase-SpotBurst` ($R^*=12$)** | **`\$0.17067`** | `0` stateful | `0.00%` state egress | **53.66% vs F2** |
| **F1: `Greedy-CheapestSpot-Chasing`** | `\$0.21069` | **`66` (thrashing)** | **`51.12%` egress** | — |
| **F2: `Static-SingleCloud-ReservedPeak`** | `\$0.36831` | `0` | **`40.04%` idle** | — |

## Reproduction
```bash
/usr/bin/lean multi-cloud-gpu-arbitrage-sched/proofs.lean
python3 multi-cloud-gpu-arbitrage-sched/verify.py
pytest -q multi-cloud-gpu-arbitrage-sched/
```
