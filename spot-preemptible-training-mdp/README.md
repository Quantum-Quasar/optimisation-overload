# `spot-preemptible-training-mdp`: Optimal Checkpointing, Elastic Rank-Scaling & On-Demand Fallback MDP Under Correlated Cloud Eviction Waves

*(Wave 22 — 7-Loop Extension 5/7, extending `async-checkpoint-recovery/` from independent Poisson hardware faults to correlated cloud spot/preemptible GPU eviction waves.)*

## Problem Statement

Cloud spot/preemptible GPU instances (`60%–75%` cheaper than On-Demand; e.g., `$1.05` vs. `$3.50`/GPU-hr for H100-SXM5) do **not** fail as independent Poisson processes. Instead, they fail in **correlated regional/AZ eviction waves** (self-exciting Hawkes cascades + Weibull-clustered `80%` simultaneous AZ capacity reclamations followed by `40-minute` spot capacity droughts) preceded by a **`30s–120s` cloud preemption notice** (GCP/Azure `30s`, AWS `120s`).

- **Pure On-Demand** guarantees `100%` SLA compliance (`99.8%` goodput) but overpays **`3.05×`** (`$3.508` vs. `$1.148`/useful GPU-hr).
- **Naive static-world-size spot training** loses **`64.0%` of progress** (`36.0%` goodput, `334.1h` wall time vs. `132h` SLA).

This lab introduces two research-grade algorithms, formalizes 9 theorem groups in pure **Lean 4.36.0 core** (`proofs.lean`, `0 sorry`, `0` custom axioms), and explicitly falsifies 4 concrete dead ends.

---

## Novel Algorithms

1. **`CorrelatedSpot-MDP-Elastic` (`mdp_solver.py:solve_correlated_spot_mdp`):**
   - Solves exact finite-horizon backward Bellman Dynamic Programming over `(remaining_work, remaining_time, hawkes_regime, avail_spot_frac)` (`max_bellman_residual = 1.46e-11`) paired with an online recursive `HawkesIntensityFilter` (`Calm / Elevated / Wave-Storm`).
   - Combines **30s-notice async cross-AZ peer-drain** (`14.20s < 30s`, `O(1)` per node), **elastic in-situ NCCL rebinding** (`12s` rebind, $N_{\min} = 50\%$), **hazard-adaptive background async PFS flushes** (`30 / 15 / 7 min` by Hawkes regime), and **Bellman-optimal On-Demand fallback** with an inductive deadline-feasibility guard.
2. **`MultiAZ-CorrSpread` (`mdp_solver.py:optimize_multi_az_corr_spread`):**
   - Jointly optimizes Availability Zone count $M^*$ and replica weights $w^*$ to minimize `$/useful-FLOP`, trading off correlated AZ wave variance reduction ($1.90\times$ at $M=2$, $2.73\times$ at $M=3$, $3.48\times$ at $M=4$) and receiver NIC fan-in saturation against cross-AZ AllReduce communication overhead (`1.74%` at $M=2$ vs. `3.86%` at $M=4$).
   - Constructs a deterministic **cross-AZ buddy ring** bijection so every evicted node drains to a surviving peer in a distinct AZ.

---

## Headline Results (64 Nodes = 512 H100 GPUs, 7,680 Useful Node-Hrs, 132h SLA, 12 Seeds)

| Policy | Verdict | `$/uGPU-hr` | vs. Pure-OD | Goodput | Wall Time | SLA Met | OD % | Rollback (Node-Hrs) | SIGKILL Ckpts |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure On-Demand** (baseline) | Baseline | `$3.508` | `1.00×` | `99.8%` | `120.3h` | `100%` | `100.0%` | `0.0` | `0.0` |
| **`CorrelatedSpot-MDP-Elastic + MultiAZ-CorrSpread` ($M^*=2$)** | **`[PROMISING]`** | **`$1.148`** | **`3.05×` cheaper (`-67.3%`)** | **`95.0%`** | **`126.4h`** | **`100%`** | **`2.9%`** | **`30.1`** | **`0.1`** |
| Heuristic-Threshold-Spot ($M=4$) | Baseline | `$1.176` | `2.98×` cheaper | `92.6%` | `129.6h` | `100%` | `3.0%` | `32.4` | `0.0` |
| **Dead End 1:** Young–Daly Poisson | `[NOT PROMISING]` | `$1.922` | `1.83×` cheaper | `62.6%` | `191.8h` | `0%` | `6.2%` | `1,748.1` | `0.0` |
| **Dead End 2:** Static Fixed-Rank | `[NOT PROMISING]` | `$2.740` | `1.28×` cheaper | `36.0%` | `334.1h` | `0%` | `0.0%` | `4,080.0` | `0.0` |
| **Dead End 3:** Sync PFS on 30s Notice | `[NOT PROMISING]` | `$1.401` | `2.50×` cheaper | `85.5%` | `140.4h` | `0%` | `6.0%` | `699.9` | **`47.4`** |
| **Dead End 4:** Single-AZ Spot ($M=1$) | `[NOT PROMISING]` | `$1.247` | `2.81×` cheaper | `92.9%` | `129.1h` | `100%`* | `6.3%` | `251.6` | **`20.1`** |

*\*Single-AZ drops to `83.3%` SLA compliance under a tight `127h` deadline, while `CorrelatedSpot-MDP-Elastic` holds `100%`.*

Across `60%–75%` spot discounts, `CorrelatedSpot-MDP-Elastic + MultiAZ-CorrSpread` sustains **`2.25×–3.40×+`** cost-per-goodput dominance over Pure On-Demand at `100%` SLA compliance.

---

## Reproduction Commands

```bash
# 1. Machine-check all 9 pure Lean 4.36.0 theorem groups (0 sorry, 0 custom axioms)
/usr/bin/lean spot-preemptible-training-mdp/proofs.lean

# 2. Run all 7 deterministic verification gates
python3 spot-preemptible-training-mdp/verify.py

# 3. Run unit & numerical-parity tests
pytest -q spot-preemptible-training-mdp/
```
