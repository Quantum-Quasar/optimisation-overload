# Straggler Detection & Elastic Micro-Batch Shedding in Synchronous AllReduce (`TailShed-StragglerAR`)

> **Wave 31 Research Lab** — Isolates transient `2×–5×` slow-GPU stragglers across `1K–32K` GPU synchronous AllReduce clusters via intra-step one-sided CUSUM anomaly detection and exact-batch-conserving elastic micro-batch shedding, eliminating both the order-statistic tail barrier and communicator-rebuild storms.

## Technical Overview

At `16K–32K` GPUs, even a `1.8e-5 / step` per-GPU transient slowdown rate guarantees that `>98%` of training steps have at least one active straggler, causing unmitigated synchronous barriers to collapse to `20.6%` goodput. `TailShed-StragglerAR` replaces rigid barriers and destructive node drains with:

1. **Intra-Step One-Sided CUSUM Detector:** Monitors per-micro-batch standardized latency residuals $z_{i,t} = (t_{i,\text{mb}} - t_0)/\sigma_t$ via $S_{i,t} = \max(0, S_{i,t-1} + z_{i,t} - k_{\text{cusum}})$ (`k = 3.0, H = 8.0`), catching `2×–5×` stragglers after micro-batch `0` (`1.0`-step detection, `0` false positives across `32K` GPUs).
2. **Exact-Batch-Conserving Elastic Micro-Batch Shedding:** Reduces a $\gamma\times$ straggler's allocation to $m' = \max(1, \lfloor m/\hat{\gamma} \rfloor)$ mid-step and dispatches the shed $d = m - m'$ micro-batches (`+1` each) to $d$ healthy donor GPUs, preserving $\sum_{i=1}^N m_i' = N \cdot m$ (`100.0%` global batch conservation, `0` dropped micro-batches).
3. **Hysteresis Auto-Recovery:** Restores full $m$ micro-batches after `3` consecutive healthy steps with **zero** NCCL communicator rebuilds.

## Lean 4 Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (**0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`s**; **12** `theorem` declarations, **11** general theorems + 1 concrete check):
1. `order_stat_tail_barrier_ge_member` — Synchronous barrier `listMax times` is `>=` every worker's step time.
2. `straggler_barrier_dominance` — A single `gamma`-straggler forces barrier `>= gamma * m * t0 + tAR`.
3. `global_batch_conservation_donor_spread` — Single-straggler shedding onto `d` donors conserves exact global batch `(1 + d + r) * m`.
4. `global_batch_conservation_multi_straggler` — Multi-straggler fleet shedding conserves exact global batch `(k + k*d + r) * m`.
5. `optimal_shed_balances_straggler` — Setting `m_rem = m / gamma` guarantees `gamma * m_rem * t0 <= m * t0`.
6. `elastic_shedding_throughput_recovery` — Strict barrier speedup when `gamma * (m - d) <= m + 1` and `(m + 1) * t0 + c_shed < gamma * m * t0`.
7. `shedding_crossover_threshold` (+ `concrete_3x_straggler_shed_beats_sync`) — Exact iff crossover inequality for elastic shedding vs unmitigated sync.
8. `static_timeout_drop_loses_batch_size` — Dropping `k >= 1` stragglers strictly shrinks global batch `(N - k) * m < N * m`.
9. `naive_drain_transient_loss_wall` — Node drain rebuild tax `tDrain` loses whenever `D * deltaStep < tDrain`.
10. `cusum_nonneg_invariant` — One-sided CUSUM `cusumStep s z >= 0`.
11. `cusum_detection_latency_bound` — Under positive excess `e > 0`, CUSUM crosses `H` once `H < n * e`.

## Verified Headline Metrics (`m = 8`, `t0 = 40 ms`, `400` Steps, `12`-Config Fleet Sweep)

`TailShed-StragglerAR` beats **Unmitigated Sync**, **Static Timeout Drop**, and **Naive Full-Node Drain** on **12/12** configs with **`100.0%` exact global batch conservation**, **`0` rebuilds**, and **`0` false positives**:

| GPUs | Straggler | Sync (`ms` / GP%) | **`TailShed` (`ms` / GP%)** | Speedup vs Sync | Batch% | Static Drop (`ms` / Dropped) | Naive Drain (`ms` / Rebuilds) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1,024` | `2.0×` | `511.6` / `68.0%` | **`395.3` / `88.0%`** | `1.29×` | `100.0%` | `399.9` / `2,080` | `832.6` / `10` |
| `1,024` | `5.0×` | `868.1` / `40.1%` | **`392.4` / `88.7%`** | `2.21×` | `100.0%` | `395.9` / `1,256` | `712.0` / `7` |
| `4,096` | `5.0×` | `1,412.6` / `25.0%` | **`414.0` / `85.3%`** | `3.41×` | `100.0%` | `422.9` / `5,104` | `1,583.0` / `25` |
| `16,384` | `5.0×` | `1,723.1` / `20.8%` | **`425.0` / `84.2%`** | `4.05×` | `100.0%` | `438.0` / `21,208` | `5,595.4` / `109` |
| `32,768` | `2.0×` | `724.8` / `49.7%` | **`427.5` / `84.3%`** | `1.70×` | `100.0%` | `440.5` / `43,552` | `10,505.4` / `222` |
| `32,768` | `5.0×` | `1,750.0` / `20.6%` | **`427.4` / `84.3%`** | **`4.09×`** | **`100.0%`** | `440.4` / **`43,232`** | `10,966.1` / **`223`** (`3.3%` GP) |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/straggler-mitigation-tail-sync-allreduce
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
