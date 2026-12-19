# Ledger: Adaptive Backup-Worker & Tail-Gradient Dropping for 64K-GPU Pretraining
- **Directory:** `straggler-mitigation-backup-workers/`
- **Audit Section(s):** `Wave 53 — Adaptive Backup-Worker & Tail-Gradient Dropping for 64K-GPU Pretraining`
- **Verification Contract:** `python3 straggler-mitigation-backup-workers/verify.py` (`PASS`)
- **Last Updated:** Wave 53 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Adaptive-K-of-N-Backup`** (`1.5%` backup pool, `K=64552/65536`) | `[PROMISING]` | **`428.04 ms`** p99.9 (**`12.30x`** cut vs F1), **`92.15%`** net throughput (**`11.40x`** vs F1), `2.16e-16` bias, `3.70e-3` loss | **Exact unbiased** (`<1e-13` bias; 10 Lean 4 theorems) | Breaks if stragglers correlate with data shard (e.g., unpacked long sequences causing selection bias) |
| **`Variance-Matched-TailDrop`** (`1.12x` median cutoff, `0` backup) | `[PROMISING]` | **`448.16 ms`** p99.9 (**`11.75x`** cut), **`89.10%`** net throughput (**`11.02x`** vs F1), **`99.79%`** gradients kept | **Exact zero-staleness** (`<0.3%` variance inflation) | Breaks under cluster-wide correlated congestion stalling `>20%` of GPUs simultaneously |
| **`Strict-Sync-64K-Barrier`** (F1) | `[NOT PROMISING]` | `5265.48 ms` p99.9, `4947.82 ms` mean, **`8.08%`** net fleet throughput (`11.40x` slower than C1) | Yes | Extreme-value max over 65,536 GPUs hits a Pareto straggler every step (`straggler_barrier_strict_inflation`) |
| **`Unbounded-Async-Hogwild-Stale`** (F2) | `[NOT PROMISING]` | Final loss explodes to **`2.16e+14`** vs `3.70e-3` on `kappa=100` quadratic | No (diverges) | Delayed gradients (`tau=20`) violate `lr * L_max * tau <= 1` (`stale_gradient_instability_certificate`) |

## Reusable Verified Primitives (For Other Problems)
- **`simulate_adaptive_backup_workers` & `simulate_variance_matched_taildrop` (`straggler-mitigation-backup-workers/simulator.py`)**: Deterministic $O(N)$ order-statistic and adaptive cutoff simulators for 64K-scale straggler fleets.
- **`backup_pool_throughput_gain_condition` & `taildrop_strictly_faster_on_straggler` (`straggler-mitigation-backup-workers/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of straggler cutoff dominance and staleness instability.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Strict all-65,536 synchronous AllReduce barrier (`Strict-Sync-64K-Barrier`) waiting for every single GPU on every pretraining step.
  - **`breaks_at`:** `N=65,536` GPUs with `p=0.002` per-step heavy-tailed Pareto stragglers (`~131` stragglers/step); `p99.9` latency balloons to `5265.48 ms` (`13.16x` nominal `400 ms`), collapsing effective fleet utilization to `8.08%`.
  - **`salvage`:** Synchronous AllReduce collectives remain optimal once scoped to the fastest `K = 98.5%` workers (`Adaptive-K-of-N-Backup`).
  - **`closeness`:** Acceptable only on small clusters (`N <= 64`) or hardware with zero transient thermal/NIC/ECC tail events.
- **`kind`:** `counterexample`
  - **`strategy`:** Removing barriers via unbounded asynchronous stale-gradient updates (`Unbounded-Async-Hogwild-Stale`).
  - **`breaks_at`:** Ill-conditioned quadratic (`kappa=100`, `lr * L_max = 1.8`) with staleness `tau = 20`; `lr * L_max * tau = 36 > 1` causes catastrophic divergence (`2.16e+14` final loss vs `3.70e-3`).
  - **`salvage`:** Asynchronous step completion works safely only when stale tail gradients are **dropped** (`Adaptive-K-of-N-Backup` / `Variance-Matched-TailDrop`) rather than applied late.
  - **`closeness`:** Converges only if learning rate is shrunk by `1/tau` (`20x` slower convergence), erasing the wall-clock speedup.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Adaptive-K-of-N-Backup` with `hierarchical-fsdp-hybrid-shard-opt/` at replica-group granularity (dropping 1 straggling 64-GPU rack out of 1024 racks).
- [ ] Add sequence-length-stratified shuffling so straggler identity remains strictly independent of token length in variable-length packing.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 53 (64K-GPU Straggler Mitigation via Backup Workers & TailDrop):** `[Empirical Note — Promising]` `Adaptive-K-of-N-Backup` (`1.5%` backup pool) and `Variance-Matched-TailDrop` (`1.12x` median cutoff, `99.79%` kept) cut 64K-GPU p99.9 step time `12.30x` (`428.04` vs `5265.48 ms`), boost net throughput `11.40x` (`92.15%` vs `8.08%`), and preserve exact `2.16e-16` unbiasedness (10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Strict all-64K sync collapses to `8.08%` throughput, and unbounded stale async diverges to `2.16e+14` loss.
