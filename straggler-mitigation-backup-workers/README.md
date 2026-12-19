# Adaptive Backup-Worker & Tail-Gradient Dropping for 64K-GPU Pretraining (`straggler-mitigation-backup-workers`)

Wave 53 research lab modeling synchronous 65,536-GPU (64K) pretraining under heavy-tailed transient stragglers (400 ms nominal step, 3% log-normal jitter, 0.2% per-step Pareto $\alpha=2.2$ stragglers).

## Pathways Tested
1. **Novel Algorithm 1 — `Adaptive-K-of-N-Backup`**: Synchronizes on the fastest $K = 64{,}552$ of $65{,}536$ GPUs ($B = 1.5\%$ backup pool), cancelling the $984$ tail stragglers with zero gradient bias.
2. **Novel Algorithm 2 — `Variance-Matched-TailDrop`**: Zero-backup adaptive cutoff at $1.12 \times \text{median}(T_i)$, retaining `99.79%` of gradients with zero staleness.
3. **Falsified Baseline F1 — `Strict-Sync-64K-Barrier`**: Naive all-65,536 synchronous barrier waiting for the slowest GPU every step.
4. **Falsified Baseline F2 — `Unbounded-Async-Hogwild-Stale`**: Asynchronous stale-gradient updates ($\tau = 20$) diverging catastrophically on ill-conditioned loss ($\kappa = 100$).

## Headline Quantitative Results (65,536 GPUs, 200 Steps)
| Pathway | Verdict | Mean Step | p99.9 Step | Net Fleet Throughput | Final Loss ($\kappa=100$) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Adaptive-K-of-N-Backup` (C1, `1.5%` backup) | `[PROMISING]` | **427.61 ms** | **428.04 ms** (`12.30x` cut) | **92.15%** (`11.40x` vs F1) | `3.70e-03` (`2.16e-16` bias) |
| `Variance-Matched-TailDrop` (C2, `12%` margin) | `[PROMISING]` | **448.03 ms** | **448.16 ms** (`11.75x` cut) | **89.10%** (`11.02x` vs F1) | `3.70e-03` (`99.79%` kept) |
| `Strict-Sync-64K-Barrier` (F1) | `[NOT PROMISING]` | 4947.82 ms | 5265.48 ms | **8.08%** | `3.92e-03` |
| `Unbounded-Async-Hogwild-Stale` (F2) | `[NOT PROMISING]` | — | — | diverged | **`2.16e+14`** (exploded) |

## Reproduction
```bash
/usr/bin/lean straggler-mitigation-backup-workers/proofs.lean
python3 straggler-mitigation-backup-workers/verify.py
pytest -q straggler-mitigation-backup-workers/
```
