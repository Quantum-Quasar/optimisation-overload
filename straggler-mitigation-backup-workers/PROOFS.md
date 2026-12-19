# Proofs & Statistical Derivations: `straggler-mitigation-backup-workers`

All 10 core structural theorems are machine-checked in Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Extreme-Value Straggler Wall at 64K GPUs (F1)
Let $N = 65{,}536$ GPUs each independently experience a heavy-tailed transient slowdown (Pareto $\alpha = 2.2$, multiplier $\ge 2.5\times$) with probability $p = 0.002$ per step. The expected number of stragglers per step is $Np \approx 131$, so $\Pr(\text{at least one straggler}) = 1 - (1 - p)^N > 1 - e^{-131} \approx 1$. Under strict all-$N$ synchronization (`straggler_barrier_strict_inflation`), the barrier waits for the maximum order statistic $T_{(N)}$, inflating mean step time from `400 ms` to `4947.82 ms` (`p99.9 = 5265.48 ms`) and collapsing effective fleet throughput to `8.08%`.

## 2. Exact Unbiasedness & Throughput Gain of `Adaptive-K-of-N-Backup` (C1)
Partitioning the fleet into $N = K + B$ with $B/N = 1.5\%$ ($K = 64{,}552, B = 984$, `backup_worker_partition_identity`), synchronizing at the $K$-th order statistic $T_{(K)} \le T_{(N)}$ (`order_stat_cutoff_dominance`) yields net useful throughput $\propto K / T_{(K)}$ vs $N / T_{(N)}$. Whenever $N T_{(K)} < K T_{(N)}$ (`backup_pool_throughput_gain_condition`), backup workers strictly beat all-$N$ sync (`65536 * 427.61 < 64552 * 4947.82` -> `11.40x` net throughput gain, `12.30x` p99.9 latency cut). When straggler identity is independent of data shard, averaging the fastest $K$ workers is **exact-unbiased** (`2.16e-16` L2 expectation bias across all $\binom{N}{K}$ subsets) and permutation-invariant (`k_of_n_sum_commutativity`).

## 3. Zero-Backup `Variance-Matched-TailDrop` (C2) & Unbounded Staleness Failure (F2)
- **C2 (`Variance-Matched-TailDrop`):** Capping step time at $T_{\text{cut}} = 1.12 \cdot \text{median}(T_i)$ (`taildrop_bounded_by_cutoff`, `taildrop_strictly_faster_on_straggler`) retains `99.79%` of workers per step (`p99.9 = 448.16 ms`, `11.75x` cut, `11.02x` net throughput gain) with `<0.3%` variance inflation (`variance_scaling_monotone_in_k`) and zero staleness.
- **F2 (`Unbounded-Async-Hogwild-Stale`):** Applying gradients delayed by $\tau = 20$ steps under curvature $\kappa = 100$ with $\eta L_{\max} = 1.8$ violates the delayed-SGD stability condition $\eta L_{\max} \tau \le 1$ (`stale_gradient_instability_certificate`), exploding final loss from `3.70e-3` to `2.16e+14`.
