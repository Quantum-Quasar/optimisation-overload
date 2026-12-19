# Falsification Graveyard: Rejected Naive Streaming Cardinality Designs (`HyperLogLog++`)

---

## 1. `[NOT PROMISING]` Exact Hash Set (`set` / Packed `uint64` Table)

- **Design:** Store every distinct token / KV-block hash in an in-memory hash set.
- **Failure Mode:** Linear $O(N)$ memory scaling collapses on large token/KV streams. Even a tightly packed 64-bit array requires `8 bytes/item` (and a Python `set` requires `~72 bytes/item`).
- **Exact Quantitative Failure (`breaks_at` $N \ge 10^5$ per shard):**
  - At $N = 500{,}000$: `4.0 MB` packed (`2,604x` larger than `1.5 KB` HLL++).
  - At $N = 10^9$: **`8.0 GB`** packed (**`5,208,333x`** larger than `1.5 KB` HLL++).

---

## 2. `[NOT PROMISING]` Arithmetic-Mean LogLog (`0.5 * m * mean(2^M)`)

- **Design:** Keep the same `m` leading-zero registers `M[j]` as HyperLogLog, but aggregate $2^{M[j]}$ with an **arithmetic mean** instead of a harmonic mean.
- **Failure Mode:** Because $M[j]$ has a geometric tail $\mathbb{P}(M[j] \ge k) \propto 2^{-k}$, a single lucky hash with $\rho = 25$ contributes $2^{25} = 33.5\text{M}$ to the arithmetic sum, blowing up variance to infinity (formalized by `HM <= AM`, Lean Theorems 9–10).
- **Exact Quantitative Failure (`breaks_at` all precisions $p \in [8, 12]$, 50 trials at $N = 50{,}000$):**
  - `p = 8` (`m = 256`): RSE = **`9,939.4%`** vs. HLL Harmonic Mean **`6.59%`** (**`1,508x`** worse).
  - `p = 11` (`m = 2048`): RSE = **`1,694.3%`** vs. HLL Harmonic Mean **`2.36%`** (**`718x`** worse).
  - `p = 12` (`m = 4096`): RSE = **`1,088.5%`** vs. HLL Harmonic Mean **`1.76%`** (**`618x`** worse).

---

## 3. `[NOT PROMISING]` Raw HyperLogLog Without Small-Range LinearCounting

- **Design:** Apply the raw harmonic-mean formula $\alpha_m m^2 (\sum 2^{-M[j]})^{-1}$ even when $N \ll m$ (many empty registers $M[j] = 0$).
- **Failure Mode:** Empty registers contribute $2^0 = 1$ to the harmonic denominator, placing an artificial floor near $\alpha_m m \approx 0.72 m$ (`~1,477` for $m = 2048$) regardless of how small $N$ is.
- **Exact Quantitative Failure (`breaks_at` $N \le 2.5 m$, `p = 11`):**
  - At $N = 100$: Raw HLL predicts **`1,523.1`** (**`1,423.1%` error**) vs. HLL++ LinearCounting **`96.2`** (**`3.77%` error**).
  - At $N = 1{,}000$: Raw HLL predicts **`2,006.4`** (**`100.6%` error**) vs. HLL++ LinearCounting **`989.9`** (**`1.01%` error**).

---

## 4. `[NOT PROMISING]` Naive Sum of Per-Shard Cardinality Estimates

- **Design:** Estimate distinct count independently on each distributed worker shard and sum the scalar counts instead of merging HLL register arrays via register-wise `max`.
- **Failure Mode:** Sums double-count every key shared across shards (violating idempotence `max x x = x`, Lean Theorem 7).
- **Exact Quantitative Failure (`breaks_at` any cross-shard overlap):**
  - Across 8 shards with `20K` shared keys + `10K` unique/shard (exact union = `100,000`): naive sum yields **`242,049.8`** (**`+142.0%` error**), whereas register-wise `max` merge yields **`99,898.7`** (**`0.10%` error**, `0` register diff vs. single-stream union).
