# Graveyard of Failed & Rejected Distributed AllReduce Designs

Each rejected collective design below was quantitatively benchmarked in `sim.py` across `P = 2..1024` GPUs and formally bounded in `proofs.lean`.

## 1. Pure Ring AllReduce (`ring_allreduce`) on Latency-Sensitive / Large-`P` Collectives
- **Failure Mode:** Linear $O(P)$ latency hop explosion (`2(P - 1)` sequential P2P steps) dominates wall-clock time for small/medium tensors and large GPU counts.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks for all **`P >= 4`** on non-blocking fabrics (Theorem `rabenseifner_latency_hops_strictly_beat_ring`); catastrophic beyond **`P >= 64`** where latency exceeds `0.5 ms` even for tiny `64 KB` gradients.
- **Measured Failure Metrics (`alpha = 4 us`, `200 GB/s`):**
  - At `P = 64`: `126` hops vs `12` (`10.5x` hop overhead); `64 KB` AllReduce takes `504.6 us` vs `48.6 us` (**10.4x slower**).
  - At `P = 1024`: `2,046` hops vs `20` (**102.3x** hop overhead, `2,026` redundant hops); `64 KB` AllReduce takes **`8,184.7 us`** vs **`80.7 us`** (**101.5x slower**), and even `16 MB` gradients are **33.73x slower**.
- **Formal Root Cause:** Theorems `rabenseifner_latency_hops_strictly_beat_ring`, `rabenseifner_1024_gpu_102x_hop_reduction`, and `rabenseifner_strictly_beats_ring_same_bw`.

## 2. Naive Binary-Tree Reduce + Broadcast AllReduce (`naive_tree`)
- **Failure Mode:** Achieves `2 * log2(P)` latency hops, but never halves the payload during reduction — transmitting `2 * log2(P) * M` bytes per rank instead of bandwidth-optimal `2 * ((P - 1)/P) * M`.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks at **`P = 4` (`k = 2`)** for bandwidth-bound messages (`M >= 1 MB`), wasting `O(log P)` fabric bandwidth.
- **Measured Failure Metrics (`P = 1024`, `256 MB` gradient tensor, `200 GB/s`):**
  - Naive binary tree takes **`26,923.5 us`** (`26.9 ms`) vs Rabenseifner **`2,761.7 us`** (`2.76 ms`) — **9.75x slower** (`~10x` bandwidth blowup!).
- **Formal Root Cause:** Theorem `naive_binary_tree_bandwidth_penalty` (`2 * (2^k - 1) < 2 * k * 2^k` for all `k >= 2`).

## 3. Naive Recursive Doubling Without Halving (AllReduce via Full-Vector Exchange)
- **Failure Mode:** Exchanges the entire vector `M` at all `log2(P)` steps (`log2(P) * M` bytes sent), achieving half the hops of Rabenseifner (`log2(P)` vs `2 * log2(P)`) at the cost of `0.5 * log2(P)` bandwidth blowup (`5x` bandwidth waste at `P = 1024`).
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks whenever `M > (log2(P) * alpha) / ((log2(P) - 2) * beta)` — at `P = 1024` (`alpha = 4 us`, `200 GB/s`), breaks above **`M = 1.0 MB`** (all realistic LLM gradient buckets).

## 4. Unconditional Rabenseifner on Heavily Bisection-Tapered Fabrics Above `M*`
- **Failure Mode:** On an oversubscribed/tapered physical topology (e.g., 2:1 tapered fat-tree or 3D torus where long-range XOR hops contend and achieve `0.80x` of nearest-neighbor Ring bandwidth), running Rabenseifner above the exact crossover `M*` loses throughput to contention-free Ring.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks strictly above **`M* = (2(P - 1) - 2 log2 P) * alpha / (2((P - 1)/P) * (beta_rab - beta_ring))`** — e.g., `M* = 14.0 MB` at `P = 8`, `176.7 MB` at `P = 64`, and `3,094.5 MB` at `P = 1024`.
- **Formal Root Cause:** Theorem `ring_vs_rabenseifner_crossover_message_size` — optimal collective selection switches cleanly at `M*`.
