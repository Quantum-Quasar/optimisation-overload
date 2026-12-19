# Falsification Graveyard: Rejected Naive Ring-Attention Designs

Four naive or over-engineered causal Ring-Attention designs falsified quantitatively by `sim.py` and formalized in `proofs.lean`:

## 1. Naive Contiguous Token Sharding (`[r·L/N, (r+1)·L/N)`)
- **Failure Mode (`known_barrier` / `hardware_wall`):** Under causal masking, GPU `r` computes `(8r + 4)` half-blocks while ideal work is `4N`. Rank `N - 1` hits `8N - 4` half-blocks (`2 - 1/N` imbalance, proven in `naive_contiguous_imbalance_and_2x_bound`), leaving rank `0` idle `(2N - 1)×` faster than rank `N - 1`.
- **Quantitative Breakdown:**
  - Single-document: **`1.8750×`** imbalance at `N=8` (`5.498 vs 2.947 ms`), **`1.9922×`** at `N=128, L=1M` (`373.834 vs 187.665 ms`, **`49.8%` wasted GPU compute**).
  - Heterogeneous packed sequences: imbalance explodes to **`2.3105×` (`N=8`) – `3.5559×` (`N=128`)**, slowing `N=128, L=1M` by **`2.557×`** (`165.660 vs 64.789 ms`).

## 2. Document-Unaware Static Striped Partitioning (`S = 4` Stripes/GPU)
- **Failure Mode (`regime_inversion`):** Static global striping reduces single-doc imbalance to `1 + (N-1)/(SN)` (`1.2188×–1.2480×` at `S=4`), but ignores packed document boundaries and circulates KV shards for short local documents over the ring.
- **Quantitative Breakdown:**
  - Single-document: **`1.268×–1.301×`** slower than `ZigZag-RingCausal` (`244.178 vs 187.665 ms` at `N=128, L=1M`).
  - Heterogeneous packed sequences: imbalance worsens to **`1.2834×–1.4820×`**, running **`1.307×–1.375×`** slower than `ZigZag-RingCausal` (`86.912 vs 64.789 ms` at `N=128, L=1M`).

## 3. Fine-Grained Over-Striping (`S = 64` Tiny Stripes/GPU)
- **Failure Mode (`overhead_exceeds_gain`):** Trying to drive static stripe imbalance toward `1.0×` by shrinking stripe length to `L / (64 N)` (`128` tokens/stripe at `N=32, L=256K`) fragments FlashAttention-3 tiles (`+18%` tile underfill) and adds `O(S · N)` mask/metadata dispatch overhead (proven in `fine_stripe_overhead_regime_inversion`).
- **Quantitative Breakdown:** At `N=32, L=262K`, `S=64` striping runs **`1.24×+`** slower than `ZigZag-RingCausal` despite near-uniform FLOP counts.

## 4. Synchronous Non-Overlapped Ring P2P Transfers (`overlap_enabled = False`)
- **Failure Mode (`overhead_exceeds_gain`):** Serializing the `N - 1` KV shard ring transfers outside attention compute exposes 100% of inter-node 400G InfiniBand latency/bandwidth (`comm_hidden_pct = 0.0%`, proven in `comm_compute_overlap_zero_stall`).
- **Quantitative Breakdown:** At `N=128, L=1M` (single-doc), disabling double-buffered async overlap inflates step time by **`>1.40×`** vs. `ZigZag-RingCausal` (`100.0%` comm hidden).
