# Graveyard: Rejected Naive MoE Offload Designs (`moe-offload-expert-prefetch-pcie`)

## G1: Naive Full-Layer Prefetch (`Naive-FullLayer-Prefetch`)
- **Kind:** `overhead_exceeds_gain` / `hardware_wall`
- **Strategy:** Eliminate mispredictions by asynchronously prefetching all `E - C = 40` uncached experts of layer `l + 1` during layer `l` compute.
- **Breaks At:** Uncached layer payload `40 * 48 MB = 1,920 MB/layer` (`61.44 GB/token`) exceeds PCIe Gen5 overlap budget (`1.60 ms * 48 GB/s = 76.8 MB`) by **25x** (Lean 4 Theorem 5):
  - Exposed stall explodes to **`38.40 ms/layer`** on PCIe Gen5 (`78.40 ms/layer` on Gen4).
  - Throughput collapses to **`0.78 tok/s`** (**20.84x slower** than `SpecPrefetch-MoEOffload` `16.28 tok/s`, and **7.1x slower** than even zero-cache `Sync-OnDemand-Offload`!).
- **Salvage:** Async overlap stream mechanics remain valid when filtered strictly to the `top_k` predicted misses.

## G2: Low-Accuracy Layer-Ahead Predictor (`p = 0.25`)
- **Kind:** `regime_inversion`
- **Strategy:** Run speculative PCIe prefetching when the residual hidden-state router predictor has poor accuracy (`p = 25%`, below the `50%` waste threshold of Lean 4 Theorem 7).
- **Breaks At:** `75%` of prefetched PCIe transfers are wasted, inflating PCIe traffic **2.27x** (`1.91 -> 4.34 GB/tok`) and exposed stall **4.43x** (`0.32 -> 1.42 ms/layer`) on PCIe Gen5:
  - Throughput drops from `16.28` to **`10.36 tok/s`** — **strictly slower than plain `LRU-Only-Cache` (`11.71 tok/s`)** with zero prefetching!
- **Salvage:** Gate speculative prefetching on online predictor precision `p >= 0.55`; disable prefetching automatically during abrupt OOD domain shifts.

## G3: Pure LRU HBM Expert Cache (`LRU-Only-Cache`)
- **Kind:** `counterexample`
- **Strategy:** Manage the `24`-expert/layer HBM cache with pure LRU eviction without frequency protection or prefetching.
- **Breaks At:** Skewed Zipfian routing ($\alpha = 1.30$) with `15%` one-off cold-tail bursts causes rare tail experts to evict hot Zipfian experts (Lean 4 Theorem 4):
  - HBM hit rate drops by **`-5.46 pp`** (`78.7% -> 73.3%`), leaving `1.07 ms/layer` exposed stall on PCIe Gen5 (`11.71 tok/s`, **1.39x slower** than `SpecPrefetch-MoEOffload` `16.28 tok/s`).
- **Salvage:** Recency tracking remains useful as a tie-breaker inside a frequency-gated LFU/recency hybrid cache.

## G4: PCIe Gen4 Bandwidth Hiding Wall (`24 GB/s`)
- **Kind:** `hardware_wall`
- **Strategy:** Rely on single-layer PCIe Gen4 (`24 GB/s`) prefetching to fully hide `48 MB` expert fetches behind `1.60 ms` layer compute.
- **Breaks At:** Single-expert transfer time `48 MB / 24 GB/s = 2.00 ms > 1.60 ms` layer compute violates Lean 4 Theorem 2 (`n_pf * S <= T_comp * B` fails even for `n_pf = 1`):
  - Even with `85.8%` prefetch accuracy and `78.7%` HBM hit rate, exposed stall stays at `1.32 ms/layer` (`10.72 tok/s`, `54.9%` of ideal HBM vs `83.3%` on PCIe Gen5 and `96.2%` on CXL 3.1).
- **Salvage:** Revived either by PCIe Gen5 (`48 GB/s`) / CXL 3.1 (`96 GB/s`), 2-layer-ahead prefetching, or INT4 expert quantization (`24 MB/expert -> 1.00 ms <= 1.60 ms` on Gen4).
