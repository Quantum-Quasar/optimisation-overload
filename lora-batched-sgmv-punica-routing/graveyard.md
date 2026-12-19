# Graveyard: Failed & Rejected Designs (`lora-batched-sgmv-punica-routing`)

All failure modes below are quantitatively reproduced by `sim.py` and `verify.py` on an H100 SXM5 (3350 GB/s HBM3, 52 GB/s PCIe Gen5, 4.0 GB HBM LoRA cache, 32-layer Llama-8B, `B = 64`, Zipf `alpha = 1.1`, mixed ranks `r in {8, 16, 32, 64}`).

---

### 1. Naive Per-Adapter Sequential Kernel Loop (`naive_sequential`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Iterate over each unique adapter in the active batch and launch separate `shrink` (`A`) and `expand` (`B`) GEMV kernels per projection per layer (`32 × 4 × 2 × K` launches/step).
- **`breaks_at`:** Breaks immediately once unique adapters per batch `K >= 8`: at `N = 100` (`58.80 ms` launch overhead, `73.94 ms` total, `865.5 tok/s`) and `N = 2000` (`83.51 ms` launch overhead = `70.3%` of total `118.75 ms` step, `539.0 tok/s` — **`5.58×` slower** than `HetSGMV-LoRACache`).
- **`salvage`:** Exact zero-padding HBM read volume (`0.42–0.54 ms`) serves as the exact numerical reference (`sim.py:naive_lora_reference`).
- **`closeness`:** Solved directly by segmented grouped GEMV (`sgmv_launch_amortization` in `proofs.lean`), collapsing `K` launches to `1` grouped launch per projection (`2.05 ms` total launch overhead).

### 2. Padded Uniform-Rank Batching (`padded_uniform_rank`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Pad all heterogeneous adapters (`r in {8, 16, 32, 64}`) with zeros to `r_max = 64` so a single uniform batched GEMM can run, paired with standard LRU HBM caching.
- **`breaks_at`:** Inflates LoRA FLOPs and HBM bandwidth by **`2.24×–3.83×`** (`3.23×` at `N = 2000`, `3.83×` at `N = 1000`, up to **`8.0×`** worst-case on rank-8 batches per `padding_waste_8x_heterogeneous_bound`), while LRU cache thrashing drops hit rate to `59.5%` at `N = 2000` (`21.27 ms` exposed PCIe stall, `38.39 ms` total = **`1.80×` slower** than `HetSGMV-LoRACache`).
- **`salvage`:** Eliminates the per-adapter kernel launch wall (`2.05 ms` launch overhead).
- **`closeness`:** Viable only when all deployed tenants share a single uniform rank (`r_min == r_max`); otherwise strictly dominated by zero-padding SGMV.

### 3. Zero-Cache PCIe Adapter Streaming (`nocache_pcie_streaming`)
- **`kind`:** `hardware_wall`
- **`strategy`:** Use zero-padding SGMV compute, but keep `0 GB` of LoRA weights in HBM and stream every active adapter in each batch synchronously from host DRAM over PCIe Gen5 (`52 GB/s`).
- **`breaks_at`:** Immediately PCIe-bandwidth-bound at every adapter count: `27.09 ms` PCIe stall at `N = 100` (`42.99 ms` total, `2.70×` slower than `HetSGMV-LoRACache`) and `35.09 ms` PCIe stall at `N = 2000` (`68.7%` of total `51.11 ms` step, `1,252.1 tok/s` — **`2.40×` slower** than `HetSGMV-LoRACache`).
- **`salvage`:** Supports unbounded tenant counts without consuming HBM capacity.
- **`closeness`:** Revives only by pairing a modest `4.0 GB` HBM value-density hot-adapter cache with async PCIe double-buffered prefetch (`HetSGMV-LoRACache` cuts exposed PCIe to `0.00 ms` at `N = 100` and `5.28 ms` at `N = 2000`).

### 4. Unweighted LRU HBM Caching Under Heterogeneous Ranks (`LRU` vs. Value-Density Pinning)
- **`kind`:** `counterexample`
- **`strategy`:** Manage the `4.0 GB` HBM adapter cache with standard unweighted LRU eviction, treating a `64 MB` cold rank-64 adapter identically to an `8 MB` hot rank-8 adapter.
- **`breaks_at`:** Once total adapter footprint exceeds `4.0 GB` (`N >= 500`, total `~9–37 GB`), cold rank-64 misses evict up to 8 hotter rank-8 adapters at once: LRU hit rate collapses from `97.5%` (`N = 100`) to `72.8%` (`N = 500`), `64.7%` (`N = 1000`), and `59.5%` (`N = 2000`), trailing value-density pinning (`freq / bytes`) by **`-12.7 pp` to `-14.4 pp`** across `N in {500, 1000, 2000}` and leaving `13.90–21.27 ms` of exposed PCIe stalls.
- **`salvage`:** LRU remains useful as a small dynamic scratchpad for the non-pinned long tail once hot adapters are pinned.
- **`closeness`:** Solved directly by fractional-knapsack value-density pinning (`probs[i] / size_bytes[i]`) in `HetSGMV-LoRACache`.
