# Graveyard: Rejected Naive Designs (`cxl3-pooled-memory-coherency-overhead`)

All failure modes below were reproduced deterministically in `sim.py` (`CXL 3.0` 1-hop switch `280 ns`, local DRAM `80 ns`, 64 KiB DMA migration `900 ns`, `BI-SnpInv` base RTT `320 ns`, `seed = 42`) and formalized in `proofs.lean`.

## 1. Hardware-Coherent Read-Write CXL 3.0 Sharing (`coherent_rw_pool`)
- **Failure Mode (`hardware_wall` / `regime_inversion`):** Allowing in-place coherent RW metadata/refcount/tail writes on KV pages shared across $H$ hosts triggers `BI-SnpInv` back-invalidation snoops scaling super-linearly with $H(H - 1)$ (Lean 4 Theorem 2), invalidating peer host caches and saturating the CXL 3.0 snoop fabric.
- **Exact `breaks_at`:**
  - `H >= 4` hosts: `541` BI snoops (`0.19/op`), mean latency rises to `293.7 ns` (`1.31×` slower than `CXL3-PoolKV`), P99 hits `895.1 ns`.
  - `H = 8` hosts: `1,700` BI snoops (`0.30/op`), local hit rate collapses to `25.6%`, mean latency hits `461.5 ns` (`2.06×` slower), P99 hits `2,284.6 ns`.
  - `H = 16` hosts: `4,713` BI snoops (`0.41/op`), local hit rate collapses to `16.5%`, mean latency hits `745.4 ns` (`3.34×` slower than `CXL3-PoolKV`), and P99 explodes to `4,753.6 ns`!
- **Why Rejected:** Sealing completed KV prefix pages as immutable read-only (`CXL3-PoolKV`) eliminates `100%` of BI-SnpInv traffic (`0` snoops).

## 2. Naive Unthrottled Hot-Page Migration (`naive_unthrottled_migration`, `r_thresh = 1`)
- **Failure Mode (`overhead_exceeds_gain`):** Immediately promoting every remote CXL KV miss to local DRAM violates the exact break-even reuse threshold $r^* = \lceil C_{\text{mig}} / (L_{\text{cxl}} - L_{\text{loc}}) \rceil = 5$ (Lean 4 Theorems 5–6). Cold one-shot KV pages trigger useless `900 ns` DMA transfers and evict genuinely hot shared prefix pages.
- **Exact `breaks_at`:** `r_thresh < 3` (`H = 8`): at `r_thresh = 1`, `1,560` of `2,626` migrations (`59.4%`) are wasted cold-page promotions, inflating mean latency `2.59×` (`581.5 ns` vs `224.1 ns` for `CXL3-PoolKV` at `r* = 5`).
- **Why Rejected:** Reuse-gated admission (`r >= r* = 5`) cuts migrations `17.2×` (`2,626 -> 153`) with `0` wasted cold promotions.

## 3. Isolated Per-Host Local DRAM (`isolated_host_dram`, No CXL Pooling)
- **Failure Mode (`known_barrier`):** Zero cross-host statistical multiplexing (`multiplexing_factor = 1.00×`). Under skewed multi-host burst demand (`peak = 2.2× avg`), bursting hosts exhaust local DRAM and suffer KV eviction / prefix recomputation (`4,200 ns` stall) while idle peers hold unused DRAM.
- **Exact `breaks_at`:** Any burst skew exceeding local DRAM headroom (`6.3%–14.4%` OOM/recompute rate across `H = 2..16`), driving P99 latency to `4,200.0 ns` and mean latency to `375.7–705.2 ns` (`1.68×–3.08×` worse than `CXL3-PoolKV`).
- **Why Rejected:** Pooled CXL 3.0 memory provides `1.19×–1.69×` statistical capacity multiplexing and `0.0%` OOM drops.

## 4. Pure Remote CXL Reads Without Hot-Tier Promotion (`r_thresh = inf`)
- **Failure Mode (`false_step`):** Keeping all KV pages permanently in remote CXL 3.0 avoids DMA migration cost and BI snoops, but pays the full `280.0 ns` CXL switch hop on every single access (`0.0%` local hit rate), forfeiting NUMA latency amortization (Lean 4 Theorem 3).
- **Exact `breaks_at`:** `H = 8`: mean latency stalls at `280.0 ns` (`+24.9%` slower than `CXL3-PoolKV`'s `224.1 ns` with `r* = 5` hot-tier pinning).
- **Why Rejected:** Selectively promoting only proven hot pages (`r >= r*`) strictly amortizes the CXL hop down to `223–229 ns`.
