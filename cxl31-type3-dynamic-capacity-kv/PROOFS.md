# Formal Proofs: CXL 3.1 Type-3 Dynamic Capacity Device (DCD) Hot-Add KV-Cache Extent Allocation

All 10 theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom `axiom`)** via `/usr/bin/lean cxl31-type3-dynamic-capacity-kv/proofs.lean`.

## Key Analytical Derivations

### 1. Watermark Pre-Allocation & Coarse Extent Amortization
- Let $t_{\text{add}}$ be the CXL FM-API mailbox hot-add latency (`85 us`) and $t_{\text{lead}}$ be the high-watermark pre-allocation lead time. Whenever $t_{\text{lead}} \ge t_{\text{add}}$, exposed synchronous hot-add stall is identically `0` (**Theorem 3**).
- Coarse `256 MiB` DCD extents reduce mailbox hot-add operations by exact factor `64x` relative to `4 MiB` fine-grained on-demand extents (**Theorem 4**).
- Every extent payload aligned via `flitAlign` is guaranteed to be a non-truncating multiple of the `256B` CXL 3.1 flit size (**Theorems 1–2**).

### 2. Shared Read-Only (RO) Prefix Deduplication & Skew Absorption
- Across $H \ge 2$ hosts sharing prefix KV volume $S$, CXL 3.1 immutable RO prefix extents (`G-FAM`/RO) save exactly $(H - 1)S$ GiB of physical DCD capacity (**Theorems 5–6**) and incur zero `BI-Snp` back-invalidations (**Theorem 8**).
- Static equal partitioning (`2048 / 4 = 512 GiB`) triggers OOM eviction under skewed tenant bursts (e.g., `800 + 300 + 300 + 300 = 1700 < 2048 GiB`) even when the pooled DCD has `348 GiB` free (**Theorem 7**).

## Theorem Index (`proofs.lean`)
1. `flit_align_mod_256` — `flitAlign n % 256 = 0`.
2. `flit_align_ge` — `n ≤ flitAlign n`.
3. `watermark_zero_hotadd_stall` — `addLatUs ≤ leadUs → exposedHotAddStall = 0`.
4. `coarse_256m_cuts_mailbox_ops_64x` — 256 MiB vs 4 MiB extents cut mailbox ops by 64x.
5. `shared_ro_strictly_saves_capacity` — Strict physical capacity savings for `H ≥ 2, shared > 0`.
6. `shared_ro_exact_savings` — Exact savings `(H - 1) * shared`.
7. `static_partition_overflows_under_skew` — Skewed burst counterexample against static partitioning.
8. `ro_extent_zero_bi_snoops` — Zero `BI-Snp` on immutable RO extents.
9. `cxl31_gen6_x8_flit_rate` — 64 GB/s link = 250M 256B-flits/s.
10. `shared_ro_footprint_monotone` — Monotonicity in unique KV demand.
