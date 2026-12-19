# Ledger: Hardware L2-Cache Persistence Window (`cudaAccessPolicyWindow`) Sizing & Hot-Prefix KV Pinning
- **Directory:** `l2-cache-persistence-kv-pinning/`
- **Audit Section(s):** `Wave 56 — Hardware L2-Cache Persistence Window Sizing & Hot-Prefix KV Pinning`
- **Verification Contract:** `python3 l2-cache-persistence-kv-pinning/verify.py` (`PASS`), `/usr/bin/lean l2-cache-persistence-kv-pinning/proofs.lean` (`PASS`), `pytest -q l2-cache-persistence-kv-pinning/` (`7 passed`)
- **Last Updated:** Loop 1 / Wave 56 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`OptWin-PrefixPin`** | `[PROMISING]` | `>= 2.0x` effective decode BW vs D1 (LRU), `>= 1.35x` vs D2 (greedy over-pin), `>= 1.50x` vs D3 (uniform 0.5); `0` weight starvation and `< 1e-13` FP64 attention parity. | Exact (`< 1e-13` FP64, `0` dropped tokens) | Optimal when shared prefix fits within `min(L2_max_persist, L2_total - W_wt)` |
| **`MultiTenant-HitRatio-Partition`** | `[PROMISING]` | Strictly beats `OptWin-PrefixPin` on oversized prefixes (`64 MiB` H100, `160 MiB` B200) via Zipfian hot-block fractional `hitRatio = W*/P_prefix`, eliminating intra-window thrashing. | Exact (`< 1e-13` FP64) | Best when shared prefix exceeds hardware `persistingL2CacheMaxSize` |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving safe persist headroom, HBM traffic monotonicity, and `> 20x` prefix HBM reduction. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Unpinned-LRU-StreamThrash`** | `[NOT PROMISING]` | Prefix L2 hit rate drops to `< 15%` when working set exceeds L2 (`50–126 MiB`); `>= 2.0x` slower effective decode BW. | Exact baseline | Streaming suffix KV + GEMV weights evict shared prefix every step |
| **Dead End D2: `Greedy-MaxPersist-Starvation`** | `[NOT PROMISING]` | Pinning `95%` of L2 causes `> 1.30x` GEMV weight HBM amplification and `<= 25%` hit rate on oversized prefixes (`>= 1.35x` slower). | Exact | Violates streaming weight headroom and triggers intra-window set conflicts |
| **Dead End D3: `Static-Uniform-HitRatio-0.5`** | `[NOT PROMISING]` | Single-use private suffixes dilute persisting L2 window; `>= 1.50x` slower than `OptWin-PrefixPin`. | Exact | Fails to separate multi-user shared prefix (`reuse = B`) from cold suffix (`reuse = 1`) |

## Reusable Verified Primitives (For Other Problems)
- **`eval_optwin_prefix_pin` & `eval_multitenant_hitratio_partition`** (`l2-cache-persistence-kv-pinning/simulator.py`): Roofline L2/HBM persistence window sizers with weight-headroom constraint and Zipfian fractional `hitRatio`.
- **Lean 4.36.0 L2 Persistence Headroom & HBM Reduction Theorems (`l2-cache-persistence-kv-pinning/proofs.lean`)**: 10 zero-dependency theorems (`safe_persist_avoids_weight_starvation`, `optwin_cuts_prefix_hbm_over_20x`, `l2_bw_exceeds_3x_hbm_bw`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Rely on default hardware LRU (`cudaAccessPropertyNormal`) for shared-prefix KV reuse.
  - **`breaks_at`:** `shared_prefix_mb + B * private_suffix_mb + weight_bytes_mb > L2_total` (`50 MiB` H100 / `126 MiB` B200), where LRU prefix hit rate collapses to `< 15%`.
  - **`salvage`:** Works only for tiny micro-batches whose entire working set fits inside L2.
  - **`closeness`:** Enable `cudaAccessPolicyWindow` with `hitProp=Persisting` on prefix and `missProp=Streaming` on cold suffix (`OptWin-PrefixPin`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Greedily pin `95%` of L2 at `hitRatio = 1.0` without reserving streaming headroom for GEMV weights or capping by `L2_max_persist`.
  - **`breaks_at`:** Remaining streaming L2 `< 12.5 MiB` (H100) / `< 24 MiB` (B200) triggers `> 1.30x` weight re-fetch amplification; `shared_prefix_mb > L2_max_persist` collapses hit rate to `<= 25%`.
  - **`salvage`:** Persisting L2 pinning is strictly beneficial once bounded by `safePersistCap`.
  - **`closeness`:** Reserve `W_wt` for streaming weights and apply fractional `hitRatio = W* / P_prefix` (`MultiTenant-HitRatio-Partition`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Apply a uniform `hitRatio = 0.5` across the entire KV buffer (prefix + private suffix).
  - **`breaks_at`:** Whenever `B * private_suffix_mb >= shared_prefix_mb`, cold single-use tokens consume `>= 50%` of the persisting window, capping effective bandwidth `>= 1.50x` below `OptWin-PrefixPin`.
  - **`salvage`:** Fractional `hitRatio` is useful only when restricted to hot prefix address ranges.
  - **`closeness`:** Separate prefix and suffix page tables into distinct `cudaAccessPolicyWindow` ranges.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `MultiTenant-HitRatio-Partition` with content-addressable KV page deduplication (`kv-cache-dedup-content-hash-page/`) so deduplicated RAG blocks are automatically promoted into the L2 persistence window.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 56 (L2-Cache Persistence KV Pinning):** `[Empirical Note — Promising]` `OptWin-PrefixPin` and `MultiTenant-HitRatio-Partition` achieve `>= 2.0x` effective decode bandwidth over unpinned LRU with `< 1e-13` FP64 exact attention parity and `10` Lean 4.36.0 proofs (`l2-cache-persistence-kv-pinning/`).
- **Wave 56:** `[Empirical Note — Not Promising / Falsified]` Default LRU (`< 15%` hit rate), greedy `95%` over-pinning (`> 1.30x` weight starvation + `<= 25%` thrash), and blind uniform `hitRatio=0.5` are falsified (`l2-cache-persistence-kv-pinning/`).
