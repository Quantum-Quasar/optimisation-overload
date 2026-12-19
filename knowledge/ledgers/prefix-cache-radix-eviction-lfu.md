# Ledger: Radix-Tree Prefix Cache Hybrid LRU/LFU Eviction under Multi-Turn Agent Workloads
- **Directory:** `prefix-cache-radix-eviction-lfu/`
- **Audit Section(s):** `Wave 76 — Radix-Tree Prefix Cache Hybrid LRU/LFU Eviction under Multi-Turn Agent Workloads`
- **Verification Contract:** `python3 prefix-cache-radix-eviction-lfu/verify.py` (`PASS`), `/usr/bin/lean prefix-cache-radix-eviction-lfu/proofs.lean` (`PASS`), `pytest -q prefix-cache-radix-eviction-lfu/` (`7 passed`)
- **Last Updated:** Loop 1 / Wave 76 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Radix-Decayed-LFU-LRU`** | `[PROMISING]` | `75.31%` prefix hit (`673.2 ms` prefill): `-13.9%` vs D1 LRU, `-35.0%` vs D2 LFU, `-24.1%` vs D3 Flat-LRU; `0` Swiss-cheese holes. | Exact (`0.0e+00` FP64) | Balances recency and decayed frequency over leaf-only radix eviction |
| **`Subtree-Cost-Aware-Radix-Pin`** | `[PROMISING]` | `76.44%` prefix hit (`85.92%` hot agent, `83.82%` new active, `642.6 ms` prefill): `-17.8%` vs D1 LRU, `-37.9%` vs D2 LFU; `0` holes. | Exact (`0.0e+00` FP64) | Ancestor credit + scan-admission filter blocks one-shot RAG pollution |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving capacity safety, Swiss-cheese penalty, scan thrashing, and decay dominance. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Pure-LRU-Leaf`** | `[NOT PROMISING]` | `71.32%` hit (`782.1 ms` prefill, `+21.7%` slower than `Subtree-Cost-Aware-Radix-Pin`). | Exact baseline | Evicts hot shared system/tool prefixes during 72-page one-shot RAG scans |
| **Dead End D2: `Pure-LFU-Undecayed`** | `[NOT PROMISING]` | `62.05%` hit (`54.45%` new active hit, `1035.0 ms` prefill, `+61.1%` slower). | Exact baseline | Frequency fossilization: dead historical sessions pin cache permanently |
| **Dead End D3: `Flat-Hash-Block-LRU-NoRadix`** | `[NOT PROMISING]` | `67.46%` hit (`887.4 ms` prefill) with `174` interior Swiss-cheese prefix holes. | Exact baseline | Evicts interior prefix blocks, rendering downstream cached suffixes unusable |

## Reusable Verified Primitives (For Other Problems)
- **`_simulate_radix_policy` & `evaluate_all_eviction_policies`** (`prefix-cache-radix-eviction-lfu/simulator.py`): Leaf-only radix cache engine with hyperbolic decayed-LFU scoring, ancestor hit propagation, scan-bypass admission, and exact FP64 KV block parity checks.
- **Lean 4.36.0 Radix Eviction Theorems (`prefix-cache-radix-eviction-lfu/proofs.lean`)**: 10 zero-dependency theorems (`capacity_invariant_preserved`, `swiss_cheese_hole_forces_suffix_recompute`, `scan_filter_protects_hot_tier`, `decay_strictly_shrinks_stale_freq`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Pure LRU leaf eviction on the radix tree.
  - **`breaks_at`:** Periodic one-shot RAG document scans whose size `S >= 45%` of HBM cache capacity (`72 / 160` pages), evicting hot shared agent system/tool prefixes (`-5.12 pp` hit rate, `+21.7%` prefill latency).
  - **`salvage`:** Leaf-first radix structural eviction preserves `0` dangling pointers and `0` Swiss-cheese holes.
  - **`closeness`:** Add decayed frequency weighting and a scan-admission bypass filter (`Subtree-Cost-Aware-Radix-Pin`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D2 — Undecayed raw-frequency LFU eviction on radix leaves.
  - **`breaks_at`:** Any non-stationary multi-turn agent workload where historical sessions accumulate `> 10` hits and then go permanently cold (`new_active_hit_rate` collapses to `54.45%`, `+61.1%` prefill latency).
  - **`salvage`:** Frequency counting protects shared root prefixes against one-shot scans.
  - **`closeness`:** Apply periodic exponential half-life decay (`gamma = 0.50`) and divide by `(age + tau)` (`Radix-Decayed-LFU-LRU`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Flat block-hash LRU eviction without radix-tree parent-child awareness.
  - **`breaks_at`:** Any hierarchical prefix workload where shared parent blocks age out before leaf blocks (`174` Swiss-cheese holes, `-8.98 pp` hit rate vs `Subtree-Cost-Aware-Radix-Pin`).
  - **`salvage`:** O(1) hash lookup remains useful for indexing nodes once tree-leaf eviction order is enforced.
  - **`closeness`:** Enforce leaf-only eviction with parent-child reference counts (`Radix-Decayed-LFU-LRU`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Subtree-Cost-Aware-Radix-Pin` with tiered CXL/NVMe prefix offloading (`kv-tiering-cxl-nvme/`) so evicted warm leaves spill to host DRAM rather than dropping completely.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 76 (Radix Prefix Cache Hybrid LRU/LFU Eviction):** `[Empirical Note — Promising]` `Radix-Decayed-LFU-LRU` (`75.31%` hit) and `Subtree-Cost-Aware-Radix-Pin` (`76.44%` hit, `0` Swiss-cheese holes, `0.0e+00` FP64 KV error) cut prefill latency by `17.8%` vs Pure-LRU and `37.9%` vs Pure-LFU, with `10` Lean 4.36.0 proofs (`prefix-cache-radix-eviction-lfu/`).
- **Wave 76:** `[Empirical Note — Not Promising / Falsified]` `Pure-LRU-Leaf` (RAG scan thrashing), `Pure-LFU-Undecayed` (frequency fossilization, `54.45%` new-active hit), and `Flat-Hash-Block-LRU-NoRadix` (`174` Swiss-cheese holes) are falsified (`prefix-cache-radix-eviction-lfu/`).
