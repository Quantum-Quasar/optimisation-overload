# Ledger: Optimal Swap-vs-Recompute Preemption Policy under HBM KV Exhaustion
- **Directory:** `sla-priority-preempt-swap-recomp/`
- **Audit Section(s):** `Wave 66 — Optimal Swap-vs-Recompute Preemption Policy under HBM KV Exhaustion`
- **Verification Contract:** `python3 sla-priority-preempt-swap-recomp/verify.py` (`PASS`), `/usr/bin/lean sla-priority-preempt-swap-recomp/proofs.lean` (`PASS`), `pytest -q sla-priority-preempt-swap-recomp/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 66 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Crossover-SwapRecomp-Opt`** | `[PROMISING]` | `> 15%` lower recovery latency vs `Always-Swap` (D1) and `> 2.2x` lower vs `Always-Recompute` (D2); `< 1e-13` FP64 KV parity. | Exact (`< 1e-13` FP64) | Optimal per-request crossover across mixed lengths and prefix hit ratios |
| **`SLA-Weighted-HybridEvict`** | `[PROMISING]` | `0` P0 interactive evictions, strictly faster recovery via async DMA overlap, and `> 10x` lower SLA penalty vs `FCFS-Blind-Victim` (D3). | Exact (`< 1e-13` FP64) | Optimal for multi-tenant P0/P1/P2 SLA-tiered serving |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving crossover dominance, prefix monotonicity, HBM conservation, and 4x quadratic scaling. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Always-Swap-PCIe`** | `[NOT PROMISING]` | `> 15%` higher recovery latency on mixed batches; stalls HBM release on short/high-prefix sequences. | Exact baseline | PCIe round-trip exceeds suffix recompute when `L - L_hit` is small |
| **Dead End D2: `Always-Recompute-Drop`** | `[NOT PROMISING]` | `> 2.2x` higher recovery latency on long low-hit contexts (`24k–32k` tokens). | Exact | Quadratic attention prefill blows up (`4x` per `2x` length) |
| **Dead End D3: `FCFS-Blind-Victim`** | `[NOT PROMISING]` | Evicts `>= 2` P0 interactive requests, incurring `> 10x` higher SLA penalty. | Exact | Ignores SLA tier weights when selecting preemption victims |

## Reusable Verified Primitives (For Other Problems)
- **`swap_roundtrip_ms`, `recompute_ms`, & `evaluate_preemption_policies`** (`sla-priority-preempt-swap-recomp/simulator.py`): Closed-form PCIe swap vs prefix-aware recompute crossover evaluator and SLA cost-per-page victim ranker.
- **Lean 4.36.0 Preemption Crossover & SLA Theorems (`sla-priority-preempt-swap-recomp/proofs.lean`)**: 10 zero-dependency theorems (`hybrid_strictly_beats_both_static`, `higher_prefix_hit_reduces_uncached`, `zero_p0_evictions_when_low_covers`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Always swap preempted KV caches to host DRAM over PCIe Gen5.
  - **`breaks_at`:** Short sequences (`<= 2k`) or high prefix-cache hit ratios (`L_hit / L >= 0.80`), where recomputing the tiny uncached suffix takes `< 15 ms` vs `> 40–100 ms` PCIe round-trip.
  - **`salvage`:** PCIe swap remains optimal for long (`>= 16k`) low-hit sequences.
  - **`closeness`:** Gate swap vs recompute per request via `min(T_swap(L), T_recomp(L, L_hit))` (`Crossover-SwapRecomp-Opt`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Always drop KV blocks and recompute from scratch on resume.
  - **`breaks_at`:** Long low-prefix-hit sequences (`24k–32k` tokens), where quadratic attention prefill makes recompute `> 2.2x–3.5x` slower than PCIe Gen5 swap.
  - **`salvage`:** Drop-and-recompute frees HBM instantaneously with zero PCIe bandwidth for short or high-prefix-hit requests.
  - **`closeness`:** Route long low-hit sequences to PCIe swap (`Crossover-SwapRecomp-Opt`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Evict victims in blind FCFS/LIFO order ignoring SLA priority tiers.
  - **`breaks_at`:** Any burst where P0 interactive requests sit alongside evictable P1/P2 batch jobs (`>= 2` P0 evictions, `> 10x` SLA penalty).
  - **`salvage`:** FCFS ordering is acceptable only within a single homogeneous SLA tier.
  - **`closeness`:** Rank victims by `(sla_weight * min(T_swap, T_recomp)) / freed_pages` (`SLA-Weighted-HybridEvict`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `SLA-Weighted-HybridEvict` with NVLink-C2C / CXL3 tiered KV offloading (`nvlink-c2c-grace-blackwell-offload/`) where higher host-link bandwidth shifts the swap-vs-recompute crossover point downward.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 66 (SLA-Priority Swap-vs-Recompute Preemption):** `[Empirical Note — Promising]` `Crossover-SwapRecomp-Opt` and `SLA-Weighted-HybridEvict` beat both `Always-Swap` (`> 15%`) and `Always-Recompute` (`> 2.2x`), eliminate P0 evictions (`> 10x` lower SLA penalty vs blind FCFS), preserve `< 1e-13` FP64 KV parity, and include `10` Lean 4.36.0 proofs (`sla-priority-preempt-swap-recomp/`).
- **Wave 66:** `[Empirical Note — Not Promising / Falsified]` Static `Always-Swap-PCIe`, static `Always-Recompute-Drop` (`> 2.2x` slower on long low-hit contexts), and SLA-blind `FCFS-Blind-Victim` (`> 10x` SLA penalty) are falsified (`sla-priority-preempt-swap-recomp/`).
