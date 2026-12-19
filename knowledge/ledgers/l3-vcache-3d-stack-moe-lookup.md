# Ledger: 3D V-Cache L3 Capacity Partitioning for Hot MoE Expert Weight Pinning
- **Directory:** `l3-vcache-3d-stack-moe-lookup/`
- **Audit Section(s):** `Wave 71 — 3D V-Cache L3 Capacity Partitioning for Hot MoE Expert Weight Pinning`
- **Verification Contract:** `python3 l3-vcache-3d-stack-moe-lookup/verify.py` (`PASS`), `/usr/bin/lean l3-vcache-3d-stack-moe-lookup/proofs.lean` (`PASS`), `pytest -q l3-vcache-3d-stack-moe-lookup/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 71 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`WayPartition-ZipfHot-Pin`** | `[PROMISING]` | Lifts L3 expert hit rate from `<= 16%` (LRU thrash) to `>= 80%`, beating D1 by `>= 2.8x` with `< 1e-12` FP64 MoE parity. | Exact (`< 1e-12` FP64) | Still suffers 50% cross-CCD hops and mild cold-expert pollution in 4 shared ways |
| **`TSV-Aware-Hysteresis-SplitPin-Prefetch`** | `[PROMISING]` | `0.0%` activation spill & `0.0%` cross-CCD hops via NT cold-loads + CCD affinity; beats Alg 1 `>= 1.30x`, D1 `>= 4.2x`, D2 `>= 3.5x`, D3 `>= 2.2x`. | Exact (`< 1e-12` FP64) | Requires Zipf routing skew (`alpha >= 1.1`) and hardware L3 QoS/CAT way-partitioning |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 768 MiB stacking, `8x` L3/DRAM BW, disjoint 13+3 ways, strict AMAT reduction, and `> 3x` local TSV latency advantage. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Unpartitioned-LRU-CacheThrash`** | `[NOT PROMISING]` | Cold-expert streaming evicts hot experts (`<= 16%` hit rate, `>= 4.2x` slower than Alg 2). | Exact baseline | Working set exceeds 768 MiB L3, triggering classic LRU streaming thrash |
| **Dead End D2: `OverPin-AllWays-ActivationStarve`** | `[NOT PROMISING]` | Pinning `16/16` ways leaves `0` ways for activations/KV (`100%` DRAM spill storm, `>= 3.5x` slower than Alg 2). | Exact | Starving activation/KV working set destroys L3 locality |
| **Dead End D3: `CrossCCD-Random-ExpertPlacement`** | `[NOT PROMISING]` | `87.5%` cross-CCD Infinity Fabric hops cap effective L3 BW (`>= 2.2x` slower than Alg 2). | Exact | Chiplet-oblivious pinning bottlenecks on inter-CCD fabric |

## Reusable Verified Primitives (For Other Problems)
- **`zipf_probabilities`, `top_m_hit_mass`, `evaluate_policy`** (`l3-vcache-3d-stack-moe-lookup/simulator.py`): Zipfian MoE routing model and 8-CCD 3D V-Cache way-partitioning simulator.
- **Lean 4.36.0 3D V-Cache Theorems (`l3-vcache-3d-stack-moe-lookup/proofs.lean`)**: 10 zero-dependency theorems (`higher_hit_rate_reduces_amat`, `partitioned_pin_beats_lru_thrash_amat`, `local_tsv_beats_cross_ccd_3x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Relying on standard unpartitioned LRU L3 replacement for sparse MoE expert weights.
  - **`breaks_at`:** Whenever aggregate expert weight footprint exceeds `768 MiB` (`64 * 24 MiB = 1.5 GiB > 768 MiB`), streaming cold experts evict Zipf-hot experts before reuse (`<= 16%` hit rate, `>= 4.2x` slower than Alg 2).
  - **`salvage`:** Works only when the entire MoE model fits inside 768 MiB L3.
  - **`closeness`:** Enable hardware QoS/CAT way-partitioning (`13/16` ways pinned) with NT cold-expert loads (`TSV-Aware-Hysteresis-SplitPin-Prefetch`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Pinning `16/16` ways (`100%` of 3D V-Cache) to MoE expert weights to maximize expert hit rate.
  - **`breaks_at`:** Zero ways remain for router/KV/activation tensors, causing `100%` activation DRAM spill storms (`>= 3.5x` slower than Alg 2 despite slightly higher expert hit rate).
  - **`salvage`:** Way-partitioning mechanism works once `>= 3` ways are reserved for activations.
  - **`closeness`:** Cap pinned ways at `13/16` and bypass L3 on cold experts via NT loads.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Pinning hot experts across 8 CCDs without NUMA/CCD thread affinity.
  - **`breaks_at`:** `7/8 = 87.5%` of L3 hits cross the Infinity Fabric (`135 ck` vs `42 ck` local TSV, `400 GB/s` vs `1600 GB/s`), slowing lookup by `>= 2.2x` vs Alg 2.
  - **`salvage`:** Way-partitioning still eliminates DRAM misses.
  - **`closeness`:** Co-locate each hot expert slice with its executing CCD thread group.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `TSV-Aware-Hysteresis-SplitPin-Prefetch` with INT2/ternary hot-expert quantization to pin >95% of routing mass inside a single 768 MiB 3D V-Cache socket.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 71 (3D V-Cache L3 MoE Expert Pinning):** `[Empirical Note — Promising]` `TSV-Aware-Hysteresis-SplitPin-Prefetch` achieves `0.0%` activation spill and `0.0%` cross-CCD hops via 13/16-way split pinning + NT cold loads (`>= 4.2x` faster than unpartitioned LRU), `< 1e-12` FP64 parity, and `10` Lean 4.36.0 proofs (`l3-vcache-3d-stack-moe-lookup/`).
- **Wave 71:** `[Empirical Note — Not Promising / Falsified]` Unpartitioned LRU thrashing (`>= 4.2x` slower), 16/16-way over-pinning activation starvation (`>= 3.5x` slower), and CCD-oblivious random placement (`>= 2.2x` slower) are falsified (`l3-vcache-3d-stack-moe-lookup/`).
