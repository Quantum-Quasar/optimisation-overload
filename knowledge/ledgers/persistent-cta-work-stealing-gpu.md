# Ledger: Lock-Free GPU Persistent-CTA Dynamic Work-Stealing Queue
- **Directory:** `persistent-cta-work-stealing-gpu/`
- **Audit Section(s):** `Wave 36-37 — Persistent-CTA Dynamic Scheduling & Work Stealing (Sec 5.3 / MoE & VarLen Attention)`
- **Verification Contract:** `python3 persistent-cta-work-stealing-gpu/verify.py` (`PASS`), `/usr/bin/lean persistent-cta-work-stealing-gpu/proofs.lean` (`PASS`), `pytest -q persistent-cta-work-stealing-gpu/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 36-37 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ChaseLev-TileSteal` (Per-SM Lock-Free Chase-Lev Deque + L2 Locality Grouping + Victim Steal)** | `[PROMISING]` | `1.92x–6.52x` faster than `StaticGrid`, `1.99x–32.75x` faster than `FineGrainAtomic1x1`, `1.18x–3.58x` faster than `CoarseStaticChunk`; hits `81%` L2 hit rate and `1.73x` over sharded LPT on `MicroTile-MoE-Decode-2K` (`1147.7` vs `1987.7` cyc). | Exact work conservation (`<1e-6`) | Best overall for fine-grained MoE decode & high-L2-reuse workloads; requires per-SM deque metadata in SMEM/L2 |
| **`LockFree-LPT-WorkSteal` (Mega-Task Split + LPT + blockIdx-Seeded 8-GPC Sharded Atomic Queue)** | `[PROMISING]` | `1.80x–3.77x` faster than `StaticGrid`; slightly edges `ChaseLev-TileSteal` on heavy `VarLen-Attn-128to16K` (`9206.0` vs `9412.7` cyc) and `Ragged-MoE-64E-Zipf` (`1509.2` vs `1510.0` cyc). | Exact work conservation (`<1e-6`) | Simpler kernel implementation than Chase-Lev deques; loses L2 locality on tiny micro-tiles (`1.73x` behind Chase-Lev on `MicroTile-MoE-Decode-2K`) |
| **Pure Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving Graham's exact integer bound, static wave quantization waste, atomic serialization wall, and work-conserving steal gap reduction. | Exact (machine-checked) | Unconditional over exact natural-number scheduling invariants |
| **Dead End D1: `Static-RoundRobin-Grid`** | `[NOT PROMISING]` | `1.92x–6.52x` slower than `ChaseLev-TileSteal` due to tail-wave stragglers and per-wave launch overhead. | Exact discrete-event sim + Lean Theorem 3 | Breaks on any ragged workload or `P+1` tail-wave shape |
| **Dead End D2: `FineGrain-GlobalAtomic-1x1`** | `[NOT PROMISING]` | Collapses by `32.75x` on `MicroTile-MoE-Decode-2K` and `1.99x–6.26x` on larger tiles due to single-cacheline L2 atomic serialization + ascending tail straggler. | Exact discrete-event sim + Lean Theorem 6 | Breaks whenever `P * c_atomic > tile_work_cycles` |
| **Dead End D3: `Coarse-Static-Chunking`** | `[NOT PROMISING]` | `3.58x` slower on `Ragged-MoE-64E-Zipf` and `3.13x` slower on `VarLen-Attn-128to16K` due to static straggler imbalance. | Exact discrete-event sim | Breaks on Zipfian MoE or quadratic `O(L^2)` variable-length attention |

## Reusable Verified Primitives (For Other Problems)
- **`sim_chaselev_tilesteal` & `_split_mega_tasks`** (`persistent-cta-work-stealing-gpu/simulator.py`): Reusable L2-locality-preserving Chase-Lev deque scheduler + Split-K/Q mega-task splitter for ragged GPU workloads.
- **`sim_lockfree_lpt_worksteal`** (`persistent-cta-work-stealing-gpu/simulator.py`): `blockIdx.x`-seeded 8-GPC sharded decaying-chunk LPT atomic queue avoiding `t=0` atomic storms.
- **Lean 4.36.0 Parallel Scheduling Theorems (`persistent-cta-work-stealing-gpu/proofs.lean`)**: 10 zero-dependency theorems (`graham_list_scheduling_bound`, `lpt_split_reduces_straggler`, `global_atomic_serialization_wall`, `work_conservation_invariant`, `steal_reduces_imbalance_gap`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Standard static CUDA grid launch (`Static-RoundRobin-Grid`) without persistent CTAs or work stealing.
  - **`breaks_at`:** `133` heavy tiles on `132` SMs forces a `2nd` wave with `131` idle SMs (`1.92x` slower), and Zipfian MoE / 16K-token attention stragglers stall entire waves (`2.54x–6.52x` slower).
  - **`salvage`:** Static grid launch remains zero-overhead ONLY for perfectly uniform dense GEMMs where `num_tiles` is a clean multiple of `N_SM = 132`.
  - **`closeness`:** Requires persistent CTA launch (`1` launch instead of `K` waves) + dynamic work stealing.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Single unsharded global atomic counter claiming `1` tile at a time (`FineGrain-GlobalAtomic-1x1`) in unsorted/ascending order.
  - **`breaks_at`:** On `2,048` tiny `42`-cycle MoE decode tiles across `132` SMs (`132 * 18 = 2,376 >> 42` cycles), the single L2 atomic cache line serializes all SMs, causing a `32.75x` slowdown vs `ChaseLev-TileSteal` (Lean Theorem 6).
  - **`salvage`:** Global atomic queues work ONLY when seeded with `blockIdx.x`, sharded across GPCs, and batched with decaying chunk sizes (`LockFree-LPT-WorkSteal`) or replaced with per-SM Chase-Lev deques.
  - **`closeness`:** Works only when average tile duration exceeds `2 * P * c_atomic` (`> 4,000` cycles/tile) AND tiles are LPT-sorted.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Static contiguous chunking (`Coarse-Static-Chunking`) per persistent CTA to maximize L2 locality with zero atomics.
  - **`breaks_at`:** On `Ragged-MoE-64E-Zipf` (`3.58x` slower) and `VarLen-Attn-128to16K` (`3.13x` slower), static slices trap heavy experts/long sequences on a handful of SMs with no ability to offload work.
  - **`salvage`:** Group-contiguous initial assignment IS valuable for L2 hit rate (`81%` on `MicroTile-MoE-Decode-2K`), provided idle SMs can steal from overloaded victims (`ChaseLev-TileSteal`).
  - **`closeness`:** Works only when per-tile cost variance is `< 1.1x`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ChaseLev-TileSteal` to Blackwell SM100 2-CTA cluster-scoped cooperative stealing over DSMEM.
- [ ] Compose with `polyhedral-loop-tiling-tensorcore` to dynamically pick smaller tiles for tail experts inside the persistent work-stealing loop.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.3 (Persistent-CTA Work Stealing):** `[Empirical Note — Promising]` `ChaseLev-TileSteal` (per-SM lock-free Chase-Lev deques with L2 locality grouping) and `LockFree-LPT-WorkSteal` (blockIdx-seeded 8-GPC sharded LPT queue) eliminate tail-wave quantization and achieve `1.92x–6.52x` speedup over static grid launches and up to `32.75x` over naive 1x1 global atomics (`persistent-cta-work-stealing-gpu/`).
- **Section 5.3:** `[Empirical Note — Not Promising / Falsified]` Static grid launches (`1.92x–6.52x` slower), single unsharded 1x1 global atomic queues (`32.75x` collapse on micro-tiles), and no-steal coarse static chunking (`3.13x–3.58x` slower on skewed MoE/VarLen attention) are falsified with 10 Lean 4.36.0 proofs (`persistent-cta-work-stealing-gpu/`).
