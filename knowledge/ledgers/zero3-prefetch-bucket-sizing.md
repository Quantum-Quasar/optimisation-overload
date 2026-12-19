# Ledger: ZeRO-3 All-Gather Prefetch Bucket Sizing vs Peak Fragmentation Memory
- **Directory:** `zero3-prefetch-bucket-sizing/`
- **Audit Section(s):** `Wave 77 — Large-Scale Distributed Training & Optimization`
- **Verification Contract:** `python3 zero3-prefetch-bucket-sizing/verify.py` (`PASS`), `/usr/bin/lean zero3-prefetch-bucket-sizing/proofs.lean` (`PASS`), `pytest -q zero3-prefetch-bucket-sizing/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 77 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Roofline-Optimal-Bucket-Sizer`** | `[PROMISING]` | Pareto-sizes buckets (`440–1198 MB`) to fit `8B–175B` in `80 GB` HBM (`39.03–71.79 GB`) and beats unbucketed D2 by `1.41x–1.84x`. | Exact (`< 1e-13` FP64) | Retains `~8%` dynamic allocator fragmentation without static ring pool |
| **`Slab-Aligned-Ring-Prefetch-Pool`** | `[PROMISING]` | Eliminates `100%` of dynamic fragmentation (`0.0%` vs `14–34%`), cuts transient HBM by `10.05x–30.20x` vs D1 (zero OOM on 70B/175B), beats D2 by `1.41x–1.85x` and D3 by `1.25x–1.82x`. | Exact (`0.00e+00` FP64) | Requires `2 MB` slab-aligned pre-allocated double buffer + async NCCL stream |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving sharding reduction, fragmentation elimination, launch savings, complete prefetch hiding, and slab padding bounds. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Oversized-Monolithic-Bucket`** | `[NOT PROMISING]` | `2.6–21.6 GB` buckets incur `34%` fragmentation and `10.05x–30.20x` transient HBM bloat, OOMing `80 GB` HBM on 70B (`96.17 GB`) and 175B (`141.56 GB`). | Exact baseline | Hardware HBM wall + BFC slab splitting |
| **Dead End D2: `Unbucketed-PerTensor-AllGather`** | `[NOT PROMISING]` | Per-tensor NCCL launches expose $\alpha$ storms and `55%` ring BW efficiency (`1.41x–1.85x` slower step time, `24%` small-block fragmentation). | Exact baseline | Launch-latency ($\alpha$) bound across `9–12` tensors/layer |
| **Dead End D3: `Sync-NoPrefetch-Bucket`** | `[NOT PROMISING]` | Blocking AllGather/ReduceScatter exposes `100%` of collective latency on the critical path (`1.25x–1.82x` slower step time). | Exact baseline | Forfeits TensorCore/NVLink concurrency |

## Reusable Verified Primitives (For Other Problems)
- **`eval_roofline_optimal_bucket` & `eval_slab_aligned_ring_pool`** (`zero3-prefetch-bucket-sizing/simulator.py`): Closed-form ZeRO-3 prefetch bucket sizer and zero-fragmentation slab-aligned ring-pool HBM/latency model.
- **Lean 4.36.0 ZeRO-3 Bucket Theorems (`zero3-prefetch-bucket-sizing/proofs.lean`)**: 10 zero-dependency theorems (`ring_pool_eliminates_fragmentation`, `bucket_launch_savings_exact`, `prefetch_complete_hiding`, `slab_align_waste_bounded`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Coalesce 6+ layers into a monolithic `2.6–21.6 GB` ZeRO-3 prefetch bucket.
  - **`breaks_at`:** Transient HBM + `34%` BFC fragmentation reaches `34.17 GB` (70B, total `96.17 GB > 80 GB` OOM) and `72.36 GB` (175B, total `141.56 GB > 80 GB` OOM).
  - **`salvage`:** Ring AllGather bandwidth efficiency reaches peak for large contiguous messages.
  - **`closeness`:** Cap bucket size at the 1-layer compute-overlap / HBM-headroom Pareto frontier (`440–1198 MB`) inside a static `2 MB` slab-aligned ring pool.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Issue unbucketed per-tensor AllGather collectives (`49–300 MB` per tensor).
  - **`breaks_at`:** `9–12` separate NCCL launches per layer expose `alpha` latency and drop ring BW utilization to `55%`, slowing step time by `1.41x–1.85x`.
  - **`salvage`:** Minimal single-tensor staging memory.
  - **`closeness`:** Coalesce tensors into compute-matched buckets (`Roofline-Optimal-Bucket-Sizer`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Use bucketed AllGather/ReduceScatter synchronously without async prefetch stream overlap.
  - **`breaks_at`:** Exposing `100%` of `fwd AG + bwd AG + bwd RS` on the critical path slows step time by `1.25x–1.82x`.
  - **`salvage`:** Slightly lower single-buffer transient memory (`1.5x` vs `2.0x` bucket).
  - **`closeness`:** Overlap layer `L+1` AllGather with layer `L` compute using a double-buffered static ring pool.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Slab-Aligned-Ring-Prefetch-Pool` with FP8 AllGather wire compression to shrink the compute-matched bucket size by `2x` on bandwidth-constrained IB clusters.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 77 (ZeRO-3 Prefetch Bucket Sizing):** `[Empirical Note — Promising]` `Roofline-Optimal-Bucket-Sizer` and `Slab-Aligned-Ring-Prefetch-Pool` eliminate `100%` of caching-allocator fragmentation (`0.0%`), cut transient HBM by `10.05x–30.20x` vs monolithic buckets (eliminating 70B/175B OOM), and speed up steps by `1.41x–1.85x` vs unbucketed AllGather with `0.00e+00` FP64 parity and `10` Lean 4.36.0 proofs (`zero3-prefetch-bucket-sizing/`).
- **Wave 77:** `[Empirical Note — Not Promising / Falsified]` Monolithic multi-layer buckets (`96.17–141.56 GB` OOM), unbucketed per-tensor AllGather (`1.41x–1.85x` slowdown), and synchronous non-prefetched buckets (`1.25x–1.82x` slowdown) are falsified (`zero3-prefetch-bucket-sizing/`).
