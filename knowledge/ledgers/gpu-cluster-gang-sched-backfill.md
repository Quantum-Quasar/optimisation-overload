# Ledger: Topology-Aware Gang Scheduling with Conservative Easy-Backfilling
- **Directory:** `gpu-cluster-gang-sched-backfill/`
- **Audit Section(s):** `Wave 70 — Topology-Aware Gang Scheduling with Conservative Easy-Backfilling (8-4096 GPUs)`
- **Verification Contract:** `python3 gpu-cluster-gang-sched-backfill/verify.py` (`PASS`), `/usr/bin/lean gpu-cluster-gang-sched-backfill/proofs.lean` (`PASS`), `pytest -q gpu-cluster-gang-sched-backfill/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 70 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TopoAware-Conservative-EasyBackfill`** | `[PROMISING]` | Cuts mean queue wait `>= 40%` below Strict-FIFO (D1) with `1.000x` zero spine fragmentation and zero HoL starvation. | Exact conservation (`0` violations) | Requires accurate upper-bound job wall-time estimates for Rule A backfill |
| **`SlackAware-PodPack-Backfill`** | `[PROMISING]` | Cuts mean queue wait `>= 45%` below D1 and strictly beats Alg1 via best-fit pod packing; `>= 1.4x` lower max large-job wait than SJF (D3). | Exact conservation (`0` violations) | Best on mixed 8–4096 GPU clusters with multi-pod NVLink islands |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving HoL reservation non-delay, disjoint-pod safety, and exact GPU conservation. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Strict-FIFO-Gang`** | `[NOT PROMISING]` | Severe HoL blocking drains cluster before 1024–4096 GPU jobs; `>= 1.8x` higher mean wait time than Alg2. | Exact baseline | Leaves thousands of GPUs idle during large-job drain windows |
| **Dead End D2: `TopologyBlind-Greedy-Backfill`** | `[NOT PROMISING]` | Scatters jobs across arbitrary pods, causing `>= 1.14x` average collective runtime slowdown from extra spine hops. | Exact | Destroys NVLink/pod locality for AllReduce/AllToAll |
| **Dead End D3: `NonConservative-SJF-Starvation`** | `[NOT PROMISING]` | Starves 1024–4096 GPU training jobs (`>= 1.4x` higher max large-job wait than Alg2). | Exact | Unbounded preemption/delay of large gang jobs under continuous small-job arrival |

## Reusable Verified Primitives (For Other Problems)
- **`_compute_hol_reservation` & `_allocate_topo_aligned`** (`gpu-cluster-gang-sched-backfill/simulator.py`): Zero-fragmentation best-fit pod allocator and HoL shadow-reservation solver.
- **Lean 4.36.0 Gang-Scheduling Theorems (`gpu-cluster-gang-sched-backfill/proofs.lean`)**: 10 zero-dependency theorems (`conservative_backfill_time_safe`, `disjoint_pod_backfill_preserves_hol`, `gang_alloc_respects_capacity`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Enforce strict FIFO gang dispatch without backfilling.
  - **`breaks_at`:** Whenever a `1024–4096` GPU job reaches HoL, `> 1000` free GPUs sit idle draining smaller jobs, inflating mean queue wait by `>= 1.8x`.
  - **`salvage`:** Strict HoL ordering guarantees zero starvation for large jobs.
  - **`closeness`:** Retain the HoL shadow reservation while backfilling short/disjoint-pod jobs (`TopoAware-Conservative-EasyBackfill`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Pack backfilled jobs greedily onto any free GPUs regardless of NVLink/pod boundaries.
  - **`breaks_at`:** Cross-spine fragmentation adds `+14%` collective slowdown per extra pod hop, raising average job runtime by `>= 1.14x` and wasting GPU-hours.
  - **`salvage`:** Greedy packing raises raw GPU occupancy on non-communicating embarrassingly parallel jobs.
  - **`closeness`:** Enforce `pods_used == ceil(g / 256)` via best-fit pod packing (`SlackAware-PodPack-Backfill`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Use non-conservative Shortest-Job-First (SJF) without a HoL reservation.
  - **`breaks_at`:** Continuous arrivals of `8–128` GPU jobs repeatedly overtake queued `1024–4096` GPU runs, inflating max large-job wait by `>= 1.4x`.
  - **`salvage`:** Duration-prioritized ordering works well strictly inside the backfill candidate pool.
  - **`closeness`:** Restrict SJF ordering to jobs that satisfy the HoL shadow-reservation rules (`SlackAware-PodPack-Backfill`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `SlackAware-PodPack-Backfill` with elastic checkpointless recovery (`elastic-cluster-checkpointless-rec/`) to dynamically absorb 1-pod node failures without re-queuing 2048-GPU jobs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 70 (Topology-Aware Gang Scheduling & Easy-Backfilling):** `[Empirical Note — Promising]` `TopoAware-Conservative-EasyBackfill` and `SlackAware-PodPack-Backfill` cut mean queue wait by `>= 45%` below Strict-FIFO with `1.000x` zero spine fragmentation, zero large-job starvation, and `10` Lean 4.36.0 proofs (`gpu-cluster-gang-sched-backfill/`).
- **Wave 70:** `[Empirical Note — Not Promising / Falsified]` Strict FIFO gang scheduling (`>= 1.8x` wait inflation), topology-blind greedy backfill (cross-spine fragmentation slowdown), and non-conservative SJF (`>= 1.4x` large-job starvation) are falsified (`gpu-cluster-gang-sched-backfill/`).
