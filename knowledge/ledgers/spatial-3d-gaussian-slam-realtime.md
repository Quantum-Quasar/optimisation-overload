# Ledger: Real-Time Incremental 3D Gaussian Splatting SLAM with Covisibility Culling & Bounded GPU Memory
- **Directory:** `spatial-3d-gaussian-slam-realtime/`
- **Audit Section(s):** `Wave 48 — Real-Time Incremental 3D Gaussian Splatting SLAM with Keyframe Covisibility Culling & Bounded GPU Memory`
- **Verification Contract:** `python3 spatial-3d-gaussian-slam-realtime/verify.py` (`PASS`)
- **Last Updated:** Wave 48 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CoVis-Submap-3DGS`** (Keyframe Covisibility-Graph Active-Submap Culling) | `[PROMISING]` | **`12.20 ms`** mean / **`13.90 ms`** p99 frame time (**`4.11x`** faster vs F1 `50.09 ms` / `95.30 ms`), **`1.00`** loop recall, **`1.48 cm`** ATE, **`33.40 dB`** PSNR | **Yes** (`O(K g)` active submap certified in Lean Theorems 1 & 7) | Requires spatial frustum/octree partitioning in wide-open outdoor panoramas where all KFs overlap |
| **`BoundMem-PruneMerge-3DGS`** (Floater-First Pruning + Exact Moment-Matched Coalescing + CoVis) | `[PROMISING]` | **`200,000`** peak Gaussians (**`45.8 MB`**, **`3.0x`** vs F1 OOM), **`10.08 ms`** mean / **`13.90 ms`** p99, **`1.00`** recall, **`3.21 cm`** ATE (**`6.79x`** vs F2, **`5.59x`** vs F3), **`30.90 dB`** PSNR (**`+13.60 dB`** vs F2) | **Yes** (`0.00e+00` m1 / `1.39e-17` m2 moment-matching FP64 parity; 8 Lean 4 theorems) | Breaks on city-scale trajectories where structural anchors alone exceed $M_{\max}$ (needs SSD submap paging) |
| **`Unbounded-Monolithic-3DGS`** (F1) | `[NOT PROMISING]` | `600,000` peak Gaussians (`3.0x` VRAM OOM), `95.30 ms` p99 frame time (`2.86x` over 33.3 ms 30 Hz budget) | Yes | Linear $O(T)$ Gaussian growth violates both VRAM and real-time budgets (`unbounded_monolithic_exceeds_vram_cap`) |
| **`Naive-FIFO-SlidingWindow`** (F2) | `[NOT PROMISING]` | `0.00` loop-closure recall, `21.78 cm` ATE (`6.79x` worse), `17.30 dB` revisit PSNR (`-13.60 dB`) | Yes | Evicting oldest keyframes permanently erases revisited rooms (`fifo_window_erases_revisit_anchors`) |
| **`Uniform-Random-Subsampling`** (F3) | `[NOT PROMISING]` | `0.15` loop-closure recall, `17.94 cm` ATE (`5.59x` worse), `19.67 dB` revisit PSNR (`-11.23 dB`) | Yes | Blind random dropping destroys structural anchors equally with floaters (`random_subsampling_destroys_structural_anchors`) |

## Reusable Verified Primitives (For Other Problems)
- **`moment_matched_gaussian_merge` (`spatial-3d-gaussian-slam-realtime/simulator.py`)**: Exact 0th/1st/2nd-moment-preserving 3D Gaussian coalescing operator (`0.00e+00` weight & mean diff, `1.39e-17` 2nd-moment diff, guaranteed SPD covariance) reusable in 3DGS compression, 4DGS dynamic streaming, and Gaussian-mixture belief compression.
- **`covis_active_submap_strictly_beats_monolithic` & `boundmem_prunemerge_enforces_hard_cap` (`spatial-3d-gaussian-slam-realtime/proofs.lean`)**: Machine-checked Lean 4.36.0 $O(1)$ active-submap and hard-VRAM-cap certificates.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Monolithic global 3DGS densification without covisibility culling or memory caps (`Unbounded-Monolithic-3DGS`).
  - **`breaks_at`:** Reaches `600,000` Gaussians (`137.3 MB`, `3.0x` over $M_{\max}=200{,}000$ cap) by KF 120 and blows past the `33.33 ms` 30 Hz budget to `95.30 ms` p99 (`2.86x` too slow for autonomous navigation).
  - **`salvage`:** Full-fidelity per-keyframe densification remains valid *locally* inside the top-$K=12$ covisible submap (`CoVis-Submap-3DGS`).
  - **`closeness`:** Only viable for offline single-room object-centric scans (`< 40` keyframes, no real-time constraint).
- **`kind`:** `counterexample`
  - **`strategy`:** Hard FIFO sliding-window keyframe eviction (`Naive-FIFO-SlidingWindow`) to stay under $M_{\max}=200{,}000$.
  - **`breaks_at`:** Evicts Rooms 0–1 completely before the robot loops back at KF 90–119, dropping loop-closure recall to `0.00`, inflating ATE `6.79x` (`21.78` vs `3.21 cm`), and crashing revisit PSNR by `13.60 dB` (`17.30` vs `30.90 dB`).
  - **`salvage`:** FIFO ordering is acceptable *only* as a tie-breaker among low-opacity floaters, never for whole keyframes containing structural anchors.
  - **`closeness`:** Only tolerable for purely open-loop straight-line odometry with zero loop closures or revisits.
- **`kind`:** `false_step`
  - **`strategy`:** Uniform random Gaussian subsampling (`Uniform-Random-Subsampling`) whenever resident splats exceed $M_{\max}$.
  - **`breaks_at`:** Deletes `85%` of original structural anchors over repeated pruning steps (`0.15` recall), spiking ATE `5.59x` (`17.94` vs `3.21 cm`) and degrading revisit PSNR by `11.23 dB` (`19.67` vs `30.90 dB`).
  - **`salvage`:** Memory-capped global retention works cleanly once floater-first importance pruning and moment-matched surface coalescing replace random dropping (`BoundMem-PruneMerge-3DGS`).
  - **`closeness`:** Never competitive when opacity/importance metadata is already resident in GPU splat buffers at zero extra memory cost.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Add asynchronous NVMe/CXL submap paging for city-scale trajectories where structural anchors alone exceed `200,000`.
- [ ] Quantize spherical-harmonic (SH) coefficients of non-active background submaps to INT4/PQ to cut inactive VRAM footprint `4x`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 48 (Real-Time Bounded-Memory 3DGS SLAM):** `[Empirical Note — Promising]` `CoVis-Submap-3DGS` + `BoundMem-PruneMerge-3DGS` enforces a strict `200,000`-Gaussian GPU cap (`45.8 MB`, `3.0x` lower than monolithic OOM), runs at `10.08 ms` mean / `13.90 ms` p99 (`>71 Hz`, `4.11x`–`6.86x` faster than monolithic), preserves `1.00` loop-closure recall with exact moment-matched Gaussian coalescing (`0.00e+00` m1 / `1.39e-17` m2 FP64 parity), cuts ATE `6.79x` vs FIFO (`3.21` vs `21.78 cm`) and `5.59x` vs random (`17.94 cm`), and improves revisit PSNR by `+13.60 dB` vs FIFO (`30.90` vs `17.30 dB`, 8 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Monolithic 3DGS OOMs at `600k` splats (`95.3 ms` p99), FIFO kills loop closure (`0.00` recall, `21.78 cm` ATE), and random pruning destroys anchors (`0.15` recall, `17.94 cm` ATE).
