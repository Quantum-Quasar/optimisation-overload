# Ledger: Cache-Coherent Multi-Resolution Hash-Grid Encoding & Morton-Ordered Ray Marching
- **Directory:** `nerf-instant-ngp-hashgrid-opt/`
- **Audit Section(s):** `Sec 5.4 / Sec 6.4 (Wave 39 — Instant-NGP Hash-Grid & Morton Ray Marching)`
- **Verification Contract:** `python3 nerf-instant-ngp-hashgrid-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 39 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Morton-ZOrder-Occupancy-RayBatcher`** | `[PROMISING]` | Skips `89.7%` empty samples; cuts L2 miss rate from `35.60%` to `22.80%` (`1.56x` fewer L2 misses vs `RowMajor-PrimeXOR-HashOnly`, `15.63x` vs `Naive`); `0.793 ms` H100 frame time | Exact FP64 (`0.00e+00` rel $L_2$, `0` Morton mismatches; 9 Lean 4.36.0 theorems) | Requires 30-bit Morton radix sort pass over active samples per marching step |
| **`CoarseDense-FineTiled-HashGrid`** | `[PROMISING]` | Eliminates `100%` of coarse collisions (`0` vs `7,558`); cuts L2 miss rate to `16.54%` (`6,667` misses — `2.15x` fewer vs `RowMajor`, `21.55x` vs `Naive`); `0.756 ms` (`<1.0 ms`, `11.30x` vs `Naive`) | Exact FP64 (`0.00e+00` rel $L_2$) + bijective coarse levels | Macro-voxel tiling requires $T$ to be a multiple of $2^{3 \cdot \text{tile\_bits}}$ (`64`) |
| **`Naive-Unsorted-Uniform-RayMarch`** | `[NOT PROMISING]` | Evaluates `8,192` samples (`0%` skip), incurs `143,655` L2 misses (`36.53%`, `21.55x` worse) and `8.544 ms` frame latency (`11.30x` slower) | Exact, severely wasteful | Bounded 3D scenes are $>80\%$ empty space; scanline rays thrash L2 |
| **`RowMajor-PrimeXOR-HashOnly`** | `[NOT PROMISING]` | `7,558` avoidable coarse collisions and `35.60%` L2 miss rate (`14,354` misses — `2.15x` worse than `CoarseDense-FineTiled-HashGrid`) | Exact (modulo hash collisions) | Prime-XOR scatters adjacent trilinear corners across unrelated cache lines |
| **`Lossy-NearestNeighbor-Lookup`** | `[NOT PROMISING]` | Collapses feature fidelity to `1.25e+00` rel $L_2$ (`11.69 dB` PSNR vs `120.0 dB` exact) and raises per-access L2 miss rate to `58.12%` | Lossy (breaks $C^0$ continuity) | Dropping trilinear interpolation creates blocky voxel discontinuities and broken gradients |

## Reusable Verified Primitives (For Other Problems)
- **`Morton3D-Bijective-RaySorter` (`simulator.py:morton3d_encode/decode`, Lean Theorem 8):** 30-bit 3D Z-order Morton encoder/decoder and sort/unsort permutation yielding exact `0.00e+00` parity and `1.56x` L2 miss reduction on unsorted 3D point queries.
- **`CoarseDense-MacroTiled-HashTable` (`simulator.py:coherent_tiled_hash`, Lean Theorems 2, 3, 5):** Switches automatically to collision-free dense indexing when $(N_l+1)^3 \le T$ and $4\times 4\times 4$ Morton-tiled hash buckets on fine levels (`0` coarse collisions, `2.15x` L2 miss reduction).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Naive-Unsorted-Uniform-RayMarch` — uniform sampling along unsorted rays without occupancy skipping.
  - **`breaks_at`:** In bounded 3D scenes (`~10.3%` occupied), `89.7%` of MLP and hash-grid lookups evaluate zero-density empty space, inflating L2 misses `21.55x` (`143,655` vs `6,667`) and frame latency `11.30x` (`8.544 ms` vs `0.756 ms`).
  - **`salvage`:** Multi-scale occupancy bitfields skip empty space losslessly (Lean Theorem 6).
  - **`closeness`:** Only competitive in dense participating media (e.g., uniform fog filling `>90%` of the volume).
- **`kind`:** `hardware_wall`
  - **`strategy`:** `RowMajor-PrimeXOR-HashOnly` — prime-XOR hashing across all levels in unsorted ray order.
  - **`breaks_at`:** Prime-XOR scatters the 8 corners of a single trilinear cell across up to 8 distinct 128B L2 cache lines and causes `7,558` unnecessary coarse collisions when $(N_l+1)^3 \le T$, leaving L2 miss rate at `35.60%` (`2.15x` more misses than `CoarseDense-FineTiled-HashGrid`).
  - **`salvage`:** Prime-XOR remains effective when applied only at the macro-voxel tile granularity (`4x4x4` Morton sub-tiles) on fine levels.
  - **`closeness`:** Only competitive if the entire multi-resolution hash table fits inside L1/L2 SRAM (`< 2 MB` total across all levels).
- **`kind`:** `counterexample`
  - **`strategy`:** `Lossy-NearestNeighbor-Lookup` — replace 8-corner trilinear lookup with 1-corner nearest-neighbor lookup to cut lookup count `8x`.
  - **`breaks_at`:** Feature error spikes to `1.25e+00` rel $L_2$ (`11.69 dB` PSNR), destroying $C^0$ continuity and spatial gradients required for NeRF optimization and smooth rendering.
  - **`salvage`:** None for primary radiance queries; nearest-neighbor is only valid for binary occupancy bitfield lookups.
  - **`closeness`:** Never viable for continuous radiance fields without an orders-of-magnitude denser voxel grid.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CoarseDense-FineTiled-HashGrid` with FP16/FP8 Tensor-Core fused tiny-MLP kernels and 4D spatiotemporal Gaussian splatting (`4d-gaussian-splat-neural-render/`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.4 / 6.4:** `[Empirical Note — Promising]` `Morton-ZOrder-Occupancy-RayBatcher` + `CoarseDense-FineTiled-HashGrid` (`nerf-instant-ngp-hashgrid-opt/`, 9 Lean 4.36.0 core theorems) achieve `0.00e+00` FP64 parity, `0` coarse collisions (vs `7,558`), `2.15x` L2 miss reduction vs unsorted Prime-XOR (`21.55x` vs uniform marching), and `0.756 ms` (`<1.0 ms`) sub-millisecond frame time.
- **Section 5.4 / 6.4:** `[Empirical Note — Not Promising / Falsified]` Uniform unsorted ray marching (`8.544 ms`, `21.55x` L2 misses), un-tiled all-level Prime-XOR (`7,558` coarse collisions, `35.60%` L2 miss rate), and 1-corner nearest-neighbor lookup (`11.69 dB` PSNR) are falsified.
