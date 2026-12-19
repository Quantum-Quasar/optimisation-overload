# Ledger: Kernel-Map Fused Submanifold 3D Sparse Convolution with Hash-Free Sorted-Index Rulebook
- **Directory:** `point-cloud-3d-sparse-conv-opt/`
- **Audit Section(s):** `Sec 5.5 / Sec 6.5 (Wave 39 — 3D Sparse Convolution for LiDAR/Robotics)`
- **Verification Contract:** `python3 point-cloud-3d-sparse-conv-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 39 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`HashFree-SortedRadix-Rulebook`** | `[PROMISING]` | `0` hash tables, `0` collisions, `0` mismatches across `11,850` edges; deterministic `13.0` max search steps vs `59.9` avg / `364` max probes for `OpenAddress-Hash-HighLoad-Rulebook` (`4.61x` avg / `28.0x` tail reduction) at `0.05 MB` metadata | Exact (`0` edge mismatches; 9 Lean 4.36.0 theorems) | Requires $O(N \log N)$ sort once per spatial resolution stage (amortized across all SSC blocks at that scale) |
| **`BitmaskFused-ImplicitGEMM-SSC`** | `[PROMISING]` | `1` fused kernel launch (vs `27`), `4.63x` lower HBM traffic (`1.25` vs `5.79 MB`), `2.80x` smaller peak buffer (`1.03` vs `2.89 MB`) vs 27-launch explicit gather; `4,778x` fewer FLOPs than dense 3D conv | Exact FP64 (`1.697e-16` rel $L_2$ vs dense 3D conv) | Optimal when $K \le 32$ (`3x3x3 = 27` fits in `uint32` bitmask); `5x5x5` kernels require 128-bit masks |
| **`Dense-3D-Conv-Fallback`** | `[NOT PROMISING]` | `463.856` vs `0.097` GFLOPs (`4,778x` FLOP blowup), `256.00` vs `1.03 MB` buffer (`248x`), `512.00` vs `1.25 MB` HBM traffic (`409x`) | Exact, unusable memory/compute | `0.199%` LiDAR occupancy wastes `99.80%` of dense volume |
| **`OpenAddress-Hash-HighLoad-Rulebook`** | `[NOT PROMISING]` | `59.9` avg probes (`4.61x` worse) and `364` max tail probes (`28.0x` worse) under linear probing at $\alpha=0.92$ | Exact, severe warp divergence | Clustered concentric LiDAR scan rings induce primary hash clustering |
| **`Naive-27Launch-ExplicitGather-SSC`** | `[NOT PROMISING]` | `27` kernel launches, `5.79 MB` HBM traffic (`4.63x` worse), `2.89 MB` peak buffer (`2.80x` worse) | Exact FP64, bandwidth-bound | Materializing per-offset gather/scatter buffers multiplies HBM round-trips |

## Reusable Verified Primitives (For Other Problems)
- **`Injective64-SortedRulebook-Builder` (`simulator.py:build_hashfree_sorted_rulebook`, Lean Theorems 1, 5, 6, 9):** Hash-free sorted-index 3D neighbor lookup with `0` collisions, `0` atomic contention, and deterministic $\lceil \log_2 N \rceil$ worst-case depth.
- **`U32-Bitmask-FusedImplicitGEMM` (`simulator.py:bitmask_fused_implicit_gemm_ssc`, Lean Theorems 2, 3, 7):** Single-`uint32` 27-bit neighbor mask enabling 1-launch implicit-GEMM SSC with `4.63x` HBM reduction and `1.697e-16` FP64 parity.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Dense-3D-Conv-Fallback` — materialize dense `[256, 256, 32, 64]` voxel tensor for standard 3D convolution.
  - **`breaks_at`:** At `0.199%` LiDAR occupancy (`4,174 / 2,097,152`), dense conv wastes `99.80%` of FLOPs (`4,778x` blowup: `463.856` vs `0.097` GFLOPs) and inflates activation buffers `248x` (`256 MB` vs `1.03 MB`; scales to `>40 GB` at full Waymo `1440x1440x40`).
  - **`salvage`:** Dense 3D conv restricted to active coords serves as the exact FP64 verification oracle.
  - **`closeness`:** Only competitive when 3D voxel occupancy exceeds `~30%` (e.g., dense medical CT/MRI volumes).
- **`kind`:** `counterexample`
  - **`strategy`:** `OpenAddress-Hash-HighLoad-Rulebook` — open-addressing linear-probing hash table at load factor `0.92` to minimize rulebook table memory.
  - **`breaks_at`:** Spatially clustered LiDAR ground rings create long contiguous occupied runs in modulo hash space, exploding probe chains to `59.9` avg and `364` max probes (`28.0x` worse tail latency than deterministic 13-step sorted search).
  - **`salvage`:** The exact same 64-bit packed key `x + X*(y + Y*z)` becomes collision-free and deterministic when sorted with radix sort + binary search.
  - **`closeness`:** Requires lowering load factor below `0.40` (tripling table memory) plus universal/murmur mixing to avoid tail probe blowup.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Naive-27Launch-ExplicitGather-SSC` — loop over all 27 offsets launching separate gather, GEMM, and scatter kernels.
  - **`breaks_at`:** Incurs `27x` kernel launch overhead and forces `4.63x` extra HBM traffic (`5.79` vs `1.25 MB`) from materializing intermediate gather/scatter tensors (`2.89 MB` peak buffer).
  - **`salvage`:** Offset-sorted index lists reuse directly inside the fused implicit-GEMM kernel.
  - **`closeness`:** Only acceptable for very large $C \ge 1024$ where GEMM arithmetic intensity completely hides gather/scatter bandwidth.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `U32-Bitmask-FusedImplicitGEMM` with warp-level `ballot_sync` active-offset compaction and FP8 Tensor-Core MMA for 200Hz closed-loop autonomous driving (`closed-loop-worldmodel-vla-200hz/`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.5 / 6.5:** `[Empirical Note — Promising]` `HashFree-SortedRadix-Rulebook` + `BitmaskFused-ImplicitGEMM-SSC` (`point-cloud-3d-sparse-conv-opt/`, 9 Lean 4.36.0 core theorems) achieve `1.697e-16` FP64 parity vs dense 3D conv, `0` rulebook mismatches, `28.0x` lower tail lookup probes than high-load linear-probing hashes, `4.63x` lower HBM traffic than 27-launch explicit gather, and `4,778x` fewer FLOPs than dense 3D conv.
- **Section 5.5 / 6.5:** `[Empirical Note — Not Promising / Falsified]` Dense 3D conv (`4,778x` FLOP blowup), high-load linear-probing hash rulebooks (`364` max tail probes), and 27-launch explicit gather-GEMM-scatter (`4.63x` HBM overhead) are falsified on sparse LiDAR clouds.
