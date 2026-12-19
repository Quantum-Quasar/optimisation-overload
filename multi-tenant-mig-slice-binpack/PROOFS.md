# Mathematical Proofs: `multi-tenant-mig-slice-binpack`

All 7-slice capacity conservation, 2D vector feasibility, hardware alignment bitmask preservation, external fragmentation existence, and bounded live-migration conservation theorems are machine-checked in Lean 4.36.0 (`proofs.lean`, pure `Init`, 0 `sorry`, 0 custom axioms).

## 1. Exact NVIDIA 7-Slice Hardware Alignment Geometry
An 80 GB H100/A100 GPU partitions into 7 compute slices (`bits 0..6`) and `80 GB` HBM (`mig_seven_slice_conservation`, `mig_2d_vector_feasibility`). Hardware placement restricts `4g.40gb` exclusively to the left quad `0b0001111` (`15`), `2g.20gb` to aligned pairs `(0,1), (2,3), (4,5)`, and `3g.40gb` to `(0,1,2), (4,5,6)`.
- **Zero-Poisoning Right-Pack Theorem (`slot6_preserves_4g_quad`, `right_2g_preserves_4g_quad`):** Placing `1g` in hardware orphan slot 6 (`64 &&& 15 = 0`) and `2g` in right pair `(4,5)` (`48 &&& 15 = 0`) leaves the entire `4g` left quad completely unpoisoned, enabling zero-fragmentation `4g + 2g + 1g = 7g` packing.

## 2. External Fragmentation & Bounded Live Reconfiguration
- **External Fragmentation Wall (`external_fragmentation_blocks_4g`):** Spreading 4 free slices across 4 GPUs (`1 + 1 + 1 + 1 = 4`) leaves `4` free cluster slices yet blocks any `4g` request without reconfiguration.
- **Live Migration Conservation & Churn Dominance (`live_migration_conserves_slices`, `bounded_surgical_migration_cap`, `surgical_reconfig_beats_global_repack`):** Surgical on-demand migration of at most $k \le 2$ stateless `1g`/`2g` tenants conserves cluster-wide allocated slices `(u_a - s) + (u_b + s) = u_a + u_b` while strictly dominating stop-the-world repacking (`26` vs `5,631` migrations — `216.6x` lower disruption).
