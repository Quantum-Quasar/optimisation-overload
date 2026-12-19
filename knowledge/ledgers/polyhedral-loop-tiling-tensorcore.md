# Ledger: Polyhedral Loop-Nest Tiling & Bank-Conflict-Free Swizzled Shared-Memory Layout Synthesis
- **Directory:** `polyhedral-loop-tiling-tensorcore/`
- **Audit Section(s):** `Wave 36-37 — Compiler & Tensor Core Polyhedral Tiling (Sec 5.2 / SM90-SM100)`
- **Verification Contract:** `python3 polyhedral-loop-tiling-tensorcore/verify.py` (`PASS`), `/usr/bin/lean polyhedral-loop-tiling-tensorcore/proofs.lean` (`PASS`), `pytest -q polyhedral-loop-tiling-tensorcore/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 36-37 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`PolyTile-ILP-Swizzle` (Exact Polyhedral Tile + Pipeline + XOR-Swizzle Co-Synthesis)** | `[PROMISING]` | `1.0x` (0-conflict) SMEM access, `100%` TMA alignment, `2.03x–4.32x` faster than `Fixed-128x128-NoSwizzle`, `1.44x–1.45x` faster than `Pad16-NoTMA`, `3.08x–6.70x` faster than `MaxTile-IgnoreWaves` across 5 irregular GEMM/Conv shapes. | Exact global optimum over MMA tile lattice + exact GF(2) bijection | Optimal for discrete MMA tile spaces; for huge fused epilogue spaces use `WaveFit-SwizzleFast` |
| **`WaveFit-SwizzleFast` (Analytical WaveFit + Analytical XOR Swizzle)** | `[PROMISING]` | Exact `0.00%` optimality gap vs `PolyTile-ILP-Swizzle` across all 5 shapes while pruning search to `<= 4` evaluations. | Exact `0.00%` gap on benchmark suite | Relies on smooth roofline/wave-efficiency proxy; exotic non-square K-split regimes need full ILP |
| **Pure Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving XOR bijection, 0-conflict 8-row `ldmatrix` banks, padding waste, 132-SM wave cliff, and SMEM padding stage drop. | Exact (machine-checked) | Unconditional over exact natural/GF(2) arithmetic |
| **Dead End D1: `Fixed-128x128-NoSwizzle`** | `[NOT PROMISING]` | `8-way` bank conflicts on transposed `ldmatrix` + `39.8%` padding waste on `M=77`; `2.03x–4.32x` slower. | Exact bank simulator + Lean Theorems 3 & 6 | Breaks on any irregular shape with power-of-2 128B row stride |
| **Dead End D2: `Pad16-NoTMA`** | `[NOT PROMISING]` | Breaks 128B TMA bulk alignment and adds `+16B/row` SMEM overhead (`4 -> 3` stage drop near capacity); `1.44x–1.45x` slower. | Exact TMA/SMEM model + Lean Theorem 9 | Breaks on Hopper/Blackwell TMA-backed kernels |
| **Dead End D3: `MaxTile-IgnoreWaves`** | `[NOT PROMISING]` | `128x256x64` tiles starve 132 SMs on irregular shapes; `3.08x–6.70x` slower. | Exact wave model + Lean Theorem 8 | Breaks whenever `ceil(M/128)*ceil(N/256) << 132` or lands just above a wave boundary |

## Reusable Verified Primitives (For Other Problems)
- **`xor_swizzle_chunk` & `verify_swizzle_bijection`** (`polyhedral-loop-tiling-tensorcore/simulator.py`): Exact bijective `SWIZZLE_128B` and `SWIZZLE_64B` GF(2) chunk swizzle with independent involutivity verifier.
- **`simulate_ldmatrix_bank_conflicts`** (`polyhedral-loop-tiling-tensorcore/simulator.py`): Exact 32-bank SMEM conflict simulator for 8-row 16-byte transposed `ldmatrix` warp loads.
- **Lean 4.36.0 Swizzle & Wave-Cliff Theorems (`polyhedral-loop-tiling-tensorcore/proofs.lean`)**: 10 zero-dependency theorems (`xor_swizzle_involutive`, `xor128_any_col_distinct_banks`, `hopper_132sm_wave_quantization_cliff`, `smem_padding_drops_pipeline_stages`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Use a fixed `(128, 128, 64)` GEMM tile with unswizzled row-major SMEM layout.
  - **`breaks_at`:** 128B power-of-2 stride maps all 8 rows of column `c` to the same bank (`8-way` conflict), and irregular `M=77` wastes `51/128 = 39.84%` rows (`2.03x–4.32x` slower).
  - **`salvage`:** Large `(128, 128, 64)` tiles remain strong for huge regular power-of-2 GEMMs (`M, N >= 4096`) *once* paired with `SWIZZLE_128B`.
  - **`closeness`:** Requires both GF(2) XOR swizzling and shape-adaptive `(BM, BN)` selection.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Classic pre-Hopper `+16B` SMEM row padding (`Pad16-NoTMA`) to break bank conflicts.
  - **`breaks_at`:** Misaligns every row past row 0 from Hopper/Blackwell 128B TMA swizzle atoms (`1.45x` HBM/TMA penalty) and inflates stage footprint (`56 KB -> 70 KB` drops pipeline stages from `4` to `3` in `228 KB` SMEM, `1.44x–1.45x` slower).
  - **`salvage`:** `+16B` padding still eliminates bank conflicts on Ampere SM80 non-TMA `cp.async` kernels with spare SMEM.
  - **`closeness`:** Replaced strictly by zero-overhead GF(2) XOR swizzle on SM90/SM100.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Greedily maximize tile arithmetic intensity `(128, 256, 64)` ignoring SM wave quantization.
  - **`breaks_at`:** On irregular shapes (`Conv-ViT-197x384x576`, `GQA-Proj-513x192x4096`), `(128, 256)` spawns only `4–5` CTAs across `132` SMs (`<4%` SM utilization, `3.08x–6.70x` slower).
  - **`salvage`:** High arithmetic-intensity tiles remain optimal only when `ceil(M/BM)*ceil(N/BN) >= 2 * N_SM` with high wave efficiency.
  - **`closeness`:** Must be gated by wave-efficiency scoring (`WaveFit-SwizzleFast`) or Stream-K/Split-K decomposition.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `PolyTile-ILP-Swizzle` with Split-K / Stream-K hybrid decomposition for extreme `M, N < 64, K >= 8192` shapes.
- [ ] Compose with `triton-warp-spec-register-alloc` to co-optimize tile size against Blackwell TMEM 256-col power-of-2 alignment.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.2 (Polyhedral Tiling & SMEM Swizzling):** `[Empirical Note — Promising]` `PolyTile-ILP-Swizzle` and `WaveFit-SwizzleFast` (`0.00%` gap, `<=4` evals) achieve `0`-conflict `SWIZZLE_128B/64B` SMEM access and `2.03x–6.70x` speedup over fixed/padded/max-tile baselines on irregular GEMM/Conv shapes (`polyhedral-loop-tiling-tensorcore/`).
- **Section 5.2:** `[Empirical Note — Not Promising / Falsified]` Fixed `128x128` unswizzled tiles (`8-way` conflict, `2.03x–4.32x` slower), classic `+16B` SMEM padding (breaks 128B TMA alignment, `1.44x–1.45x` slower), and wave-blind `128x256` tiles (`3.08x–6.70x` slower) are falsified with 10 Lean 4.36.0 proofs (`polyhedral-loop-tiling-tensorcore/`).
