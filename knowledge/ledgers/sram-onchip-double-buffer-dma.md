# Ledger: On-Chip SRAM Scratchpad Double-Buffered DMA Tiling & Bank-Conflict Elimination
- **Directory:** `sram-onchip-double-buffer-dma/`
- **Audit Section(s):** `Wave 71 — On-Chip SRAM Scratchpad Double-Buffered DMA Tiling & Bank-Conflict Elimination`
- **Verification Contract:** `python3 sram-onchip-double-buffer-dma/verify.py` (`PASS`), `/usr/bin/lean sram-onchip-double-buffer-dma/proofs.lean` (`PASS`), `pytest -q sram-onchip-double-buffer-dma/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 71 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`XOR-Swizzled-DoubleBuf-DMA`** | `[PROMISING]` | `1.0x` conflict-free 32-bank SRAM, hides steady-state DMA inside `64 KiB` double-buffer, `< 1e-12` FP64 GEMM parity. | Exact (`< 1e-12` FP64) | Skinny `(64, 64, 128)` tile has `32 FLOP/B` AI and exposes per-output-block prologue/epilogue |
| **`Padded-Skewed-2D-Tile-Preload-DMA`** | `[PROMISING]` | `>= 96%` MAC utilization (`128 FLOP/B` AI, `4x` vs Alg 1); beats Alg 1 `>= 1.12x`, D1 `>= 1.45x`, D2 `>= 7.5x`, D3 `>= 2.2x`. | Exact (`< 1e-12` FP64) | Requires `M, N >= 256` and `K >= 128` for full `(256, 256, 128)` square tiling |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 256 KiB double-buffer feasibility, `4x` AI gain, dual-axis XOR injectivity, and 32-way bank-0 aliasing. | Exact (machine-checked) | Unconditional over exact natural & `Fin 8` arithmetic |
| **Dead End D1: `SingleBuffer-SyncDMA-NoOverlap`** | `[NOT PROMISING]` | Exposes `100%` of DMA latency every K-step (`>= 1.45x` slower than Alg 2). | Exact baseline | No compute/DMA overlap |
| **Dead End D2: `Unswizzled-Pow2-Stride-BankStorm`** | `[NOT PROMISING]` | Power-of-2 stride aliases all 32 column-read rows onto bank 0 (`32x` conflict, `>= 7.5x` slower than Alg 2). | Exact | `tile_cols % 32 == 0` collapses 32-bank SRAM into 1 bank |
| **Dead End D3: `Oversized-Tile-SRAM-Spill`** | `[NOT PROMISING]` | `(256, 256, 256)` tile needs `512 KiB > 256 KiB` SRAM, forcing synchronous L2/HBM spill (`>= 2.2x` slower than Alg 2). | Exact | Violates `2 * tile_bytes <= SRAM_cap` double-buffer invariant |

## Reusable Verified Primitives (For Other Problems)
- **`xor_bank_index` & `measure_transpose_bank_conflicts`** (`sram-onchip-double-buffer-dma/simulator.py`): Dual-axis conflict-free 32-bank XOR swizzle and cycle-accurate double-buffered DMA model.
- **Lean 4.36.0 SRAM DMA Theorems (`sram-onchip-double-buffer-dma/proofs.lean`)**: 10 zero-dependency theorems (`optimal_tile_fits_256kib_double_buf`, `xor_bank_swizzle_col_conflict_free`, `unswizzled_pow2_stride_all_hit_bank0`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Single-buffered synchronous DMA tile loads followed by systolic compute.
  - **`breaks_at`:** Every K-tile exposes full `t_dma` (`>= 1.45x` slower than Alg 2), capping MAC utilization below `68%`.
  - **`salvage`:** Single-buffer tiles still maximize capacity only for pure compute-bound `K = 1` single-shot kernels.
  - **`closeness`:** Split SRAM 50/50 into ping/pong double buffers (`Padded-Skewed-2D-Tile-Preload-DMA`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Storing power-of-2-stride tiles (`tile_cols = 256`) in 32-bank SRAM without XOR bank swizzling.
  - **`breaks_at`:** `(r * 256) % 32 == 0` maps all 32 column-read rows to bank 0 (`32-way` conflict, `>= 7.5x` slower than Alg 2).
  - **`salvage`:** Double-buffered DMA schedule remains sound once SRAM addressing is swizzled.
  - **`closeness`:** Apply `xor_bank_index(r, c, 32)` on SRAM writes and reads.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Maximizing tile volume `(256, 256, 256)` beyond `SRAM_cap / 2` to increase reuse.
  - **`breaks_at`:** Exceeding `128 KiB` per buffer (`256 KiB` single buffer -> `512 KiB > 256 KiB` double-buffer budget) breaks ping/pong overlap and triggers L2/HBM spills (`>= 2.2x` slower than Alg 2).
  - **`salvage`:** Square-aspect `Tm = Tn` heuristic transfers cleanly once bounded by `2 * tile_bytes <= SRAM_cap`.
  - **`closeness`:** Cap `Tk = 128` so `2 * (256*128 + 128*256) * 2B = 256 KiB`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Padded-Skewed-2D-Tile-Preload-DMA` to FP4/MXFP4 weight tiles to double effective `Tk = 256` inside the same 256 KiB SRAM budget.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 71 (On-Chip SRAM Double-Buffered DMA Tiling):** `[Empirical Note — Promising]` `Padded-Skewed-2D-Tile-Preload-DMA` sustains `>= 96%` MAC utilization with `1.0x` conflict-free 32-bank SRAM (`>= 7.5x` faster than unswizzled power-of-2 strides), `< 1e-12` FP64 parity, and `10` Lean 4.36.0 proofs (`sram-onchip-double-buffer-dma/`).
- **Wave 71:** `[Empirical Note — Not Promising / Falsified]` Synchronous single-buffered DMA (`>= 1.45x` slower), unswizzled power-of-2 stride bank storms (`>= 7.5x` slower), and oversized tiles spilling SRAM (`>= 2.2x` slower) are falsified (`sram-onchip-double-buffer-dma/`).
