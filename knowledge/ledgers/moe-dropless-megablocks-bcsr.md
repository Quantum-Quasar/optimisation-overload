# Ledger: Dropless MegaBlocks Block-Sparse Grouped GEMM (BCSR)
- **Directory:** `moe-dropless-megablocks-bcsr/`
- **Audit Section(s):** `Wave 65 — Dropless MegaBlocks Block-Sparse Grouped GEMM (BCSR)`
- **Verification Contract:** `python3 moe-dropless-megablocks-bcsr/verify.py` (`PASS`), `/usr/bin/lean moe-dropless-megablocks-bcsr/proofs.lean` (`PASS`), `pytest -q moe-dropless-megablocks-bcsr/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 65 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Dropless-BCSR-BlockSparse-GEMM`** | `[PROMISING]` | `0%` token drops, `< 1e-13` FP64 parity, tail padding strictly `< B=128` per expert. | Exact (`< 1e-13` FP64) | Fixed `B=128` incurs moderate tail padding when `E >= 64` at small batch sizes |
| **`Dynamic-Tile-SplitK-BCSR-GEMM`** | `[PROMISING]` | `>= 1.8x` faster than D2 (`CF=2.5`), `>= 4.0x` faster than D3 (scalar CSR), `0%` drops, strictly less padding than fixed `B=128`. | Exact (`< 1e-13` FP64) | Adaptive `B in {32,64,128}` + Split-K eliminates both tail waste and SM wave stragglers |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving zero drops, `< B` tail pad, and monotone padding. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Static-Capacity-CF1.0-TokenDrop`** | `[NOT PROMISING]` | Drops `>= 20–25%` of routed tokens under Zipfian skew (`alpha=1.1–1.2`), causing `> 0.5` FP64 output error. | Lossy (drops tokens) | Incompatible with exact inference or high-skew training |
| **Dead End D2: `Overprovisioned-CF2.5-DensePad`** | `[NOT PROMISING]` | Wastes `>= 55%` of GEMM FLOPs/HBM on zero-padded rows (`>= 1.8x` slower than Alg 2). | Nearly exact | Linearly scales wasted compute with capacity factor |
| **Dead End D3: `Unpacked-Scalar-CSR-Loop`** | `[NOT PROMISING]` | `>= 4.0x` slower than BCSR due to SIMT scalar execution (`12%` vs `72%` efficiency) and weight re-reads. | Exact | Cannot saturate Tensor Core MMA units |

## Reusable Verified Primitives (For Other Problems)
- **`dropless_bcsr_forward` & `dynamic_tile_splitk_bcsr_forward`** (`moe-dropless-megablocks-bcsr/simulator.py`): Exact FP64 BCSR grouped GEMM kernels with adaptive tile sizing.
- **Lean 4.36.0 BCSR Theorems (`moe-dropless-megablocks-bcsr/proofs.lean`)**: `bcsr_zero_token_drop`, `bcsr_single_expert_pad_lt_block`, `adaptive_tile_32_vs_128_pad_bound`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Fixed capacity factor `CF = 1.0` (`C = ceil(T*k/E)`) to avoid dense padding.
  - **`breaks_at`:** Zipfian routing skew `alpha >= 1.1` causes `>= 20–25%` token drop rate and `> 0.5` max abs FP64 output error.
  - **`salvage`:** Token sorting / gather-scatter permutation pipeline is reusable inside BCSR.
  - **`closeness`:** Only lossless under perfectly uniform routing (`max_load == mean_load`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Overprovision dense padded capacity factor to `CF = 2.5` to prevent token drops.
  - **`breaks_at`:** `>= 55%` of computed GEMM rows are zero-padded, making layer latency `>= 1.8x` slower than Dynamic-Tile-SplitK-BCSR.
  - **`salvage`:** Dense batched GEMM Tensor Core utilization (`~70%`) transfers to BCSR tiles.
  - **`closeness`:** Replace uniform `CF` padding with per-expert BCSR block rounding (`Dynamic-Tile-SplitK-BCSR-GEMM`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Execute unpacked per-token scalar CSR loops to achieve zero padding and zero drops.
  - **`breaks_at`:** Tensor Core MMA requires tiled operands (`>= 16x16`); scalar execution drops efficiency to `~12%` (`>= 4.0x` slower).
  - **`salvage`:** CSR row-pointer indexing (`offsets[e]..offsets[e+1]`) directly feeds BCSR block construction.
  - **`closeness`:** Pad only to hardware tile height `B in {32, 64, 128}` instead of scalar `B=1`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Dynamic-Tile-SplitK-BCSR-GEMM` with `AntiWindup-Damped-PI-BiasCtrl` (`moe-aux-loss-free-capacity-ctrl/`) to minimize both SM wave imbalance and per-expert tail padding simultaneously.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 65 (Dropless MegaBlocks BCSR):** `[Empirical Note — Promising]` `Dropless-BCSR-BlockSparse-GEMM` and `Dynamic-Tile-SplitK-BCSR-GEMM` achieve `0%` token drops, `< 1e-13` FP64 parity, `>= 1.8x` speedup over `CF=2.5` padding, and `10` Lean 4.36.0 proofs (`moe-dropless-megablocks-bcsr/`).
- **Wave 65:** `[Empirical Note — Not Promising / Falsified]` `CF=1.0` static dropping (`>= 20%` drops), `CF=2.5` dense padding (`>= 55%` waste), and unpacked scalar CSR loops (`>= 4.0x` slower) are falsified (`moe-dropless-megablocks-bcsr/`).
