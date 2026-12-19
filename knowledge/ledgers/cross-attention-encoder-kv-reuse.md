# Ledger: Encoder-Output Cross-Attention KV Precomputation & Spatial-Tile Reuse
- **Directory:** `cross-attention-encoder-kv-reuse/`
- **Audit Section(s):** `Wave 57 — Encoder-Output Cross-Attention KV Precomputation & Spatial-Tile Reuse`
- **Verification Contract:** `python3 cross-attention-encoder-kv-reuse/verify.py` (`PASS`), `/usr/bin/lean cross-attention-encoder-kv-reuse/proofs.lean` (`PASS`), `pytest -q cross-attention-encoder-kv-reuse/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 57 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Precomp-Static-CrossKV-Cache`** | `[PROMISING]` | Reduces encoder KV projections from `M*T` (`256–512`) to `1` across multi-turn decode with `< 1e-12` FP64 parity. | Exact (`< 1e-12` FP64) | Still HBM-read bound if each query streams cross-KV separately |
| **`SpatialTile-SRAM-BatchQ-Reuse`** | `[PROMISING]` | `1` projection + `1` cross-KV HBM pass per `B_q` block; `>= 3.0x` faster than D1 and `>= 3.0x` faster than D2 with `< 1e-12` FP64 parity. | Exact (`< 1e-12` FP64) | Requires `B_q >= 2` (beam, speculative, or batched multi-turn queries) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving projection elimination, `B_q`-fold HBM amortization, and ceiling tile coverage. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Recompute-CrossKV-PerStep`** | `[NOT PROMISING]` | Pays `256–512x` encoder projection FLOPs and `H_enc` reads; `>= 3.0x` slower than `SpatialTile-SRAM-BatchQ-Reuse`. | Exact reference | Redundant linear projection of static encoder states |
| **Dead End D2: `Unbatched-SingleQ-StreamKV`** | `[NOT PROMISING]` | Transfers `B_q * crossKvBytes` from HBM per step (`>= 3.0x` slower at `B_q = 8..16`). | Exact | HBM bandwidth wall on large 4K–16K encoder KV tensors |
| **Dead End D3: `Lossy-Spatial-2x2-Pool-KV`** | `[NOT PROMISING]` | `2x2` spatial KV pooling induces `> 0.05` L-inf output error on fine-grained OCR patches. | Lossy | Nonlinear softmax does not commute with spatial average pooling |

## Reusable Verified Primitives (For Other Problems)
- **`precomp_static_crosskv_fp64`** & **`spatial_tile_sram_batchq_reuse_fp64`** (`cross-attention-encoder-kv-reuse/simulator.py`): Exact FP64 precomputed & SRAM-tiled multi-query cross-attention (`< 1e-12` parity).
- **Lean 4.36.0 Cross-KV Amortization Theorems (`cross-attention-encoder-kv-reuse/proofs.lean`)**: 10 zero-dependency theorems including `multi_turn_proj_savings` and `tile_cover_exact_count`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Avoid storing cross-KV cache by recomputing `H_enc @ W_K` and `H_enc @ W_V` on every decode step.
  - **`breaks_at`:** `T_total >= 2` (at `256–512` multi-turn steps on Whisper/VLM, wastes `255–511x` projection compute and runs `>= 3.0x` slower).
  - **`salvage`:** Single-step projection math is exact and reused once at prefill.
  - **`closeness`:** Pin `K_enc, V_enc` once in a static read-only cross-KV cache.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Precompute cross-KV once, but launch single-query cross-attention per beam/turn query (`B_q` independent HBM passes).
  - **`breaks_at`:** `B_q >= 4` on `N_enc >= 1500` (streams `B_q * crossKvBytes` from HBM every step, `>= 3.0x` slower).
  - **`salvage`:** Precomputed static cross-KV cache layout is reused unchanged.
  - **`closeness`:** Tile `(K_enc, V_enc)` in SRAM and evaluate all `B_q` queries simultaneously with online softmax.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Apply 2x2 spatial average pooling to `K_enc, V_enc` to cut cross-KV HBM traffic 4x.
  - **`breaks_at`:** Any high-frequency single-patch feature (e.g., dense OCR token), producing `> 0.05` L-inf attention error.
  - **`salvage`:** Spatial locality is still useful for tile ordering in SRAM.
  - **`closeness`:** Use exact lossless SRAM tiling (`SpatialTile-SRAM-BatchQ-Reuse`) instead of lossy pooling.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `SpatialTile-SRAM-BatchQ-Reuse` with FP8 static cross-KV quantization for 32K+ video-frame VLMs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 57 (Cross-Attention Encoder KV Reuse):** `[Empirical Note — Promising]` `Precomp-Static-CrossKV-Cache` and `SpatialTile-SRAM-BatchQ-Reuse` eliminate `>99%` of encoder KV projections and amortize cross-KV HBM reads `B_q`-fold (`>= 3.0x` faster than D1 and D2, `< 1e-12` FP64 parity, `10` Lean 4.36.0 proofs) (`cross-attention-encoder-kv-reuse/`).
- **Wave 57:** `[Empirical Note — Not Promising / Falsified]` Per-step cross-KV recomputation, unbatched single-Q HBM streaming, and lossy 2x2 spatial KV pooling (`>0.05` OCR error) are falsified (`cross-attention-encoder-kv-reuse/`).
