# Ledger: Zigzag Ring Attention Load-Balanced Causal Chunk Pairing
- **Directory:** `context-parallel-zigzag-ring/`
- **Audit Section(s):** `Wave 77 — Large-Scale Distributed Training & Optimization`
- **Verification Contract:** `python3 context-parallel-zigzag-ring/verify.py` (`PASS`), `/usr/bin/lean context-parallel-zigzag-ring/proofs.lean` (`PASS`), `pytest -q context-parallel-zigzag-ring/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 77 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Zigzag-Symmetric-Chunk-Pairing`** | `[PROMISING]` | Eliminates `100%` of causal load imbalance (`1.00x` ratio, `0.0%` bubble; identical active causal pairs per rank) with `5.55e-16` FP64 LSE parity. | Exact (`< 1e-13` FP64) | Requires `seq_len % (2 * P) == 0`; exposes P2P KV latency without double-buffering |
| **`Zigzag-DoubleBuf-Overlap-Ring`** | `[PROMISING]` | Hides `100%` of P2P KV ring latency (`0.0 ms` exposed comm on `128K–1M`), achieving `1.88x–1.97x` speedup vs contiguous D1, `2.00x` vs unmasked D2, and `1.92x` vs strided D3. | Exact (`< 1e-13` FP64) | Requires compute per ring hop >= KV shard transfer time (holds for GQA & long contexts) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact `4*P` Zigzag work invariance, `(2*P-1)` contiguous max/min imbalance, and `2x` FLOP savings vs unmasked ring. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Contiguous-Causal-Ring`** | `[NOT PROMISING]` | Rank `P-1` computes `(2P-1)/P = 1.875x–1.969x` average causal FLOPs, idling `46.67%–49.21%` of cluster compute behind ring barriers. | Exact baseline | Inherent causal triangle asymmetry under contiguous sharding |
| **Dead End D2: `Unmasked-Full-Ring-Then-Mask`** | `[NOT PROMISING]` | Achieves `1.00x` load balance only by computing the full `S x S` attention matrix (`2.00x` FLOP waste, exact `2.00x` slower than Zigzag). | Exact baseline | Computes and discards upper-triangle attention scores |
| **Dead End D3: `Interleaved-Stride-Token-Split`** | `[NOT PROMISING]` | Strided `t mod P` token assignment breaks FlashAttention block coalescing and contiguous causal masks (`52%` sustained TFLOPS, `1.92x` slower). | Exact baseline | Uncoalesced gather/scatter & fragmented SRAM tiles |

## Reusable Verified Primitives (For Other Problems)
- **`verify_zigzag_attention_parity` & `eval_zigzag_doublebuf_overlap`** (`context-parallel-zigzag-ring/simulator.py`): Exact FP64 online-LSE Zigzag Ring Attention reference and overlap roofline model.
- **Lean 4.36.0 Zigzag Balance Theorems (`context-parallel-zigzag-ring/proofs.lean`)**: 10 zero-dependency theorems (`zigzag_work_invariant`, `contiguous_max_to_min_ratio`, `zigzag_exact_2x_fewer_flops_than_unmasked`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Contiguous `[rC, (r+1)C)` sequence sharding in causal Ring Attention.
  - **`breaks_at`:** For `P >= 8`, rank `P-1` carries `(2P-1)/P >= 1.875x` mean work (`46.67%–49.21%` cluster idle bubble).
  - **`salvage`:** Contiguous local KV tiles maximize FlashAttention SRAM throughput per chunk.
  - **`closeness`:** Split each rank's contiguous slice into two half-chunks `(r, 2P-1-r)` (`Zigzag-Symmetric-Chunk-Pairing`) to retain contiguous tiling while achieving exact `1.00x` balance.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Compute unmasked full `S x S` Ring Attention to balance rank loads, then mask upper triangle.
  - **`breaks_at`:** Exact `2.00x` FLOP overhead across all `P >= 2` and sequence lengths (`156.38 ms` vs `78.19 ms` at 128K).
  - **`salvage`:** Uniform non-causal FlashAttention kernel launch.
  - **`closeness`:** Use Zigzag symmetric chunk pairing with causal skip-upper-triangle kernels.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Assign tokens with stride `t mod P` to balance causal work without chunking.
  - **`breaks_at`:** Destroys FlashAttention `128x128` contiguous tile coalescing and forces pack/unpack copies, cutting sustained throughput to `52%` (`1.92x` slower).
  - **`salvage`:** Asymptotically balanced token-level work.
  - **`closeness`:** Pair contiguous macro-chunks `(r, 2P-1-r)` instead of individual strided tokens.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Zigzag-DoubleBuf-Overlap-Ring` with FP8 KV P2P quantization to keep `0.0 ms` exposed comm on lower-bandwidth Ethernet/RoCE fabrics at `CP >= 64`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 77 (Zigzag Ring Attention):** `[Empirical Note — Promising]` `Zigzag-Symmetric-Chunk-Pairing` and `Zigzag-DoubleBuf-Overlap-Ring` eliminate `100%` of causal load-imbalance bubbles (`0.0%` vs `46.7%–49.2%`), delivering `1.88x–1.97x` speedup over contiguous Ring Attention and `2.00x` over unmasked Ring with `5.55e-16` FP64 LSE parity and `10` Lean 4.36.0 proofs (`context-parallel-zigzag-ring/`).
- **Wave 77:** `[Empirical Note — Not Promising / Falsified]` Contiguous causal Ring (`46.7%–49.2%` bubble), unmasked full Ring (`2.00x` FLOP waste), and strided token sharding (`1.92x` tile-coalescing slowdown) are falsified (`context-parallel-zigzag-ring/`).
