# Ledger: NaViT Native-Resolution Patch Packing & Block-Diagonal Attention
- **Directory:** `vit-native-res-pack-seq-attn/`
- **Audit Section(s):** `Wave 79 — NaViT Native-Resolution Aspect-Preserving Patch Packing & Block-Diagonal Attention`
- **Verification Contract:** `python3 vit-native-res-pack-seq-attn/verify.py` (`PASS`), `/usr/bin/lean vit-native-res-pack-seq-attn/proofs.lean` (`PASS`), `pytest -q vit-native-res-pack-seq-attn/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 79 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`NaViT-FFD-BlockDiagAttn`** | `[PROMISING]` | Cuts quadratic attention FLOPs by `57.8–58.4%` vs max-seq padded batching with `5.93e-15` FP64 L2 parity and `3.7–7.5%` packing pad waste. | Exact (`<1e-13` FP64) | FFD can co-locate two large images in one pack, creating quadratic straggler skew |
| **`NaViT-QuadBalanced-Pack`** | `[PROMISING]` | Matches `57.8–58.4%` FLOPs reduction and `5.93e-15` parity while minimizing max per-pack $\sum n_i^2$ (straggler ratio `1.11–1.26`; `1.88x` lower on bimodal batches). | Exact (`<1e-13` FP64) | Requires batch lookahead over microbatch window |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact $2ab$ savings, `>74%` padded waste, and `>1.88x` straggler reduction. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `FixedPad-MaxSeq-Batch`** | `[NOT PROMISING]` | `0%` FLOPs reduction; wastes `>57%` of attention FLOPs on padding or causes `>=2.0x` aspect distortion. | Exact baseline | Quadratic cost scales with $N_{\max}^2$ regardless of median image size |
| **Dead End D2: `Unmasked-Concat-Pack`** | `[NOT PROMISING]` | Cross-image attention leakage causes `L2 = 8.65–9.44` error vs exact per-image attention. | Lossy (unbounded) | Softmax mixes keys/values across unrelated images |
| **Dead End D3: `NaiveFIFO-OnlinePack`** | `[NOT PROMISING]` | Online Next-Fit packing leaves `13.3–34.2%` padding fragmentation (`2x–7x` more waste than FFD). | Exact (`<1e-13`) | Interleaved large/small images force premature pack flushes |

## Reusable Verified Primitives (For Other Problems)
- **`pack_quad_balanced` + `run_packed_attention`** (`vit-native-res-pack-seq-attn/simulator.py`): Minimum-pack quadratic-work load balancer + exact block-diagonal attention mask builder.
- **Lean 4.36.0 Block-Diagonal Theorems (`vit-native-res-pack-seq-attn/proofs.lean`)**: 10 zero-dependency theorems (`two_seq_block_diag_exact_savings`, `heterogeneous_padded_wastes_over_74pct`, `quad_balanced_pack_reduces_straggler`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Concatenate native-resolution patch sequences into fixed-length packs without block-diagonal attention masks.
  - **`breaks_at`:** Any pack containing `>= 2` non-empty images exposes `2ab > 0` cross-image attention entries (proven in `unmasked_concat_leakage_positive`), producing `L2 = 8.65–9.44` representation corruption.
  - **`salvage`:** Sequence concatenation and `cu_seqlens` packing remain valid once paired with block-diagonal masking.
  - **`closeness`:** Enable exact block-diagonal `cu_seqlens` masking (`NaViT-FFD-BlockDiagAttn`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Pack variable-resolution images online in FIFO arrival order (Next-Fit) to avoid batch sorting.
  - **`breaks_at`:** Interleaved large (`384–576` patches) and medium (`256` patches) images at pack capacity `768` trigger premature pack flushes, inflating padding waste to `13.3–34.2%` (`2x–7x` worse than FFD).
  - **`salvage`:** Online streaming works if buffered over a small sorting window (`W >= 16` images).
  - **`closeness`:** Buffer `16–32` images and apply `NaViT-QuadBalanced-Pack`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `NaViT-QuadBalanced-Pack` with `FastV-SpatialAnchor-Budgeted` (`vlm-visual-token-pruning-fastv/`) for native-res VLM prefill.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 79 (NaViT Native-Res Patch Packing):** `[Empirical Note — Promising]` `NaViT-FFD-BlockDiagAttn` and `NaViT-QuadBalanced-Pack` cut quadratic attention FLOPs by `57.8–58.4%` with `5.93e-15` FP64 parity, `1.0x` aspect distortion, up to `1.88x` lower per-pack straggler skew, and `10` Lean 4.36.0 proofs (`vit-native-res-pack-seq-attn/`).
- **Wave 79:** `[Empirical Note — Not Promising / Falsified]` Unmasked sequence concatenation (`L2 = 8.65–9.44` leakage), fixed max-seq padding (`0%` reduction), and online FIFO packing (`13.3–34.2%` pad waste) are falsified (`vit-native-res-pack-seq-attn/`).
