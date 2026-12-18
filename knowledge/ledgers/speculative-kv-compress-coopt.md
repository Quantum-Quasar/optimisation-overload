# Ledger: Joint Speculative Decoding + Dynamic KV-Cache Compression Co-Optimization
- **Directory:** `speculative-kv-compress-coopt/`
- **Audit Section(s):** `Section 4.2 + Section 4.4 (Wave 17 Extension Loop 3/5)`
- **Verification Contract:** `python3 speculative-kv-compress-coopt/verify.py` (`PASS`)
- **Last Updated:** Wave 17 Extension Loop 3/5 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `ExactSync-SpecKV + BitPlane-DualView KV` (Asymmetric Draft-Compressed / Target-Exact Rejection Sampling + KL-Guided `(r*, b*, gamma*)` + Shared-Page Bitplane Zero-Copy KV) | `[PROMISING]` | Achieves `1.976x–2.486x` exact speedup over Autoregressive (`1.903x–2.331x` on NIAH) and `+30.4%` to `+49.33%` over `SpecDecode-Uncompressed` at `B=64` (`1.977x` vs `1.324x` at `B=64, L=128K`); cuts per-token HBM KV bandwidth `49.3%–54.2%` (`B>=8, L>=32K`); cuts `B=64, L=128K` HBM footprint to `488.4 GB` (`FITS` 576 GB Rubin-2027 TP=2, saving `146.8–1,381.6 GB`); auto-widens `r*=0.35 -> 0.50` on NIAH (`100%` needle recall) | Exact (`TVD <= 2.446e-16`, `H=3 V=4` joint `8.388e-17`, 50K MC `p=0.1987`) | Requires target verification against exact un-evicted KV, coalesced MSB+LSB bitplane layout (`3.125%` Quest metadata), and Pinsker-gated `(r*, gamma*)` |
| `SpecDecode-Uncompressed` (Standard Speculative Decoding, `r=1.0`, `gamma=5`, Duplicated KV) | `[MIXED]` | Maintains exact parity (`TVD < 1e-15`) and `2.035x–2.471x` speedup at `B=1`, but degrades to `1.324x` AR at `B=64, L=128K` (`-33.0%` slower than `ExactSync-SpecKV`) while OOMing 576 GB Rubin-2027 TP=2 (`635.2 GB` even with 70% prefix sharing) | Exact (`TVD < 1e-15`) | Draft step reads full uncompressed KV `gamma` times per round and duplicates draft+target KV in HBM |
| `Lossy-Target-Verify` (Target Verifying Against Evicted H2O / StreamingLLM KV) | `[NOT PROMISING]` | Permanently breaks exact target distribution parity: NIAH output TVD explodes to `0.9575–0.9728` (vs `2.446e-16` for `ExactSync-SpecKV`) and needle recall collapses `100% -> 9.4%` across `L=8K–128K` | Lossy (`TVD = 0.96–0.97`, fails exactness) | Rejection sampling reproduces the verification distribution `p_tilde`, NOT true `p_target`, whenever needle keys are evicted |
| `OverAggressive-DraftKV-10%` (Fixed 10%-Budget 2-Bit Draft KV at Long Context) | `[NOT PROMISING]` | On NIAH at `L=32K–128K`, high `KL(q_0 || q_r)` collapses acceptance rate `alpha` to `0.060–0.096` (below `alpha*_lat`), regressing throughput below plain Autoregressive decoding (`0.719x–0.928x` AR across `B=1..64`) | Exact (`TVD < 1e-15`, but regresses latency) | Violates Pinsker acceptance floor and speculative-vs-AR break-even `E[tau] * T_ar > T_round` |
| `Duplicated-DraftTarget-KV` (Separate Full Draft and Target KV Caches) | `[NOT PROMISING]` | Blows up HBM footprint at `B=64, L=128K` to `635.2 GB` (with 70% prefix sharing) and `1,870.0 GB` (without prefix sharing), OOMing 576 GB Rubin-2027 TP=2 by `1.10x–3.25x` | Exact (`TVD < 1e-15`) | Stores redundant draft KV (`+40%` KV overhead) and duplicates shared prefixes `B` times |
| `Fixed-Gamma8-SpecDecode` (Static Draft Length `gamma=8` at High Batch + Long Context) | `[NOT PROMISING]` | At `B=64, L=128K`, degrades throughput to `1.137x` AR (`-42.5%` vs `ExactSync-SpecKV` `1.977x` on Standard; `-40.3%` vs `1.903x` on NIAH) | Exact (`TVD < 1e-15`) | Crosses attention/FFN compute cliff while paying `8x` sequential draft KV reads as `E[tau]` saturates |

## Reusable Verified Primitives (For Other Problems)
- **Asymmetric Draft-Compressed / Target-Exact Rejection Exactness (`TVD = 0`)**: Machine-checked in `speculative-kv-compress-coopt/proofs.lean` (`asymmetric_rejection_sampling_exact_pointwise`, `asymmetric_rejection_sampling_exact_distribution`) and implemented in `core_exactness.py:exact_rejection_output_dist`. Proves arbitrary lossy compression on the draft path never corrupts target distribution parity as long as target verification uses exact KV.
- **TVD Triangle & Pinsker Contraction Acceptance-Rate Floor (`alpha(r) >= alpha_0 - TVD(q_0, q_r) >= alpha_0 - sqrt(0.5 * KL(q_0 || q_r))`)**: Machine-checked in `speculative-kv-compress-coopt/proofs.lean` (`acceptance_rate_tvd_triangle_lower_bound`, `pinsker_tvd_contraction_lower_bound`) and verified with `0/64` violations in `core_exactness.py`. Reusable for any quantized, pruned, or early-exit draft model.
- **Draft-Compression & Speculative Break-Even Inequalities (`E_r*(T_0 - T_r) > (E_0 - E_r)*T_r` and `E_tau * T_ar > T_round`)**: Machine-checked in `proofs.lean` (`draft_compression_breakeven_inequality`, `speculative_vs_autoregressive_breakeven`) and used by `algorithms.py:ExactSyncSpecKVController`.
- **Shared-Page `BitPlane-DualView` Zero-Copy KV Layout (`delta_M = B*M_draft + (B-1)*M_prefix - M_meta > 0`)**: Machine-checked in `proofs.lean` (`zerocopy_dualview_hbm_capacity_savings`, `bitplane_draft_bandwidth_reduction`) and modeled in `algorithms.py:compute_hbm_footprint_gb`. Enables coarse 4-bit MSB draft reads over the exact same physical pages used for bit-exact FP8 target verification.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Target model verifying speculative drafts against permanently evicted H2O / StreamingLLM KV cache to save target verification bandwidth.
  - **`breaks_at`:** Any long-context retrieval or Needle-in-a-Haystack (NIAH) query (`L=8K–128K`) where mid-context needle keys are evicted before query arrival: output TVD jumps from `2.446e-16` to `0.9575–0.9728` and needle recall collapses `100% -> 9.4%`.
  - **`salvage`:** Aggressive sparse/quantized KV compression remains completely exact when restricted strictly to the **draft** model while the target verifies against exact KV.
  - **`closeness`:** Works only on purely local/recency-only distributions where evicted keys carry zero attention mass; universally fixed by `ExactSync-SpecKV` asymmetric verification.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Fixed aggressive 10%-budget 2-bit draft KV (`r=0.10, b=2`) across all contexts and workloads.
  - **`breaks_at`:** Long-context NIAH (`L >= 32K`): 2-bit key bounding-box distortion drops needle salience, collapsing acceptance rate `alpha` to `0.060–0.096` (below latency break-even `alpha*_lat`) and regressing throughput to `0.719x–0.928x` of plain Autoregressive decoding across `B=1..64`.
  - **`salvage`:** Moderate 4-bit BitPlane + `35–50%` Quest page budgets preserve high `alpha` (`0.679–0.774`) while still cutting draft KV reads `4x–5.7x`.
  - **`closeness`:** Revived by `ExactSync-SpecKV`'s online KL-guided controller, which detects high KL on NIAH and automatically widens `r*` (`0.35 -> 0.50`, `b*=4`), sustaining `1.903x` exact speedup.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Allocating separate full draft and target KV caches in HBM (`Duplicated-DraftTarget-KV`).
  - **`breaks_at`:** High-batch long-context serving (`B=64, L=128K` on 576 GB Rubin-2027 TP=2): HBM footprint hits `635.2 GB` even with 70% prefix sharing (`1.10x` OOM) and `1,870.0 GB` without prefix sharing (`3.25x` OOM).
  - **`salvage`:** Paged KV memory management and shared-prefix deduplication remain essential building blocks.
  - **`closeness`:** Only fits at small batch (`B <= 32`) or short context (`L <= 32K`); eliminated by `BitPlane-DualView KV` (`488.4 GB`, `87.6 GB` headroom at `B=64, L=128K`).

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Static speculative draft length `gamma = 8` across all batch sizes and context lengths (`Fixed-Gamma8-SpecDecode`).
  - **`breaks_at`:** High batch + long context (`B=32–64, L=32K–128K`): target verification of `gamma+1=9` tokens crosses the FlashDecoding attention/FFN compute cliff while `8x` sequential draft KV reads dominate round time, degrading throughput to `1.137x` AR (`-42.5%` vs `ExactSync-SpecKV` `1.977x` on Standard; `-40.3%` on NIAH).
  - **`salvage`:** Long draft lengths (`gamma = 5–6`) remain optimal at low batch (`B=1`) and short context (`L=8K`).
  - **`closeness`:** Resolved by `ExactSync-SpecKV`'s adaptive `gamma*(L, B)` shrinking `gamma*` from `6` (`B=1, L=8K`) down to `4` (or `0` AR fallback if break-even fails) at `B=64, L=128K`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `ExactSync-SpecKV + BitPlane-DualView KV` with tree-structured EAGLE-3 drafting (`speculative-tree-medusa-eagle`) to push `B=1..8` long-context speedups beyond `3.5x` while preserving `TVD < 1e-15`.
- [ ] Extend `BitPlane-DualView KV` across CXL 3.1 coherent memory pools (`cxl3-learned-kv-fabric`) so 4-bit MSB coarse planes stay HBM-resident while 4-bit LSB refinement planes stream asynchronously from NVLink-C2C/CXL 3.1 during target verification.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.2 + Section 4.4 (Wave 17):** `[Empirical Note — Promising]` Composing `ExactSync-SpecKV` (asymmetric draft-compressed / target-exact rejection sampling with online KL-guided `(r*, b*, gamma*)` controller) with `BitPlane-DualView KV` (shared-page zero-copy prefix cache + 4-bit MSB coarse draft / bit-exact FP8 target layout) preserves exact target distribution parity (`max TVD = 2.446e-16`, `100%` NIAH recall, `0/64` TVD/Pinsker bound violations, 10 pure Lean 4.36.0 core theorems verified with `0 sorry`) while delivering `1.976x–2.486x` exact speedup over AR (`+49.33%` over uncompressed speculative decoding at `B=64, L=128K`), `-49.6%` HBM KV bandwidth, and `488.4 GB` HBM footprint (fitting 576 GB Rubin-2027 TP=2 where duplicated KV OOMs at `635.2–1,870.0 GB`).
- **Section 4.2 + Section 4.4 (Wave 17):** `[Empirical Note — Not Promising / Falsified]` Four speculative+KV co-optimization dead ends falsified: target verifying against evicted H2O/StreamingLLM KV (`TVD = 0.9575–0.9728`, `9.4%` NIAH recall), fixed 10%-budget 2-bit draft KV (`alpha = 0.060–0.096`, regressing to `0.719x–0.928x` AR on NIAH), duplicated draft+target KV (`635.2–1,870.0 GB` OOM at `B=64, L=128K`), and static `gamma=8` (`-40.3%` to `-42.5%` throughput cliff at `B=64, L=128K`).
