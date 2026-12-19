# Ledger: Unified Multimodal Tokenizer-Free Backbone (`BLT × Mimi × ST-Submod-VLM`)
- **Directory:** `unified-multimodal-blt-mimi/`
- **Audit Section(s):** `Audit v2 Frontier #10` (`Sec 4.8 × 4.10.3 × 4.10.4`)
- **Verification Contract:** `python3 unified-multimodal-blt-mimi/verify.py && python3 -m pytest unified-multimodal-blt-mimi/` (`PASS`)
- **Last Updated:** Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`UniDyn-TokenFree KKT` (Guarded BLT + Mimi 12.5 Hz / Q=8 Depth + ST-Submod-VLM + Rev-Delta-Paging)** | `[PROMISING]` | Cuts global KV HBM **`5.70×–23.14×`**, FLOPs **`8.27×–41.59×`**, and TTFT **`8.23×–38.21×`** vs. `fixed_bpe_75hz_vit` across all 4 regimes while passing **all** modality fidelity floors (`100%` byte round-trip, `0%` UTF-8 breaks, `100%` transient OCR, `100%` Turn-2 BG recall, `0.00`-patch fast-pan blur, `96.0%` phoneme acc, `171.7 ms` audio M2E p95). | Exact lossless byte round-trip, `54.0×` audio KV ratio, `64.0×` Pre-LLM ViT offload ratio, and 8 pure Lean 4 `Init` theorems (`0 sorry`, `0` axioms) | Requires budget $B \ge l_t + l_a + l_v$ (verified feasible across all 4 regimes including `extreme_low_budget`: `768 + 240 + 240 = 1248 <= 1400`). |
| **`independent_per_modality_opt` (Static per-modality ratios, no KKT slack transfer)** | `[MIXED]` | Passes `base64_audio_stream` (`1,889` tok) and `fastpan_video_ocr_speech` (`1,444` tok) when slack exists, **but** fails `text_code` (audio drops `250 -> 202` tok, `93%` phoneme acc, `190.7 ms` M2E) and collapses on `extreme_low_budget` (`B=1,400`: audio `164` tok / `72%` phoneme acc, `274.6 ms` M2E; vision `204` tok / `61%` OCR). | Approximate (uniform scaling violates floors) | Lacks cross-modal dual-variable slack reallocation; uniform downscaling ignores hard semantic/OCR floors. |
| **`fixed_bpe_75hz_vit` (BPE-128K + flattened 75 Hz × 9 audio + unpruned ViT)** | `[NOT PROMISING]` | Consumes **`2,624.0–5,838.1 MiB`** KV HBM (`20,992–46,705` tokens), **`514,007–1,773,243 GFLOP`**, **`945.9–3,261.0 ms`** TTFT, and **`53,493–200,600 ms`** audio M2E queue blowup. | Exact analytical HBM/FLOP accounting | Flattened `75 Hz × 9` (`675 tok/s`) consumes `54.0×` more audio KV than Mimi `12.5 Hz` Depth and saturates H100 HBM bandwidth; unpruned ViT adds `2,304–9,216` tokens. |
| **`naive_unguarded_concat` (Global-threshold BLT + flattened 12.5 Hz × 8 + naive merge)** | `[NOT PROMISING]` | On `base64_audio_stream` (`H=3.46` bits), collapses to **`1.00` byte/patch** (`16,384` text tokens, `2,826.8 MiB` KV vs `293.8 MiB` for `UniDyn-TokenFree`); on `fastpan_video_ocr_speech`, induces **`4.21` patches** fast-pan blur and **`0.0%`** transient OCR survival. | Lossless text round-trip; severe compute/fidelity collapse | Unguarded entropy threshold fails on sustained high-entropy plateaus; naive cross-frame merging fuses shifted objects and erases 1-frame transient OCR. |
| **Fixed-stride byte patching (`P=6`) + uniform temporal frame subsampling (`s=4`)** | `[NOT PROMISING]` | Breaks **`53.1%`** of multilingual UTF-8 byte patches mid-codepoint (`UnicodeDecodeError`) at `P=6`; drops off-stride 1-frame transient OCR (`0.0%` survival). | Invalid per-patch UTF-8 | Ignores codepoint boundaries and temporal surprise spikes. |

## Reusable Verified Primitives (For Other Problems)
- **`JointKKTMultimodalAllocator` (Exact Water-Filling + Fidelity Floors)**: Solves $\max \sum_m w_m \log(1 + (n_m - l_m)/s_m)$ s.t. $\sum_m n_m \le B, l_m \le n_m \le u_m$ via exact bisection on dual multiplier $\lambda > 0$ with deterministic largest-remainder integer rounding (`unified-multimodal-blt-mimi/kkt_allocator.py:solve_kkt_budget`, feasibility iff machine-checked in `proofs.lean:fidelity_floors_feasible_iff`).
- **`UnifiedModalityCostModel` (BLT × Mimi × ST-Submod-VLM)**: Integrates guarded monotonic BLT patching (`min=3, max=16`, closed-form $\bar{P}^* = 4.34$ at 7B), exact `54.0×` Mimi `12.5 Hz / Q=8` Depth KV reduction, exact `64.0×` Pre-LLM ViT offload ratio, and `Rev-Delta-Paging` (`>9.0×` INT8 DRAM compression vs. raw ViT, `>576×` vs. full 32-layer KV) (`unified-multimodal-blt-mimi/modalities.py`).
- **`UniDynInitProofs` (8 Pure Lean 4 `Init` Theorems)**: Machine-checked additive budget conservation, `54×` audio KV ratio, `64×` Pre-LLM ViT offload ratio, strict KV dominance, guarded patch floor/cap bounds, and fidelity-floor feasibility (`unified-multimodal-blt-mimi/proofs.lean`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Naive unguarded concatenation (`naive_unguarded_concat`: global-threshold BLT $\theta_g = 1.80$ bits + flattened `12.5 Hz × 8` + naive cross-frame merge).
  - **`breaks_at`:** High-entropy `base64_audio_stream` ($H = 3.46$ bits/byte) collapses text patching to `1.00` byte/patch (`16,384` tokens, `2,826.8 MiB` KV, `9.62×` worse than `UniDyn-TokenFree`); `fastpan_video_ocr_speech` (shift `= 2` patches/frame) induces `4.21` patches coordinate blur and `0.0%` transient OCR survival.
  - **`salvage`:** Lossless byte re-concatenation holds; switching to monotonic-relative guarded BLT (`min=3, max=16`) + `ST-Submod-VLM` cures both regressions completely.
  - **`closeness`:** Viable only on low-entropy static-camera prose streams with zero transient OCR.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Fixed BPE-128K + flattened `75 Hz × 9` audio (`675 tok/s`) + unpruned ViT (`fixed_bpe_75hz_vit`).
  - **`breaks_at`:** Streaming multimodal contexts (`16–60 s` speech + `4–16` video frames): consumes `2,624.0–5,838.1 MiB` KV HBM (`20,992–46,705` tokens), `945.9–3,261.0 ms` TTFT, and `53,493–200,600 ms` audio M2E queue blowup (`54.0×` more audio KV than Mimi `12.5 Hz` Depth).
  - **`salvage`:** Preserves 100% raw information without dynamic selection overhead for short offline prompts.
  - **`closeness`:** Requires replacing flattened audio with a Depth Transformer (`12.5–25 Hz`) and pruning visual tokens via `ST-Submod-VLM`.

- **`kind`:** `gap`
  - **`strategy`:** Independent per-modality optimal budgeting with uniform scaling when $\sum_m n_m > B$ (`independent_per_modality_opt`).
  - **`breaks_at`:** Tight global token budgets (`extreme_low_budget`, $B = 1{,}400$): uniform scaling cuts audio to `164` tok (`5.47 Hz`, phoneme acc collapses to `72%`, M2E `274.6 ms`) and vision to `204` tok (`61%` transient OCR survival). Even on `text_code` ($B = 4{,}200$), audio drops to `202` tok (`93%` phoneme acc).
  - **`salvage`:** Uses the exact same guarded BLT, Mimi Depth, and `ST-Submod-VLM` encoders; works cleanly whenever $B$ exceeds the unscaled sum (e.g., `base64_audio_stream` at `1,889` tok).
  - **`closeness`:** Replace uniform scaling with `solve_kkt_budget` enforcing explicit modality fidelity floors $l_m$.

- **`kind`:** `counterexample`
  - **`strategy`:** Unconstrained KKT budget allocation without modality-specific fidelity floors ($l_m = 0$).
  - **`breaks_at`:** Extreme low-budget regimes with asymmetric utility weights ($w_v \gg w_t, w_a$): unconstrained water-filling drives text below the guarded patch cap ceiling ($n_t < \lceil N_{\text{bytes}} / 16 \rceil$) or audio below `8.0 Hz` semantic floor, breaking UTF-8/byte latency bounds or phoneme accuracy (`<90%`).
  - **`salvage`:** Interior stationarity $\frac{\partial F_m}{\partial n_m} = \lambda$ remains globally optimal once hard lower floors $l_m$ are restored.
  - **`closeness`:** Always enforce $l_t = \lceil N_{\text{bytes}} / P_{\max} \rceil$, $l_a = \lceil T_{\text{sec}} \cdot f_{\min} \rceil$, and $l_v = \lceil N_v \cdot r_{\text{ocr}} \rceil$.

- **`kind`:** `counterexample`
  - **`strategy`:** Fixed-stride byte patching (`P=6`) paired with uniform temporal frame subsampling (`s=4`).
  - **`breaks_at`:** Multilingual UTF-8 streams (`Devanagari + emoji`) break **`53.1%`** of byte patches mid-codepoint (`UnicodeDecodeError`), and off-stride 1-frame transient OCR needles drop to **`0.0%`** survival.
  - **`salvage`:** $O(1)$ uniform indexing with zero dynamic ragged-batch overhead.
  - **`closeness`:** Only viable on pure ASCII text with slow static scenes where events persist for $\ge s$ frames.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Replace analytical fidelity proxies with end-to-end trained adapter checkpoints (BLT byte encoder + Mimi 12.5 Hz + SigLIP-SO400M) on real audio-visual OCR benchmarks.
- [ ] Extend `solve_kkt_budget` to streaming sliding-window dual updates ($\lambda_t$) for online full-duplex video+speech+text sessions.
- [ ] Fuse `ST-Submod-VLM` surprise scoring and KKT water-filling into a single Triton/CUDA dispatch kernel (<0.3 ms overhead at `N = 36,864`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Audit v2 Frontier #10 (`BLT × Mimi × ST-Submod-VLM`):** `[Empirical + Formally Verified Note — Promising]` Unifying guarded monotonic BLT (`min=3, max=16`, $\bar{P}^*=4.34$), causal Mimi `12.5 Hz / Q=8` Depth (`54.0×` audio KV cut), and `ST-Submod-VLM` + `Rev-Delta-Paging` (`>9.0×` INT8 DRAM cut vs. raw ViT) under a joint KKT water-filling allocator (`UniDyn-TokenFree`) passes **all** modality fidelity floors across `text_code`, `base64_audio_stream`, `fastpan_video_ocr_speech`, and `extreme_low_budget` (`B=1,400`), achieving **`5.70×–23.14×`** lower KV HBM and **`8.27×–41.59×`** fewer FLOPs than fixed BPE-128K + `75 Hz × 9` + unpruned ViT, backed by 8 pure Lean 4 `Init` theorems (`unified-multimodal-blt-mimi/proofs.lean`, `0 sorry`, `0` axioms).
