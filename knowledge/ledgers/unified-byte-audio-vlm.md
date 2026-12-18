# Ledger: Unified Byte-Latent + Modality-Unified Tokenizer-Free Architectures (`BLT × Mimi × ST-Submod-VLM`)
- **Directory:** `unified-byte-audio-vlm/`
- **Audit Section(s):** `Section 4.10.5` (Wave 16 — 2027+ Frontier #10)
- **Verification Contract:** `/usr/bin/lean unified-byte-audio-vlm/proofs.lean && python3 unified-byte-audio-vlm/verify.py && pytest -q unified-byte-audio-vlm/` (`PASS`)
- **Last Updated:** Wave 16 Extension Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`OmniPatch-Router` + `Causal-CrossModal-Paging`** (`omni_patch_router`) | `[PROMISING]` | **7.54×–8.26× fewer FLOPs/s** (`2.07–2.14` vs `16.15–17.65 TFLOP/s`), **8.10×–8.94× lower KV growth** (`1,036–1,068` vs `8,653–9,457 MiB/min`), **11.27× lower peak HBM** (`256.0` vs `2,884.3 MiB` at 20s), duplex **p95 = `174.0–175.3 ms`** (`<200 ms` SLA, `0.0%` violations), **100.0% Turn-1 OCR**, **100.0% Turn-2 BG** (`0.75 ms` PCIe Gen5 rehydration, `509×–525×` host DRAM cut), **`0.840 bpb`** (`ppl 1.790` vs `0.940 bpb` static BPE). | Exact byte round-trip (`0` mismatches) & 8 Lean 4.36.0 core invariants; approximate visual pruning (`R=5%`) with exact lossless host recovery. | Requires `12.5 Hz` split semantic-acoustic audio + guarded `P_min >= 3` byte patching + `B_tick = 40` token cap; breaks if `T_fixed + T_depth + B_tick * c_tok > 200 ms` (e.g., WAN RTT > `85 ms`). |
| `Static-BPE-FixedViT-50Hz` (`static_bpe_fixed_vit_50hz`) | `[NOT PROMISING]` | `16.15–17.65 TFLOP/s`, `8,653–9,457 MiB/min` KV, `max 620–654 tok/tick`, **duplex p95 = `562.9–1,103.4 ms`** (`70.4%–85.2%` SLA violations), `0.940 bpb`. | Exact byte round-trip (`0` mismatches), unpruned ViT. | 50 Hz × 8 unsplit audio (`32 tok/tick`) + 576-patch ViT spikes saturate shared causal backbone and cause unbounded queueing. |
| `Unguarded-Global-Pruning` (`unguarded_global_pruning`) | `[NOT PROMISING]` | Cuts FLOPs to `1.56–1.58 TFLOP/s` and passes latency (`p95 = 172.1–173.6 ms`), but **starves transient OCR to `10.0%`**, **collapses Turn-2 BG to `0.0%`**, and **degrades byte bpb to `1.448–1.520`** (`ppl 2.73–2.87`). | Lossy (drops code bytes and OCR patches). | Uniform global token budget without modality floors lets 576-patch visual frames starve code bytes and uniform spatial subsampling drops OCR. |
| `Unguarded-BLT-Duplex` (`unguarded_blt_duplex`) | `[NOT PROMISING]` | On high-entropy base64/hex bursts, collapses to **`1.49 B/patch`** (`max 121 tok/tick`), spiking **duplex p95 to `211.5 ms`** (`max 239.4 ms`, `11.2%` SLA violations) and inflating FLOPs by `2.74×` (`5.859` vs `2.136 TFLOP/s`) and KV by `2.88×`. | Exact byte round-trip (`0` mismatches). | Fails whenever high-entropy byte streams (`H > 5.5 bits/byte`) exceed `~64 B` inside an `80 ms` duplex audio tick without `P_min` and `k_t_max` guards. |
| `NonCausal-Batch-Pooled` (`noncausal_batch_pooled`) | `[NOT PROMISING]` | Matches `OmniPatch-Router` FLOPs (`2.07–2.14 TFLOP/s`), OCR (`100%`), and Turn-2 BG (`100%`), but **breaks `<200 ms` duplex SLA at `p95 = 494.2–495.3 ms`** (`100%` violations). | Exact byte round-trip. | 4-tick (`320 ms`) non-causal pooling lookahead exceeds the entire `200 ms` mouth-to-ear budget before compute even starts. |
| `Irreversible-Visual-Drop` (`irreversible_visual_drop`) | `[NOT PROMISING]` | Matches `OmniPatch-Router` on Turn-1 OCR (`100.0%`) and duplex p95 (`174.2–175.3 ms`), but **collapses Turn-2 screen-share background recall to `0.0%`**. | Lossy (permanent visual eviction). | Unusable for multi-turn agentic screen-share workflows without `Rev-Delta-Paging` host offload. |

## Reusable Verified Primitives (For Other Problems)
- **`OmniPatch-Router` 3-Tier Causal Tick Allocator (`unified-byte-audio-vlm/algorithms.py`, `proofs.lean`)**: Hierarchical budget conservation (`k_a` audio floor + `k_t <= min(k_t_max, B_tick - k_a)` guarded byte patches + `k_v <= B_tick - k_a - k_t` causal visual tokens) with machine-checked Lean 4 theorems `duplex_audio_sla_invariant` and `cross_modal_flop_kv_conservation`.
- **`BLT-Guarded` Monotonic Patch-Count Bound (`unified-byte-audio-vlm/algorithms.py`, `proofs.lean`)**: Enforcing `P_min >= 3` bytes per full patch guarantees `patches.length <= L / P_min` (`guarded_patch_count_upper_bound`), eliminating `1-byte` high-entropy jitter bursts while preserving `0` round-trip byte mismatches.
- **`Causal-CrossModal-Paging` (`unified-byte-audio-vlm/algorithms.py`, `proofs.lean`)**: Partitioned HBM KV ceiling with modality-protected floors (`hbm_modality_floor_non_starvation`), OCR eviction-immunity pinning (`reversible_ocr_retention_invariant`), and GOP-16 INT8 `Rev-Delta-Paging` host offload (`rev_delta_cross_modal_host_ram_bound`, `>= 576×` host-RAM reduction vs. full 32-layer KV offload).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Uniform global token budget across modalities (`unguarded_global_pruning`) allocating a shared `30 tok/tick` budget proportionally without modality floors or OCR pinning.
  - **`breaks_at`:** Any tick where a `24×24` (`576`-patch) visual frame co-arrives with code bytes: proportional sharing drops `>85%` of code patches (`bpb` spikes from `0.840` to `1.448–1.520`), and uniform spatial pruning drops `90.0%` of transient 1-frame OCR patches (`10.0%` recall).
  - **`salvage`:** The global `B_tick` ceiling itself is necessary for latency control; replacing proportional sharing with `OmniPatch-Router`'s 3-tier modality floors + OCR pinning recovers `100.0%` OCR and `0.840 bpb`.
  - **`closeness`:** Only viable on single-modality streams or static scenes without transient OCR or interleaved high-entropy code.

- **`kind`:** `counterexample`
  - **`strategy`:** Unguarded global-entropy BLT byte patching (`unguarded_blt_duplex`) paired with Mimi `12.5 Hz` duplex audio.
  - **`breaks_at`:** High-entropy bursts (`H = 5.6–7.6 bits/byte`, `76–96 B/tick`, e.g., base64/SHA-256/minified JSON logs) collapse mean patch size to `1.49 B/patch`, emitting `k_t >= 64` (up to `121` total tokens) in one `80 ms` tick and pushing duplex p95 to `211.5 ms` (`max 239.4 ms`, Lean Theorem `unguarded_burst_breaks_sla`).
  - **`salvage`:** Entropy-guided patching remains optimal on prose/code (`0.840 bpb`); adding `P_min = 3` guard + `k_t_max = 12` tick cap with lossless backpressure completely eliminates SLA violations (`p95 = 175.3 ms`).
  - **`closeness`:** Works only on low-entropy English prose/code streams without base64/hex/compressed bursts, or offline non-duplex batch serving.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Flattened unsplit `50 Hz × 8` audio RVQ + fixed unpruned ViT + static BPE (`static_bpe_fixed_vit_50hz`) on a shared 7B GQA causal backbone.
  - **`breaks_at`:** `50 Hz × 8` audio emits `32 tok/tick` (`32×` Mimi `12.5 Hz`, `80%` of a `40-tok/tick` SLA budget; Lean Theorem `audio_50hz_unsplit_flop_dominance`), and unpruned ViT emits `576 tok/frame`, causing `max 620–654 tok/tick`, `16.15–17.65 TFLOP/s`, `8.65–9.46 GiB/min` KV, and `562.9–1,103.4 ms` duplex p95 latency.
  - **`salvage`:** Exact byte/visual fidelity; must be replaced by Mimi `12.5 Hz` Split Temporal+Depth and reversible `ST-Submod-VLM`.
  - **`closeness`:** Requires `>8×` faster HBM/compute per token (`<0.06 ms/tok`) or decoupled non-shared modality backbones to meet `<200 ms` SLA.

- **`kind`:** `known_barrier`
  - **`strategy`:** Non-causal 4-frame (`320 ms`) batch-pooled multimodal fusion (`noncausal_batch_pooled`).
  - **`breaks_at`:** Algorithmic lookahead of `320 ms` + `156 ms` fixed transport/framing floor = `476 ms` minimum before backbone compute (`p95 = 494.2–495.3 ms`), unconditionally violating the `200 ms` duplex SLA.
  - **`salvage`:** Useful only for offline video summarization / post-hoc transcription where latency SLA is `>1 s`.
  - **`closeness`:** Cannot satisfy `<200 ms` full-duplex conversation unless lookahead is reduced to `0 ms` (strictly causal).

- **`kind`:** `gap`
  - **`strategy`:** Irreversible visual token dropping (`irreversible_visual_drop`) without host-DRAM `Rev-Delta-Paging`.
  - **`breaks_at`:** At `R = 5%` visual retention (`29/576` patches), any Turn-2 query targeting unkept background UI regions suffers `0.0%` recall.
  - **`salvage`:** Turn-1 transient OCR (`100.0%`) and duplex latency (`174.2–175.3 ms`) are preserved; attaching `Causal-CrossModal-Paging` (`1.5–3.0 MiB` host DRAM, `0.75 ms` PCIe Gen5 rehydration) restores `100.0%` Turn-2 recall with zero SLA penalty.
  - **`closeness`:** Acceptable only for strictly single-turn captioning/OCR pipelines with no follow-up visual queries.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `OmniPatch-Router` to multi-tenant batched duplex serving (`B = 8..32` concurrent voice+screen-share streams) with cross-user HBM floor arbitration.
- [ ] Integrate speculative Mimi acoustic codebook drafting inside the Depth Transformer to cut `T_depth` from `4.0 ms` to `<2.0 ms`, expanding `B_tick` slack on higher-RTT WAN links (`>65 ms`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.10.5 (Frontier #10):** `[Empirical Note — Promising]` `OmniPatch-Router` + `Causal-CrossModal-Paging` (`unified-byte-audio-vlm/`) unifies `BLT-Guarded` byte patching, `Mimi 12.5 Hz` duplex audio, and reversible `ST-Submod-VLM` inside a single 7B-class GQA backbone, cutting FLOPs/s by `7.54×–8.26×` and KV growth by `8.10×–8.94×` vs. static BPE+FixedViT+50Hz while preserving `<200 ms` duplex audio SLA (`p95 = 174.0–175.3 ms`, `0.0%` violations), `100.0%` Turn-1 OCR, `100.0%` Turn-2 background recall (`0.75 ms` rehydration), and `0.840 bpb` (8 Lean 4.36.0 core invariants verified).
- **Section 4.10.5 (Frontier #10):** `[Empirical Note — Not Promising / Falsified]` Uniform global cross-modal token budgets (`10%` OCR, `1.45–1.52 bpb`), unguarded BLT patching on high-entropy bursts (`1.49 B/patch`, `p95 = 211.5 ms` SLA break), unsplit `50 Hz × 8` audio RVQ (`32×` token blowup, `p95 = 563–1,103 ms`), non-causal batch pooling (`p95 = 495 ms`), and irreversible visual dropping (`0.0%` Turn-2 recall) are all empirically and formally falsified.
