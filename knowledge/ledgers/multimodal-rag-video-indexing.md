# Ledger: Multimodal Long-Video (10-Hour+) Hierarchical Spatio-Temporal Indexing & Late-Interaction Retrieval
- **Directory:** `multimodal-rag-video-indexing/`
- **Audit Section(s):** `Section 4.10.4`
- **Verification Contract:** `python3 multimodal-rag-video-indexing/verify.py` (`PASS`)
- **Last Updated:** Wave 20 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`HierVideo-MUVERA-RaBitQ`** (3-Tier Dual-Channel Shot+OCR Anchor + Salience-Anchored 2-Bit RaBitQ-FDE + Exact INT8 MaxSim Rerank) | `[PROMISING]` | **99.50% Recall@10** (`MRR@10=0.9950`, `100.0%` 2s OCR needle capture, `36.0x` temporal compression) empirically; at 10h @ 2 FPS (`72,000` frames, `P=1024`), **`119.87 MB`** total RAM (`1.90 MB` L3-resident Tier-1 FDE) = **`314.9x`** compression vs $D=128$ FP32 (`157.5x` vs FP16, `1259.7x` vs $D=512$ FP32; `79.7x` even with all 1024 patches INT8) at **`4.53 ms`** query latency (`<15 ms` target). | Approximate Stage-1 + Exact MaxSim Stage-2 (INT8 patch cos `>0.999`; 8 Lean 4.36.0 theorems certified) | Breaks if continuous high-motion camera cuts exceed `K > 14,000` keyframes/10h (eroding temporal compression below `50x`) or if `M` rerank pool is smaller than Stage-1 FDE noise rank. |
| **`PS-Anchor + CertMaxSim`** (Dual-Channel Patch-Surprise Anchor + 4-Bit RaBitQ-FDE + Affine-Calibrated Early-Exit MaxSim) | `[PROMISING]` | **100.00% Recall@10** (`MRR@10=1.0000`) while cutting Stage-2 reranks from `48.0` to `41.8`/query; **Salience-Anchored FDE** beats uniform-patch FDE by **`+6.00 pp`** at tight `M=16` (`97.50%` vs `91.50%`, 5-seed; **`+6.25 pp`** over 10 seeds: `98.00%` vs `91.75%`). | Certified Stage-1 $\to$ Stage-2 recall preservation under gap $> 2\varepsilon$ (Lean 4) | Requires `min_rerank >= 16` to calibrate affine FDE$\to$MaxSim residual variance reliably; setting `safety_sigma < 1.0` risks premature early-exit on high-variance queries. |
| **Uniform 0.1 FPS Subsampling** (`uniform_0.1fps_subsample`) | `[NOT PROMISING]` | **24.00% Recall@10** (5-seed) / **20.50% Recall@10** (10-seed, `79.50%` miss rate) even with exact oracle MaxSim on sampled frames; Lean 4 proves `>=80.0%` analytical miss lower bound for 2s needles. | Exact on sampled frames, catastrophically lossy temporally | Violates Nyquist/event-duration coverage whenever needle duration $d < \Delta t = 1/\text{fps}$ ($2\text{ s} < 10\text{ s}$). |
| **Single Mean-Pooled Clip Embedding** (`single_mean_pool_clip`) | `[NOT PROMISING]` | **10.50% Recall@10** (`MRR@10=0.0405`, `<15%` failure threshold) on 2s small-region OCR needles despite 100% temporal clip coverage. | Lossy single-vector pooling | Mean pooling dilutes a $16/1024$ patch OCR needle by `64x` spatially (`320x` across a 10s clip), drowning signal in background variance (Lean 4). |
| **Unquantized Per-Patch ColPali Late-Interaction** (`unquantized_colpali_raw`) | `[NOT PROMISING]` | **`150.99 GB`** RAM at $D=512$ FP32 / $D=1024$ FP16 (`>100 GB` wall) and **`37.75 GB`** raw / **`56.62 GB`** (+HNSW) at $D=128$ FP32 for 10h @ 2 FPS, with **`9,437.2 ms`** brute-force scan latency. | Exact MaxSim oracle (`100.00%` Recall@10) | Infeasible RAM and latency wall (`>600x` over `15 ms` target) for multi-hour video archives (`>20M-73M` visual patch tokens). |
| **Naive Global Frame-Diff Deduplication** (`naive_global_frame_diff`) | `[NOT PROMISING]` | **13.00% Recall@10** (`13.0%` needle capture rate; drops `87.0%` of 2s small-region OCR needles) at $\tau_{\text{global}} = 0.08$. | Lossy keyframe filter | Global frame diff scales as $O(\rho)$ where $\rho \approx 2\text{–}3\%$ OCR area, falling below background jitter threshold (Lean 4 SNR separation). |

## Reusable Verified Primitives (For Other Problems)
- **`Dual-Channel Macro-Scene + Micro-Patch-Surprise Trigger`** (`multimodal-rag-video-indexing/src/indexing.py:extract_keyframes_dual_channel`, Lean 4 `global_frame_diff_misses_small_ocr_vs_max_patch`): Area-invariant $O(1/\rho)$ SNR boost for detecting brief localized visual/OCR events inside stationary video streams without inflating keyframe counts (`100.0%` capture, `36x` temporal reduction).
- **`Salience-Anchored MUVERA FDE + RaBitQ`** (`multimodal-rag-video-indexing/src/indexing.py:HierVideoMuveraRaBitQIndex`, Lean 4 `hier_video_muvera_rabitq_compression_ge_50x`): Constructs MUVERA FDE exclusively over Tier-0 salient/surprise patches before RaBitQ orthogonal quantization, preventing SimHash bucket averaging from diluting small OCR needles (`+6.00–6.25 pp` Recall@10 at tight rerank budgets) while fitting 10 hours of video into `1.90 MB` L3-resident RAM.
- **`Certified Stage-1 -> Stage-2 Recall Preservation Lemma`** (`multimodal-rag-video-indexing/proofs.lean:fde_rabitq_rerank_recall_preservation` & `maxsim_exact_under_argmax_preservation`): Pure Lean 4.36.0 core proof templates reusable across any two-stage approximate-retrieve + exact-MaxSim-rerank pipeline.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Uniform temporal subsampling at `0.1 FPS` (`1` frame every `10 s`) followed by exact ColPali MaxSim on retained frames.
  - **`breaks_at`:** Any transient visual/OCR event with duration $d < \Delta t = 10\text{ s}$; specifically for $d = 2\text{ s}$, exact Nyquist/coverage miss rate is $1 - d/\Delta t = 80.0\%$ (empirically `76.0%–79.5%` missed, `20.5%–24.0%` Recall@10 ceiling).
  - **`salvage`:** Exact `nyquist_uniform_subsample_miss_lower_bound` Lean 4 theorem; uniform stride remains usable solely as a max-gap heartbeat (`max_gap = 120` frames) inside event-triggered ingestion.
  - **`closeness`:** Works only when target events persist for $\ge 10\text{ s}$ (long static slides or whole-scene queries where $d \ge \Delta t$).

- **`kind`:** `counterexample`
  - **`strategy`:** Single mean-pooled dense vector per 10-second video clip (`SingleMeanPoolClipIndex`) scored via cosine similarity against a mean-pooled query vector.
  - **`breaks_at`:** Localized OCR/object needles occupying fractional patch area $\rho \le 0.05$ (`2/64 = 3.1%` or `16/1024 = 1.56%`): spatial + temporal averaging dilutes needle inner product by $64\times\text{–}320\times$ (`mean_pool_needle_dilution_bound`), collapsing Recall@10 to `10.50%` (`<15%`).
  - **`salvage`:** Fast single-vector scan architecture; salvaged by replacing naive mean pooling with **Salience-Anchored MUVERA FDE + RaBitQ** which preserves multi-vector MaxSim structure inside a single fixed-dimensional vector.
  - **`closeness`:** Still viable for coarse global-scene or full-frame semantic queries where $>40\%$ of patches match the query.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Storing and scanning unquantized per-frame, per-patch ColPali late-interaction embeddings for all frames of a 10-hour video (`72,000` frames $\times$ `1024` patches = `73.73M` tokens).
  - **`breaks_at`:** Exceeds `100 GB` RAM at $D = 512$ FP32 / $D = 1024$ FP16 (`150.99 GB`) and `37.75 GB` raw / `56.62 GB` (+HNSW) at $D = 128$ FP32 (`unquantized_colpali_10h_ram_wall`), with `9,437.2 ms` brute-force scan latency (`>600x` above `15 ms` SLA).
  - **`salvage`:** Exact ColPali MaxSim operator (`exact_maxsim_batch`) is salvaged as the **Stage-2 reranker** restricted to `M <= 128` salient-INT8 keyframes (`3.57 ms` Stage-2 latency).
  - **`closeness`:** Only feasible for short clips (`<2–5 minutes`, `<300` frames) or offline batch indexing with multi-node RAM clusters.

- **`kind`:** `counterexample`
  - **`strategy`:** Naive global frame-difference deduplication triggering keyframes only when global mean-embedding cosine distance exceeds $\tau_{\text{global}} = 0.08$.
  - **`breaks_at`:** Stationary shots containing small-region OCR changes ($\rho \approx 2\text{–}3\%$ of patches): global frame distance moves by $O(\rho \Delta) \approx 0.02 < \tau_{\text{global}} = 0.08$, dropping `87.0%` of brief OCR needles (`13.00%` Recall@10, `global_frame_diff_misses_small_ocr_vs_max_patch`). Lowering $\tau_{\text{global}} < 0.02$ triggers on background lighting/camera jitter and destroys compression.
  - **`salvage`:** Retained as **Channel A** (macro scene-cut detector) in our Dual-Channel trigger, paired with **Channel B** (max-patch residual) to close the small-region blind spot.
  - **`closeness`:** Works only for full-frame scene cuts or large foreground transitions covering $>25\%$ of frame patches.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend Tier-2 INT8 salient patch reranking with AVX-512 / NEON C++20 FastScan kernels and NVMe-backed async prefetching for 1,000-hour multi-video archives (`>360,000` keyframes).
- [ ] Couple `HierVideo-MUVERA-RaBitQ` with `vlm-token-pruning-lab`'s `Rev-Delta-Paging` so retrieved keyframes feed directly into a 95%-pruned VLM prefill pipeline without re-encoding ViT patches.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.10.4:** `[Empirical Note — Promising]` `HierVideo-MUVERA-RaBitQ` (Dual-Channel Macro-Scene + Micro-Patch-Surprise keyframe anchoring + Salience-Anchored 2-bit RaBitQ-MUVERA FDE + INT8 exact MaxSim reranking) achieves `99.50%–100.00%` Recall@10 on brief 2-second OCR needles while compressing 10-hour 2 FPS ColPali indexes by `314.9x` (`119.87 MB` total, `1.90 MB` Tier-1 RAM) at `4.53 ms` query latency (8 Lean 4.36.0 theorems verified).
- **Section 4.10.4:** `[Empirical Note — Not Promising / Falsified]` Uniform `0.1 FPS` subsampling (`20.5%–24.0%` Recall@10, `>=80%` Nyquist miss bound), single mean-pooled clip embeddings (`10.50%` Recall@10), naive global frame-diff deduplication (`13.00%` Recall@10, `87%` OCR drop), and unquantized per-patch ColPali (`151.0 GB` RAM at $D=512$, `9.4 s` scan) all fail long-video transient-OCR retrieval bounds.
