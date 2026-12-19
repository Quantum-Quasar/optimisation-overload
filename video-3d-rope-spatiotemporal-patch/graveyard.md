# Graveyard: Rejected Naive Long-Video Prefill Strategies

Every rejected design below was quantitatively falsified on the canonical 10-minute (600s) 4 fps video stream (`76,800` dense tokens, `16` sparse rapid `0.25s–0.50s` motion events, H100 SXM5 80GB VLM-8B-BF16) and formalized in `proofs.lean`.

## 1. Dense Video Prefill (No Token Merging)
- **Failure Mode:** Quadratic $O(N^2)$ attention FLOP and linear KV-cache memory explosion.
- **Breaks At:** Long video durations ($\ge 5$–$10$ minutes at 4 fps, `76,800` tokens): attention alone consumes **`1,546.19 TFLOPs`** and KV cache consumes **`10.07 GB`** for a single video request.
- **Quantitative Impact:** Prefill latency hits **`3,700.0 ms`** vs **`111.1 ms`** for `TubeMerge-3DRoPE` (**33.29x slower**, **253.0x more attention FLOPs**, **15.91x larger KV cache**).
- **Salvage / Closeness:** Exact 100% recall and zero compression artifacts; viable only for short clips ($\le 15$–$30$ seconds).

## 2. Uniform 1 fps Temporal Subsampling (`stride = 4`)
- **Failure Mode:** Aliasing / complete blindness to rapid motion events falling between uniform sample ticks (`uniform_subsampling_event_miss`).
- **Breaks At:** Any rapid motion event with duration $e < \text{stride}$ (`0.25s–0.50s < 1.0s`) occurring strictly between integer-second ticks (`4k < t_ev < 4(k+1)`).
- **Quantitative Impact:** **Event recall collapses to `25.0%`** (misses **75.0%** of rapid motion events!) while still costing **`538.4 ms`** prefill (**4.84x slower** than `TubeMerge-3DRoPE`) and **`2.52 GB` KV** (**3.98x larger**).
- **Salvage / Closeness:** Trivial $O(1)$ frame-drop logic with exact timestamps on sampled frames; acceptable only for slow-changing slide decks or surveillance with event durations `>> 1s`.

## 3. Spatial-Only 2x2 Pooling (No Temporal Merging)
- **Failure Mode:** Localized small-object motion blur + fixed 4x compression ceiling regardless of temporal redundancy.
- **Breaks At:** Fine-grained / single-patch localized motion events (OCR flashes, small object gestures) averaged with 3 static neighboring patches.
- **Quantitative Impact:** **Spatial motion SNR drops 4x to `0.25`** (vs `1.00` for `TubeMerge-3DRoPE`), while keeping `19,200` tokens (**3.98x more tokens**, **`538.4 ms` prefill** = **4.84x slower**, **`2.52 GB` KV**).
- **Salvage / Closeness:** Preserves 100% temporal frame presence; useful only for full-frame global scene changes where fine spatial detail is irrelevant.

## 4. Naive Contiguous-Index Tubelet Merging (No 3D-RoPE Phase Preservation)
- **Failure Mode:** Severe temporal relative-distance corruption when merged tubelets are assigned sequential 1D positions `0, 1, 2, ...` (`naive_reindex_corrupts_temporal_offset`).
- **Breaks At:** Any sequence containing static tubelets of window $W \ge 2$ between dynamic events: $G$ merged static tubelets collapse $G \cdot W$ frames of elapsed time into $G$ index steps.
- **Quantitative Impact:** **Mean temporal phase error explodes to `1,091.5 frames` (`272.9 seconds`)** vs **`0.3 frames`** for `TubeMerge-3DRoPE` (an order-of-magnitude breakdown in temporal grounding and event-ordering attention).
- **Salvage / Closeness:** Achieves identical `15.91x` compression and `111.1 ms` prefill speed; immediately salvaged by passing true 3D `(t_mid, h, w)` coordinates into M-RoPE / 3D-RoPE.
