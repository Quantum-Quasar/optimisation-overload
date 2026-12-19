# `vlm-dynamic-highres-tile-budget`: Dynamic Any-Resolution VLM Tiling (`DynTile-VLMBudget`)

## Technical Overview

High-resolution Vision-Language Models (VLMs) face a sharp accuracy-latency cliff: resizing to a single `336×336` tile destroys small OCR text and aspect ratio, while uniform max-tiling (`12 + 1` tiles = `7,488` visual tokens) triggers quadratic $O(N^2)$ LLM prefill blowup (`529.8 ms`, `0.0%` SLO compliance).

**`DynTile-VLMBudget`** solves this under a strict visual token ceiling (`B_max = 1,440` tokens, `120 ms` prefill SLO):
1. **Aspect-Ratio-Preserving Grid Selector (`<= 6` tiles):** Picks `(g_w, g_h)` minimizing log aspect-ratio distortion (`1.11×` mean vs `1.75×` for fixed `336×336`).
2. **Per-Tile Entropy / Density Scorer:** Separates high-entropy OCR/text tiles from moderate natural foreground and low-entropy whitespace/sky margins.
3. **Adaptive Spatial Pooling (`1×1` / `2×2` / `4×4`):** Retains OCR-dense tiles (`entropy >= 0.75`) at full `1×1` (`576` tokens), pools moderate foreground tiles `2×2` (`144` tokens, `4×` fewer tokens, `16×` fewer attention FLOPs), and pools whitespace margins `4×4` (`36` tokens), strictly respecting `B_max = 1,440`.

## Verified Metrics Table (`sim.py`, 24-Image Benchmark, `seed=42`)

| Policy | OCR Acc | Natural Acc | Overall Acc | Mean Tokens | Max Tokens | Mean Prefill | SLO (`<=120ms`) | Aspect Dist | Attn GFLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DynTile-VLMBudget`** | **82.1%** | **88.5%** | **85.3%** | **1074.0** | **1440** | **61.7 ms** | **100.0%** | **1.11** | **800.1** |
| `Fixed 336×336 Resize` | 6.1% | 83.0% | 44.5% | 576.0 | 576 | 39.4 ms | 100.0% | 1.75 | 259.8 |
| `Uniform Max-Tile (12)` | 97.9% | 94.0% | 96.0% | 7488.0 | 7488 | 529.8 ms | 0.0% | 1.06 | 30410.5 |
| `Naive Random Drop` | 6.4% | 56.1% | 31.3% | 1440.0 | 1440 | 78.8 ms | 100.0% | 1.06 | 1289.0 |

- **`DynTile-VLMBudget` headline gains:** **`+76.0 pp` OCR** over Fixed `336×336`, **`+75.7 pp` OCR** over Naive Random Drop, **`6.97×` fewer tokens**, **`8.59×` faster prefill**, **`38.01×` lower attention GFLOPs**, and **`100.0%` SLO compliance** vs `0.0%` for Uniform Max-Tile (12).

## Lean 4 Theorem Inventory (`proofs.lean` — 8 Pure `Init` Theorems, 0 `sorry`, 0 `Mathlib`, 0 Axioms)

1. `visual_token_budget_ceiling`: Strict `<= 1,440` token invariant and `> 5×` reduction vs Uniform Max-Tile (`7,488`).
2. `spatial_pooling_2x2_token_reduction`: Exact `4×` token reduction `(2*h)*(2*w) = 4*(h*w)` (`576 -> 144`).
3. `quadratic_prefill_attention_flop_savings`: Exact `p^2` (`16×` for `2×2` pooling) quadratic attention FLOP reduction.
4. `aspect_ratio_distortion_bound`: Zero distortion on `1×3` tiling vs `3×` distortion on `336×336` for `672×2016`.
5. `ocr_density_retention_threshold`: `3 < 8 px` illegible collapse under `336×336` vs `10 >= 8 px` legible retention under `1×3` tiling.
6. `entropy_guided_allocation_beats_random_drop`: Strict utility dominance over replacing `k > 0` OCR tokens with background.
7. `prefill_latency_monotonicity_and_slo_bound`: Monotonicity of `a*N + b*N^2` guaranteeing SLO compliance for all `N <= B_max`.
8. `uniform_max_tile_quadratic_blowup`: Proves `7,488^2 > 27 * 1,440^2` quadratic attention blowup.

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/vlm-dynamic-highres-tile-budget
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
