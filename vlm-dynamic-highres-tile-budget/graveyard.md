# Graveyard: Rejected / Failed VLM Tiling & Token-Budget Designs

All dead ends below were quantitatively falsified on the deterministic 24-image benchmark (12 OCR-dense documents + 12 natural scenes, `sim.py`, `seed=42`, strict `B_max = 1,440` tokens / `120 ms` prefill SLO).

## 1. Fixed 336×336 Single-Tile Resize
- **`kind`:** `regime_inversion`
- **`strategy`:** Resize every input image to a single `336×336` ViT tile (`576` visual tokens) regardless of native resolution or aspect ratio.
- **`breaks_at`:** High-resolution and non-square OCR documents (`672×2016` receipts, `2016×672` wide tables, `1344×1680` dense PDFs): aspect distortion jumps to **`1.75×`** mean (`3.00×` on `1:3` documents) and `20 px` text shrinks to **`3 px < 8 px`** legibility cliff, collapsing OCR accuracy to **`6.1%`** (`44.5%` overall vs `85.3%` for `DynTile-VLMBudget`).
- **`salvage`:** Fast (`39.4 ms` prefill, `100.0%` SLO) and adequate (`83.0%`) on low-frequency natural scenes; retained as a `2×2`-pooled global thumbnail (`144` tokens) inside `DynTile-VLMBudget`.
- **`closeness`:** Viable only for square (`~1:1`), non-OCR natural images where fine text legibility is not required.

## 2. Uniform Max-Tile (12 High-Res Tiles + Thumbnail)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Uniformly tile every image to `12` high-resolution `336×336` tiles plus `1` thumbnail (`13 × 576 = 7,488` visual tokens) without entropy-guided pooling.
- **`breaks_at`:** Strict interactive prefill SLO (`120 ms`): `7,488` visual tokens inflate quadratic LLM self-attention to **`30,410.5 GFLOPs`** (`38.01×` higher than `DynTile-VLMBudget`'s `800.1 GFLOPs`) and push mean prefill latency to **`529.8 ms`** (`4.42×` over SLO), yielding **`0.0%` SLO compliance**.
- **`salvage`:** Serves as an offline accuracy upper-bound oracle (`97.9%` OCR, `94.0%` natural).
- **`closeness`:** Practical only for offline batch processing with no latency SLO (`> 500 ms` prefill budget) or linear-attention VLMs without $O(N^2)$ prefill scaling.

## 3. Naive Uniform Random Token Drop (12 Tiles Dropped to 1,440 Tokens)
- **`kind`:** `false_step`
- **`strategy`:** Generate all `13 × 576 = 7,488` tokens from Uniform Max-Tile, then uniformly drop `80.8%` of visual tokens at random to fit `B_max = 1,440` (`78.8 ms <= 120 ms`).
- **`breaks_at`:** Dense OCR documents where exact multi-character strings require contiguous high-resolution tokens: dropping `80.8%` of text tokens uniformly collapses OCR accuracy to **`6.4%`** and degrades natural-scene accuracy to **`56.1%`** (`31.3%` overall — **`54.0 pp` worse** than `DynTile-VLMBudget` at higher latency `78.8 vs 61.7 ms`).
- **`salvage`:** Proves that hitting `B_max = 1,440` is necessary for SLO compliance, but token selection *must* be entropy/density-guided rather than random.
- **`closeness`:** Only mildly tolerable at light drop rates (`<= 15%` drop) on redundant natural backgrounds, never at `80%` drop on OCR documents.
