# Graveyard: Rejected Naive SSM/Attention Hybrid Designs (`ssm-transformer-hybrid-layer-ratio`)

All 4 entries below are falsified with exact quantitative `breaks_at` thresholds on a 32-layer GQA-4 BF16 model (`16 GB` weights) on H100 SXM5 (`80 GB` HBM3, `3.35 TB/s`) across `8K–512K` contexts.

## 1. Pure SSM / Zero-Attention Architecture (`Pure-SSM`, `1:0`)
- **`kind`:** `known_barrier`
- **`strategy`:** Replace all 32 attention layers with Mamba/SSM layers (`0.00 GB` KV cache, constant `0.07 GB` recurrent state) to maximize throughput (`34,009 tok/s` prefill, `162.6 tok/s` decode).
- **`breaks_at`:** Information-theoretic fixed state-capacity bottleneck (Lean 4 Theorem 5: `K * b_kv > B_state`). MQAR/NIAH exact recall collapses from `88.50%` at `8K` to **`42.56%` at `32K`**, **`20.47%` at `128K`**, and **`9.85%` at `512K`** (`-88.59 pp` behind Pure Transformer).
- **`salvage`:** Linear-time scan throughput and `O(1)` memory are preserved across 28 of 32 layers (`87.5%` of depth) by interleaving just 4 global attention layers (`7:1`).
- **`closeness`:** Viable only for short-context (`<= 4K`) streaming or pure perplexity tasks without verbatim multi-key associative recall.

## 2. Pure Transformer (`Pure-Transformer`, `0:1`)
- **`kind`:** `hardware_wall`
- **`strategy`:** Retain full global attention on all 32 layers to maximize MQAR recall (`99.40%` at `8K`, `98.44%` at `512K`).
- **`breaks_at`:** Linearly growing KV cache across all 32 layers hits `17.18 GB` at `128K` (`MaxB = 3`) and **`68.72 GB`** at **`512K`** — pushing total HBM to **`84.72 GB > 80.0 GB` H100 HBM3 (OOM, `MaxB = 0`)**. Quadratic prefill collapses `16.8×` from `25,905` (`8K`) to `1,546.6 tok/s` (`512K`) and memory-bound decode drops to `30.8 tok/s` (`3.44×` slower than `7:1`). Formalized in Lean 4 Theorems 4 and 9.
- **`salvage`:** Global attention layers are essential as periodic recall anchors (`4`–`8` layers), not at every layer.
- **`closeness`:** Requires multi-GPU tensor/context parallelism or lossy KV eviction/quantization past `256K` on an 80 GB GPU.

## 3. End-Clustered Attention Placement (`Clustered-7:1-Graveyard`)
- **`kind`:** `false_step`
- **`strategy`:** Keep the `7:1` ratio (4 attention layers, `8.59 GB` KV at `512K`), but stack all 28 SSM layers first and place all 4 attention layers together at layers `28..31`.
- **`breaks_at`:** Uninterrupted SSM run length quadruples from `7` to **`28` layers** (Lean 4 Theorem 6: `stride - 1 < stride * L_attn - L_attn`). Early-token representations are compressed/overwritten through 28 recurrent layers before reaching attention, collapsing MQAR recall by **`-19.50 pp` at `8K`** (`96.93% -> 77.43%`) and **`-35.43 pp` at `512K`** (`95.93% -> 60.50%`) for zero memory or speed benefit.
- **`salvage`:** Exact same `7:1` layer count and `8.0×` KV savings achieve `95.93%` recall at `512K` simply by placing the 4 attention layers uniformly at stride `8` (layers `3, 11, 19, 27`).
- **`closeness`:** Never preferable to uniform interleaving at equal attention budget.

## 4. Over-Allocated `1:1` Hybrid Ratio (`Hybrid-1:1`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Alternate SSM and Attention `1:1` (16 attention layers) to stay near Pure-Transformer recall (`98.66%` at `512K`).
- **`breaks_at`:** Past the `3:1` / `7:1` Pareto knee, doubling attention layers from `3:1` (8) to `1:1` (16) buys only **`+1.19 pp`** MQAR recall at `512K` (`97.47% -> 98.66%`), while doubling KV cache (`17.18 -> 34.36 GB`), cutting `512K` max batch size **`3×`** (`3 -> 1`, `7×` smaller than `7:1`), slowing prefill **`1.84×`** (`5,443.7 -> 2,958.6 tok/s`, `3.17×` slower than `7:1`), and slowing decode **`1.51×`** (`78.6 -> 51.9 tok/s`).
- **`salvage`:** `3:1` (`97.47%` recall) and `7:1` (`95.93%` recall) bracket the true recall-vs-KV Pareto knee.
- **`closeness`:** Justifiable only when strict `>= 98.5%` verbatim recall is mandated at `<= 128K` context where HBM is not saturated.
