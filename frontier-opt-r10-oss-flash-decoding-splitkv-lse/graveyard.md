# Graveyard — Rejected & Failed Long-Context Decode Attention Designs

Every failure mode below was verified directly in `sim.py` (H100-SXM5, `132` SMs, `B = 1`, `H_kv = 8` GQA) and formally proved in `proofs.lean`.

## 1. `[NOT PROMISING]` Monolithic Batch=1 GQA FlashAttention (`K = 1`, No KV Splitting)
- **Idea:** Parallelize decode attention solely across `(batch, kv_head)` blocks (`B * H_kv` CTAs), letting each thread block sequentially stream the entire KV cache of length $S$.
- **Why it fails:** With modern Grouped-Query Attention (`H_kv = 8`) at `B = 1`, only **8 CTAs** launch on a 132-SM H100—leaving **93.9% of GPU SMs completely idle** (`8 / 132 = 6.1%` SM utilization!). Because decode is strictly HBM-bandwidth-bound, those 8 SMs can only pull a tiny fraction of the 3.35 TB/s HBM bus.
- **`breaks_at`:** Breaks whenever **$B \cdot H_{\text{kv}} \ll S_{\text{SM}}$** (formally proved in `h100_batch1_gqa_starvation_vs_saturation`):
  - `S = 4096`: `93.50 us` vs. Split-KV (`K = 16`) `13.40 us` (**`6.98×`** slower).
  - `S = 16384`: `362.96 us` vs. Split-KV (`K = 16`) `30.24 us` (**`12.00×`** slower).
  - `S = 65536`: `1440.79 us` vs. Split-KV (`K = 16`) `97.60 us` (**`14.76×`** slower).

## 2. `[NOT PROMISING]` Extreme Over-Splitting (`K = S`, One Split per KV Token)
- **Idea:** Maximize parallelism by splitting every single KV token into its own Stage-1 CTA (`K = S`).
- **Why it fails:** Launching $B \cdot H_{\text{kv}} \cdot S$ CTAs explodes Stage-1 wave count and partial `(O_k, LSE_k)` HBM writeback traffic, while Stage-2 reduction must read and reduce $K = S$ full FP32 output vectors per query head—reintroducing $O(S)$ serial reduction overhead (`S / S + S = S + 1 > S`, proved in `naive_k_equals_s_blowup`).
- **`breaks_at`:** Breaks past **$K > 2 \cdot \lceil S_{\text{SM}} / (B \cdot H_{\text{kv}}) \rceil$** and collapses catastrophically at `K = S`: at `S = 16384`, `K = 16384` explodes to **`> 5×`** slower than `K = 16`, with Stage-2 reduction alone exceeding the entire `K = 16` runtime.

## 3. `[NOT PROMISING]` Un-Stabilized Stage-2 LSE Reduction (`exp(LSE_k) / sum_j exp(LSE_j)`)
- **Idea:** Combine Stage-1 partial outputs by exponentiating `LSE_k` directly without first subtracting `m_global = max_k(LSE_k)`.
- **Why it fails:** In FP32, `exp(x)` overflows to `+inf` whenever `x > 88.7` (and underflows to `0.0` below `-103.9`). Long-context attention sinks and high-norm query/key projections routinely produce logits exceeding `88.7`, turning `exp(LSE_k) / sum_j exp(LSE_j)` into `inf / inf = NaN` and corrupting the entire generation step.
- **`breaks_at`:** Breaks in **FP32 whenever any logit exceeds `~88.7`** (formally protected by `lse_shift_invariance_ratio` in `proofs.lean`): under extreme logits (`+-80..+95`), `flash_decoding_unstable_lse` produces **`NaN` outputs**, whereas shifted Flash-Decoding maintains **`0 NaNs`** and `< 1e-5` FP32 accuracy vs. FP64 reference.
