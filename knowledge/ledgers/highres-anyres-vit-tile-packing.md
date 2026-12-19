# Ledger: Sequence-Packed Variable-Resolution (AnyRes) ViT Dynamic Tile Batching
- **Directory:** `highres-anyres-vit-tile-packing/`
- **Audit Section(s):** `Sec 4.6 / Sec 6.2 (Wave 39 — AnyRes ViT Dynamic Tile Packing)`
- **Verification Contract:** `python3 highres-anyres-vit-tile-packing/verify.py` (`PASS`)
- **Last Updated:** Wave 39 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`RaggedCuSeqlens-BFD-Packer`** | `[PROMISING]` | `0.00%` token pad, `0.00%` quad waste, `4.52x` FLOP reduction vs `Rectangular-PadToMax-Batching` (`164,179.42` vs `742,170.35` GFLOPs) and `1.36x` vs `Fixed-Bucket-Quantized-Padding` | Exact FP64 (`0.00e+00` rel $L_2$, `0.0` leakage; 9 Lean 4.36.0 theorems) | Requires varlen FlashAttention (`cu_seqlens`) kernel support and sample length $\le$ bin capacity $C$ |
| **`CostAware-QuadBalance-BinPacker`** | `[PROMISING]` | Cuts 8-rank DP imbalance from `1.3612x` to `1.0042x` (`1.36x` effective DP step FLOP savings: `164,875.20` vs `223,475.74` GFLOPs) with `0.00%` padding | Exact FP64 + exact token conservation | Assumes global micro-batch sequence lengths are known before DP rank dispatch |
| **`Rectangular-PadToMax-Batching`** | `[NOT PROMISING]` | `72.42%` token padding and `84.11%` quadratic attention waste (`4.52x` total FLOP blowup) | Exact (masked), severely wasteful | Heavy-tailed mixed image/video resolution skew ($24\times$ tile count spread) |
| **`Fixed-Bucket-Quantized-Padding`** | `[NOT PROMISING]` | `17.43%` token padding and `39.20%` quadratic attention waste (`1.36x` total FLOP blowup; $>3\times$ worst-case quadratic boundary blowup) | Exact (masked), wasteful | Power-of-2 bucket boundaries amplify $O(L^2)$ waste quadratically |
| **`TokenOnly-LPT-Packing`** | `[NOT PROMISING]` | Equal-token DP sharding incurs `1.3612x` peak-to-mean FLOP imbalance (`35.5%` synchronized DP barrier overhead) | Exact FP64, imbalanced | Ignores quadratic $O(L^2)$ attention dominance of long video sequences |

## Reusable Verified Primitives (For Other Problems)
- **`RaggedCuSeqlens-BFD` (`simulator.py:pack_bfd_cuseqlens`, Lean Theorems 1–4, 7, 9):** Capacity-bounded Best-Fit Decreasing ragged sequence packer with exact `cu_seqlens` segment isolation (`0.0` leakage).
- **`DualMetric-QuadLPT-Dispatcher` (`simulator.py:pack_cost_aware_quad_balance`, Lean Theorems 5, 8):** Exact $\alpha L + \beta L^2$ FLOP-cost LPT multi-GPU dispatcher eliminating DP quadratic-attention stragglers (`1.0042x` balance).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Rectangular-PadToMax-Batching` — pad every mixed image/video micro-batch (`B=16`) to $L_{\max}$.
  - **`breaks_at`:** Whenever a single 24-tile video (`6144` tokens) co-occurs with 1–3 tile images (`256–768` tokens), linear padding hits `72.42%` and quadratic attention waste hits `84.11%` (`4.52x` total FLOP inflation).
  - **`salvage`:** Dense 3D batched GEMM weights and projections remain identical when flattened to 2D `[sum(L_i), D]` with `cu_seqlens`.
  - **`closeness`:** Only viable for strictly fixed-resolution single-tile image datasets where $L_{\min} = L_{\max}$.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Fixed-Bucket-Quantized-Padding` — round each sample up to the next power-of-2 bucket (`256..8192`).
  - **`breaks_at`:** Samples just above a half-bucket boundary ($L = h + 1 \to 2h$) incur $>3\times$ quadratic attention blowup (Lean Theorem 6); across mixed workloads, quadratic waste remains `39.20%` (`1.36x` FLOP overhead).
  - **`salvage`:** Useful only as a fallback when running on legacy hardware/compilers lacking `cu_seqlens` varlen attention.
  - **`closeness`:** Tighter geometric bucket spacing ($1.1\times$) reduces padding but fragments small micro-batches into under-filled kernels.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `TokenOnly-LPT-Packing` — shard ragged sequences across 8 DP ranks by equal linear token budget $\sum L_i$.
  - **`breaks_at`:** Concentrating long video sequences onto fewer ranks creates a `1.3612x` compute imbalance (up to `4.0x` quadratic skew for equal token sums, Lean Theorem 5), stalling all 8 GPUs at the allreduce barrier.
  - **`salvage`:** Replacing the scalar key `L_i` with exact $\alpha L_i + \beta L_i^2$ FLOP cost in the same LPT loop collapses imbalance to `1.0042x`.
  - **`closeness`:** Only balanced when all sequences have near-uniform lengths or $L \ll d_{\text{model}}$ so linear FFN completely dominates attention.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CostAware-QuadBalance-BinPacker` with dynamic token merging (`dynamic-token-merging-vit-video/`) and FP8 FlashAttention-3 varlen kernels for 16K-token video-VLM prefill.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6 / 6.2:** `[Empirical Note — Promising]` `RaggedCuSeqlens-BFD-Packer` + `CostAware-QuadBalance-BinPacker` (`highres-anyres-vit-tile-packing/`, 9 Lean 4.36.0 core theorems) achieve exact FP64 parity (`0.00e+00` rel $L_2$, `0.0` leakage), `4.52x` FLOP reduction over rectangular padding, and `1.0042x` 8-rank DP balance (`1.36x` faster than token-only sharding).
- **Section 4.6 / 6.2:** `[Empirical Note — Not Promising / Falsified]` Rectangular pad-to-max (`72.42%` token pad, `84.11%` quad waste), power-of-2 bucket padding (`39.20%` quad waste), and token-only DP sharding (`1.3612x` straggler imbalance) are falsified on mixed AnyRes image/video workloads.
