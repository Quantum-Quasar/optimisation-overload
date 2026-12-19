# Graveyard: Failed & Rejected Sparse Attention Designs (NSA & MoBA)

All failure modes below are quantitatively verified in `sim.py` (`probe_graveyard_failures()`) and checked by `verify.py` / `test_nsa_moba.py`.

---

## G1: Independent Per-Head Block Selection Inside a GQA Group (`G = 16`)
- **Kind:** `hardware_wall`
- **Strategy:** Allow each of the `G = 16` query heads sharing a single KV head to independently pick its own top-`k = 16` fine blocks (`B = 64`) instead of summing importance scores across the GQA group.
- **Breaks at:** `N = 65,536` (`64K` context). Union of per-head blocks balloons fine KV HBM reads from `1,024` tokens up to `16,384` tokens (`16x` fine-branch bloat, `3.73x` total NSA HBM bloat: `20,991` vs `5,631` tokens), collapsing end-to-end KV HBM read reduction from **`11.64x`** down to **`3.12x`** (and at `4K–16K`, unshared NSA actually reads *more* KV tokens than Full Attention: `0.84x–0.91x`!).
- **Salvage:** Always aggregate importance scores across all `G` query heads in each GQA group (`p_fine_group = sum_h p_fine^{(h)}`) before top-`k` selection (`gqa_shared_selection_hbm_factor_G`).

## G2: Redundant Fine-Block Scoring Instead of Coarse-to-Fine Score Reuse
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Compute a separate auxiliary `Q @ K_block_mean^T` scoring pass for Branch 2 (fine selection) instead of reusing Branch 1's compressed attention probability map `p_cmp`.
- **Breaks at:** `N = 65,536`, `G = 16`, `d_k = 128`. Wastes **`8,386,560` redundant scoring MACs per GQA group per decode query** (vs **`0` redundant MACs** in NSA via coarse-to-fine probability pooling, proved in `coarse_to_fine_score_reuse_eliminates_flops`).
- **Salvage:** Pool `p_cmp` over overlapping compressed blocks directly to rank fine blocks at zero extra GEMM cost.

## G3: Pure Local Sliding-Window Attention (`w = 128`) Without Compressed + Selected Branches
- **Kind:** `counterexample`
- **Strategy:** Drop Branch 1 (compressed) and Branch 2 (top-`k` selected) and keep only a local sliding window to cut KV HBM reads.
- **Breaks at:** Long-context needle-in-a-haystack (`N = 2048`, needles at blocks `7` and `29`). Sliding-window-only completely misses both distant needles, collapsing attention cosine similarity to **`0.1506`** and inflating relative L2 error to **`1.3152`** (vs NSA **`1.00` needle recall**, **`0.9945` cosine**, **`0.1097` rel L2**).
- **Salvage:** Keep the local sliding window strictly as Branch 3 alongside compressed global context and top-`k` fine retrieval.

## G4: Unaligned Token-Level Top-`k` (`B = 1`) Instead of Hardware-Aligned Blocks (`B = 64`)
- **Kind:** `hardware_wall`
- **Strategy:** Select `1,024` individual scattered KV tokens (`B = 1`) rather than `k = 16` contiguous `B = 64` blocks.
- **Breaks at:** Tensor Core MMA tile & HBM coalescing boundaries. Requires **`64x` more scattered index fetches** (`1,024` vs `16`, `block_alignment_64x_fewer_fetches`), shattering HBM 128B cache-line coalescing and preventing Tensor Core `WGMMA` tile utilization.
- **Salvage:** Hardware-aligned block granularity (`B = 64`) matches FlashAttention/Tensor Core tile dimensions while preserving `100%` needle recall.
