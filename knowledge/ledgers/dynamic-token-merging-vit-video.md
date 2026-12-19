# Ledger: Ragged-Tensor Hardware-Aligned Dynamic Token Merging & Spatiotemporal Patch Routing for Ultra-Long Video Transformers
- **Directory:** `dynamic-token-merging-vit-video/`
- **Audit Section(s):** `Sec 4.6 / Sec 6.2 (Wave 27 — Dynamic Token Merging & Ragged Video ViT)`
- **Verification Contract:** `python3 dynamic-token-merging-vit-video/verify.py` (`PASS`)
- **Last Updated:** Wave 27 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`WarpAligned-MassPreserving-ToMe`** | `[PROMISING]` | Exact softmax attention mass at `3.37x` compression (`eps=0`: `max_err = 7.772e-16`, `TVD = 1.601e-16`; `eps=0.01`: `rel_L2 < 1e-5`); on 8-clip 32K ragged batches achieves `4.81x` FLOP reduction vs full video, `3.71x` speedup vs `Padded-Dense-Ragged`, `2.31x` speedup vs `Unaligned-ScatterGather-ToMe`, `100.0%` warp lane efficiency, `0%` pad waste | Exact on duplicates (`<1e-13` FP64 parity; 10 Lean 4.36.0 theorems) | Requires `T = 64` tile quantization + ragged FlashAttention `cu_seqlens` support; approximation error scales linearly with intra-cluster diameter `eps` |
| **`MotionGated-ST-Router`** | `[PROMISING]` | `100.0%` foreground recall & exact `T = 64` alignment (`2048 -> 448` tok: `4.57x` token / `20.90x` quadratic attention FLOP reduction); holds foreground attention `rel_L2` to `2.35e-7` vs `1.0284` for uniform temporal pooling (`4.38M x` lower error) | Exact mass conservation (`sum(s_i) = N`, `0` foreground drops) | Gains shrink on 100%-high-motion camera-pan videos where `delta >= tau_motion` across all patches |
| **`Unweighted-ToMe-NoLogSize`** | `[NOT PROMISING]` | Even on exact duplicate static patches (`eps = 0`, `s = 16`), omitting `log(s_i)` explodes TVD from `1.601e-16` to `0.5930` and output `rel_L2` to `0.9116` (`0.9115` at `eps = 0.01`) | Exact counterexample (Lean Theorem 2) | Violates softmax probability mass conservation whenever merged cluster sizes vary (`s_i > 1`) |
| **`Padded-Dense-Ragged`** | `[NOT PROMISING]` | Wastes `73.1%` of Tensor Core attention FLOPs on masked pad tokens across heterogeneous 8-clip 32K batches (`max/mean = 2.24x`), running `3.71x` slower than `WarpAligned-MassPreserving-ToMe` | Exact quadratic FLOP accounting (Lean Theorem 6) | Only competitive on homogeneous batches where all clips share nearly identical merge ratios |
| **`Unaligned-ScatterGather-ToMe`** | `[NOT PROMISING]` | Partial-tile tails (`N'_b mod 64 != 0`) and indirect scatter/gather drop warp lane efficiency from `100.0%` to `47.9%` and amplify HBM cache-line transactions `2.80x` (`2.31x` slower than `WarpAligned-MassPreserving-ToMe`) | Exact warp/transaction model (Lean Theorems 3, 4, 9) | Hardware warp divergence & uncoalesced loads erase >55% of theoretical token-merging speedup |

## Reusable Verified Primitives (For Other Problems)
- **`Proportional-LogSize-Attn` (`tome_video_kernels.py:proportional_merged_attention`, Lean Theorems 1–2):** Adds `log(s_i)` to attention logits for size-`s_i` merged token clusters, achieving exact FP64 parity (`7.772e-16` max err, `1.601e-16` TVD) on duplicate tokens and Lipschitz stability on `eps`-close clusters.
- **`TileQuantized-Ragged-Packer` (`tome_video_kernels.py:evaluate_ragged_hardware_efficiency`, Lean Theorems 3, 4, 7, 9):** Snaps per-clip surviving token counts to exact multiples of `T = 64` (hence `W = 32`) inside a contiguous `cu_seqlens` buffer (`0%` padding waste, `100.0%` warp lane occupancy, `1.0x` coalesced HBM).
- **`MotionGated-TubeSplit-Aligner` (`tome_video_kernels.py:evaluate_motion_gated_router`, Lean Theorems 8 & 10):** Partitions video tokens by temporal delta `Delta_{t,p}` and snaps total count up to `T = 64` by splitting largest static background tubes, guaranteeing `0` foreground drops (`100.0%` foreground recall).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Unweighted-ToMe-NoLogSize` — averaging merged tokens without tracking cluster multiplicity `s_i` or adding `log(s_i)` to attention logits.
  - **`breaks_at`:** Even at `eps = 0` (exact duplicate background patches across `F = 16` frames, `s = 16`), omitting `log(s_i)` under-weights background mass by `16x`, driving `TVD = 0.5930` and output `rel_L2 = 0.9116`.
  - **`salvage`:** The exact same cluster-centroid merge becomes mathematically exact (`7.772e-16` error) by passing a 1D `log(s_i)` bias vector into FlashAttention.
  - **`closeness`:** Only avoids severe distortion when all clusters have identical size (`s_1 = s_2 = ... = s_M`, where `log(s)` cancels in softmax).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Padded-Dense-Ragged` — zero-padding dynamically merged variable-length video clips to `max_b(N'_b)` to use standard batched dense attention.
  - **`breaks_at`:** On heterogeneous video batches (`keep_ratios` `0.18..0.88`, `max/mean = 2.24x`), quadratic padding wastes `73.1%` of Tensor Core FLOPs and runs `3.71x` slower than contiguous ragged `cu_seqlens` packing.
  - **`salvage`:** Dynamic per-clip compression ratios are highly valuable once paired with `cu_seqlens` varlen FlashAttention.
  - **`closeness`:** Only viable for batch size `B = 1` or pre-sorted micro-batches with `<10%` length variance.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Unaligned-ScatterGather-ToMe` — allowing arbitrary surviving token counts (`N'_b mod 64 != 0`) and executing indirect gather/scatter inside attention tiles.
  - **`breaks_at`:** Partial-tile tail warps and non-contiguous indirect loads collapse warp efficiency to `47.9%` and amplify HBM cache-line transactions `2.80x` (`2.31x` slower than `WarpAligned-MassPreserving-ToMe`).
  - **`salvage`:** Replacing indirect scatter/gather with a single pre-attention prefix-sum compaction into `T = 64` aligned contiguous ragged buffers restores `100.0%` warp efficiency.
  - **`closeness`:** Would require hardware fine-grained gather/scatter units with 1-cycle coalescing across arbitrary addresses to match contiguous Tensor Core loads.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `MotionGated-ST-Router` with FP8/FP4 ragged FlashAttention-4 varlen kernels for 1,024-frame (`262K`-token) single-GPU video understanding.
- [ ] Extend `MotionGated-ST-Router` with lightweight optical-flow / homography compensation so camera-pan videos still achieve `>4x` background tube compression.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6 / 6.2:** `[Empirical Note — Promising]` `WarpAligned-MassPreserving-ToMe` + `MotionGated-ST-Router` (`dynamic-token-merging-vit-video/`, 10 Lean 4.36.0 core theorems) achieve exact FP64 attention mass preservation (`7.772e-16` max err, `1.601e-16` TVD), `4.57x` token / `20.90x` quadratic FLOP reduction with `100.0%` foreground recall (`2.35e-7` fg `rel_L2` vs `1.0284` uniform), and `4.81x` FLOP reduction / `3.71x` speedup over dense padding / `2.31x` over unaligned scatter-gather at `100.0%` warp efficiency.
- **Section 4.6 / 6.2:** `[Empirical Note — Not Promising / Falsified]` Three dynamic video token-merging baselines are falsified in `dynamic-token-merging-vit-video/`: unweighted ToMe without `log(s_i)` (`0.5930` TVD, `0.9116` `rel_L2` even on exact duplicates), zero-padded dense batching (`73.1%` wasted FLOPs, `3.71x` slower), and unaligned indirect scatter/gather (`47.9%` warp efficiency, `2.80x` HBM transactions, `2.31x` slower).
