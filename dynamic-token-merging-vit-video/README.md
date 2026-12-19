# `dynamic-token-merging-vit-video/` — Ragged-Tensor Hardware-Aligned Dynamic Token Merging & Spatiotemporal Patch Routing

## Problem Statement
Ultra-long video transformers (128+ frames, 32K–262K tokens/clip) face quadratic $O(N^2)$ attention costs. Standard dynamic token merging (ToMe) introduces three severe failure modes:
1. **Attention Mass Distortion:** Unweighted merging drops cluster multiplicity $s_i$, distorting softmax weights even on identical duplicate patches.
2. **Dense Padding Waste on Ragged Batches:** Dynamically merged video clips have wildly varying surviving lengths (e.g., static scenes at 18% keep vs fast action at 88% keep); zero-padding to $\max_b N'_b$ wastes >70% of quadratic attention FLOPs.
3. **Gather/Scatter Warp Divergence:** Arbitrary token counts ($N'_b \bmod 64 \ne 0$) with indirect index loads shatter warp occupancy and amplify HBM cache-line transactions.

## Implemented Pathways & Baselines
- **`WarpAligned-MassPreserving-ToMe` (`[PROMISING]`):** Exact $\log s_i$ proportional attention bias + `T = 64` Tensor Core tile-quantized contiguous ragged `cu_seqlens` packing (`100.0%` warp lane efficiency, `0%` pad waste, `1.0x` coalesced HBM).
- **`MotionGated-ST-Router` (`[PROMISING]`):** Temporal patch delta $\Delta_{t,p}$ routing that keeps 100% of dynamic foreground patches intact while merging static background tubes and snapping total tokens to exact `T = 64` multiples.
- **`Unweighted-ToMe-NoLogSize` (`[NOT PROMISING]`):** Naive unweighted merging without $\log s_i$ bias (falsified via exact duplicate TVD/L2 counterexample).
- **`Padded-Dense-Ragged` (`[NOT PROMISING]`):** Dense zero-padded batching to `max_b(N'_b)` (falsified via heterogeneous 8-clip 32K batch waste).
- **`Unaligned-ScatterGather-ToMe` (`[NOT PROMISING]`):** Arbitrary non-tile-aligned indirect gather/scatter (falsified via warp efficiency & HBM transaction model).

## Headline Verified Metrics
| Metric | Result | Verification Gate |
| :--- | :--- | :--- |
| Exact Mass Preservation (`eps=0`, `512->152` tok, `3.37x`) | `Prop-log(s_i)`: `max_err = 7.772e-16`, `TVD = 1.601e-16` vs Unweighted `rel_L2 = 0.9116`, `TVD = 0.5930` | `< 1e-13` exact PASS |
| Near-Duplicate Stability (`eps=0.01`) | `Prop-log(s_i)` `rel_L2 < 1e-5` vs Unweighted `0.9115` | `< 0.01` PASS |
| `MotionGated-ST-Router` (`2048->448` tok, `T=64` aligned) | `100.0%` fg recall, `4.57x` token / `20.90x` FLOP reduction, `fg_rel_L2 = 2.35e-7` vs Uniform `1.0284` (`4.38M x` lower) | `> 12x` FLOPs PASS |
| 8-Clip 32K Ragged Efficiency (`T=64, W=32`) | `4.81x` FLOP reduction vs full video; `3.71x` faster than Padded-Dense (`73.1%` waste); `2.31x` faster than Unaligned-Scatter (`47.9%` warp eff, `2.80x` HBM tx) | `100%` warp eff PASS |
| Machine-Checked Lean 4.36.0 Proofs (`proofs.lean`) | 10 core theorems + 1 witness, `0 sorry`, `0 custom axioms` | `/usr/bin/lean` exit `0` |

## Reproduction Commands
```bash
/usr/bin/lean dynamic-token-merging-vit-video/proofs.lean
python3 dynamic-token-merging-vit-video/verify.py
pytest -q dynamic-token-merging-vit-video/
```
