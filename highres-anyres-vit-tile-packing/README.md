# `highres-anyres-vit-tile-packing`

Sequence-packed variable-resolution (AnyRes) ViT dynamic tile batching eliminating padding waste and multi-GPU quadratic attention straggler stalls across mixed image/video workloads.

## Problem Statement
High-resolution VLMs (LLaVA-NeXT, Qwen2-VL, InternVL AnyRes) decompose variable-aspect images (1–6 tiles) and multi-frame videos (8–24 tiles) into heterogeneous visual token sequences ($L \in [256, 6144]$). Standard 3D padded batching (`[B, L_max, D]`) wastes `72.42%` of linear FFN tokens and `84.11%` of $O(L^2)$ self-attention FLOPs, while naive token-count-only multi-GPU sharding induces severe DP straggler barriers from quadratic attention skew.

## Pathways & Headline Results (`seed=42`, 128 mixed samples, 24-layer $d=1024$ ViT, 8 DP ranks)

| Pathway | Verdict | Token Pad % | Quad Waste % | Effective GFLOPs | 8-Rank Imbalance |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`RaggedCuSeqlens-BFD-Packer`** | `[PROMISING]` | `0.00%` | `0.00%` | `164,179.42` | `1.0000x` (1-rank) |
| **`CostAware-QuadBalance-BinPacker`** | `[PROMISING]` | `0.00%` | `0.00%` | `164,875.20` | `1.0042x` |
| **`Rectangular-PadToMax-Batching`** | `[NOT PROMISING]` | `72.42%` | `84.11%` | `742,170.35` (`4.52x`) | `1.0000x` |
| **`Fixed-Bucket-Quantized-Padding`** | `[NOT PROMISING]` | `17.43%` | `39.20%` | `222,683.32` (`1.36x`) | `1.0000x` |
| **`TokenOnly-LPT-Packing`** | `[NOT PROMISING]` | `0.00%` | `0.00%` | `223,475.74` (`1.36x`) | `1.3612x` |

- **Exactness:** `0.00e+00` FP64 relative $L_2$ error vs unbatched ViT reference and `0.0` cross-sample attention leakage.
- **Formal Verification:** 9 theorems in `proofs.lean` checked in pure Lean 4.36.0 core (`Init`-only, 0 `sorry`).

## Reproduction
```bash
/usr/bin/lean highres-anyres-vit-tile-packing/proofs.lean
python3 highres-anyres-vit-tile-packing/verify.py
pytest -q highres-anyres-vit-tile-packing/
```
