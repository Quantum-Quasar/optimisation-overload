# `flex-attention-block-mask-sparsity`

**Wave 74 — FlexAttention Block-Sparse Mask Compression & Skipped-Tile FLOP Savings**

## Problem Statement
General-purpose attention masks (`causal`, `sliding_window`, `doc_packed`, `prefix_lm`) are highly block-sparse, yet materializing a dense $N \times N$ boolean mask consumes `4.29 GB` at $N = 64\text{K}$ and wastes `49.7%–99.0%` of attention FLOPs. Even with block-sparse skipping, merging `FULL` and `PARTIAL` tiles into a single masked loop wastes `~22%` predicate overhead on unmasked interior tiles, while oversized blocks (`B = 1024`) inflate boundary FLOPs by `3.8x–4.0x` on fine-grained masks.

## Novel Algorithms
1. **`Dual-Stream-BCSR-FullPartial-BlockMask` (Alg 1):** Compresses any 2D `mask_mod` into disjoint BCSR streams (`full_kv_indices` on a mask-free TensorCore fast path and `partial_kv_indices` on a boundary-masked path), omitting `100%` of `EMPTY` tiles and achieving `8082x–232613x` mask compression.
2. **`Adaptive-BlockSize-Granularity-Optimizer` (Alg 2):** Automatically selects $B^* \in \{32, 64, 128, 256\}$ per topology—picking $B^* = 128$ on causal/prefix-LM/long-window and $B^* = 64$ on fine-grained $W=512$ / $D=512$ masks—balancing boundary over-computation against TensorCore MMA tile efficiency.

## Headline Verified Results
- **Exact FP64 Parity Across 4 Topologies:** `causal=6.66e-16`, `sliding_window=6.66e-16`, `doc_packed=8.88e-16`, `prefix_lm=5.55e-16` (`< 1e-13` gate).
- **Causal-64K:** `49.9%` FLOP savings, `8113x` mask compression (`0.53 MB` vs `4295 MB` D1), `2.43x` speedup over D1, `1.22x` over D2.
- **SlidingWindow-W4096-64K:** `93.8%` FLOP savings, `61731x` compression, `19.28x` speedup over D1.
- **SlidingWindow-W512-32K & DocPacked-D512-32K:** Alg 2 selects $B^* = 64$, reaching `62.69x` and `124.40x` speedup over D1 (`3.83x` and `4.00x` faster than coarse $B=1024$ D3).
- **Lean 4.36.0 Proofs:** `10` theorems verified (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean flex-attention-block-mask-sparsity/proofs.lean
python3 flex-attention-block-mask-sparsity/verify.py
pytest -q flex-attention-block-mask-sparsity/
```
