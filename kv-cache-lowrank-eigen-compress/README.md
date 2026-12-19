# `kv-cache-lowrank-eigen-compress`: Fisher-Guided Low-Rank KV-Cache Compression (`SpecRank-KVComp`)

## Problem Statement

Long-context LLM serving is memory-capacity and HBM-bandwidth bound by the FP16 KV cache. Low-rank KV-cache compression methods (Palu, EigenAttention, MLA) exploit singular-value decay across channels, while quantization methods (KIVI INT2) reduce bit-width per element. However, naive low-rank KV compression faces three sharp failure cliffs:

1. **Heterogeneous Layer Spectra:** Retrieval/induction layers exhibit slow singular-value decay (`r* = 36` on `d_head = 128`), whereas redundant/local layers decay exponentially (`r ~ 5`). Uniform-rank SVD starves retrieval layers and collapses Needle-in-a-Haystack (NIAH) recall (`70.0%` at `4.0×`, `10.0%` at `5.0×`).
2. **RoPE Non-Commutativity:** Applying SVD *after* Rotary Position Embeddings (RoPE) mixes position-rotated coordinates `(cos mθ, sin mθ)` into a prefix-calibrated basis, destroying relative-position inner products past the calibration prefix (`10.0%` NIAH recall, `AttnKL = 0.9562` at `4.0×`).
3. **$\pm 12\sigma$ Outlier Channels & Over-Compression Cliffs:** Unpinned outlier channels distort SVD modes (degrading `AttnKL` from `0.0000` to `0.0142`), and compressing past `8×` forces retrieval layers below their irreducible rank floor `r* = 36`, collapsing NIAH recall to `0.0%`.

## Novel Method: `SpecRank-KVComp`

`SpecRank-KVComp` combines three verified primitives:
1. **Fisher/Spectrum-Weighted Heterogeneous Rank Allocator (`allocate_specrank_fisher_ranks`):** Solves $\min \sum_\ell w_\ell \sum_{i \ge r_\ell} \sigma_{\ell,i}^2$ subject to exact total rank budget conservation via globally optimal greedy water-filling over concave marginal gains `w_l * sigma_{l, r_l}^2`.
2. **Decoupled RoPE-Aware Latent Projection:** Keeps a compact decoupled RoPE key subspace (`d_rope = 8`) unmixed by SVD so exact Euclidean norm and relative-position inner-product invariance hold (`< 1e-13` FP64 error).
3. **Residual Outlier Channel Pin (`p = 4`):** Pins top-4 high-magnitude outlier channels of `K_nope` in FP16 so $\pm 12\sigma$ needle-carrying channels never suffer low-rank truncation or 2-bit clipping.

## Headline Quantitative Results (12-Layer NIAH Benchmark, `L=1024`, `d=128`, 20 Needles, `seed=42`)

| Method | Compression | NIAH Recall | Attn KL | Value Cos | Key Rel Err | Ret Avg Rank | Red Avg Rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_fp16_baseline` | 1.00× | 100.0% | 0.0000 | 0.9996 | 0.0000 | 128.0 | 128.0 |
| **`specrank_kvcomp_4.0x`** | **4.00×** | **100.0%** | **0.0000** | **0.9996** | **0.0105** | 38.0 | 20.0 |
| **`specrank_kvcomp_5.0x`** | **5.00×** | **100.0%** | **0.0000** | **0.9996** | **0.1549** | 36.0 | 11.4 |
| **`specrank_kvcomp_6.0x`** | **6.00×** | **100.0%** | **0.0000** | **0.9996** | **0.2978** | 36.0 | 5.0 |
| `uniform_svd_4.0x` | 4.00× | 70.0% | 0.0763 | 0.8210 | 0.0912 | 28.0 | 28.0 |
| `uniform_svd_5.0x` | 5.00× | 10.0% | 0.1723 | 0.6013 | 0.1181 | 21.5 | 21.6 |
| `kivi_int2_g32` | 5.00× | 100.0% | 0.0404 | 0.9294 | 0.5100 | 128.0 | 128.0 |
| `post_rope_naive_svd_4.0x` | 4.00× | 10.0% | 0.9562 | 0.7957 | 0.3794 | 32.0 | 32.0 |
| `specrank_no_outlier_pin_5.0x` | 5.00× | 100.0% | 0.0142 | 0.9995 | 0.1301 | 36.0 | 14.4 |
| `specrank_overcompress_8.5x` | 8.51× | 0.0% | 0.1726 | 0.5078 | 0.4212 | 19.0 | 4.0 |
| `specrank_overcompress_10.0x` | 10.01× | 0.0% | 0.3227 | 0.1864 | 0.4469 | 12.2 | 4.0 |

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

7 core pure Lean 4 `Init` theorems (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):
1. `kv_memory_compression_ratio`: Proves `c * (2 * L * T * r) ≤ 2 * L * T * d` whenever `c * r ≤ d`, with exact `4×`, `5×`, `6×` bounds on `d = 128`.
2. `total_rank_budget_conservation`: Reallocating `δ` rank from a redundant layer to a retrieval layer strictly conserves total rank across arbitrary layer stacks.
3. `reconstruction_error_monotonicity_in_rank`: Tail spectral error `tailEnergy spec r` is monotonically non-increasing in rank `r`.
4. `heterogeneous_beats_uniform_spectrum`: Shifting `δ` rank from a saturated redundant layer to a high-Fisher retrieval layer strictly lowers Fisher-weighted total error while conserving rank `2 * r_unif`.
5. `rope_inner_product_relative_invariance`: Exact algebraic preservation of 2D RoPE inner products over `Int`.
6. `rope_2d_orthogonality_norm_preservation`: Exact algebraic Euclidean norm preservation under 2D RoPE rotation.
7. `overcompression_retrieval_cliff_bound`: Any K-rank budget `B < 4 * 36 + 8 * 4 = 176` (e.g., `B = 108` at `8.5×`) provably forces at least one retrieval layer below `r* = 36`.

## Exact Reproduction Commands

```bash
$HOME/.elan/bin/lean kv-cache-lowrank-eigen-compress/proofs.lean
python3 kv-cache-lowrank-eigen-compress/verify.py
python3 -m pytest kv-cache-lowrank-eigen-compress/
```
