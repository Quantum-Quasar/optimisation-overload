# `paged-attention-block-size-fragmentation` (`OptPage-BlockSize`)

Formal and empirical analysis of the **PagedAttention block-size trade-off**: internal tail fragmentation (`O(B_blk)`), block-table metadata & indirection (`O(L / B_blk)`), and HBM 128B cache-line coalescing across `B_blk in {4, 8, 16, 32, 64, 128}` vs Contiguous Pre-Allocation on an H100-class GPU (Llama-3-70B TP=4: `35 GB` weights/GPU, `40 GB` KV pool, `3.35 TB/s` HBM3).

## Formal Lean 4 Proof Corpus (`proofs.lean`)

**11 public theorems** machine-checked in pure Lean 4 `Init` (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `ceil_div_blocks_ge_len` — Allocated block slots `ceil(L / B) * B ≥ L`.
2. `internal_frag_upper_bound` — Exact internal tail fragmentation `≤ B - 1` tokens/sequence.
3. `internal_frag_zero_when_divisible` — Zero internal fragmentation when `B ∣ L`.
4. `zero_external_frag_uniform_pool` — Uniform fixed-size pool guarantees `0` external fragmentation.
5. `page_table_entries_mono_decreasing` — `numBlocks L B2 ≤ numBlocks L B1` for `1 ≤ B1 ≤ B2`.
6. `page_table_overhead_upper_bound` — Exact `O(L / B)` bound: `numBlocks L B ≤ L / B + 1`.
7. `total_batch_frag_bound` — Total batch fragmentation across `N` sequences bounded by `N * B`.
8. `paged_beats_contiguous_memory` — PagedAttention strictly beats Contiguous whenever `L + (B - 1) < L_max`.
9. `optimal_block_size_balance_inequality` — Convex AM-GM balance inequality `2 * a * B_opt * B ≤ a * B^2 + a * B_opt^2`.
10. `tiny_page_4x_indirection_vs_b16` — `B = 4` incurs exactly `4x` the page-table entries of `B = 16`.
11. `cacheline_coalescing_waste_tiny_block` — Any block strip `< 128B` wastes `128 - B * strip_bytes > 0` HBM bytes per fetch.

## Verified Metrics (`sim.py` / `verify.py`, seed `20261218`)

### Bimodal Serving Workload (`mean_len = 586.4` tokens, Optimal `B_blk* = 32`)

| Scheme | Frag % | Mean Frag (tok) | Blks/Seq | Coalescing Eff | Max Batch | Step (us) | Throughput (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Contiguous | 85.68% | 3509.6 | 1.00 | 1.000 | 119.2 | 12157.3 | 9805.6 |
| Paged-B4 | 0.26% | 1.5 | 146.99 | 0.500 | 830.4 | 34477.9 | 24086.4 |
| Paged-B8 | 0.60% | 3.5 | 73.75 | 0.904 | 827.6 | 23684.0 | 34945.2 |
| Paged-B16 | 1.25% | 7.4 | 37.12 | 0.950 | 822.2 | 22918.3 | 35874.5 |
| **Paged-B32 (`B_blk*`)** | **2.57%** | **15.4** | **18.81** | **0.974** | **811.3** | **22417.9** | **36187.9** |
| Paged-B64 | 4.98% | 30.7 | 9.64 | 0.987 | 791.1 | 21957.8 | 36029.9 |
| Paged-B128 | 9.48% | 61.4 | 5.06 | 0.993 | 753.7 | 21335.5 | 35326.3 |

- **Bimodal (`B_blk* = 32`):** **`3.69x`** vs Contiguous (`9,805.6 → 36,187.9 tok/s`), **`1.50x`** vs Tiny `B=4`, **`1.024x`** vs Huge `B=128`.
- **Log-normal (`mean_len = 405.4`, `B_blk* = 32`):** **`5.08x`** vs Contiguous (`10,250.6 → 52,076.3 tok/s`), **`1.49x`** vs Tiny `B=4`, **`1.042x`** vs Huge `B=128`.
- **Short-chat (`mean_len = 54.9`, `B_blk* = 8`):** **`32.51x`** vs Contiguous, **`1.42x`** vs Tiny `B=4`, **`1.52x`** vs Huge `B=128` (`58.11%` frag).

## Reproduction

```bash
/home/spark/.elan/bin/lean paged-attention-block-size-fragmentation/proofs.lean
python3 paged-attention-block-size-fragmentation/verify.py
python3 -m pytest -q paged-attention-block-size-fragmentation/test_optpage.py
```
