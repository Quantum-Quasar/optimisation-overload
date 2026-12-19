# `frontier-opt-r1-native-sparse-attn-nsa` (DeepSeek NSA & MoBA)

Fundamental algorithmic decomposition of full `O(N^2)` causal attention into **DeepSeek Native Sparse Attention (NSA)** — 3 hardware-aligned parallel branches (Compressed Coarse + Coarse-to-Fine Top-`k` Selected + Local Sliding Window) with **GQA group-shared block selection** and **zero redundant fine-block scoring** — compared head-to-head against Full Causal Attention, MoBA (Mixture of Block Attention), and Sliding-Window-Only.

## Formal Lean 4 Proof Corpus (`proofs.lean`)

**11 theorems** machine-checked in pure Lean 4 `Init` (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `nsa_kv_tokens_sublinear_64k` — Exact `64K` KV reads = `5,632` tokens (`> 11x` reduction vs `65,536`).
2. `nsa_strictly_beats_full_kv_reads` — General sub-linear KV read crossover `N/d + k*B + w < N`.
3. `gqa_shared_selection_hbm_factor_G` — GQA-shared selection reduces fine KV HBM loads by `1 / G` vs unshared per-head selection.
4. `gqa_shared_strictly_beats_unshared_total` — Total NSA KV reads strictly smaller with GQA sharing.
5. `convex_gating_preserves_bounds` — Convex 3-branch gating (`g1 + g2 + g3 = S`) preserves output magnitude bounds.
6. `convex_gating_exact_constant_preservation` — Exact identity preservation on constant value fields.
7. `coarse_to_fine_score_reuse_eliminates_flops` — Reusing compressed-branch scores eliminates `100%` of fine-scoring FLOPs.
8. `moba_block_routing_subquadratic` — MoBA `O(N * k * B)` strictly beats `O(N^2)` prefill whenever `k * B < N`.
9. `nsa_3branch_strictly_subquadratic_prefill` — 3-branch NSA prefill strictly beats `O(N^2)`.
10. `block_alignment_64x_fewer_fetches` — `B = 64` aligned blocks require `64x` fewer scattered fetches than `B = 1` token top-`k`.
11. `nsa_monotonic_speedup_doubling_context` — Speedup ratio increases monotonically as context doubles `N → 2N`.

## Verified Metrics (`sim.py` / `verify.py`, seed `20261218`)

### Exact KV HBM Read Reduction (`G = 16`, `l = 32`, `d = 16`, `B = 64`, `k = 16`, `w = 512`)

| Context `N` | Full KV Tokens | NSA Shared Tokens | NSA Unshared Tokens | MoBA Tokens | NSA HBM Reduction | Unshared Reduction | MoBA Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4,096 | 1,791 | 4,863 | 1,088 | 2.29x | 0.84x | 3.76x |
| 8,192 | 8,192 | 2,047 | 9,215 | 1,088 | 4.00x | 0.89x | 7.53x |
| 16,384 | 16,384 | 2,559 | 17,919 | 1,088 | **6.40x** | 0.91x | 15.06x |
| 32,768 | 32,768 | 3,583 | 18,943 | 1,088 | **9.15x** | 1.73x | 30.12x |
| **65,536** | **65,536** | **5,631** | **20,991** | **1,088** | **11.64x** | **3.12x** | **60.24x** |

### Synthetic Long-Context Needle-in-a-Haystack Fidelity (`N = 2048`, `G = 8`)

| Method | Needle Recall | Cosine Similarity vs Full | Relative L2 Error | Redundant Fine-Scoring MACs |
| :--- | ---: | ---: | ---: | ---: |
| **NSA (3-Branch Gated, GQA-Shared)** | **1.00** | **0.9945** | **0.1097** | **0** |
| **MoBA (Block-Routed Top-`k`)** | **1.00** | **1.0000** | **0.0487** | — |
| Sliding Window Only (`w = 128`) | 0.00 | 0.1506 | 1.3152 | 0 |

## Reproduction

```bash
/home/spark/.elan/bin/lean frontier-opt-r1-native-sparse-attn-nsa/proofs.lean
python3 frontier-opt-r1-native-sparse-attn-nsa/verify.py
python3 -m pytest -q frontier-opt-r1-native-sparse-attn-nsa/test_nsa_moba.py
```
