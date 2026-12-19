# GQA Shared-KV Broadcast Elimination via Query-Group Tensor-Core Packing

Pure algorithmic optimization and redundant-computation elimination for Grouped-Query Attention (GQA) decode. By packing all `G` query heads belonging to a shared KV group into the `M`-dimension of a grouped GEMM (`[G, d_h] × [d_h, S]` and `[G, S] × [S, d_h]`), KV tensors are read **once** from HBM and reused in registers/SRAM across all `G` heads — eliminating `repeat_interleave` copies completely and boosting arithmetic intensity by an exact factor of **`G×`** (`8×` for Llama-3 70B GQA-8).

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified with pure Lean 4 core (`Init` only — **0 `Mathlib`, 0 `sorry`, 0 custom axioms**, **12 theorems**):
1. `head_index_kv_group_recovery` — `(h_kv * G + g) / G = h_kv` for all `g < G`.
2. `dotProd_congr` — Congruence lemma for finite integer dot products.
3. `grouped_matmul_score_equiv_repeated_kv` — Exact equivalence of packed `[G, d_h] × [d_h, S]` logits with repeated-KV head-wise dot products.
4. `grouped_output_equiv_repeated_kv` — Exact equivalence of packed `[G, S] × [S, d_h]` outputs with repeated-KV weighted sums.
5. `hbm_kv_reads_exact_g_reduction` — `naiveKVBytes = G * packedKVBytes`.
6. `hbm_kv_reads_strict_savings` — `packedKVBytes < naiveKVBytes` for all `G >= 2`.
7. `zero_copy_buffer_memory_overhead` — `packedCopyBufferBytes = 0` vs `(G - 1) * packedKVBytes` redundant copies.
8. `total_flops_invariant_under_packing` — Exact FLOP invariance (`4 * H_kv * G * S * d`).
9. `arithmetic_intensity_exact_g_boost` — Exact `AI_packed = G * AI_naive` identity.
10. `roofline_decode_speedup_exact_g_in_membound` — Exact `G×` memory-bound decode latency reduction.
11. `llama3_70b_gqa8_concrete_savings` — Concrete Llama-3 70B GQA-8 (`H_q=64, H_kv=8, G=8, d_h=128`): `4,096` vs `32,768` B/token (`87.5%` traffic eliminated).
12. `tensor_core_padding_waste_reduction` — Strict reduction of Tensor-Core M-tile padding waste (`T_M - G < T_M - 1`).

## Verified Metrics (`seed=2026`)

### 1. Exact FP64 Parity & Zero Copy Overhead (`B=2, H_kv=4, S=256, d_h=64`)
| `G` | Packed Max Abs Err | SRAM-Tiled Max Abs Err | Naive Copy Buffer (B) | Packed Copy Buffer (B) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | `3.886e-16` | `2.220e-16` | 2,097,152 | **0** |
| 4 | `3.331e-16` | `2.776e-16` | 6,291,456 | **0** |
| 8 | `5.551e-16` | `2.776e-16` | 14,680,064 | **0** |
| 16 | `6.106e-16` | `4.718e-16` | 31,457,280 | **0** |

### 2. H100 SXM5 Roofline & Arithmetic Intensity Sweep (`H_kv=8, d_h=128, S=4096, FP16`)
| `G` | Naive KV | Packed KV | Eliminated KV | AI Naive (FLOP/B) | AI Packed (FLOP/B) | H100 Naive | H100 Packed | Roofline Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 32.0 MB | 16.0 MB | 16.0 MB (50.0%) | 1.00 | **2.00** | 10.02 us | 5.01 us | **2.00×** |
| 4 | 64.0 MB | 16.0 MB | 48.0 MB (75.0%) | 1.00 | **4.00** | 20.04 us | 5.01 us | **4.00×** |
| **8** | **128.0 MB** | **16.0 MB** | **112.0 MB (87.5%)** | **1.00** | **8.00** | **40.07 us** | **5.02 us** | **7.99×** |
| 16 | 256.0 MB | 16.0 MB | 240.0 MB (93.8%) | 1.00 | **16.00** | 80.15 us | 5.03 us | **15.94×** |

### 3. Real CPU Wall-Clock Benchmark (Llama-3 70B GQA-8: `B=2, H_kv=8, G=8, S=4096, FP32`)
- **Naive `repeat_interleave` GQA:** `185.73 ms` (allocates **`448.0 MB`** of redundant KV copies)
- **Packed Query-Group GQA:** `18.10 ms` (**`0.0 MB`** KV copies)
- **Real CPU Wall-Clock Speedup:** **`10.26×`** (`FP32 max abs err = 1.12e-07`)

## Reproduction
```bash
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache_gqa
/home/spark/.elan/bin/lean proofs.lean
```
