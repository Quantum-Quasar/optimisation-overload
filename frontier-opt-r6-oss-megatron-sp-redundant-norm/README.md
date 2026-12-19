# Megatron-LM TP+SP AllReduce Decomposition & Redundant Norm Elimination (`frontier-opt-r6-oss-megatron-sp-redundant-norm`)

**Phase 2 — Frontier Algorithmic Optimization (Round 6, OSS Extraction)** — Extracted from [`NVIDIA/Megatron-LM`](https://github.com/NVIDIA/Megatron-LM) (`megatron/core/tensor_parallel/mappings.py` lines 123, 164, 325, 380, 556, 570; `megatron/core/tensor_parallel/layers.py` lines 517, 705).

## Extracted Mechanism (`NVIDIA/Megatron-LM`)
Standard Megatron Tensor Parallelism (`TP`) terminates `RowParallelLinear` with an `AllReduce` (`2 * ((TP - 1) / TP) * M` bytes), leaving every rank with a full replicated `(S, H)` tensor that redundantly executes LayerNorm, Dropout, and Residual Add across all `TP` GPUs. Megatron Sequence Parallelism (`TP+SP`) algebraically decomposes `AllReduce = ReduceScatter + AllGather`:
1. **`RowParallelLinear` output**: `reduce_scatter_to_sequence_parallel_region` (`(TP - 1)/TP * M` bytes) shards the output along sequence dim 0 (`S -> S / TP`).
2. **SP Region (LayerNorm, Dropout, Residual)**: Each GPU executes only on its `S / TP` local shard — eliminating **`(TP - 1) / TP`** of redundant norm/dropout FLOPs and shrinking SP-region activation memory by **`TP×`**.
3. **`ColumnParallelLinear` input**: `gather_from_sequence_parallel_region` (`(TP - 1)/TP * M` bytes) reconstructs `(S, H)` right before the next column-parallel GEMM.
4. **Backward Adjoints**: `_GatherFromSequenceParallelRegion.backward` runs `ReduceScatter` and `_ReduceScatterToSequenceParallelRegion.backward` runs `AllGather` — preserving **0 B communication overhead** in both forward and backward passes!

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified via `/home/spark/.elan/bin/lean proofs.lean` (**11 pure `Init` theorems**, zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `allreduce_eq_reducescatter_plus_allgather` — Exact zero-overhead decomposition `allReduceBytes TP M = reduceScatterBytes TP M + allGatherBytes TP M`.
2. `transformer_layer_zero_comm_overhead` — Full Transformer layer (4 collectives) has identically zero comm overhead.
3. `activation_memory_exact_tp_reduction` — Exact `TP`-fold per-GPU SP-region activation memory reduction.
4. `redundant_norm_flops_eliminated_exact` — Eliminates `(TP - 1) * F_full` redundant cluster norm/dropout FLOPs.
5. `elementwise_commutes_with_sequence_sharding` — Exact functional commutativity `(shards.flatten).map op = (shards.map (List.map op)).flatten`.
6. `shard_length_preserved` — Local shard length preservation under per-token operators.
7. `backward_adjoint_comm_symmetry` — Forward and backward TP+SP collective volumes are identical and equal to `allReduceBytes`.
8. `layernorm_wgrad_sync_strictly_smaller` — LayerNorm `d_gamma, d_beta` sync (`2 * H`) is strictly smaller than activation size (`S * H`) for `S >= 3`.
9. `multilayer_sp_strictly_dominates_tp` — Strict multi-layer activation footprint dominance across `L >= 1` layers.
10. `dropout_mask_memory_tp_reduction` — Exact `TP`-fold dropout-mask memory reduction.
11. `balanced_sharding_zero_padding` — Divisible `S = TP * S_local` incurs zero padding waste.

## Verified Quantitative Results (`sim.py`, `TP = 2..16`)

### 1. Exact FP64 Forward/Backward Parity & Communication Conservation
| `TP` | Fwd Max Err | `dX` Max Err | `dW_row` Max Err | `d_gamma` Max Err | Comm Overhead | Act Mem Reduction | Norm FLOPs Eliminated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | `0.00e+00` | `0.00e+00` | `0.00e+00` | `2.66e-15` | **0 B** | **2.0×** | 50.00% |
| 4 | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.78e-15` | **0 B** | **4.0×** | 75.00% |
| **8** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **`3.55e-15`** | **0 B** | **8.0×** | **87.50%** |
| 16 | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.78e-15` | **0 B** | **16.0×** | 93.75% |

### 2. 70B LLM (`S = 8192, H = 8192, L = 80`) SP-Region Activation Memory & Fabric Scaling
| `TP` | TP Act Mem (GB/GPU) | TP+SP Act Mem (GB/GPU) | Saved (GB/GPU) | Layer Comm (MB) | Fabric BW (GB/s) | Layer Comm (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 75.162 | 37.581 | 37.581 | 536.87 | 450.0 (NVLink) | 1.193 |
| 4 | 75.162 | 18.790 | 56.371 | 805.31 | 450.0 (NVLink) | 1.790 |
| **8** | **75.162** | **9.395** | **65.767** | **939.52** | **450.0 (NVLink)** | **2.088** |
| 16 | 75.162 | 4.698 | 70.464 | 1006.63 | 50.0 (IB) | 20.133 (`9.64×` cliff) |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
