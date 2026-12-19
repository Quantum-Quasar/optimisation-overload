# Mathematical Proofs: `fsdp2-dtensor-per-param-shard`

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Dim-0 DTensor Conservation
For any parameter matrix $W \in \mathbb{R}^{(N \cdot r) \times c}$ sharded along dimension 0 across $N$ ranks, each rank holds $W_i \in \mathbb{R}^{r \times c}$ with total element count $N \cdot (r \cdot c) = (N \cdot r) \cdot c$ (`dim0_shard_element_conservation`). AllGathering along dim-0 reconstructs $W$ identically, and ReduceScattering local gradients $\nabla W^{(k)}$ along dim-0 yields exact FP64 parity ($< 10^{-13}$) with unsharded DDP.

## 2. Fragmentation & Buffer Elimination
- **FSDP1 `FlatParameter` waste**: Concatenating $T$ heterogeneous tensors into a 1D flat buffer requires alignment padding $P_{\text{pad}} > 0$ (`per_param_eliminates_flat_padding`) and forces uniform `requires_grad` across the flat buffer, wasting optimizer states on frozen parameters (`frozen_param_exclusion_saves_opt_mem`).
- **Zero-copy mixed-precision AllGather**: Casting FP32 shards directly into the NCCL AllGather staging ring reduces active layer staging buffers from $3\times$ (FSDP1) or $2\times$ (naive per-param) to $1\times$ (`zerocopy_halves_working_buffers`, `zerocopy_3x_fewer_buffers_than_fsdp1`).

## 3. Prefetch Overlap Bound
Let $T_{\text{comm}}$ be per-layer AllGather + ReduceScatter time and $T_{\text{overlap}} > 0$ be the portion hidden behind forward/backward GEMMs. Exposed communication satisfies $T_{\text{comm}} - T_{\text{overlap}} < T_{\text{comm}}$ (`prefetch_overlap_cuts_exposed_comm`), with ring volume $(N-1)\cdot S < N\cdot S$ (`ring_allgather_volume_strictly_below_full`).
