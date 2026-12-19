# Graveyard: Failed & Rejected Tensor/Sequence Parallelism Designs

All quantitative thresholds below are deterministically verified by `sim.py` against `NVIDIA/Megatron-LM` (`megatron/core/tensor_parallel/{mappings,layers}.py`).

---

## 1. Omitting LayerNorm Parameter-Gradient (`d_gamma`, `d_beta`) AllReduce in TP+SP
- **Strategy**: Shard LayerNorm forward/backward across `S / TP` tokens on each rank, but skip the post-backward `AllReduce` on the replicated LayerNorm parameter gradients `d_gamma, d_beta` (size `2 * H`).
- **Breaks at**: Training step 1 (`TP >= 2`). Because each rank only sums `d_gamma` over its local `S / TP` sequence slice, rank 0's gradient misses `(TP - 1) / TP` of the sequence. Verified in `sim.py`: rank-0 `d_gamma` relative error hits **`69.17%`** (`TP=2`), **`91.13%`** (`TP=4`), **`92.27%`** (`TP=8`), and **`95.59%`** (`TP=16`), immediately diverging replicated LayerNorm weights across TP ranks.
- **Salvage**: Perform one `AllReduce` of size `2 * H` on `d_gamma, d_beta` per LayerNorm (strictly smaller than any activation collective `S * H` for all `S >= 3`, Lean Theorem 8 `layernorm_wgrad_sync_strictly_smaller`), restoring `< 3.55e-15` exact gradient parity.

## 2. Standard Replicated TP Without Sequence Parallelism (`Gather-Before-Norm`)
- **Strategy**: Keep full `AllReduce` after `RowParallelLinear` and execute LayerNorm, Dropout, and Residual Add redundantly on the full `(S, H)` activation tensor on every TP rank.
- **Breaks at**: `S >= 8192, H = 8192, L = 80` (70B LLM) on 80 GB H100 GPUs. Replicated SP-region activation buffers alone consume **`75.162 GB/GPU`** regardless of `TP` (`2..16`), leaving `< 5 GB` for model weights, gradients, and optimizer states -> immediate OOM, while wasting `87.50%` of LayerNorm/Dropout FLOPs at `TP = 8`.
- **Salvage**: Decompose `AllReduce -> ReduceScatter + AllGather` (TP+SP), cutting SP-region activation memory **`8.0×`** to **`9.395 GB/GPU`** (`65.767 GB` saved per GPU at `TP = 8`) at **`0 B`** extra communication volume.

## 3. Extending TP+SP Across Inter-Node InfiniBand (`TP = 16` Across 2×8-GPU Nodes)
- **Strategy**: Scale `TP+SP` to `TP = 16` across two 8-GPU nodes to further halve SP-region activation memory from `9.395 GB` to `4.698 GB`.
- **Breaks at**: `TP > 8` (crossing the intra-node NVLink boundary from `450 GB/s` uni-dir NVLink down to `50 GB/s` inter-node InfiniBand). Even though `ReduceScatter + AllGather` adds `0` bytes over `AllReduce`, collective latency per layer explodes **`9.64×`** from **`2.088 ms/layer`** (`TP = 8`) to **`20.133 ms/layer`** (`TP = 16`, `1.61 s` per 80-layer pass!).
- **Salvage**: Cap `TP+SP` strictly within the intra-node NVLink domain (`TP <= 8`), and use Context Parallelism (Ring Attention) or Pipeline Parallelism across nodes.

## 4. Non-Divisible Sequence Length `S % TP != 0` Without Padding Alignment
- **Strategy**: Apply `_reduce_scatter_along_first_dim` / `_gather_along_first_dim` directly to variable-length unpadded sequences where `S % TP != 0`.
- **Breaks at**: Any sequence length not divisible by `TP` (`S % TP != 0`), causing uneven `ReduceScatter` chunk sizes or collective shape assertion failures in `megatron/core/tensor_parallel/mappings.py`.
- **Salvage**: Pad sequence length `S` to the nearest multiple of `TP` (`S = TP * S_local`, Lean Theorem 11 `balanced_sharding_zero_padding`) or pass explicit `output_split_sizes` to `_gather_along_first_dim`.
