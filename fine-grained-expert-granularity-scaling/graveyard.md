# Graveyard: Rejected & Failed MoE Granularity Designs

All failure modes below are deterministically verified by `sim.py` and `verify.py` on 64–512 NVIDIA H100 SXM5 GPUs (`N0=8, k0=2, d_model=4096, d_ff0=12288, tokens_per_gpu=2048`).

---

## 1. `Naive-Uncapped-FineGrain` (Uncapped BF16 All-to-All at `G >= 4`)
- **Design:** Scale expert granularity `G` from `1` to `16–32` using standard top-`(G * k0)` routing across all Expert-Parallel (EP) ranks with BF16 dispatch and per-expert uncoalesced RDMA buckets.
- **Failure Mode:** Inter-node InfiniBand traffic scales linearly with `k = G * k0` while message fragmentation scales as `N * ep_nodes`.
- **Quantitative Breakdown (`verify.py` / `sim.py`):**
  - On **64–512 H100s**, `Naive-Uncapped` **cannot scale past `G = 1`** (`Optimal G* = 1`, `QPS = 163.0`).
  - At `G = 4` (`32/8`), All-to-All jumps `31×` from `0.31 ms` to `9.64 ms`, cutting QPS by `-42.5%` (`163.0 -> 93.7`).
  - At `G = 16` (`128/32`, 128–512 GPUs), All-to-All hits `65.37 ms` (`83.6%` of step time), collapsing QPS to `24.0` (`7.13×` slower than `FineGrain-MoEScale`).
  - At `G = 32` (`256/64`, 256–512 GPUs), All-to-All explodes to `185.55 ms`, making step latency `12.76×` worse than `FineGrain-MoEScale`.

## 2. `Over-Segmented-G32` (Extreme Segmentation `G = 32`, `d_ff = 384`)
- **Design:** Push segmentation to `G = 32` (`256` experts, `top-64`, `d_ff = 384`) even *with* node-limited routing, FP8 dispatch, and fused grouped-GEMM.
- **Failure Mode:** Even with communication capped, shrinking `d_ff = d_ff0 / G` to `384` forces per-expert grouped-GEMM arithmetic intensity **below the H100 BF16 roofline ridge point (`295.2 FLOPs/Byte`)** and triggers severe 128×128 MMA tile/epilogue underutilization (`gemm_ai_strict_drop` and `post_saturation_wall` in `proofs.lean`).
- **Quantitative Breakdown (`sim.py`):**
  - Arithmetic intensity drops from `438.9 FLOPs/B` (`G=1`) to **`219.9 FLOPs/B` (`G=32`, memory-bandwidth bound)**.
  - Tensor Core utilization collapses from `77.3%` (`G=1`) to **`35.4%` (64 GPUs) / `31.5%` (256–512 GPUs)**.
  - Meanwhile, validation loss improves by only `0.008` nats over `G=16` (`2.050 -> 2.042`), causing `FineGrain-MoEScale` QPS to fall `-25.9%` on 64 GPUs (`191.0 -> 141.6`) and **`-38.9%` on 256–512 GPUs (`191.0 -> 116.7`)**.

## 3. `Unfused-Per-Expert-GEMM` (Sequential Per-Expert cuBLAS Launches)
- **Design:** Launch separate BF16 GEMM kernels per local expert instead of a single persistent grouped-GEMM kernel.
- **Failure Mode:** Kernel launch overhead (`3 * experts_per_gpu * 4.5 us`) and L2 activation thrashing compound with `G`, degrading effective Tensor Core utilization by `1 / (1 + 0.04 * (G - 1))`.
- **Quantitative Breakdown (`sim.py`):**
  - At `G = 16`, unfused utilization drops to `34.4%` (vs `55.1%` fused on 64 GPUs), inflating GEMM time by `1.60×`.
  - At `G = 32`, unfused utilization drops to `15.8%` (vs `35.4%` fused), inflating GEMM time by `2.24×`.

## 4. `Coarse-G1-Mixtral-Baseline` (No Segmentation, `G = 1`, `8/2` Experts)
- **Design:** Keep coarse `8`-expert, `top-2` (`d_ff = 12288`) architecture to maximize single-GEMM Tensor Core utilization (`77.3%`) and stay intra-node (`ep_ranks = 8`).
- **Failure Mode:** Leaves massive combinatorial specialization on the table: only $\binom{8}{2} = 28$ (`4.8` bits) expert combinations vs $\binom{32}{8} = 10.5\text{M}$ (`23.3` bits) at `G = 4` and $\binom{64}{16} = 4.89 \times 10^{14}$ (`48.8` bits) at `G = 8`.
- **Quantitative Breakdown (`sim.py`):**
  - Validation loss stalls at `2.150` (vs `2.081` at `G=4` and `2.062` at `G=8`).
  - Quality-adjusted throughput (`QPS = 168.0` fused / `163.0` naive) trails `FineGrain-MoEScale` at `G* = 4` (`QPS = 191.0`) by **`-12.0%` to `-14.7%`** across all 64–512 H100 clusters.
