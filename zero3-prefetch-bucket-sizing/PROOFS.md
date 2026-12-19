# Mathematical Proofs: ZeRO-3 All-Gather Prefetch Bucket Sizing vs Peak Fragmentation Memory

All 10 core theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## 1. Persistent Sharding & Transient Ring-Pool Bounds
Under ZeRO-3 with $N \ge 2$ ranks, persistent parameter/optimizer memory scales as $M_{\text{persist}} = 16 P / N$ (Theorem 1: `zero3_sharding_reduces_persistent_mem`). During forward and backward passes, prefetching bucket $i+1$ while computing on bucket $i$ requires a double buffer of size $2 B$.

With a dynamic PyTorch BFC caching allocator, variable-size buckets incur slab splitting and reserved-but-unallocated fragmentation $F > 0$, raising transient HBM to $2B + F$. A pre-allocated slab-aligned static ring pool (`Slab-Aligned-Ring-Prefetch-Pool`) eliminates dynamic fragmentation ($F = 0$), strictly reducing peak transient HBM (Theorem 2: `ring_pool_eliminates_fragmentation`). Oversizing the bucket by a factor $f \ge 2$ inflates transient memory proportionally (Theorem 3: `oversized_bucket_inflates_peak_mem`), which breaches the 80 GB HBM cap on 70B+ models.

## 2. Launch-Latency Amortization & Prefetch Overlap
Grouping $K \ge 2$ parameter tensors per layer into a single bucket reduces NCCL launch latency from $K \alpha$ to $\alpha$ (Theorem 4: `bucketing_reduces_launch_overhead`), saving exactly $(K - 1) \alpha$ per bucket (Theorem 5: `bucket_launch_savings_exact`).

When the AllGather ring transfer time $T_{\text{comm}}(B) = \alpha + \frac{N-1}{N} \frac{B}{\text{BW}}$ satisfies $T_{\text{comm}}(B) \le T_{\text{comp}}$, exposed communication stall vanishes identically (Theorem 6: `prefetch_complete_hiding`). For any $T_{\text{comm}} > 0$ and $T_{\text{comp}} > 0$, async prefetch strictly beats synchronous blocking AllGather (Theorem 7: `async_prefetch_beats_sync`).

## 3. Slab Alignment & HBM Feasibility
Rounding bucket size $B$ up to a multiple of allocator slab granularity $S$ (`slabAlign`) guarantees zero under-allocation ($B \le \text{slabAlign}(B, S)$, Theorem 8) and strictly bounds internal padding waste below one slab ($\text{slabAlign}(B, S) < B + S$, Theorem 9). Finally, total HBM feasibility is monotone in bucket size (Theorem 10: `ring_pool_budget_monotone`).
