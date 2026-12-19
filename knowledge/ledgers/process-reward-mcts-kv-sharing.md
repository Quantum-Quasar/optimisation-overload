# Ledger: Process-Reward MCTS KV Sharing & Batch-Coalesced PRM Verification
- **Directory:** `process-reward-mcts-kv-sharing/`
- **Audit Section(s):** `Wave 28 — Test-Time MCTS Compute Scaling`
- **Verification Contract:** `python3 process-reward-mcts-kv-sharing/verify.py` (`PASS`)
- **Last Updated:** Wave 28 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CoW-RadixTree-KV`** (Zero-Copy CoW Radix-KV Tree + Tree-Shared Cascade Attention) | `[PROMISING]` | **3.42x** HBM capacity & KV-read reduction at $N=1{,}024$ (`125.41 GB` vs `429.50 GB`, fitting `220 GB` 4x H100 KV wall with `94.59 GB` headroom); `0` CoW copies on block-aligned steps; `0` leaked blocks | **Yes** (`4.441e-16` FP64 Cascade Attention parity; 11 Lean 4 theorems) | Breaks single-node 4x H100 `220 GB` KV budget at $N=2{,}048$ (`246.42 GB`), requiring 4x H200 / 8x H100 |
| **`CoalescePRM-Batch`** (Incremental Radix-KV PRM + Wave Micro-Batching + Exact BnB Early Pruning) | `[PROMISING]` | **71.1x** PRM speedup at $N=1{,}024$ (`2,660.06 ms` vs `189,164.8 ms`; `26.2x`–`78.3x` across $N=64..2048$); collapses PRM share from `91.0%` to `12.4%`; prunes `75.4%` dominated steps | **Yes** (`0` top-$K$ rank inversions; exact monotone log-penalty bound) | Requires non-negative step penalties ($r_t \in (0, 1]$) and frontier synchronization across MCTS workers |
| **Naive Unshared Rollout KV Allocation** (F1) | `[NOT PROMISING]` | Overflows `220 GB` 4x H100 KV budget at $N \ge 525$; requires `429.50 GB` at $N=1{,}024$ (`1.95x` OOM) and `858.99 GB` at $N=2{,}048$ | Yes | Hardware capacity wall on HBM3 |
| **Synchronous Unbatched Full-Trajectory PRM** (F2) | `[NOT PROMISING]` | `189,164.8 ms` at $N=1{,}024$ (`91.0%` of total test-time latency, `71.1x` slower than `CoalescePRM-Batch`) | Yes | Streams `14.0 GB` PRM weights per candidate at $B_{\text{prm}}=1$ plus redundant prefix prefill |
| **Stateless Prefix Recomputation Without Radix Sharing** (F3) | `[NOT PROMISING]` | `17.45x` redundant prefill token/FLOP blowup at $N=1{,}024$ (`16.68x`–`17.53x` across $N=64..2048$) | Yes | $O(D^2)$ triangular recomputation blowup whenever depth $D \ge 2$ |

## Reusable Verified Primitives (For Other Problems)
- **`CoWRadixKVTree` (`process-reward-mcts-kv-sharing/simulator.py`)**: Exact page-refcounted Copy-on-Write radix-KV tree supporting `O(1)` zero-copy forks, block-aligned `0`-copy boundaries (`cow_tail_block_alignment_zero_copy`), and leak-free recursive subtree pruning (`cow_refcount_conservation_on_fork_and_prune`).
- **`cascade_tree_attention_parity_check` (`process-reward-mcts-kv-sharing/simulator.py`)**: Exact online log-sum-exp merge combining shared-ancestor KV tiles (read once from HBM) with per-leaf private KV tiles (`4.441e-16` FP64 max error).
- **`prm_early_pruning_monotone_safety` (`process-reward-mcts-kv-sharing/proofs.lean`)**: Machine-checked branch-and-bound pruning certificate for cumulative non-negative log-penalties guaranteeing exact top-$K$ preservation (`0` rank inversions).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Naive unshared KV allocation per MCTS rollout (allocating independent prompt + ancestor KV pages for each parallel rollout).
  - **`breaks_at`:** $N \ge 525$ parallel rollouts on a 4x H100-SXM5 node (`220 GB` usable KV HBM for 70B FP8 GQA-8 at $L_p=1024, D=12, L_s=128$); reaches `429.50 GB` (`1.95x` OOM) at $N=1{,}024$.
  - **`salvage`:** Contiguous per-sequence KV layout remains simpler for single-rollout decoding ($N=1$) or tiny beams ($N \le 16$).
  - **`closeness`:** Viable only when $N \le 524$ on 4x H100, or with ultra-compact MLA/INT4 KV compression reducing per-token KV by $\ge 4\times$.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Synchronous unbatched per-step PRM verification (`B_prm = 1`) with full-trajectory re-prefill.
  - **`breaks_at`:** Already exceeds `61.7%` of total test-time latency at $N = 64$ and reaches `91.0%` (`189,164.8 ms`) at $N = 1{,}024$ due to streaming `14.0 GB` BF16 PRM weights per single candidate step.
  - **`salvage`:** Per-step scoring semantics remain valid when paired with radix-KV incremental caching and micro-batching (`CoalescePRM-Batch`).
  - **`closeness`:** Only competitive for tiny `<100M`-parameter verifier heads whose weights fit inside GPU L2 cache.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Stateless prefix recomputation (evicting ancestor KV blocks to fit HBM and re-prefilling shared prefixes on each MCTS expansion).
  - **`breaks_at`:** Depth $D \ge 2$ (`stateless_recompute_quadratic_blowup` in `proofs.lean`); reaches `17.45x` redundant token/FLOP blowup at $D=12, N=1{,}024$.
  - **`salvage`:** Useful only as a last-resort fallback when HBM is completely exhausted and NVMe/CXL offload latency exceeds recompute time on short prefixes ($L_p \le 256, D \le 2$).
  - **`closeness`:** Requires $O(1)$ depth or sub-200-token prompts where prefill compute is negligible.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CoW-RadixTree-KV` with `erasure-coded-rdma-kv-failover/` so shared radix-tree ancestor blocks are RS-protected across disaggregated decode pools without losing tree deduplication.
- [ ] Extend `CoalescePRM-Batch` to asynchronous speculative PRM verification overlapping policy generation of depth $d+1$ with batched PRM scoring of depth $d$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 28 (Test-Time MCTS Compute Scaling):** `[Empirical Note — Promising]` `CoW-RadixTree-KV` + `CoalescePRM-Batch` enables 1,024-rollout MCTS reasoning on a single 4x H100 node (`125.41 GB` vs `429.50 GB` OOM, `3.42x` HBM reduction; `71.1x` PRM speedup with `75.4%` exact BnB pruning and `4.441e-16` Cascade Attention parity; 11 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Naive unshared KV OOMs at $N \ge 525$, unbatched PRM consumes `91.0%` of latency, and stateless recompute suffers `17.45x` FLOP blowup.
