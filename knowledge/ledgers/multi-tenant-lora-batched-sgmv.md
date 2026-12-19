# Ledger: Heterogeneous-Rank Multi-Tenant LoRA Batched SGMV/BGMV Serving
- **Directory:** `multi-tenant-lora-batched-sgmv/`
- **Audit Section(s):** `Section 4.6, Section 4.2` (Wave 28)
- **Verification Contract:** `python3 multi-tenant-lora-batched-sgmv/verify.py` (`PASS`)
- **Last Updated:** Wave 28 Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Alg 1: `Tiered-SGMV-PrefixCoalesce`** | `[PROMISING]` | `7.105e-15` FP64 max abs err (`4.619e-14` under $\pm 12\sigma$ outliers); `0%` padding waste (`1.00x`); `3.47x` fewer LoRA FLOPs vs `Uniform-Pad64-BGMV`; `1.36x` prefix coalescing on mixed batches | **Yes** (`<1e-13` FP64 normal, Lean 4 Theorems 1–5) | Exact algebraic factorization eliminates both rank-padding waste across $r \in \{4,8,16,32,64\}$ and redundant shared-prefix SGMV passes. |
| **Novel Alg 2: `DualTier-CSF-DRF`** | `[PROMISING]` | H100-Op: `69,372.9 tok/s` (`+10.9%` vs S-LoRA), `3.52x` lower p99 (`209.3ms` vs `737.6ms`), `93.3%` vs `10.4%` SLO, `Jain=0.998`; H100-Overload: `76,371.0 tok/s` (`+21.8%`), `13.78x` lower cold-tenant p99 vs Greedy (`169.6ms` vs `2337.2ms`); B200-Op: `132,455.0 tok/s` (`+12.6%`), `3.76x` lower p99 (`115.6ms` vs `434.2ms`), `97.0%` SLO | **Yes** (exact scheduler + Lean 4 Theorems 6–10) | Coupled SRAM/HBM utility-density pinning + bounded prefix coalescing + tail-SLO slack guard maintains high hit rate without starving cold/high-rank tenants. |
| **Strong Baseline: `S-LoRA-MBGMM-LRU`** | `[MIXED]` | Scales cleanly without rank padding (`1.00x`), but saturates earlier under load (`62,580.5 tok/s` H100-Op, `10.4%` SLO; `117,680.7 tok/s` B200-Op, `30.2%` SLO) | **Yes** (`<1e-13` FP64) | Zero SRAM tier, zero prefix coalescing, and LRU eviction loses `+14–17 pp` residency hit rate on skewed/large adapter pools. |
| **Dead End 1: `Uniform-Pad64-BGMV`** | `[NOT PROMISING]` | Wastes `5.45x` (H100) to `5.78x` (B200) rank-token FLOPs/HBM traffic (up to `16.0x` on $r=4$); `10.6%` SLO on H100-Op (`p99=773.3ms`) and `29.1%` SLO on B200-Op (`p99=445.0ms`) | **Yes** (zero-padded) | Uniform padding to $r_{\max}=64$ strictly wastes $(r_{\max}-r_i)$ slices per segment (Lean Theorems 4–5). |
| **Dead End 2: `Greedy-SRAM-NoFairness`** | `[NOT PROMISING]` | Under H100-Overload (320 rps), overall p99 explodes `2.81x` (`1533.9ms` vs `546.1ms`), cold-tenant p99 explodes `13.78x` (`2337.2ms` vs `169.6ms`), and Jain fairness collapses from `0.974` to `0.843` | **Yes** | Unbounded SRAM/HBM/prefix affinity batching starves cold and high-rank tenants whenever queue depth exceeds batch size. |
| **Dead End 3: `Static-HBM-LRU-NoSRAM`** | `[NOT PROMISING]` | Collapses to `0.0%` hit rate on cyclic $W = C + 1 = 17$ working set ($C=16$) vs `94.12%` (`17.0x` fewer PCIe swaps) for `DualTier-CSF-DRF` | **Yes** | Standard LRU suffers Belady/cyclic thrashing whenever active working set exceeds HBM pool capacity (Lean Theorem 8). |

## Reusable Verified Primitives (For Other Problems)
- **`TieredSGMVPrefixCoalesce` (`multi-tenant-lora-batched-sgmv/sgmv_kernel.py`, Lean Theorems 1–5):** Zero-padding heterogeneous-rank SGMV kernel with exact `(prefix_id, adapter_id)` coalescing (`7.105e-15` FP64 parity).
- **`DualTierCSFPinning` (`multi-tenant-lora-batched-sgmv/tiered_fair_scheduler.py::compute_dual_tier_pinning`, Lean Theorems 6–8):** Coupled Tier-0 SRAM/L2 (`u_SRAM`) + Tier-1 HBM (`u_HBM`) utility-density knapsack placement immune to cyclic LRU thrashing.
- **`DeficitSlackTailSLOGuard` (`multi-tenant-lora-batched-sgmv/tiered_fair_scheduler.py::simulate_serving`, Lean Theorems 9–10):** Bounded coalescing window + remaining-SLO slack & fair-share deficit promotion preventing cold-tenant starvation.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Uniform-Pad64-BGMV` — padding heterogeneous-rank LoRA adapters ($r \in \{4,8,16,32,64\}$) to uniform $r_{\max} = 64$ for single-shape BGMV launches.
  - **`breaks_at`:** Any heterogeneous rank mix with mean rank $\bar{r} < 32$; wastes `5.45x` (H100) to `5.78x` (B200) LoRA FLOPs/HBM traffic (`16.0x` on $r=4$), dropping H100-Op SLO attainment to `10.6%` (`p99 = 773.3 ms`).
  - **`salvage`:** Contiguous per-adapter BGMV tiling remains useful once segmented by exact rank bucket without zero padding (`Tiered-SGMV-PrefixCoalesce`).
  - **`closeness`:** Only viable when all deployed adapters share an identical uniform rank $r = r_{\max}$.

- **`kind`:** `counterexample`
  - **`strategy`:** `Greedy-SRAM-NoFairness` — greedily batching SRAM/HBM-resident and shared-prefix requests without tail-SLO slack guards or fair-share deficit bounds.
  - **`breaks_at`:** Saturated multi-tenant load (`320 rps` on H100, $A=260$, Zipf $s=1.20$), where cold/high-rank tenants are repeatedly deferred: cold-tenant p99 TTFT explodes `13.78x` to `2337.2 ms` (vs `169.6 ms` for `DualTier-CSF-DRF`) and Jain's fairness drops to `0.843`.
  - **`salvage`:** SRAM/HBM affinity and prefix coalescing still yield `+11%–22%` throughput gains once gated behind `DeficitSlackTailSLOGuard`.
  - **`closeness`:** Acceptable only under lightly loaded single-tenant or homogeneous-popularity regimes where queue depth never exceeds `max_batch_size`.

- **`kind`:** `known_barrier`
  - **`strategy`:** `Static-HBM-LRU-NoSRAM` — managing the GPU adapter pool strictly with LRU eviction and no persistent SRAM/HBM utility-density pinning.
  - **`breaks_at`:** Cyclic active working sets of size $W = C + 1$ (`W = 17, C = 16`), where LRU suffers `0.0%` hit rate vs `94.12%` (`17.0x` swap reduction) for utility-density pinning (Lean Theorem 8), plus `-14 to -17 pp` lower residency on Zipf workloads.
  - **`salvage`:** Keeping a small `15%` dynamic LRU scratch buffer *alongside* an `85%` utility-pinned HBM+SRAM core captures bursty cold adapters without thrashing hot ones.
  - **`closeness`:** Only competitive when the entire active adapter catalog fits strictly inside HBM ($W \le C_{\text{HBM}}$) and SRAM bandwidth amplification is negligible.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Tiered-SGMV-PrefixCoalesce` to quantized FP8/FP4 LoRA adapter weights (`A_a, B_a`) with per-rank micro-scaling to double effective SRAM-pinned adapter capacity.
- [ ] Compose `DualTier-CSF-DRF` with disaggregated Prefill/Decode routing so prefix-coalesced LoRA prefill and low-latency SRAM-pinned LoRA decode scale independently.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6 / 4.2:** `[Empirical Note — Promising]` Coupling exact zero-padding prefix-coalesced SGMV (`Tiered-SGMV-PrefixCoalesce`, `7.105e-15` FP64 parity) with 2-tier SRAM/HBM utility-density pinning and Deficit-Bounded Tail-SLO Fair Scheduling (`DualTier-CSF-DRF`) achieves `+10.9%–21.8%` throughput and `3.52x–3.76x` lower p99 TTFT over S-LoRA on H100/B200 while lifting SLO attainment from `10.4%–30.2%` to `93.3%–97.0%` and preventing cold-tenant starvation (`13.78x` lower cold p99 than greedy affinity; `multi-tenant-lora-batched-sgmv/`, 10 Lean 4.36.0 core theorems).
- **Section 4.6 / 4.2:** `[Empirical Note — Not Promising / Falsified]` Three multi-tenant LoRA serving pitfalls are falsified: (1) uniform `r_max=64` BGMV padding wastes `5.45x–5.78x` rank-token traffic; (2) greedy SRAM/prefix affinity without tail-SLO fairness guards blows up cold-tenant p99 TTFT `13.78x` (`2337.2 ms`, `Jain=0.843`); (3) pure HBM LRU without SRAM/HBM pinning collapses to `0.0%` hit rate on cyclic $W = C + 1$ working sets (`knowledge/ledgers/multi-tenant-lora-batched-sgmv.md`).
