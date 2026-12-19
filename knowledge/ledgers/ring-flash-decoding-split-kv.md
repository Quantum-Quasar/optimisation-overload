# Ledger: Split-KV Ring FlashDecoding Across NVLink-5/IB Rings
- **Directory:** `ring-flash-decoding-split-kv/`
- **Audit Section(s):** `Sec 4.1 / Sec 6.2`
- **Verification Contract:** `python3 ring-flash-decoding-split-kv/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `LSE-Tree-Ring-FlashDecode` | `[PROMISING]` | `3.109e-15` FP64 max err; `10.50x` faster reduction at $P=64$ (6 vs 63 rounds: `23.11` vs `242.66 us` IB-NDR, `5.25` vs `55.13 us` NVLink-5); `4.69x` IB-NDR / `3.54x` NVLink-5 E2E 512K decode speedup | Yes (FP64 `<1e-13`) | Associative `(m, l, O)` monoid enables $\lceil \log_2 P \rceil$ tree-ring reduction without overflow |
| `WarpSteal-SplitKV-Balancer` | `[PROMISING]` | Cuts straggler makespan imbalance `1.450x -> 1.032x` (`1.57x` makespan speedup: `2.38 -> 1.52 us`) | Yes (exact tile partition) | Speed-weighted rank split + 64-token atomic warp work-stealing bounds imbalance to 1 micro-tile |
| `Naive-Linear-Ring-FlashDecode` | `[NOT PROMISING]` | `10.50x` slower reduction at $P=64$ (`242.66 us` IB-NDR, `55.13 us` NVLink-5) | Yes (FP64) | Sequential $O(P)$ hops dominate decode step once $P \ge 16$ |
| `FixedMax-Unsafe-LSE-Merge` | `[NOT PROMISING]` | `100.0%` NaN/Inf output rate in FP16 under ~56 logit spikes | No (NaN/Inf) | `exp(s)` overflows FP16 (`65504`) whenever any logit $s > 11.09$ |
| `Static-Uniform-SplitKV` | `[NOT PROMISING]` | `1.450x` makespan imbalance (`2.38 us` vs `1.52 us`) | Yes | Static partitioning stalls fast warps/ranks behind slowest straggler |

## Reusable Verified Primitives (For Other Problems)
- **Associative Online LSE Monoid (`merge_lse_exact` in `simulator.py`, Lean: `lse_max_comm`, `lse_max_assoc`, `lse_scaled_denom_assoc`)**: Overflow-free `(m, l, O)` partial attention merge supporting empty chunks (`m = -inf`) and arbitrary binary reduction trees with `<1e-14` FP64 error.
- **Logarithmic Tree-Ring Round Bound (Lean: `tree_rounds_strictly_less_than_linear`, `tree_latency_strictly_beats_linear`)**: Proves $\lceil \log_2 P \rceil < P - 1$ for all $P = 2^k \ge 4$.
- **Micro-Tile Work-Stealing Imbalance Bound (`simulate_warp_load_balancing`, Lean: `warp_steal_imbalance_bounded`)**: Bounds max-min warp load difference by at most one micro-tile cost $t$.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** `Naive-Linear-Ring-FlashDecode` — Sequential nearest-neighbor ring reduction over $P$ ranks.
  - **`breaks_at`:** $P \ge 16$ on IB-NDR (`>57 us` reduction) and $P \ge 32$ on NVLink-5 (`>27 us`), reaching `242.66 us` at $P=64$ on IB-NDR (4.2x larger than local HBM read time).
  - **`salvage`:** Local `(m, l, O)` partial computation kernel is identical and reusable.
  - **`closeness`:** Competitive only at $P \le 2$ (where $P - 1 = \lceil \log_2 P \rceil = 1$).
- **`kind`:** `counterexample`
  - **`strategy`:** `FixedMax-Unsafe-LSE-Merge` — Merging partial attention outputs via unscaled `exp(s)` in FP16 without per-block max rescaling.
  - **`breaks_at`:** Any attention logit $s > \ln(65504) \approx 11.09$ in FP16 (or $s > 88.72$ in FP32), producing `100.0%` NaN/Inf outputs under realistic attention sink / outlier logits (~56).
  - **`salvage`:** None for unscaled FP16; requires online max tracking `m_new = max(m_a, m_b)`.
  - **`closeness`:** Works only when logits are strictly clamped to `[-10, 10]` (which alters exact attention).
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Static-Uniform-SplitKV` — Equal static KV allocation per rank and warp.
  - **`breaks_at`:** Any $\ge 15\%$ thermal/clock straggler or ragged prefix distribution (`1.450x` imbalance at 0.65x straggler speed).
  - **`salvage`:** Zero atomic scheduling overhead when all ranks/warps are strictly homogeneous and lockstep.
  - **`closeness`:** Optimal only for homogeneous single-sequence workloads with zero clock jitter.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `LSE-Tree-Ring-FlashDecode` to hierarchical 2-level NVLink-5 (intra-node) + IB-XDR (inter-node) k-ary tree schedules.
- [ ] Compose with MLA-v2 latent KV compression to reduce per-rank HBM read time further.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.1 / 6.2:** `[Empirical Note — Promising]` Logarithmic tree-ring online LSE reduction paired with 64-token micro-tile warp stealing (`ring-flash-decoding-split-kv/`) achieves exact FP64 parity (`3.109e-15`), `10.50x` reduction speedup at $P=64$, and `4.69x` IB-NDR / `3.54x` NVLink-5 E2E 512K decode speedup.
- **Section 4.1:** `[Empirical Note — Not Promising / Falsified]` Linear ring LSE reduction (`O(P)` hops), unscaled FP16 partial softmax merge (`100%` NaN at logits > 11.1), and static uniform Split-KV (`1.45x` straggler stall) are falsified.
