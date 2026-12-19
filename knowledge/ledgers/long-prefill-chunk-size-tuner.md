# Ledger: Closed-Form Optimal Chunk-Size Tuner for Chunked Prefill
- **Directory:** `long-prefill-chunk-size-tuner/`
- **Audit Section(s):** `Sec 4.3`
- **Verification Contract:** `python3 long-prefill-chunk-size-tuner/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `ClosedForm-PrefixAware-QuadTuner` | `[PROMISING]` | `0.0%` ITL SLO violations (`44.5 ms` p99 ITL), `4.35 ms` jitter (`4.63x` < Fixed-2048), `97.5%` TC util (`3.71x` > Fixed-128), `743.8 ms` TTFT (`3.75x` < Fixed-128) | Yes (exact token conservation + quadratic root) | Exact prefix-offset quadratic root tapers $C^*(P, B_d)$ smoothly as $P$ grows |
| `RidgePinned-SlackAware-Tuner` | `[PROMISING]` | `0.0%` ITL SLO violations (`43.0 ms` p99 ITL), `3.14 ms` jitter (`6.41x` < Fixed-2048), `98.3%` TC util, `749.4 ms` TTFT | Yes (exact token conservation) | Fast $O(1)$ linearized upper-bound tuner pinning chunk size above H100 compute ridge |
| `Fixed-Large-Chunk-2048` | `[NOT PROMISING]` | `96.5%` ITL SLO violations, `113.7 ms` p99 ITL (`2.53x` > SLO), `20.12 ms` jitter | Yes | Ignores linear growth of quadratic attention cost $c_{\text{attn}} C(P + C/2)$ with prefix $P$ |
| `Fixed-Tiny-Chunk-128` | `[NOT PROMISING]` | `26.3%` TC utilization (`424` idle ridge tokens/step), `2,792.8 ms` TTFT (`3.75x` blowup) | Yes | Operates deep below 576-token Tensor Core ridge, paying full HBM weight read every 128 tokens |
| `NonChunked-Atomic-Prefill` | `[NOT PROMISING]` | `100.0%` ITL SLO violations, `961.9 ms` p99 ITL (`21.4x` > SLO), `218.10 ms` jitter | Yes | Atomic 8K–24K prefills stall all 24 active decode streams |

## Reusable Verified Primitives (For Other Problems)
- **Closed-Form Prefix-Aware Chunk Root (`closed_form_quad_chunk`, Lean: `attn_work_monotone_in_prefix`, `slo_compliant_zero_violation`)**: $O(1)$ exact quadratic root computing maximum SLO-safe chunk size $C^*(P, B_d)$ at any prefix offset $P$.
- **Tensor Core Ridge Saturation Guard (`tc_ridge_saturated`, `below_ridge_wastes_compute`)**: Ensures fused batch tokens $C + B_d \ge M_{\text{ridge}}$ whenever SLO slack permits.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Fixed-Large-Chunk-2048` — Fixed 2,048-token chunk size across all prefix offsets.
  - **`breaks_at`:** Prefix offsets $P \ge 4\text{K}$ under `45 ms` ITL SLO (`96.5%` violation rate, `113.7 ms` p99 ITL, `20.12 ms` jitter).
  - **`salvage`:** Achieves near-minimal prefill TTFT (`679.7 ms`) and `99.1%` TC utilization when no interactive decode SLO exists.
  - **`closeness`:** Viable only on disaggregated prefill-only pools or when ITL SLO $\ge 120\text{ ms}$.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Fixed-Tiny-Chunk-128` — Fixed 128-token chunk size to guarantee low ITL.
  - **`breaks_at`:** Any GPU with Tensor Core ridge $M_{\text{ridge}} \ge 512$ (`128 + 24 = 152 << 576`, wasting `73.7%` of Tensor Core compute and inflating TTFT `3.75x` to `2,792.8 ms`).
  - **`salvage`:** Ultra-low ITL jitter (`1.20 ms`) and `0.0%` violations.
  - **`closeness`:** Only competitive when concurrent decode batch size $B_d \ge 450$ already saturates Tensor Cores.
- **`kind`:** `known_barrier`
  - **`strategy`:** `NonChunked-Atomic-Prefill` — Executing full 8K–24K prefills atomically before resuming decode.
  - **`breaks_at`:** Any prompt $L \ge 4\text{K}$ sharing a GPU with interactive decode (`961.9 ms` p99 ITL, `100.0%` violations).
  - **`salvage`:** Lowest standalone prefill TTFT (`621.4 ms`) in offline batch-only inference.
  - **`closeness`:** Requires full P/D disaggregation (`prefill-decode-autoscaler-queue/`) to isolate decode ITL.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ClosedForm-PrefixAware-QuadTuner` to multi-prompt concurrent prefill packing where two prefills at different offsets $P_1, P_2$ share one step.
- [ ] Couple with KV-cache compression (`kv-cache-compression-svd-lowrank/`) to reduce $c_{\text{kv}}$ and unlock larger prefill chunk budgets at high $B_d$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.3:** `[Empirical Note — Promising]` Closed-form prefix-aware quadratic chunk tuning (`long-prefill-chunk-size-tuner/`) achieves `0.0%` ITL SLO violations (`44.5 ms` p99 ITL), `97.5%` Tensor Core utilization, and `3.75x` faster prefill TTFT than static tiny chunking (`743.8` vs `2,792.8 ms`) on 8K–24K prompts.
- **Section 4.3:** `[Empirical Note — Not Promising / Falsified]` Fixed large chunking (`96.5%` SLO violations), fixed tiny chunking (`26.3%` TC utilization, `3.75x` TTFT blowup), and non-chunked atomic prefill (`961.9 ms` p99 ITL) are falsified.
