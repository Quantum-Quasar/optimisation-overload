# Ledger: Memory-Budget-Constrained Speculative Tree Pruning
- **Directory:** `speculative-kv-tree-pruning-budget/`
- **Audit Section(s):** `Sec 6.8`
- **Verification Contract:** `python3 speculative-kv-tree-pruning-budget/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Lagrange-Budget-TreePruner` | `[PROMISING]` | `5,326.5 tok/s` (`1.80x` > AR, `+39.4%` > StaticFull), **`0` OOM**, **`0` preemptions**, `22.9 ms` P99 | Yes (lossless verify, strict KV bound) | Concave marginal-utility water-filling allocates free KV blocks to highest-gain sessions while strictly preserving $\sum(L_i+w_i)\le M_{\text{KV}}$ |
| `PressureAware-Hysteresis-WidthCap` | `[PROMISING]` | `4,835.6 tok/s` (`1.63x` > AR, `+26.5%` > StaticFull), **`0` OOM**, **`0` preemptions**, `22.9 ms` P99 | Yes | $O(1)$ uniform safe cap $\lfloor H/B \rfloor$ eliminates OOM with zero solver overhead and graceful degradation to AR |
| `Static-FullTree-NoBudgetGuard` | `[NOT PROMISING]` | `3,821.7 tok/s` (`1.29x`), **`124` OOM events**, `124` preemptions, `79.6 ms` P99 (`3.48x` spike) | Yes | Fixed `W=32` (`1,536` blocks/step) overflows `96K` KV budget whenever utilization exceeds `98.4%` |
| `Hard-Cutoff-SpecDisable-75pct` | `[NOT PROMISING]` | `2,960.0 tok/s` (`1.00x` — collapses to AR), `0` OOM | Yes | Binary cutoff at `75%` KV utilization wastes `100%` of speculative headroom across `86%–99%` pressure |
| `NoSpec-AR-Baseline` | `[NOT PROMISING]` | `2,960.0 tok/s` (`1.80x` slower than Lagrange), `0` OOM | Yes | Autoregressive `w=1` leaves Tensor Core verification bandwidth underutilized |

## Reusable Verified Primitives (For Other Problems)
- **Discrete Concave Water-Filling KV Tree Pruner (`allocate_lagrange_tree_widths`, Lean: `zero_oom_kv_invariant`)**: Exact integer optimum for heterogeneous speculative tree widths under a hard KV-block budget.
- **$O(1)$ Safe Uniform Width Cap (`PressureAware-Hysteresis-WidthCap`, Lean: `uniform_safe_cap_feasible`, `ar_graceful_degradation`)**: Zero-overhead KV OOM guard scaling smoothly down to `w=1` AR at `99%+` utilization.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Static-FullTree-NoBudgetGuard` — Expanding full `W=32` Medusa/EAGLE verification trees across all `48` sessions without checking KV headroom.
  - **`breaks_at`:** Any high-concurrency step where `used_kv + B * W > M_KV` (`>98.4%` KV util on `96K` blocks): triggers `124` OOM preemptions, spikes P99 latency `3.48x` (`79.6 ms` vs `22.9 ms`), and drops goodput `28.3%` below `Lagrange-Budget-TreePruner`.
  - **`salvage`:** `W=32` tree expansion is optimal whenever free KV headroom exceeds `B * 32` (`<98.4%` util).
  - **`closeness`:** Only viable when admission control caps committed KV utilization strictly below `1 - (B * W_max) / M_KV`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Hard-Cutoff-SpecDisable-75pct` — Binary kill-switch turning off speculative decoding (`w=1`) above `75%` KV utilization.
  - **`breaks_at`:** Production high-concurrency regimes operating at `85%–98%` KV utilization: disables speculation on `100%` of steps (`2,960.0 tok/s`), forfeiting `+80%` goodput despite `1,400+` free KV blocks remaining.
  - **`salvage`:** High-water-mark KV telemetry is useful once mapped to a continuous width cap rather than a binary off switch.
  - **`closeness`:** Only competitive on lightly loaded servers (`<70%` KV utilization) where the cutoff rarely triggers.
- **`kind`:** `known_barrier`
  - **`strategy`:** `NoSpec-AR-Baseline` — Standard `w=1` autoregressive decoding to guarantee zero speculative KV overhead.
  - **`breaks_at`:** Memory-bandwidth-bound decode at `B=48`, capping goodput at `2,960.0 tok/s` (`1.80x` slower than `Lagrange-Budget-TreePruner`).
  - **`salvage`:** Serves as the exact `w=1` floor state for graceful degradation at `>99%` KV utilization.
  - **`closeness`:** Only competitive when batch size `B` alone saturates Tensor Core FLOPs or free KV headroom is literally `< 2 * B`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Joint KV-tree pruning + paged KV quantization (FP8/INT4) to expand effective KV headroom $H$ by `2x` under peak concurrency.
- [ ] Online empirical Bayes estimation of per-session tree acceptance slope $(g_i, \beta_i)$ from recent verification hits.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.8:** `[Empirical Note — Promising]` Lagrange-budgeted speculative tree pruning (`speculative-kv-tree-pruning-budget/`) achieves `5,326.5 tok/s` (`1.80x` > AR, `+39.4%` > static full-tree) with `0` KV OOMs and `22.9 ms` P99 latency under `86%–99.2%` KV pressure.
- **Section 6.8:** `[Empirical Note — Not Promising / Falsified]` Unbounded static full-tree expansion (`124` OOM preemptions, `79.6 ms` P99) and binary `75%` speculation cutoffs (collapsing to `1.00x` AR) are falsified.
