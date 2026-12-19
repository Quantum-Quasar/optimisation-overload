# Ledger: Overlapped Speculative-Drafting + Chunked-Prefill Stall-Free Pipeline
- **Directory:** `speculative-prefill-chunk-overlap/`
- **Audit Section(s):** `Sec 4.3 / Sec 6.2`
- **Verification Contract:** `python3 speculative-prefill-chunk-overlap/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Adaptive-TokenBudget-Piggyback` | `[PROMISING]` | `0.0%` ITL SLO violations (`34.49 ms` p99 ITL, `11.01x` < FCFS), `83.3 tok/s` per-user decode (`3.43x` > FixedLargeChunk), `32.4%` faster prefill TTFT than static small chunk (`1,670.3` vs `2,469.8 ms`) | Yes (exact token conservation + SLO bound) | Dynamic per-step prefill budget fills exact remaining SLO slack while hiding draft latency behind target pass |
| `StallFree-SpecChunk-Overlap` | `[PROMISING]` | `0.0%` ITL SLO violations, `30.50 ms` p99 ITL, `98.6 tok/s` per-user decode (`10.21 ms` TPOT, `4.06x` > FixedLargeChunk) | Yes (exact token conservation) | Fixed `900`-token SLO-safe chunk overlapped with $K=4$ drafting prioritizes interactive responsiveness |
| `PrefillFirst-NonChunked-FCFS` | `[NOT PROMISING]` | `379.64 ms` p99 ITL (`11.01x` blowup), `22.9 tok/s` per-user decode, `9.5%` SLO violations | Yes | Atomic 16K–24K prefills induce massive head-of-line blocking on active chat streams |
| `FixedLargeChunk-NoSpec` | `[NOT PROMISING]` | `49.0%` ITL SLO violations (`74.96 ms` p99 ITL), `24.3 tok/s` per-user decode | Yes | 4,096-token chunks exceed SLO budget while AR decode wastes HBM bandwidth |
| `NaiveSpec-SerializedLargeChunk` | `[NOT PROMISING]` | `57.9%` ITL SLO violations (`84.34 ms` p99 ITL), `49.5 tok/s` per-user decode | Yes | Serializing draft forward passes with oversized prefill chunks compounds step latency |

## Reusable Verified Primitives (For Other Problems)
- **Dynamic SLO-Slack Token Budgeter (`Adaptive-TokenBudget-Piggyback`, Lean: `step_token_budget_conservation`, `slo_ceiling_preserved`)**: Computes $C_t = \max(C_{\min}, \lfloor (T_{\text{SLO}} - t_{\text{base}} - t_{\text{ver}}(B, K) - t_{\text{sync}}) / t_{\text{pref}} \rfloor)$ per step; composable with continuous-batching EDF schedulers.
- **Overlapped Draft-Target Stream Hiding (`StallFree-SpecChunk-Overlap`, Lean: `overlap_strictly_beats_serial`, `pipeline_overlap_saves_draft_time`)**: Hides 100% of draft latency whenever $t_{\text{draft}} \le t_{\text{target}}$.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** `PrefillFirst-NonChunked-FCFS` — Executing entire long-context prefills before resuming interactive decode steps.
  - **`breaks_at`:** Prompt lengths $L \ge 4{,}096$ tokens under interactive ITL SLO $\le 50\text{ ms}$ (`379.64 ms` p99 ITL at 16K–24K tokens).
  - **`salvage`:** Achieves minimal standalone prefill TTFT (`308.0 ms`) when no interactive decode SLO exists.
  - **`closeness`:** Viable only in disaggregated prefill-only pools or offline batch inference without interactive ITL SLOs.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `FixedLargeChunk-NoSpec` — Fixed 4,096-token chunked prefill with standard 1-token AR decode.
  - **`breaks_at`:** Interactive ITL SLO $\le 50\text{ ms}$ (`49.0%` SLO violation rate, `74.96 ms` p99 ITL) and memory-bound decode (`24.3 tok/s`).
  - **`salvage`:** Chunked prefill architecture itself is sound once chunk size is dynamically bounded to SLO slack.
  - **`closeness`:** Acceptable only when ITL SLO is relaxed to $\ge 100\text{ ms}$.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `NaiveSpec-SerializedLargeChunk` — Adding $K=4$ speculative decoding without overlapping drafting or budgeting prefill chunks.
  - **`breaks_at`:** Mixed prefill+decode steps where `target_ms + draft_ms > itl_slo_ms` (`57.9%` SLO violations, `84.34 ms` p99 ITL).
  - **`salvage`:** Multi-token acceptance ($\approx 2.91$ tok/step) transfers directly once drafting is overlapped and prefill chunks are SLO-budgeted.
  - **`closeness`:** Works only on decode-only GPUs with zero concurrent long-context prefill traffic.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Adaptive-TokenBudget-Piggyback` to dynamically adapt speculative draft length $K_t \in \{1..5\}$ based on live batch size and KV bandwidth saturation.
- [ ] Compose with disaggregated P/D routing to offload prefills exceeding 32K tokens when interactive chat concurrency spikes.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.3 / 6.2:** `[Empirical Note — Promising]` Overlapped speculative drafting + adaptive SLO-budgeted chunked prefill (`speculative-prefill-chunk-overlap/`) achieves `0.0%` ITL SLO violations (`34.49 ms` p99 ITL, `11.01x` lower than FCFS) and `3.43x–4.06x` higher per-user decode speed (`83.3–98.6` vs `24.3 tok/s`) on mixed 16K–24K prefill + chat workloads.
- **Section 4.3:** `[Empirical Note — Not Promising / Falsified]` Non-chunked prefill-first FCFS (`379.64 ms` p99 ITL), fixed 4,096-token AR chunking (`49.0%` SLO violations), and serialized speculative + large-chunk serving (`57.9%` SLO violations) are falsified.
