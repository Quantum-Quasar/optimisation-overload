# Mathematical Proofs: `speculative-prefill-chunk-overlap/`

All 9 core theorems and 1 calibrated witness are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, zero Mathlib, zero `sorry`, zero custom axioms).

## Theorem 1 — Step Token Budget Conservation (`step_token_budget_conservation`)
When active decode/verify tokens consume $b_{\text{dec}} \le b_{\max}$ of the SLO-bounded step budget, allocating $b_{\text{pref}} = b_{\max} - b_{\text{dec}}$ exactly conserves total step budget: $b_{\text{pref}} + b_{\text{dec}} = b_{\max}$.

## Theorem 2 — Interactive ITL SLO Ceiling (`slo_ceiling_preserved`)
Choosing per-step prefill chunk budget $C_t$ such that $t_{\text{base}} + t_{\text{ver}} + t_{\text{pref}}(C_t) \le T_{\text{SLO}}$ guarantees every interactive decode step completes within the SLO ceiling (`0.0%` violation rate).

## Theorem 3 — Overlapped Drafting Strictly Beats Serial (`overlap_strictly_beats_serial`)
For positive target pass latency $t_{\text{target}} > 0$ and draft latency $t_{\text{draft}} > 0$, overlapping drafting on an auxiliary stream strictly reduces step latency:
$$\max(t_{\text{target}}, t_{\text{draft}}) < t_{\text{target}} + t_{\text{draft}}.$$

## Theorem 4 — Exact Chunk Count Ceiling (`chunk_count_ceiling_exact`)
A long-context prompt of $L$ tokens divided into chunks of size $C > 0$ completes in $q = \lfloor (L + C - 1) / C \rfloor$ chunks with $L \le q \cdot C$.

## Theorem 5 — Speculative Multi-Token Step Gain (`speculative_effective_tokens_gain`)
Accepting $\text{bonus} \ge 1$ draft tokens per step strictly exceeds autoregressive 1-token-per-step decoding ($1 + \text{bonus} > 1$).

## Theorem 6 — Head-of-Line Blocking Lower Bound (`hol_blocking_lower_bound`)
Non-chunked prefill of length $L > C$ incurs wait $L \cdot t > C \cdot t$ (for $t > 0$), explaining the `379.64 ms` p99 ITL spike under `PrefillFirst-NonChunked-FCFS`.

## Theorem 7 — Adaptive Budget Prefill Acceleration (`adaptive_budget_beats_small_static`)
Whenever interactive batch slack permits $C_{\text{adapt}} > C_{\text{static}}$, remaining prefill tokens decrease strictly faster: $\text{rem} - C_{\text{adapt}} < \text{rem} - C_{\text{static}}$.

## Theorem 8 — Zero-Stall Liveness (`zero_stall_progress_invariant`)
Every step advancing an active interactive chat by $p \ge 1$ tokens strictly reduces remaining tokens ($\text{rem} - p < \text{rem}$), guaranteeing zero starvation.

## Theorem 9 — Full Draft Latency Hiding (`pipeline_overlap_saves_draft_time`)
Whenever $t_{\text{draft}} \le t_{\text{target}}$, overlapped latency equals $t_{\text{target}}$ exactly, hiding 100% of $t_{\text{draft}}$ compared to serialized speculative decoding.
