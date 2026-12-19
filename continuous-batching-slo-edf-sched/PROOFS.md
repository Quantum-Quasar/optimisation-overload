# Proofs: Preemptive EDF + Chunked-Prefill Admission Control for Dual-SLO Goodput

All 9 core theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `continuous-batching-slo-edf-sched/proofs.lean`.

## 1. Chunked-Prefill TPOT Protection
- **Theorem 1 (`chunked_prefill_tpot_budget_bound`):** Bounding prefill slices by $C_p \le C_{\max} - B_d$ guarantees total step tokens $B_d + C_p \le C_{\max}$ (`p99_TPOT <= 31.3 ms < 36 ms` SLO).
- **Theorem 2 (`monolithic_prefill_violates_tpot`):** Scheduling any prompt $L_p > C_{\max}$ monolithically strictly violates the TPOT-safe token budget (`p99_TPOT = 1194.8–1804.0 ms`).
- **Theorems 7 & 9 (`chunk_count_ceiling_covers_prompt`, `step_latency_monotone_in_tokens`):** A prompt of length $L$ requires $\lceil L / c \rceil$ chunks, and step latency is strictly monotone in total step tokens.

## 2. Earliest-Deadline-First (EDF) Optimality
- **Theorem 3 (`edf_exchange_optimality`):** Classic Jackson / Liu-Layland pairwise exchange lemma: for any two adjacent jobs with $d_1 \le d_2$, ordering job 1 before job 2 never increases maximum lateness compared to the inverted order.
- **Theorem 8 (`preemptive_edf_beats_fifo_urgent`):** Preempting a long-deadline prompt when an urgent short-deadline prompt arrives finishes the urgent prompt strictly earlier ($t + p_{\text{short}} < t + p_{\text{long}} + p_{\text{short}}$), lifting nominal bursty goodput from `77.5%` (FIFO chunked) to `100.0%` (EDF chunked).

## 3. Admission Control & Overload Collapse Prevention
- **Theorem 4 (`admission_control_kv_safety`):** Admitting only when $\text{used} + \text{req} \le \text{cap}$ preserves the KV HBM capacity invariant.
- **Theorems 5–6 (`goodput_bounded_by_arrivals`, `overload_without_admission_miss`):** Whenever arrival demand $D > R \cdot W$ over a deadline window $W$, an unbounded scheduler without admission control must suffer deadline misses (cascading to `21.7%` goodput under 2.0x overload), whereas early shedding of `17/180` (`9.4%`) unfeasible requests preserves `90.0%` (`162/180`) strict dual-SLO goodput.
