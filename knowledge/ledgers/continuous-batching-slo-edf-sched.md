# Ledger: Preemptive EDF + Chunked-Prefill Admission Control for Dual-SLO Goodput
- **Directory:** `continuous-batching-slo-edf-sched/`
- **Audit Section(s):** `Sec 4.7 (Wave 33 — Preemptive EDF + Chunked-Prefill Admission Control for Dual-SLO Goodput)`
- **Verification Contract:** `python3 continuous-batching-slo-edf-sched/verify.py` (`PASS`)
- **Last Updated:** Wave 33 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Preemptive-EDF-ChunkedPrefill`** | `[PROMISING]` | Nominal bursty traffic: `100.0%` (`160/160`) dual-SLO goodput, `p99 TPOT = 29.5 ms` (`+22.5pp` vs FIFO-Chunked `77.5%`, `3.64x` vs FCFS-Monolithic `27.5%`) | Exact discrete-event sim (Lean Theorems 1, 3, 7–9) | Must be paired with admission control under `>1.2x` sustained overload |
| **`WorkConserving-Admission-EDF`** | `[PROMISING]` | Nominal: `100.0%` (`0` shed); 2.0x bursty overload: `90.0%` (`162/180`, `p95 TTFT = 938.3 ms`, `p99 TPOT = 31.2 ms`, `17` shed) — `4.15x` vs unbounded EDF (`21.7%`), `6.75x` vs FIFO-Chunked (`13.3%`), `32.4x` vs FCFS-Monolithic (`2.8%`) | Exact conservation & KV safety (Lean Theorems 4–6) | Sheds unfeasible requests early (returns 429 / defers to spillover replica) |
| **`FCFS-Monolithic-Prefill`** | `[NOT PROMISING]` | Blows out `p99 TPOT` to `1194.8 ms` (nominal) and `1804.0 ms` (overload); goodput collapses to `27.5%` and `2.8%` | Exact counterexample (Lean Theorem 2) | Unchunked 2K–3.5K prefills stall all active decode sequences |
| **`FIFO-Chunked-NoAdmission`** | `[NOT PROMISING]` | Goodput drops to `77.5%` (nominal) and `13.3%` (overload, `p95 TTFT = 2035.0 ms`) | Exact sim comparison | FIFO ordering head-of-line blocks urgent `260 ms`-SLO short prompts behind `3.5K` prompts |
| **`Unbounded-NoAdmission-EDF`** | `[NOT PROMISING]` | Under 2.0x overload, goodput collapses to `21.7%` (`39/180`, `p95 TTFT = 1972.0 ms`) vs `90.0%` with admission control | Exact pigeonhole barrier (Lean Theorem 6) | Admitting more work than capacity causes cascading TTFT misses across the entire queue |

## Reusable Verified Primitives (For Other Problems)
- **`Roofline-Chunked-EDF-Step` (`simulator.py:simulate_scheduler`, Lean Theorems 1, 3, 8):** Decode-first + EDF-ordered chunked prefill (`C_max = 512`) guaranteeing `p99 TPOT < 32 ms` and `100.0%` nominal dual-SLO goodput.
- **`SLO-Feasibility-Admission-Gate` (`simulator.py:simulate_scheduler`, Lean Theorems 4–6):** $O(Q)$ deadline-prefix workload estimator + KV capacity check preventing overload goodput collapse (`90.0%` vs `21.7%`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `FCFS-Monolithic-Prefill` — running full prompt prefills without chunking in FCFS order.
  - **`breaks_at`:** Any prompt `L_p >= 2048` takes `> 85 ms` (`> 2.3x` the `36 ms` TPOT SLO), spiking `p99 TPOT` to `1194.8 ms` (nominal) and `1804.0 ms` (overload) and collapsing dual-SLO goodput to `27.5%` and `2.8%`.
  - **`salvage`:** Continuous batching decode loop is reusable; enforce `C_max = 512` chunked prefill immediately.
  - **`closeness`:** Viable only when all prompts are short (`L_p <= 512`) or TPOT SLO is relaxed (`> 250 ms`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** `FIFO-Chunked-NoAdmission` — chunked prefill (`C_max = 512`) in arrival-order FIFO without EDF or admission control.
  - **`breaks_at`:** Under bimodal deadlines (`260 ms` short vs `1100 ms` long), FIFO head-of-line blocking drops nominal goodput `-22.5pp` (`77.5%` vs `100.0%`) and overload goodput to `13.3%` (`p95 TTFT = 2035.0 ms`).
  - **`salvage`:** Chunked prefill protects TPOT (`29.3–31.3 ms`, `100%` TPOT SLO); replacing FIFO with preemptive EDF immediately recovers `100.0%` nominal goodput.
  - **`closeness`:** Matches EDF only when all requests have identical TTFT deadlines and prompt lengths.
- **`kind`:** `known_barrier`
  - **`strategy`:** `Unbounded-NoAdmission-EDF` — running preemptive EDF without admission control during 2.0x bursty overload.
  - **`breaks_at`:** When burst arrival rate exceeds server prefill capacity (`burst_intensity = 2.0`), queue depth grows past every request's TTFT deadline, collapsing goodput from `90.0%` (`162/180`) down to `21.7%` (`39/180`, `4.15x` collapse).
  - **`salvage`:** EDF ordering itself remains optimal for the admitted subset; adding the `SLO-Feasibility-Admission-Gate` recovers `90.0%` goodput by shedding only `17/180` (`9.4%`) unfeasible requests.
  - **`closeness`:** Optimal only when offered load stays strictly below `1.0x` service capacity.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `WorkConserving-Admission-EDF` with `disaggregated-pd-kv-quant-wire/` so prefill replicas shed/route overflow prompts to idle decode-adjacent prefill pools.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.7:** `[Empirical Note — Promising]` `Preemptive-EDF-ChunkedPrefill` + `WorkConserving-Admission-EDF` (`continuous-batching-slo-edf-sched/`, 9 Lean 4.36.0 core theorems) achieve `100.0%` (`160/160`, `p99 TPOT = 29.5 ms`) dual-SLO goodput in nominal bursty traffic (`+22.5pp` vs FIFO-Chunked, `3.64x` vs FCFS-Monolithic) and `90.0%` (`162/180`, `17` shed) under 2.0x bursty overload (`4.15x` vs unbounded EDF `21.7%`, `6.75x` vs FIFO-Chunked `13.3%`, `32.4x` vs FCFS-Monolithic `2.8%`).
- **Section 4.7:** `[Empirical Note — Not Promising / Falsified]` Monolithic FCFS prefill (`p99 TPOT = 1194.8–1804.0 ms`, `2.8%–27.5%` goodput), FIFO chunked prefill (`13.3%–77.5%`), and unbounded EDF under 2.0x overload (`21.7%`) are falsified.
