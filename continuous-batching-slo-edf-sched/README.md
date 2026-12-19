# `continuous-batching-slo-edf-sched`

**Wave 33 Research Lab:** Preemptive Earliest-Deadline-First (EDF) + chunked-prefill admission control for strict TTFT + TPOT goodput maximization under bursty arrivals.

## Problem Statement
LLM serving under bursty mixed-length traffic (70% short interactive prompts `128–384` tok with `260 ms` TTFT SLO; 30% long prompts `2048–3584` tok with `1100 ms` TTFT SLO; all requiring `TPOT <= 36 ms`) suffers three failure modes: monolithic prefill stalls active decodes (`p99 TPOT > 1,100 ms`), FIFO chunked prefill head-of-line blocks urgent short prompts behind long prompts, and unbounded queues collapse goodput under bursty 2.0x overload.

## Pathways Tested
1. **`Preemptive-EDF-ChunkedPrefill` (`[PROMISING]`):** Roofline-budgeted chunked prefill (`C_max = 512`) prioritizing active decodes and ordering prefill slices by Earliest TTFT Deadline First. In nominal bursty traffic, achieves `100.0%` (`160/160`) dual-SLO goodput (`p99 TPOT = 29.5 ms`) vs `77.5%` (`124/160`) for `FIFO-Chunked-NoAdmission` (`+22.5pp`) and `27.5%` (`44/160`) for `FCFS-Monolithic-Prefill` (`3.64x`).
2. **`WorkConserving-Admission-EDF` (`[PROMISING]`):** Adds fast SLO-feasibility + KV-capacity admission control. Maintains `100.0%` (`160/160`, `0` shed) in nominal traffic, and under 2.0x bursty overload (`180` requests) sustains `90.0%` (`162/180`) strict dual-SLO goodput (`p95 TTFT = 938.3 ms`, `p99 TPOT = 31.2 ms`, shedding only `17` unfeasible requests) — `4.15x` higher goodput than unbounded EDF (`21.7%`), `6.75x` vs FIFO chunked (`13.3%`), and `32.4x` vs FCFS monolithic (`2.8%`).
3. **`FCFS-Monolithic-Prefill` (`[NOT PROMISING]`):** Unchunked prefill blows out `p99 TPOT` to `1194.8 ms` (nominal) and `1804.0 ms` (overload), collapsing goodput to `27.5%` and `2.8%`.
4. **`FIFO-Chunked-NoAdmission` (`[NOT PROMISING]`):** Protects TPOT (`29.3–31.3 ms`) but suffers head-of-line TTFT misses (`77.5%` nominal, `13.3%` overload).
5. **`Unbounded-NoAdmission-EDF` (`[NOT PROMISING]` under overload):** Without admission control during 2.0x bursty overload, unbounded queue backlog collapses goodput from `90.0%` down to `21.7%` (`39/180`).

## Reproduction
```bash
/usr/bin/lean continuous-batching-slo-edf-sched/proofs.lean
python3 continuous-batching-slo-edf-sched/verify.py
pytest -q continuous-batching-slo-edf-sched/
```
