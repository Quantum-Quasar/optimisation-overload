# Ledger: Zero-Overhead eBPF + Hardware-Counter Telemetry & Causal Straggler Localization
- **Directory:** `gpu-telemetry-anomaly-ebpf-zero/`
- **Audit Section(s):** Wave 50 — 100K-GPU Telemetry & Straggler Root-Cause Localization
- **Verification Contract:** `python3 gpu-telemetry-anomaly-ebpf-zero/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `eBPF-RingBuf-CountMin-Sketch` (Algo 1) | `[PROMISING]` | `0.0893%` step overhead (`124.3x` vs F1), `0.512 Gbps` control-plane BW (`6,000.0x` vs F1, `0.128%` of 400 Gbps spine), `112.0 ms` localization latency | Exact analytical BW/overhead model + 9 Lean 4 theorems | Zero-copy eBPF ring buffer + async 100 ms `mmap` DCGM/PMU + 3-level tree sketch stays `<0.25%` overhead up to 100K+ GPUs |
| `Causal-Collective-DAG-Localizer` (Algo 2) | `[PROMISING]` | `100.0%` top-1 precision & recall, `0.0%` victim FP rate, `100.0%` shared-rail fault accuracy across 240 fault episodes (`118.4 ms` latency) | Exact arrival-skew separation (`proofs.lean` Thm 4) + deterministic sim (seed `20261218`) | Requires collective entry timestamps + async HW counters; breaks if simultaneous multi-root faults affect >50% of a collective group without ECN correlation |
| `Full-CUPTI-Sync-Trace-Ship` (F1) | `[NOT PROMISING]` | `11.1%` step slowdown, `3,072.0 Gbps` ingest load (`768.0%` of 400 Gbps spine), `2,633.8 ms` latency | Exact analytical model + Lean 4 Thm 2, 9 | Unfiltered synchronous CUPTI Activity flush stalls critical path and saturates telemetry spine above ~13K GPUs |
| `Naive-StepTime-Outlier-Blame` (F2) | `[NOT PROMISING]` | `0.0%` top-1 root-cause precision, `56.14%` victim FP rate, `0.0%` rail-fault accuracy, `840.0 ms` latency | Exact barrier-wait paradox (`proofs.lean` Thm 3) + deterministic sim | Early-arriving innocent victims spend strictly longer spinning in `ncclAllReduce` than the late-arriving straggler |

## Reusable Verified Primitives (For Other Problems)
- **`BarrierArrivalSkewSeparator`**: In synchronous collectives, ranking by arrival skew $\Delta_i = t_{\text{enter},i} - \min_j t_{\text{enter},j}$ instead of collective wait duration $t_{\text{exit}} - t_{\text{enter},i}$ strictly separates root-cause stragglers from barrier victims (`gpu-telemetry-anomaly-ebpf-zero/simulator.py`, `proofs.lean` Theorems 3–4).
- **`HierarchicalSketchTreeReduction`**: Replacing per-kernel raw event shipping with 100 ms per-node 512 B sketches aggregated over a 3-level node/ToR/spine tree cuts control-plane traffic by `6,000x` at 100K GPUs (`gpu-telemetry-anomaly-ebpf-zero/simulator.py`, `proofs.lean` Theorems 1, 6, 9).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Full-CUPTI-Sync-Trace-Ship` — enable synchronous CUPTI Activity API on all 100K GPUs and stream raw 64 B kernel records to a centralized 400 Gbps collector.
  - **`breaks_at`:** Training overhead exceeds `10%` at kernel launch rate `60 kHz` (`1.85 us/kernel` = `11.1%`), and raw ingest hits `3,072.0 Gbps` (`7.68x` the `400 Gbps` spine cap; saturates 400 Gbps above `13,020` GPUs).
  - **`salvage`:** Hardware PMU/DCGM counter semantics (NVLink CRC, HBM ECC, throttle bitmasks) remain essential when polled asynchronously via `mmap` at `10 Hz` instead of synchronous per-kernel CUPTI callbacks.
  - **`closeness`:** Viable only for short-duration single-node or `<1,000`-GPU targeted profiling bursts when triggered on demand after `Causal-Collective-DAG-Localizer` isolates a suspect node.
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-StepTime-Outlier-Blame` — flag ranks with highest `ncclAllReduce` wait duration as stragglers.
  - **`breaks_at`:** Fails on 100% of pre-barrier compute stalls in any synchronous group $G \ge 2$ (`0.0%` top-1 precision, `56.14%` victim FP rate at $G = 16$) because victim wait $t_s - t_v > 0$ strictly exceeds straggler wait $0$.
  - **`salvage`:** Collective wait spikes remain useful as a cheap global *trigger* indicating that *some* rank or rail in the group stalled, provided root-cause attribution switches to arrival skew + HW counter deltas.
  - **`closeness`:** Only works for purely asynchronous point-to-point stalls where the stalled rank itself blocks inside the network call rather than before barrier entry.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Causal-Collective-DAG-Localizer` to coupled multi-dimensional TP+PP+EP+DP meshes with overlapping async communication streams.
- [ ] Integrate automated quarantine/elastic-rank replacement triggers with sub-second RDMA checkpointless failover.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 50 (100K-GPU Telemetry):** `[Empirical Note — Promising]` Zero-copy eBPF ring buffers + async 100 ms `mmap` DCGM sketches (`eBPF-RingBuf-CountMin-Sketch`) achieve `0.0893%` step overhead and `0.512 Gbps` fabric bandwidth (`6,000x` lower than raw CUPTI), while arrival-skew + rail-voting (`Causal-Collective-DAG-Localizer`) achieves `100.0%` top-1 straggler precision and `0.0%` victim false positives.
- **Wave 50 (100K-GPU Telemetry):** `[Empirical Note — Not Promising / Falsified]` Synchronous CUPTI raw trace shipping (`11.1%` overhead, `3,072 Gbps` ingest) and barrier-blind collective-wait blaming (`0.0%` precision, `56.14%` victim FP) are formally falsified at 100K-GPU scale.
