# Ledger: Predictive Cold-Start-Aware GPU Autoscaling & RDMA/NVMe Weight-Streaming Restore
- **Directory:** `open-weights-serving-slo-autoscale/`
- **Audit Section(s):** Wave 50 — Open-Weights Serving Autoscaling & Weight-Streaming Snapshot Restore
- **Verification Contract:** `python3 open-weights-serving-slo-autoscale/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `LayerStream-RDMA-NVMe-Restore` (Algo 1) | `[PROMISING]` | `1.62 s` effective cold start (`29.63x` vs S3 `48.0 s`), `0.0%` SLO violations (`0/417,696`), `35.68` GPU-hrs (`-73.8%` vs F2), `27.74%` idle waste | Exact restore physics + 9 Lean 4 theorems + deterministic 3,600s trace | Pipelining Layer-1 prefill over 50 GB/s peer-GPU RDMA + CRIU/CUDA snapshot eliminates the S3 cold-start cliff; requires peer warm replica or local NVMe cache |
| `Predictive-LeadTime-MPC-Autoscale` (Algo 2) | `[PROMISING]` | `0.0%` SLO violations (`0/417,696`), `38.21` GPU-hrs (`-71.9%` vs F2, `-12.0%` vs F1), `32.52%` idle waste, conformal lead-time pre-warming | Exact backlog-zero proof (`proofs.lean` Thm 4) + deterministic trace | EWMA-smoothed lead-time forecasting + conformal margin prevents violations even on step-function spikes where reactive thresholds lag |
| `Reactive-HPA-S3-ColdStart` (F1) | `[NOT PROMISING]` | `26.34%` TTFT SLO violations (`110,014` requests), `48.0 s` cold start, `43.43` GPU-hrs (`49.08%` idle waste) | Exact backlog lower bound (`proofs.lean` Thm 3) + deterministic trace | 48 s S3 pull + CUDA init outlasts 11–15 s burst ramps, causing runaway backlog and wasting GPU-seconds during cold warmup |
| `Static-Peak-HotPool` (F2) | `[NOT PROMISING]` | `0.0%` SLO violations, but `136.0` GPU-hrs (`3.81x` Algo 1, `3.56x` Algo 2) with `81.04%` idle GPU waste | Exact idle-waste bound (`proofs.lean` Thm 6) + deterministic trace | Always-on provisioning for 99.9th-percentile flash crowds burns >80% of fleet spend idling |

## Reusable Verified Primitives (For Other Problems)
- **`LayerPipelinedRDMASnapshotRestore`**: Overlapping first-layer forward-pass compute with 400G peer-GPU RDMA weight streaming + pre-initialized CUDA snapshot cuts 70B cold start `29.63x` (`48.0 s -> 1.62 s`) (`open-weights-serving-slo-autoscale/simulator.py`, `proofs.lean` Theorems 1, 2, 8, 9).
- **`EWMAConformalLeadTimeMPC`**: Smoothing arrival velocity with EWMA ($\alpha = 0.45$) before projecting across restore lead time $\Delta_{\text{cold}}$ avoids white-noise amplification while maintaining `0.0%` SLO violations and `>71%` GPU savings vs static hot pools (`open-weights-serving-slo-autoscale/simulator.py`, `proofs.lean` Theorems 4, 5, 7).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Reactive-HPA-S3-ColdStart` — scale out reactively at 85% utilization by pulling 70 GB FP8 weights from S3 (`2 GB/s`) and running cold CUDA/graph init (`13 s`).
  - **`breaks_at`:** Total cold start `48.0 s` exceeds burst ramp times (`11–15 s`), accumulating massive backlog ($T_{\text{cold}}(\lambda - \mu) > 0$) that violates `26.34%` of all requests (`110,014` violations) and paradoxically consumes *more* GPU-hours (`43.43`) than fast-restore autoscaling (`35.68`).
  - **`salvage`:** Standard utilization-threshold HPA logic becomes viable once cold start drops below `~2 s` via `LayerStream-RDMA-NVMe-Restore`.
  - **`closeness`:** Only works for slow diurnal ramps (`> 10 min` ramp duration) or tiny models (`< 3 GB` weights) where S3 pull finishes in `< 2 s`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Static-Peak-HotPool` — keep `34` 4-GPU replicas (`136` GPUs) permanently hot to absorb 99.9th-percentile spikes with zero cold starts.
  - **`breaks_at`:** Under bursty open-weights traffic (peak-to-mean ratio `~4.9x`), `81.04%` of provisioned GPU-hours sit idle (`136.0` vs `35.68–38.21` GPU-hrs), inflating serving cost by `3.56x–3.81x` for zero SLO advantage over `Predictive-LeadTime-MPC-Autoscale`.
  - **`salvage`:** Maintaining a minimal base hot pool (`4` replicas = `16` GPUs) remains essential as the RDMA peer-copy source for `LayerStream-RDMA-NVMe-Restore`.
  - **`closeness`:** Only justified when peak-to-mean traffic ratio `< 1.25` or when idle hot replicas are monetized via preemptible Batch valley-filling (`inference-pricing-sla-queue-econ/`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `LayerStream-RDMA-NVMe-Restore` to multi-model LoRA/MoE clusters sharing a unified NVMe/CXL weight cache across 20+ open-weights checkpoints.
- [ ] Compose `Predictive-LeadTime-MPC-Autoscale` with `ValleyFill-Capacity-Reservation-DP` so warming/standby replicas serve preemptible Batch tokens between bursts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 50 (Open-Weights Autoscaling):** `[Empirical Note — Promising]` Pipelined layer-wise RDMA/NVMe snapshot restore (`LayerStream-RDMA-NVMe-Restore`) cuts 70B cold start `29.63x` (`48.0 s -> 1.62 s`), and paired with EWMA conformal lead-time MPC (`Predictive-LeadTime-MPC-Autoscale`) achieves `0.0%` TTFT SLO violations while cutting GPU-hours `71.9%–73.8%` vs static hot pools.
- **Wave 50 (Open-Weights Autoscaling):** `[Empirical Note — Not Promising / Falsified]` Reactive HPA with S3 weight pulls (`26.34%` SLO violations) and static peak hot pools (`81.04%` idle GPU waste, `3.81x` cost) are formally falsified under bursty open-weights serving.
