# Ledger: Offline 24-Hour Batch-API Sequence Packing & Spot-GPU Scheduling
- **Directory:** `batch-inference-offline-binpack/`
- **Audit Section(s):** `Sec 6.6`
- **Verification Contract:** `python3 batch-inference-offline-binpack/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `LengthSorted-FFD-Spot-Checkpoint` | `[PROMISING]` | `93.7M tok/$` (`8.83x` > FIFO-OD, `3.27x` > Sorted-OD), `99.5%` pack eff, `0.7%` preemption waste, `9.0h` wall (`SLA PASS`) | Yes (exact token conservation) | Global length sorting eliminates `99.2%` of padding waste and composes multiplicatively with `3.33x` checkpointed Spot arbitrage |
| `WindowBucket-Spot-Hybrid` | `[PROMISING]` | `78.2M tok/$` (`7.37x` > FIFO-OD), `83.0%` pack eff, `0.6%` preemption waste, `10.8h` wall (`SLA PASS`) | Yes | Streaming 128-job window bucketing captures most packing gains without waiting for full 24h queue ingestion |
| `FIFO-Padded-OnDemand` | `[NOT PROMISING]` | `10.6M tok/$` (`1.00x`, `$286.81`), `36.8%` pack eff (`63.2%` padding waste), `23.9h` wall | Yes | Mixing `256`- and `6144`-token jobs in FIFO batches wastes `63.2%` of FLOPs at `$3.00/hr` On-Demand rates |
| `Naive-Spot-NoCheckpoint-MacroBatch` | `[NOT PROMISING]` | `18.8M tok/$` (`1.77x`), `46.9%` preemption waste, `45.0h` wall (**`SLA FAIL`**) | Yes | Uncheckpointed `3.5h` macro-batches exceed Spot `MTBF=3.0h`, causing exponential restart churn |
| `LengthSorted-OnDemand-Only` | `[NOT PROMISING]` | `28.6M tok/$` (`2.70x` — misses `3.5x` target), `99.5%` pack eff, `$106.24` cost | Yes | Eliminates padding waste but forfeits `3.33x` Spot GPU price arbitrage |

## Reusable Verified Primitives (For Other Problems)
- **Rearrangement Length-Sorted Batch Packing (`_pack_batches`, Lean: `sorted_two_batch_strict_dominance`)**: Provably optimal contiguous length-sorted batching lifting packing efficiency from `36.8%` to `99.5%`.
- **Micro-Batch Checkpointed Spot Arbitrage (`_simulate_spot_execution`, Lean: `checkpoint_loss_bounded`, `multiplicative_tpd_composition`)**: Bounds Spot preemption loss to `<0.8%` via `120 s` checkpointing while preserving `3.33x` hourly cost reduction.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Naive-Spot-NoCheckpoint-MacroBatch` — Running large uncheckpointed `3.5h` offline macro-batches directly on preemptible Spot GPUs.
  - **`breaks_at`:** Any Spot regime where uncheckpointed chunk duration $T \ge \text{MTBF}$ (`3.5h > 3.0h`): repeated preemption restarts waste `46.9%` of billed GPU-hours, inflate wall time to `45.0h` (violating the `24h` SLA), and collapse TPD gain to `1.77x`.
  - **`salvage`:** Spot GPU pricing (`$0.90/hr`) itself yields `3.33x` savings once paired with `120 s` micro-batch progress checkpointing.
  - **`closeness`:** Only viable if Spot `MTBF > 20 * T` (e.g., `MTBF > 70h` stable spot pools).
- **`kind`:** `known_barrier`
  - **`strategy`:** `LengthSorted-OnDemand-Only` — Sorting offline jobs by length while keeping execution on `$3.00/hr` On-Demand GPUs.
  - **`breaks_at`:** Even at near-perfect `99.5%` packing efficiency, On-Demand pricing caps TPD gain at `2.70x` (strictly below the `3.5x` target).
  - **`salvage`:** Global FFD length sorting is a direct multiplicative prerequisite for `LengthSorted-FFD-Spot-Checkpoint`.
  - **`closeness`:** Can exceed `3.5x` on On-Demand only if baseline FIFO packing efficiency is even worse (`<28%`, e.g., `B >= 32` extreme skew).
- **`kind`:** `known_barrier`
  - **`strategy`:** `FIFO-Padded-OnDemand` — Serving offline 24h batch jobs using online-style unsorted FIFO batching on On-Demand GPUs.
  - **`breaks_at`:** Heavy-tailed sequence distributions (`256`–`6144` tokens at `B=16`) where a single long sequence pads 15 short sequences, wasting `63.2%` of GPU FLOPs (`10.6M tok/$`).
  - **`salvage`:** Simple FIFO dispatch order with zero queueing delay.
  - **`closeness`:** Only competitive when all offline prompts share nearly identical lengths (`CV < 0.05`) and zero Spot capacity exists.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Dynamic deadline-slack On-Demand fallback controller when Spot capacity droughts exceed `4` continuous hours.
- [ ] Joint length-sorted packing with ragged FlashAttention variable-length (`varlen`) kernels to pack mixed-length remainders.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.6:** `[Empirical Note — Promising]` Length-sorted FFD packing + `120 s` checkpointed Spot scheduling (`batch-inference-offline-binpack/`) achieves `93.7M tok/$` (`8.83x` over FIFO-OD, `99.5%` packing efficiency, `0.7%` preemption waste, `9.0h` wall time).
- **Section 6.6:** `[Empirical Note — Not Promising / Falsified]` Uncheckpointed Spot macro-batches (`46.9%` preemption waste, `45.0h` SLA miss) and On-Demand-only sorting (`2.70x < 3.5x`) are falsified.
