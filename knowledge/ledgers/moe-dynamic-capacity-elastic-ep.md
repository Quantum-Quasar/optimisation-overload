# Ledger: Elastic Expert-Parallel (EP) Load Shedding & Live Hot-Expert Replica Migration
- **Directory:** `moe-dynamic-capacity-elastic-ep/`
- **Audit Section(s):** `Sec 4.3 / Sec 4.6`
- **Verification Contract:** `python3 moe-dynamic-capacity-elastic-ep/verify.py` (`PASS`)
- **Last Updated:** Wave 17 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `ElasticEP-ShadowMig` (`Code -> Math -> Multilingual`, 64–256 GPUs) | `[PROMISING]` | `13.87×` (64 GPUs: `804.10 ms` vs `11155.85 ms`, `33.7%` MFU), `20.35×` (128 GPUs), `26.52×` (256 GPUs) vs `Static EPLB`; `0.00%` drops, `1.31×` imbalance, `<= 78.4 GB` HBM | Exact zero-drop conservation (`err=0`) | Bounded by `S_max = 3` shadow slots/GPU (`8.4 GB <= 10.0 GB` headroom); extreme skew shifts residual load to local dense fallback |
| `ElasticEP-ShadowMig` (sudden Zipf `s=0.0 -> 1.6`, 64 GPUs) | `[PROMISING]` | `700.52 ms/step` (`38.7%` MFU, `0.00%` drop, `q_pen=0.0153`, `75.6 GB` HBM) vs `Static EPLB` `5763.63 ms` (`8.23×`) & `C=2.0` `1002.22 ms` (`1.43×`, `37.7×` lower `q_pen`) | Exact zero-drop conservation (`err=0`) | Near-zero overhead at uniform `s=0.0` (`511.39 ms` vs `502.16 ms`) |
| Hysteresis-Gated Live Slot Migration (noisy oscillation `s=0.65`) | `[PROMISING]` | `0` migrations, `0` thrashing events (`768.50 ms`, `35.3%` MFU) vs zero-hysteresis `768` migrations / `728` reversals (`1583.70 ms`, `2.06×` slower) | Deterministic sim | Requires burst dwell `>= 2` steps before pre-warming |
| Pure Lean 4 `Init` Formal Proofs (`proofs.lean`) | `[PROMISING]` | `9` machine-checked pure `Init` theorems (`0 sorry`, `0 Mathlib`, `0` custom axioms) | Machine-checked | Covers replica ceiling bounds, monotonicity, HBM feasibility/OOM, break-even amortization, thrashing net loss, zero-drop conservation |
| Static EPLB (periodic offline rebalance, `R=25`) | `[MIXED]` | `0.00%` drop & `<= 78.4 GB` HBM, but `22.30×–65.16×` imbalance (`11.2 s–35.9 s/step`, `0.8%–2.4%` MFU) under domain shifts faster than rebalance window | Exact (`err=0`) | Works only on stationary or slowly varying workloads (`shift period >> R`) |
| Static `C=1.0` Hard Capacity Dropping | `[NOT PROMISING]` | Drop rate spikes from `0.63%` (`s=0.0`) to `41.25%` (`s=0.8`), `66.11%` (`s=1.2`), `82.66%` (`s=1.6`); `68.50%` drop on domain shifts (`17.0%` MFU) | Lossy (`q_pen=0.685–0.827`) | Hard per-expert cap truncates heavy Zipfian tails |
| Zero-Hysteresis Synchronous Live Migration | `[NOT PROMISING]` | `768` migrations, `728` thrashing reversals on 48-step noisy oscillation; `1583.70 ms/step` vs `768.50 ms` (`0.49×` net speedup, `17.1%` MFU) | Deterministic sim | Dwell `R = 1 < R_breakeven = ceil(M/S)`; un-prewarmed RDMA stall (`56 ms/expert`) exceeds straggler savings |
| Unbounded Hot-Expert Replica Migration | `[NOT PROMISING]` | Allocates `>= 4` shadow slots/GPU under `s=1.6` burst, pushing peak HBM to `81.2 GB > 80.0 GB` H100 limit (`OOM = True`) | HBM OOM | Violates HBM headroom (`4 × 2.8 GB = 11.2 GB > 10.0 GB`) |
| Over-Provisioned `C=2.0` Padded Dispatch | `[NOT PROMISING]` | Permanent `1.96×` latency tax at uniform `s=0.0` (`1002.22 ms` vs `511.39 ms`, halving MFU to `27.1%`) yet still drops `62.62%` on domain shifts & `76.86%` at `s=1.6` | Lossy at `s >= 0.8` | Static padding wastes compute/RDMA when uniform and still overflows on `s >= 1.2` bursts |

## Reusable Verified Primitives (For Other Problems)
- **`ElasticEPShadowMigPolicy`** (`moe-dynamic-capacity-elastic-ep/policies.py`): Bounded-HBM shadow replica pre-warming + hysteresis deadband (`[0.85, 1.35]`, `dwell=2`, `cooldown=4`) + dynamic token-cap overflow to local dense fallback with exact zero-drop conservation (`conservation_error == 0`).
- **`migration_breakeven_rounds(M, S)` & `peak_hbm_gb(slots, cfg)`** (`moe-dynamic-capacity-elastic-ep/cluster_model.py`): Exact analytical break-even round count `ceil(M / S)` and HBM feasibility guard matching Lean 4 Theorems 5–8.
- **ElasticEP Pure Lean 4 `Init` Proof Suite** (`moe-dynamic-capacity-elastic-ep/proofs.lean`): 9 reusable `Nat`-arithmetic theorems (`replica_load_upper_bound`, `replica_monotonic_load_reduction`, `hbm_budget_feasibility`, `unbounded_replica_oom_witness`, `migration_amortization_breakeven`, `migration_thrashing_net_loss`, `zero_drop_conservation_law`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Static `C = 1.0` hard capacity factor with token dropping (`static_c1_drop`).
  - **`breaks_at`:** Zipfian skew `s >= 0.8` (`41.25%` drop), worsening to `66.11%` at `s = 1.2`, `82.66%` at `s = 1.6`, and `68.50%` across `Code -> Math -> Multilingual` shifts (`q_pen = 0.6850`, MFU `17.0%`).
  - **`salvage`:** Achieves near-ideal `502.16 ms` (`53.7%` MFU, `0.63%` drop) under uniform routing (`s = 0.0`).
  - **`closeness`:** Only viable when auxiliary-loss or dynamic-bias routing keeps per-expert load strictly within `<= 1.05×` mean (no sudden domain bursts).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Zero-hysteresis, zero-cooldown, un-prewarmed live slot migration (`zero_hysteresis_mig`: `trigger_high = 1.05`, `trigger_low = 1.04`, `dwell = 1`, `prewarm_steps = 0`).
  - **`breaks_at`:** Alternating 1-step micro-bursts (`s = 0.65`, dwell `R = 1 < R_breakeven = ceil(56 ms / S)`): triggers `768` migrations and `728` thrashing reversals over 48 steps, inflating latency to `1583.70 ms/step` vs `768.50 ms` for `ElasticEP-ShadowMig` (`0.49×` net speedup, `17.1%` MFU).
  - **`salvage`:** Incremental per-expert replica routing (`ceilDiv L r`) remains exact once placement stabilizes.
  - **`closeness`:** Add dual-threshold hysteresis deadband (`[0.85, 1.35]`), `dwell_steps >= 2`, background RDMA pre-warming (`prewarm_steps = 2`), and break-even gating.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unbounded hot-expert shadow replication (`unbounded_replica_mig`, `max_shadow_slots_per_gpu = None`) targeting `<= 1.05×` imbalance under `s = 1.6` bursts.
  - **`breaks_at`:** `active_shadow >= 4` slots per GPU on 80 GB H100 (`70.0 GB` base/KV + `4 × 2.8 GB = 81.2 GB > 80.0 GB` HBM3 capacity -> `OOM = True`; formalized in Lean 4 Theorem 6).
  - **`salvage`:** D'Hondt / greedy hot-expert replication works cleanly inside a hard `S_max = 3` slot cap (`78.4 GB <= 80.0 GB`, Lean 4 Theorem 5).
  - **`closeness`:** Requires `>= 96 GB` HBM3e (H200 / B200) or FP4 expert weight quantization (`1.4 GB`/shard) to expand `S_max` without OOM.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Over-provisioned `C = 2.0` statically padded dispatch (`overprov_c2_pad`).
  - **`breaks_at`:** Uniform `s = 0.0` already suffers a `1.96×` latency penalty (`1002.22 ms` vs `511.39 ms`, MFU `27.1%` vs `53.0%`), AND heavy skew `s >= 1.2` still exceeds `2.0×` expert cap (`57.01%` drop at `s = 1.2`, `76.86%` at `s = 1.6`, `62.62%` on domain shifts).
  - **`salvage`:** Zero-drop coverage holds for mild skew (`s <= 0.4`) without dynamic routing metadata.
  - **`closeness`:** Replace static padding with dynamic grouped-GEMM + bounded shadow replicas + local dense fallback overflow.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `ElasticEP-ShadowMig` with `moe-ep-alltoall-overlap` (DeepEP 2-microbatch ping-pong + node-limited routing) and verify zero RDMA bandwidth collision between background shadow pre-warming and foreground All-to-All.
- [ ] Evaluate FP4/MXFP4 expert weight quantization for shadow slots (`1.4 GB`/shard) to double `S_max` from `3` to `6` slots/GPU within 80 GB HBM3.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 4.3 / Sec 4.6:** `[Empirical Note — Promising]` `ElasticEP-ShadowMig` combines bounded background-RDMA shadow replica pre-warming (`S_max = 3`, `<= 78.4 GB` HBM), hysteresis-gated live slot migration (`0` thrashing under 1-step micro-bursts), and dynamic token-cap overflow to local dense fallback (`0.00%` token drops, exact conservation `err = 0`), delivering `13.87×–26.52×` speedups over `Static EPLB` across 64–256 GPUs under `Code -> Math -> Multilingual` shifts and `8.23×` under sudden `s = 0.0 -> 1.6` Zipfian bursts, backed by 9 pure Lean 4 `Init` theorems.
- **Sec 4.3 / Sec 4.6:** `[Empirical Note — Not Promising / Falsified]` Static `C = 1.0` dropping (`66.11%–82.66%` drops at `s >= 1.2`), over-provisioned `C = 2.0` padding (`1.96×` uniform tax + `76.86%` drop at `s = 1.6`), zero-hysteresis live migration (`728` thrashing reversals, `2.06×` slowdown), and unbounded replica placement (`81.2 GB > 80.0 GB` HBM OOM) all break under realistic 64–256 GPU MoE bursts.
