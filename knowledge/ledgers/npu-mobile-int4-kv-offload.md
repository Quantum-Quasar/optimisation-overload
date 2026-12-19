# Ledger: Smartphone/Edge NPU + LPDDR5X Heterogeneous Prefill/Decode Splitting & Thermal-Envelope DVFS Control
- **Directory:** `npu-mobile-int4-kv-offload/`
- **Audit Section(s):** `Wave 40 — Smartphone/Edge NPU + LPDDR5X Heterogeneous Prefill/Decode Splitting & Thermal-Envelope DVFS Control`
- **Verification Contract:** `python3 npu-mobile-int4-kv-offload/verify.py` (`PASS`)
- **Last Updated:** Wave 40 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`HeteroSplit-NPU-LPDDR5X`** (80 TOPS NPU Prefill + Double-Buffered Group-64 INT4 KV Offload) | `[PROMISING]` | **`51.43x`** faster prefill TTFT vs F1 (`497.78` vs `25600.00 ms`), **`3.56x`** KV BW reduction (`36864` vs `131072 B/tok`), **`2.22x`** faster sustained decode vs F1 (`16.42` vs `7.38 tok/s`) & **`1.30x`** vs F3 (`12.60 tok/s`) | **Approximate KV** (`0.99635` attn out cos sim, `0.01673` L1 err) / **Exact** SRAM & RAM accounting (9 Lean 4 theorems) | Breaks at >48K context where INT4 KV exceeds remaining 8 GB unified RAM headroom |
| **`ThermalMPC-DVFS`** (2-Node RC Thermal Model-Predictive OPP Governor) | `[PROMISING]` | **`0`** thermal violations (vs `2` for F2), **`1.70x`** lower p99 TPOT vs F2 (`64.00` vs `109.04 ms`), **`1.10x`** higher sustained throughput (`16.42` vs `14.93 tok/s`) at lower mean power (`9.10` vs `9.69 W`) | **Yes** (deterministic 2-node RC thermal ODE + cubic Jensen Lean proof) | Breaks if ambient temperature exceeds `40 C` where steady-state thermal dissipation falls below minimum OPP leakage |
| **`All-CPU-LPDDR5X-FP16`** (F1) | `[NOT PROMISING]` | `25600.00 ms` prefill TTFT (`51.43x` worse), `135.42 ms` mean TPOT, `7.38 tok/s` (`2.22x` slower) | Yes | Mobile CPU (1.6 TFLOPS) is compute-bound on 2048-token prefill and serialized on FP16 KV decode (`npu_prefill_dominates_cpu`) |
| **`Reactive-Thermal-Trip-DVFS`** (F2) | `[NOT PROMISING]` | `2` thermal violations (`85.05 C` peak die), `109.04 ms` p99 TPOT (`1.70x` worse), `9.69 W` mean power, `14.93 tok/s` | Yes | Sawtooth 100%->35% oscillation wastes power via cubic convexity (`cubic_power_jensen_dvfs`) and causes severe tail jitter |
| **`Naive-Sync-KV-Offload`** (F3) | `[NOT PROMISING]` | `79.39 ms` mean TPOT (`1.30x` worse), `82.21 ms` p99 TPOT, `12.60 tok/s` | Yes | Serializing blocking FP16 KV fetches with weight streaming forfeits DMA overlap (`double_buffer_hides_kv_latency`) |

## Reusable Verified Primitives (For Other Problems)
- **`quantize_dequantize_kv_int4` (`npu-mobile-int4-kv-offload/simulator.py`)**: Group-64 INT4 KV quantizer with FP16 scale+zero-point achieving `3.56x` bandwidth compression and `0.99635` attention output cosine similarity.
- **`cubic_power_jensen_dvfs` (`npu-mobile-int4-kv-offload/proofs.lean`)**: Machine-checked Lean 4.36.0 proof of $2 f_{\text{mid}}^3 < f_{\text{lo}}^3 + f_{\text{hi}}^3$, certifying smooth DVFS power dominance over sawtooth throttling for any cubic-power CMOS device.
- **`double_buffer_hides_kv_latency` (`npu-mobile-int4-kv-offload/proofs.lean`)**: Reusable overlap bound $\max(t_w, t_{kv}) < t_w + t_{kv}$ saving $\min(t_w, t_{kv})$.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Running 7B prefill and FP16-KV decode entirely on mobile big CPU cores (`All-CPU-LPDDR5X-FP16`).
  - **`breaks_at`:** 2048-token prefill requires `28.67 TFLOPs`; at `1.6 TFLOPS` (`70%` eff), TTFT hits `25.6 s` (`51.43x` slower than 80 TOPS NPU), and serialized decode drops to `7.38 tok/s`.
  - **`salvage`:** Mobile CPU remains useful for lightweight token sampling, detokenization, and DMA orchestration while NPU executes dense/KV math.
  - **`closeness`:** Viable only for tiny `<0.5B` models with `<128`-token prompts.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Reactive OS thermal-trip DVFS (`Reactive-Thermal-Trip-DVFS`) running 100% boost until `85.0 C` die trip, then clamping to `35%` frequency.
  - **`breaks_at`:** Under warm handheld sustained decode (`>10 s`), boost triggers `85.05 C` die trip (`2` violations), clamping TPOT to `109.04 ms` p99 (`1.70x` worse) and burning `9.69 W` vs `9.10 W` for lower sustained throughput (`14.93` vs `16.42 tok/s`).
  - **`salvage`:** Hardware thermal trip remains necessary as a last-resort safety fuse beneath a predictive MPC governor.
  - **`closeness`:** Only competitive for short `<3 s` bursts on a cold device (`T_die < 45 C`) that finish before hitting `T_die_crit`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Blocking synchronous per-layer LPDDR5X FP16 KV fetch (`Naive-Sync-KV-Offload`) without INT4 compression or SRAM double buffering.
  - **`breaks_at`:** At 2048+ context, `131072 B/tok` FP16 KV serialized with weight reads + `32 x 0.45 ms` layer barriers inflates mean TPOT to `79.39 ms` (`1.30x` worse) and cuts sustained throughput to `12.60 tok/s`.
  - **`salvage`:** LPDDR5X KV paging itself works once paired with group-64 INT4 compression and 12 MB double-buffered SRAM prefetch.
  - **`closeness`:** Overhead becomes negligible only at very short context (`<256` tokens) where KV traffic is `<1%` of weight reads.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ThermalMPC-DVFS` with adaptive speculative-decoding draft length ($K \in \{0, 2, 4\}$) co-scheduled with OPP frequency under skin-temperature constraints.
- [ ] Compose `HeteroSplit-NPU-LPDDR5X` with cross-layer KV sharing to extend 8 GB mobile context beyond `64K` tokens.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 40 (Mobile NPU + LPDDR5X INT4 KV Offload & Thermal DVFS):** `[Empirical Note — Promising]` `HeteroSplit-NPU-LPDDR5X` + `ThermalMPC-DVFS` cuts 7B prefill TTFT `51.43x` vs CPU (`497.78` vs `25600 ms`), compresses KV traffic `3.56x` (`0.99635` attn out cos sim), boosts sustained decode to `16.42 tok/s` (`2.22x` vs CPU, `1.30x` vs sync FP16), and eliminates thermal violations (`0` vs `2`, `1.70x` lower p99 TPOT vs reactive DVFS; 9 Lean 4 theorems verified). `[Empirical Note — Not Promising]` All-CPU prefill stalls at `25.6 s`, reactive thermal-trip DVFS spikes p99 TPOT to `109.04 ms` while burning more power (`9.69 W`), and blocking FP16 KV offload degrades decode by `1.30x`.
