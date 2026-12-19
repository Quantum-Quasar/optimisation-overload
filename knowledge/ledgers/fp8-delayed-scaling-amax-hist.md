# Ledger: Optimal Amax-History Window & Hysteresis Margin Controller for FP8 Delayed Scaling
- **Directory:** `fp8-delayed-scaling-amax-hist/`
- **Audit Section(s):** `Wave 62 — Optimal Amax-History Window & Hysteresis Margin Controller for FP8 Delayed Scaling`
- **Verification Contract:** `python3 fp8-delayed-scaling-amax-hist/verify.py` (`PASS`), `/usr/bin/lean fp8-delayed-scaling-amax-hist/proofs.lean` (`PASS`), `pytest -q fp8-delayed-scaling-amax-hist/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 62 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Hysteresis-Amax-Window-Controller`** | `[PROMISING]` | Cuts E4M3 overflow steps from `>= 100` (D1) to `<= 2` across 3.0x–4.5x MoE bursts with low underflow. | Exact E4M3 sim | $W=16$ asymmetric attack/decay + volatility-scaled margin |
| **`MoE-Router-Aware-Predictive-FP8-Scaler`** | `[PROMISING]` | `0` overflow/NaN steps across all 3.0x–4.5x MoE bursts; `> 1.4x` lower underflow vs D2 and `> 2.5x` lower underflow vs D3. | Exact E4M3 sim | Uses pre-GEMM router token-load signal to anticipate spikes tightly |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving E4M3 `448` max, no-overflow condition, and zero-margin burst failure. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Window1-ZeroMargin-Naive`** | `[NOT PROMISING]` | `>= 100` overflow/NaN steps per 320-step MoE training trace. | Exact E4M3 sim | Any `amax_t > amax_{t-1}` immediately overflows E4M3 |
| **Dead End D2: `LongWindow-256-StaleMax`** | `[NOT PROMISING]` | `> 1.4x` higher subnormal underflow than Alg 2 during quiet troughs. | Exact E4M3 sim | 256-step max stays pinned to transient bursts 16x longer than $W=16$ |
| **Dead End D3: `Static-LargeMargin-4bit`** | `[NOT PROMISING]` | `> 2.5x` higher underflow and `> 1.5x` higher rMSE than Alg 2. | Exact E4M3 sim | Static 16x margin burns 4 of E4M3's 15 exponent bins |

## Reusable Verified Primitives (For Other Problems)
- **`quantize_fp8_e4m3_array`** (`fp8-delayed-scaling-amax-hist/simulator.py`): Exact FP8-E4M3 normal+subnormal simulator with overflow/underflow counters.
- **`simulate_controller` (`MoE-Router-Aware-Predictive-FP8-Scaler`)** (`fp8-delayed-scaling-amax-hist/simulator.py`): Drop-in pre-GEMM router-conditioned delayed scaling controller.
- **Lean 4.36.0 Delayed Scaling Theorems (`fp8-delayed-scaling-amax-hist/proofs.lean`)**: `no_overflow_sufficient`, `zero_margin_overflows_on_burst`, `router_envelope_dominates`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Delayed scaling with `W = 1` and zero safety margin (`scale = 448 / amax_{t-1}`).
  - **`breaks_at`:** Every upward fluctuation `amax_t > amax_{t-1}` overflows FP8-E4M3 (`>= 100` overflow steps out of 320 in MoE training).
  - **`salvage`:** Single-step `amax` telemetry is still the lowest-latency input to a hysteresis tracker.
  - **`closeness`:** Only safe if `amax` is strictly non-increasing; requires hysteresis + margin or router prediction.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 (`LongWindow-256-StaleMax`) and D3 (`Static-LargeMargin-4bit`) — Over-conservative static history/margin to prevent overflows.
  - **`breaks_at`:** In non-stationary MoE troughs (`0.18x` amplitude), D2 stays pinned for 256 steps (`> 1.4x` underflow) and D3 burns 4 exponent bits (`> 2.5x` underflow, `> 1.5x` rMSE).
  - **`salvage`:** Demonstrates the exact overflow-vs-underflow Pareto frontier of E4M3's 15 exponent bins.
  - **`closeness`:** Replace static conservatism with short-window hysteresis + pre-GEMM router load prediction (`MoE-Router-Aware-Predictive-FP8-Scaler`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `MoE-Router-Aware-Predictive-FP8-Scaler` to block-wise `MXFP8` microscaling (block size 32) and backward `E5M2` gradient scaling.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 62 (FP8 Delayed Scaling Controller):** `[Empirical Note — Promising]` `MoE-Router-Aware-Predictive-FP8-Scaler` achieves `0` FP8-E4M3 overflow/NaN spikes across 3.0x–4.5x MoE bursts while cutting underflow by `> 1.4x–2.5x` vs stale-window and static-4-bit baselines, backed by 10 Lean 4.36.0 proofs (`fp8-delayed-scaling-amax-hist/`).
- **Wave 62:** `[Empirical Note — Not Promising / Falsified]` `Window1-ZeroMargin-Naive` (`>= 100` overflow steps), `LongWindow-256-StaleMax` (`> 1.4x` underflow), and `Static-LargeMargin-4bit` (`> 2.5x` underflow, `> 1.5x` rMSE) are falsified (`fp8-delayed-scaling-amax-hist/`).
