# Ledger: RoCEv2 ECN/DCQCN Marking Threshold Tuning to Prevent PFC Deadlock & Incast Collapse
- **Directory:** `rocev2-pfc-ecn-dcqcn-tuning/`
- **Audit Section(s):** `Wave 80 — RoCEv2 ECN/DCQCN Marking Threshold Tuning to Prevent PFC Deadlock & Incast Collapse`
- **Verification Contract:** `python3 rocev2-pfc-ecn-dcqcn-tuning/verify.py` (`PASS`), `/usr/bin/lean rocev2-pfc-ecn-dcqcn-tuning/proofs.lean` (`PASS`), `pytest -q rocev2-pfc-ecn-dcqcn-tuning/` (`7 passed`)
- **Last Updated:** Loop 1 / Wave 80 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`BDP-Aware-DualSlope-ECN`** | `[PROMISING]` | `0` PFC pause ticks across 48:1–128:1 incast at 400GbE/800GbE with `97.1%–97.6%` goodput (`+10.3–11.6 pp` vs D2). | Exact fluid conservation (`< 1e-12 KB`) | Requires `Q_xoff >= 2.5 * BDP` switch headroom for full burst absorption |
| **`Telemetry-QueueSlope-Predictive-DCQCN`** | `[PROMISING]` | `0` PFC pause ticks, `97.0%–97.7%` goodput, and up to `17.8%` lower p99 queue latency vs Alg1 (`909.9 KB` vs `1107.5 KB`). | Exact fluid conservation (`< 1e-12 KB`) | Needs switch queue-derivative / INT telemetry (`lead = 1.25 RTT`) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving BDP headroom safety, predictive preemption, and PFC goodput loss. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Static-High-Kmin-LateECN`** | `[NOT PROMISING]` | Triggers `349–782` PFC pause ticks (`14.0%–22.3%` duty) and `> 2x` p99 queue depth under N:1 incast. | Exact baseline | CNP feedback arrives 1 RTT too late when `Kmax = 0.96 * Q_xoff` |
| **Dead End D2: `UltraLow-HairTrigger-ECN`** | `[NOT PROMISING]` | Avoids PFC pauses but loses `10.3–11.6 pp` of bottleneck goodput (`85.9%–87.3%`). | Exact baseline | Premature DCQCN throttling on normal microbursts starves link |
| **Dead End D3: `PFC-Only-No-ECN`** | `[NOT PROMISING]` | Collapses into `39.5%–42.4%` PFC pause duty cycle and persistent HoL/deadlock-zone buffer saturation. | Exact baseline | Lossless XOFF/XON alone cannot pace N:1 incast senders |

## Reusable Verified Primitives (For Other Problems)
- **`bdp_kb` & `_ecn_prob_dual_slope` & `simulate_policy`** (`rocev2-pfc-ecn-dcqcn-tuning/simulator.py`): BDP-calibrated dual-slope RED/ECN and queue-derivative predictive DCQCN switch-port simulator.
- **Lean 4.36.0 RoCEv2 Headroom Theorems (`rocev2-pfc-ecn-dcqcn-tuning/proofs.lean`)**: 10 zero-dependency theorems (`headroom_prevents_pfc_xoff`, `predictive_preempts_static_ecn`, `pfc_pause_strictly_reduces_goodput`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Configure high static ECN thresholds (`Kmin = 0.78 * Q_xoff`, `Kmax = 0.96 * Q_xoff`) to maximize switch buffer utilization before marking.
  - **`breaks_at`:** Under 48:1–128:1 incast (`12–20 us` RTT), unthrottled in-flight burst bytes exceed `0.04 * Q_xoff` headroom, crossing `Q_xoff` and triggering `349–782` PFC pause ticks (`14.0%–22.3%` duty).
  - **`salvage`:** Linear RED marking remains usable only when `Q_xoff - Kmax > 2 * BDP`.
  - **`closeness`:** Reserve `>= 2.0 * BDP` headroom below `Q_xoff` via `BDP-Aware-DualSlope-ECN`.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Set ultra-low hair-trigger ECN thresholds (`Kmin = 0.03 * BDP`, `Kmax = 0.08 * BDP`) with aggressive `g = 0.65`.
  - **`breaks_at`:** Normal traffic microbursts saturate ECN marking immediately, throttling DCQCN senders down to `85.9%–87.3%` link utilization (`-10.3` to `-11.6 pp` vs Alg1).
  - **`salvage`:** Early marking still guarantees zero PFC pauses.
  - **`closeness`:** Anchor `Kmin >= 0.55 * BDP` with a gentle lower RED slope (`p_mid = 0.22`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Disable ECN/DCQCN and rely solely on lossless Ethernet PFC XOFF/XON backpressure.
  - **`breaks_at`:** Sustained N:1 incast oscillates the port between `Q_xoff` and `Q_xon`, incurring `39.5%–42.4%` PFC pause duty cycle and upstream HoL/deadlock exposure.
  - **`salvage`:** PFC XOFF/XON remains a last-resort packet-drop safety net when paired with active ECN/DCQCN.
  - **`closeness`:** Enable BDP-aware ECN + predictive queue-slope CNP pacing so PFC never fires in steady operation.
