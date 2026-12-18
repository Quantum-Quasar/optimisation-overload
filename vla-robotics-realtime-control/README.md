# `vla-robotics-realtime-control` — Dual-Frequency Fast/Slow Action Chunking for Real-Time VLA Robotics

**Wave 20 (7-Loop Extension 3/7 — Robotics & Embodied AI Frontiers)**

## 1. Problem Statement

Running a 7B-class Vision-Language-Action (VLA) backbone directly inside a hard real-time `50–200 Hz` (`5–20 ms` SLA) robot control loop is physically infeasible: 7B VLM inference latency is `40–120 ms` (with stochastic jitter $\sigma_L = 15\text{–}24\text{ ms}$), causing **100.0%** deadline misses. Conversely, naive open-loop action chunking ($K=64$ steps / `320 ms` blind window) fails to reject mid-chunk external contact disturbances and creates torque-limit-violating jerk spikes at chunk seams.

This lab designs, formally proves in **pure Lean 4.36.0 core** (`proofs.lean`, `0 sorry`, `0` custom axioms), and empirically benchmarks **`AsyncRTC-FlowVLA`**, combining two decoupled algorithms:

1. **`AsyncRTC-PrefixBlend` (Jitter-Adaptive Predictive Horizon Alignment + $C^1$ Convex Prefix Ensembling):**
   - Decouples the `10 Hz` 7B VLM semantic planner onto an asynchronous background stream and enforces the latency-hiding horizon lower bound $H \ge \lceil L_{\max} f_{\text{ctrl}} \rceil + P_{\text{slow}} + W$ (e.g., $H = 56 \ge 24 + 20 + 8 = 52$ at `200 Hz`, $L_{\max} = 120\text{ ms}$).
   - Uses measured per-call inference delay $d_k = \lceil L_k f_{\text{ctrl}} \rceil$ to discard stale prefixes and align index $j = t - t_k$ with exact zero phase-index error.
   - Blends across chunk boundaries over window $W$ using $C^1$ raised-cosine convex weights, preserving actuator box limits and attenuating seam discontinuities by $1/W$.
2. **`FastFlow-Residual` (Decoupled `200 Hz` 2-Step CFM Proprioceptive Residual Head):**
   - Runs a lightweight 2-step deterministic Heun Conditional Flow-Matching (CFM) residual policy in `~0.45 ms` (`1.25–1.43 ms` total fast tick latency, $\ll 5.0\text{ ms}$ `200 Hz` SLA) conditioned on real-time joint state and contact wrench $(q_t, \dot{q}_t, F_{\text{ext}, t})$.
   - Guarantees discrete-time closed-loop disturbance contraction ($\rho = p/q < 1$) and an all-time Input-to-State Stability (ISS) error tube even during `120 ms` slow-VLM blind windows.

---

## 2. Headline Quantitative Results (`seed=2026`)

### Scenario 1: `6dof_contact_tracking_disturbance` (6-DoF, 200 Hz / 5 ms SLA, $L \in [40, 120]\text{ ms}, \sigma_L = 15\text{ ms}$)

| Method | Miss % | p95 (ms) | RMSE (rad) | Peak Dist Err | Recovery (ms) | Peak TR (N·m/s) | Jerk Viol | Starv | Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`async_rtc_flow_vla`** | **0.0** | **1.42** | **0.0500** | **0.0660** | **5.0** | **1020.0** | **0** | **0** | **True** |
| `async_rtc_prefix_only` | 0.0 | 0.93 | 0.0808 | 0.1021 | 2545.0 | 752.6 | 0 | 0 | False |
| `sync_vlm_7b` | 100.0 | 75.65 | 0.1203 | 0.1346 | 500.0 | 3618.5 | 50 | 0 | False |
| `open_loop_chunk_k64` | 1.5 | 0.77 | 0.1618 | 0.1820 | 500.0 | 3454.7 | 22 | 0 | False |
| `async_uncompensated` | 0.0 | 0.83 | 0.1611 | 0.1933 | 500.0 | 3570.6 | 31 | 0 | False |
| `async_hard_switch` | 0.0 | 0.86 | 0.0808 | 0.1038 | 700.0 | 2928.0 | 31 | 3 | False |
| `naive_ema_unaligned` | 0.0 | 0.98 | 0.1598 | 0.1875 | 500.0 | 2012.1 | 3 | 0 | False |

### Scenario 2: `2dof_peg_insertion_jitter` (2-DoF Stiff Contact, 200 Hz / 5 ms SLA, High Jitter $\sigma_L = 24\text{ ms}$)

| Method | Miss % | p95 (ms) | RMSE (rad) | Peak Dist Err | Recovery (ms) | Peak TR (N·m/s) | Jerk Viol | Starv | Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`async_rtc_flow_vla`** | **0.0** | **1.42** | **0.0415** | **0.0753** | **5.0** | **769.9** | **0** | **0** | **True** |
| `async_rtc_prefix_only` | 0.0 | 0.93 | 0.0658 | 0.1233 | 5.0 | 394.3 | 0 | 0 | True |
| `sync_vlm_7b` | 100.0 | 80.65 | 0.1133 | 0.1727 | 235.0 | 3893.4 | 34 | 0 | False |
| `open_loop_chunk_k64` | 1.5 | 0.77 | 0.1317 | 0.1919 | 305.0 | 2571.5 | 12 | 0 | False |
| `async_uncompensated` | 0.0 | 0.83 | 0.1467 | 0.2443 | 1220.0 | 2079.5 | 14 | 0 | False |
| `async_hard_switch` | 0.0 | 0.86 | 0.0654 | 0.1326 | 5.0 | 2200.2 | 12 | 0 | False |
| `naive_ema_unaligned` | 0.0 | 0.98 | 0.1505 | 0.2558 | 1220.0 | 1014.5 | 0 | 0 | False |

### Scenario 3: `6dof_replan_50hz_sla` (6-DoF Mid-Flight Goal Shift, 50 Hz / 20 ms SLA, $\sigma_L = 18\text{ ms}$)

| Method | Miss % | p95 (ms) | RMSE (rad) | Peak Dist Err | Recovery (ms) | Peak TR (N·m/s) | Jerk Viol | Starv | Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`async_rtc_flow_vla`** | **0.0** | **1.42** | **0.0505** | **0.0610** | **20.0** | **612.0** | **0** | **0** | **True** |
| `async_rtc_prefix_only` | 0.0 | 0.93 | 0.0839 | 0.1027 | 540.0 | 549.5 | 0 | 0 | False |
| `sync_vlm_7b` | 100.0 | 89.16 | 0.1246 | 0.1428 | 500.0 | 1057.3 | 14 | 0 | False |
| `open_loop_chunk_k64` | 1.5 | 0.77 | 0.1668 | 0.1950 | 500.0 | 794.9 | 2 | 0 | False |
| `async_uncompensated` | 0.0 | 0.83 | 0.1622 | 0.2010 | 500.0 | 883.3 | 1 | 0 | False |
| `async_hard_switch` | 0.0 | 0.86 | 0.0799 | 0.1183 | 460.0 | 810.5 | 2 | 0 | False |
| `naive_ema_unaligned` | 0.0 | 0.98 | 0.1622 | 0.2016 | 500.0 | 591.4 | 0 | 0 | False |

### Horizon Latency-Hiding Ablation (`200 Hz`, $L_{\max}=120\text{ ms} \Rightarrow d_{\max}=24, P_{\text{slow}}=20, W=8$)

| Horizon $H$ | Starvation Ticks | Tracking RMSE (rad) | Meets $H \ge d_{\max} + P_{\text{slow}} + W = 52$? |
| :--- | ---: | ---: | :---: |
| $H = 18$ | 969 | 0.0997 | No ($< d_{\max}$) |
| $H = 24$ | 801 | 0.0717 | No ($< d_{\max} + P_{\text{slow}} + W$) |
| **$H = 56$** | **0** | **0.0325** | **Yes** |

---

## 3. Reproduction Commands

```bash
# 1. Machine-check pure Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean vla-robotics-realtime-control/proofs.lean

# 2. Run deterministic verification suite (checks Lean + all 3 scenarios + dead ends + ablation)
python3 vla-robotics-realtime-control/verify.py

# 3. Run full benchmark table printout
python3 vla-robotics-realtime-control/benchmark.py

# 4. Run unit & regression tests
pytest -q vla-robotics-realtime-control/tests/
```
