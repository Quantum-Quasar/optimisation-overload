# Graveyard: Rejected / Failed P/D Pool Scheduling Designs

Every dead end below was quantitatively falsified on the deterministic 600s 16-GPU multi-regime trace (`sim.py`, `seed=42`).

## 1. Static 1:3 Prefill/Decode Pool Split (`4 P : 12 D`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Partition a 16-GPU disaggregated cluster permanently into 4 Prefill + 12 Decode GPUs to eliminate KV migration downtime.
- **`breaks_at`:** Under the RAG long-prefill regime (`L_in ~ 8192`, `arrival_rps ~ 46`, requiring `~10` Prefill GPUs), static `4 P` leaves a `60%` capacity deficit (`4 * C_P` vs `10 * C_P`), exploding p95 TTFT to **`7,179.9 ms`** (`14.4×` above the `500 ms` SLO) and collapsing RAG SLO goodput to **`0.1%`** and overall goodput to **`29.4%`**.
- **`salvage`:** Disaggregation itself eliminates P/D interference; only the fixed ratio fails under workload drift.
- **`closeness`:** Viable only for stationary workloads whose prompt-to-output token ratio stays fixed near `1:3` GPU-equivalents.

## 2. Colocated Serving (Shared Prefill + Decode on All 16 GPUs)
- **`kind`:** `hardware_wall`
- **`strategy`:** Run chunked/colocated prefill and decode on all 16 GPUs simultaneously to avoid pool-ratio mismatch and KV-migration downtime.
- **`breaks_at`:** During long-prompt RAG bursts (`L_in ~ 8192`, prefill share `> 65%`), SM/compute contention injects `+18–24 ms` interference into in-flight decode iterations, pushing p95 TPOT to **`50.2 ms`** (`> 35 ms` SLO) and collapsing RAG SLO goodput to **`36.3%`** (`75.6%` overall vs `86.5%` for `DynPD-AutoScale`).
- **`salvage`:** Achieves strong TTFT (`187.4 ms` p95) and `100.0%` goodput in pure decode-dominated reasoning regimes (`L_in ~ 512, L_out ~ 2100`).
- **`closeness`:** Competitive only when average prompt length stays short (`L_in <= 1024`) so prefill interference stays below `tpot_slo - tpot_base`.

## 3. Naive Zero-Hysteresis Autoscaler (`deadband = 1`, `cooldown = 0s`, Raw Instantaneous Arrivals)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Rebalance the P/D GPU pool every `5s` control tick directly to the instantaneous optimal integer ratio without EWMA smoothing, deadband, cooldown, or KV-drain amortization.
- **`breaks_at`:** Under noisy bursty mixed arrivals (Phase 4, alternating `5s` prompt/output jitter), the controller triggers **`59` rebalances** (`131` GPU migrations), burning **`1,518.0` GPU-seconds** (`15.8%` of total cluster GPU-seconds!) in `12s` KV-drain downtime. Queue backlogs blow up p95 TTFT to **`7,035.1 ms`** and p95 TPOT to **`246.9 ms`**, collapsing noisy-regime goodput to **`0.5%`** (`66.1%` overall).
- **`salvage`:** The underlying instantaneous optimal ratio formula (`compute_optimal_prefill_gpus`) is sound once wrapped in EWMA smoothing (`alpha = 0.25`), deadband (`H = 2` GPUs), cooldown (`40s`), and the KV-drain amortization gate (`DynPD-AutoScale`).
- **`closeness`:** Would only avoid thrashing if KV migration became instantaneous (`T_drain < 0.2s`, `60×` faster than NVLink/IB KV drain) or arrival streams had zero variance.
