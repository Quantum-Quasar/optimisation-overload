# Graveyard: Rejected Naive GPU Fleet Clock-Governor Designs (`SyncGov-ThermalDVFS`)

All rejected designs below are quantitatively verified in `sim.py` and `verify.py` on a 64-GPU H100-SXM5-class rack RC-thermal model (`T_throt = 83 C`, `T_recover = 77 C`, `P_active(f) = 69*f^3 + 160 W`, synchronous AllReduce barrier every step).

## 1. Uncapped Boost Clocks (`1.98 GHz`, Hardware Sawtooth Throttling)
- **Strategy:** Run all GPUs at maximum boost (`1.98 GHz`, `~695 W`) and rely on per-GPU hardware thermal protection (`83 C -> 1.15 GHz`, `77 C` recovery).
- **Quantitative Failure Mode:**
  - Triggers **`53` sawtooth throttle events** on `64gpu_standard` (`65` on `64gpu_hot_aisle`), inducing **`25.05%`–`34.27%` collective barrier jitter** as 63 fast GPUs repeatedly stall on throttled top-of-rack GPUs.
  - Yields **lower effective throughput** (`201,475 tok/s` standard, `181,355 tok/s` hot aisle) than `SyncGov-ThermalDVFS` (`241,186` / `229,735 tok/s`) while burning **`+36.1%` to `+47.5%` more Joules/token** (`0.1710–0.1770` vs `0.1200–0.1256 J/tok`) and **`1.63×–1.87×` worse EDP**.

## 2. Per-GPU Independent Thermal PID DVFS (Uncoordinated Fleet)
- **Strategy:** Give each GPU an independent closed-loop thermal PID targeting `80.5 C` with no rack-level frequency synchronization.
- **Quantitative Failure Mode:**
  - Cool bottom-rack GPUs (`T_amb = 26 C`, `R_th = 0.068 C/W`) settle near `1.98 GHz` while hot top-rack GPUs (`36–40 C`, `0.094 C/W`) settle near `1.56–1.65 GHz`.
  - Produces **`15.54%`–`24.39%` persistent collective barrier jitter** every single step; cool GPUs burn cubic boost power only to sit idle at the NCCL barrier, wasting **`+23.5%` to `+36.1%` more Joules/token** (`0.1551–0.1633` vs `0.1200–0.1256 J/tok`) and **`1.23×–1.50×` worse EDP** than `SyncGov-ThermalDVFS`.

## 3. Static Conservative Frequency Cap (`1.25 GHz` Open-Loop)
- **Strategy:** Lock all GPUs statically to a conservative `1.25 GHz` (`~295 W`) well below any thermal limit.
- **Quantitative Failure Mode:**
  - Achieves `0` throttle events and `0.00%` jitter, **but** surrenders **`24.5%` throughput** on `64gpu_standard` (`182,044` vs `241,186 tok/s`) and **`20.8%`** on `64gpu_hot_aisle` (`182,044` vs `229,735 tok/s`).
  - Because `1.25 GHz` sits far below the rack-level EDP optimum `f* = (2*P_stat/k)^(1/3) = 1.668 GHz`, static leakage dominates and EDP degrades by **`+9.2%`** (`0.569` vs `0.521–0.522`).

## 4. Aggressive Open-Loop Fleet Lock (`1.85 GHz` Without RC Thermal Feedback)
- **Strategy:** Lock the fleet to a fixed `1.85 GHz` (`~597 W`) hoping to keep barrier jitter at zero without closed-loop thermal telemetry.
- **Quantitative Failure Mode:**
  - Top-of-rack GPUs (`T_amb = 36 C, R_th = 0.094 C/W`) have equilibrium temperature `36 + 0.094 * 597 = 92.1 C > 83 C`, breaking the lock and triggering **`>=15` hardware throttle events** and **`>=10%` collective barrier jitter**.
- **Fix:** `SyncGov-ThermalDVFS` computes `f_safe` from worst-GPU RC equilibrium and tracks `max_i T_i` in closed loop (`0` throttles, `0.00%` jitter, `80.50 C` ceiling).
