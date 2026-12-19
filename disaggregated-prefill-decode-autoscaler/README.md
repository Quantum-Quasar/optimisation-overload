# `disaggregated-prefill-decode-autoscaler`: Dynamic P/D Pool Autoscaling (`DynPD-AutoScale`)

## Technical Overview

Disaggregated Prefill/Decode (P/D) LLM serving eliminates prefill-decode TPOT interference, but static P/D GPU ratios collapse under prompt-length / output-length drift (e.g., RAG long-prefill $\to$ Reasoning long-decode), while naive zero-hysteresis autoscalers thrash GPUs and burn cluster capacity in `12s` KV-cache drain downtime.

**`DynPD-AutoScale`** combines four mechanisms on a 16-GPU cluster (`N_P + N_D = 16`):
1. **EWMA Demand Estimator (`alpha = 0.25`):** Filters high-frequency arrival jitter before computing the optimal integer split `N_P*`.
2. **Hysteresis Deadband (`H = 2` GPUs):** Suppresses spurious migrations when bounded noise stays within `|N_P* - N_P| < 2`.
3. **Cooldown Gate (`T_cool = 40s`):** Caps maximum rebalances over horizon `T` to `<= T / T_cool + 1`.
4. **KV-Drain Amortization Gate (`T_horizon = 60s`, `T_drain = 12s`):** Executes a migration only when projected steady-state goodput gain over `(T_horizon - T_drain)` strictly exceeds transient drain loss.

## Verified Metrics Table (`sim.py`, 600s Multi-Regime Trace, `seed=42`)

| Policy | Overall SLO Goodput | RAG Goodput | Reasoning Goodput | Noisy Goodput | p95 TTFT | p95 TPOT | Rebalances | GPUs Migrated | KV-Drain GPU-s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DynPD-AutoScale`** | **86.5%** | **100.0%** | **85.8%** | **78.7%** | **396.5 ms** | 81.3 ms | **4** | **17** | **204.0 s** |
| `Static 1:3 P/D` | 29.4% | 0.1% | 19.5% | 51.4% | 7179.9 ms | 89.8 ms | 0 | 0 | 0.0 s |
| `Colocated Serving` | 75.6% | 36.3% | 100.0% | 78.9% | 187.4 ms | 50.2 ms | 0 | 0 | 0.0 s |
| `Naive Zero-Hysteresis` | 66.1% | 94.6% | 88.7% | 0.5% | 7035.1 ms | 246.9 ms | 59 | 131 | 1518.0 s |

- **`DynPD-AutoScale` gains:** **`+57.1 pp`** overall goodput over Static 1:3, **`+10.9 pp`** over Colocated, **`+20.4 pp`** over Naive Zero-Hysteresis; **`14.75×` fewer rebalances** (`4 vs 59`) and **`7.44×` less KV-drain GPU-seconds** (`204.0s vs 1,518.0s`).

## Lean 4 Theorem Inventory (`proofs.lean` — 8 Pure `Init` Theorems, 0 `sorry`, 0 `Mathlib`, 0 Axioms)

1. `pool_conservation_under_rebalance`: Exact GPU conservation `nP' + nD' = nTotal` and non-emptiness (`nP' ≥ 1 ∧ nD' ≥ 1`).
2. `optimal_pd_ratio_bottleneck_balance`: Aggregate capacity coverage and strict prefill deficit when `nP < minP`.
3. `hysteresis_thrashing_prevention_bound`: Cooldown `tCool` bounds rebalances `m ≤ tTotal / tCool + 1` (`16` vs `121` over `600s`).
4. `hysteresis_deadband_noise_immunity`: Zero spurious triggers when noise radius `eps < hBand`.
5. `kv_drain_amortization_threshold`: Exact iff threshold `tDrain * g0 < dg * (tHold - tDrain) ↔ tDrain * (g0 + dg) < dg * tHold`.
6. `slo_goodput_monotonicity_in_capacity`: `cap1 ≤ cap2 → Nat.min demand cap1 ≤ Nat.min demand cap2`.
7. `colocated_interference_tpot_degradation`: Positive P/D interference violates TPOT SLO when `tBase ≤ slo < tBase + tInterf`.
8. `static_pd_regime_mismatch_bound`: Static `4 P : 12 D` suffers a `60%` (`6 * cP`) unmet deficit under `10 P` RAG demand.

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/disaggregated-prefill-decode-autoscaler
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
