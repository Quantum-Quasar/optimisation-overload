# Online Adaptive Conformal Risk Control Under Non-Stationary OOD Drift (`online-crc-agent-drift`)

> **Wave 16 / Loop 2 of 12 — Audit v2 Frontier #8**  
> Extends `Split-CRC` (`multi-agent-routing-cascades`) and `RiskBudget-AgentRAG` (`e2e-agentic-rag-stack-sim`) to non-stationary OOD distribution shifts without periodic offline recalibration batches.

## Quickstart & Verification

```bash
python3 online-crc-agent-drift/verify.py
python3 -m pytest online-crc-agent-drift/
$HOME/.elan/bin/lean online-crc-agent-drift/proofs.lean
```

## Module Layout

- `workload.py` — Serving-tier pricing (`8B $0.10/1M`, `70B $0.80/1M`, `Frontier 400B $10.00/1M`) and deterministic 5,000-query streams across 4 scenarios: `stationary`, `abrupt_shift` (`5% -> 45%` OOD at `t=1500`), `gradual_drift` (`5% -> 40%` linear ramp `t=1000..4000`), and `bursty_spikes` (three 250-query `75%` OOD spikes).
- `algorithms.py` — Implements (1) Static offline Split-CRC, (2) Periodic recalibration every `W=500` queries, (3) Naive uncalibrated confidence threshold, and (4) **`Online-ACD-CRC`**:
  - **Rolling risk martingale update:** $\tau_{t+1} = \mathrm{clip}(\tau_t + \eta_t (\ell_t - \alpha_{\text{eff},t}),\; \tau_{\min},\; \tau_{\max})$.
  - **Shift-detection step-size reset:** Page-Hinkley residual detector (`ph_delta=0.04`, `ph_threshold=2.20`, `cooldown=80`) boosts $\eta_t \leftarrow 0.24$ with geometric decay `0.94` back to `0.03` plus a conservative threshold jump.
  - **KKT DAG budget coupling:** Closed-form Lagrangian allocator `solve_kkt_dag_budget` across `Hybrid-BMW`, `AR-RaBitQ`, and `8B->70B->400B` cascade stages (`kkt_res = 1.50e-16`, exact sum `= 0.05`).
- `experiments.py` — Runs the 4×4 benchmark matrix and 4 graveyard falsification sweeps (`breaks_at` thresholds).
- `proofs.lean` — 11 pure Lean 4 `Init` theorems (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s) formalizing the telescoping online risk regret bound, threshold monotonicity and clipping invariants, KKT DAG union-bound feasibility and Cauchy-Schwarz optimality, shift-reset recovery speedup bound, delayed-feedback overshoot bound, and adaptive cascade cost dominance.
- `tests/test_online_crc.py` — Unit and invariant test suite (`pytest`).
- `verify.py` — Deterministic end-to-end verification entrypoint (`<20s` CPU, exit `0` on PASS).

## Headline Results (`alpha = 0.05`, `seed = 20261218`, `n = 5000`, `n_cal = 500`)

| Scenario | Policy | `E[R]` | `PostR` | `PeakR` | `$/1K` | Savings vs 400B | `RecT` (q) | `400B%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stationary` | `naive_uncalibrated` | `0.0451` | `0.0451` | `0.0800` | `$1.014` | `88.1%` | `0` | `8.2%` |
| `stationary` | `static_split_crc` | `0.0702` | `0.0702` | `0.1000` | `$0.495` | `94.2%` | `0` | `3.1%` |
| `stationary` | `periodic_recal_500` | `0.0633` | `0.0633` | `0.0900` | `$1.342` | `84.2%` | `0` | `3.9%` |
| `stationary` | **`online_acd_crc`** | **`0.0416`** | **`0.0416`** | **`0.0750`** | `$1.934` | **`77.3%`** | **`0`** | `18.3%` |
| `abrupt_shift` | `naive_uncalibrated` | `0.2971` | `0.3703` | `0.4450` | `$1.096` | `87.1%` | `3500` | `9.1%` |
| `abrupt_shift` | `static_split_crc` | `0.3438` | `0.4231` | `0.5000` | `$0.455` | `94.7%` | `3500` | `2.8%` |
| `abrupt_shift` | `periodic_recal_500` | `0.1191` | `0.1323` | `0.4750` | `$5.651` | `33.6%` | `784` | `51.0%` |
| `abrupt_shift` | **`online_acd_crc`** | **`0.0522`** | **`0.0557`** | **`0.0750`** | `$6.655` | **`21.8%`** | **`152`** | `70.5%` |
| `gradual_drift` | `naive_uncalibrated` | `0.2102` | `0.2290` | `0.3950` | `$1.052` | `87.6%` | `30` | `8.6%` |
| `gradual_drift` | `static_split_crc` | `0.2340` | `0.2542` | `0.4250` | `$0.627` | `92.6%` | `156` | `4.2%` |
| `gradual_drift` | `periodic_recal_500` | `0.0947` | `0.0975` | `0.1850` | `$4.745` | `44.2%` | `151` | `40.3%` |
| `gradual_drift` | **`online_acd_crc`** | **`0.0511`** | **`0.0525`** | **`0.0750`** | `$6.319` | **`25.7%`** | **`30`** | `66.7%` |
| `bursty_spikes` | `naive_uncalibrated` | `0.1418` | `0.1605` | `0.6650` | `$0.939` | `89.0%` | `397` | `7.5%` |
| `bursty_spikes` | `static_split_crc` | `0.1553` | `0.1747` | `0.6850` | `$0.664` | `92.2%` | `415` | `4.7%` |
| `bursty_spikes` | `periodic_recal_500` | `0.1380` | `0.1534` | `0.7000` | `$3.303` | `61.2%` | `393` | `25.0%` |
| `bursty_spikes` | **`online_acd_crc`** | **`0.0444`** | **`0.0447`** | **`0.0900`** | `$3.395` | **`60.1%`** | **`153`** | `34.5%` |

*Frontier 400B baseline cost: `$8.511 / 1K` queries.*
