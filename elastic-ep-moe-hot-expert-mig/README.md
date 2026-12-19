# `elastic-ep-moe-hot-expert-mig/`

Zero-downtime **Elastic Expert Parallelism (EP)** with **live hot-expert shadow replication**, **Holt-trend CUSUM predictive migration**, and **bounded KV/activation handoff latency** for 1.2T+ Sparse MoE serving ($L = 96$ layers, $E = 256$ experts, top-$8$, EP $= 64$, $50.33\text{ MB}$ FP8/expert, 800G IB XDR, $25.0\text{ ms}$ ITL SLA).

## Tested Pathways & Headline Results

| Pathway | Verdict | Key Quantitative Result | Exact? |
| :--- | :--- | :--- | :--- |
| **`ElasticEP-LiveShadowRep`** (Novel Algo 1) | `[PROMISING]` | **`0.110 ms`** bounded handoff (**522.91x** faster than F2 STW `57.520 ms`), **`0.0`** FP64 output diff, `78.2 GB/s` foreground BW preserved; cuts mean ITL **2.07x** (`23.185` vs `47.968 ms` F1) and p99 ITL **3.85x** vs F2 (`36.279` vs `139.613 ms`) | **Yes** (`0.0` FP64 diff, exact token conservation; 10 Lean 4 theorems) |
| **`PredMig-CUSUM-WaterFill`** (Novel Algo 2) | `[PROMISING]` | **3.73x** lower migration churn vs F3 (`37` vs `138`), **3.00x** fewer SLA violations vs F1 (`31` vs `93`) and **1.74x** fewer vs F2/F3 (`31` vs `54`), **2.89x** lower mean imbalance (`1.938x` vs `5.606x`), 100% HBM cap compliance | **Yes** (exact water-filling + strict HBM slot cap) |
| **`Static-Uniform-EP`** (F1) | `[NOT PROMISING]` | `47.968 ms` mean / `75.945 ms` p99 ITL, `5.606x` mean / `10.406x` max imbalance, `93/120` SLA violations | Yes (exact static barrier) |
| **`StopTheWorld-LiveMigration`** (F2) | `[NOT PROMISING]` | `57.520 ms` freeze per migration, `139.613 ms` p99 / `197.213 ms` max ITL (`3.85x`/`4.72x` worse) | Yes (synchronous 96-layer copy stall) |
| **`Reactive-ZeroHysteresis-Mig`** (F3) | `[NOT PROMISING]` | `138` migrations (`3.73x` thrashing churn) and `54` SLA violations (`1.74x` worse) | Yes (zero deadband oscillation) |

## Reproduction Commands

```bash
/usr/bin/lean elastic-ep-moe-hot-expert-mig/proofs.lean
python3 elastic-ep-moe-hot-expert-mig/verify.py
pytest -q elastic-ep-moe-hot-expert-mig/
```
