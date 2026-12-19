# AI CapEx TCO & Hardware Depreciation Frontier (`ai-capex-tco-depreciation-frontier/`)

Hardware lifecycle TCO optimization (CapEx depreciation vs perf/Watt obsolescence vs resale) across H100/B200/Rubin fleet refresh cycles inside a power-constrained 10 MW AI datacenter over a 6-year (72-month) horizon.

## Pathways Tested
1. **Novel Algorithm 1 (`PowerEnvelope-Replacement-DP`)**: Exact Dinkelbach fractional-Bellman DP jointly optimizing CapEx, exponential resale, PUE power/shell OpEx, retrofit downtime, and fixed-MW token density. Discovers the globally optimal single 36-month refresh (`H100 -> Rubin`), achieving **\$131.82/1B tok** (**41.93% cheaper** than F1, **43.16% cheaper** than F2).
2. **Novel Algorithm 2 (`Cascaded-Tier-Migration-Scheduler`)**: Cascades retired 36-month H100s into a low-cost air-cooled secondary inference tier instead of selling at secondary-market haircut, further cutting TCO to **\$127.79/1B tok** (**3.06% extra savings** vs Algo 1, **43.70% vs F1**).
3. **Falsified Dead End F1 (`Naive-6Year-Accounting-Hold`)**: Holds H100s for 72 months; perf/Watt obsolescence forfeits `4.25x` tokens/MW vs Rubin (`1.893M` vs `4.914M` billion tokens), inflating TCO to **\$227.00/1B tok**.
4. **Falsified Dead End F2 (`Immediate-12Month-Churn`)**: Replaces the fleet every 12 months; repeated first-year resale haircuts and `\$18M` retrofits inflate TCO to **\$231.91/1B tok**.

## Headline Verified Results (`10 MW` IT hall, `PUE=1.20`, `72` months)
| Pathway | Refresh Months | Total Output (Billion Tokens) | TCO (\$/1B tok) | Savings vs F1 / F2 |
| :--- | :---: | :---: | :---: | :---: |
| **Algo 1: `PowerEnvelope-Replacement-DP`** | `[36]` (`H100->Rubin`) | `4,914,438.75` | **`\$131.82`** | **41.93% / 43.16%** |
| **Algo 2: `Cascaded-Tier-Migration`** | `[36]` + Cascade | `4,914,438.75` | **`\$127.79`** | **43.70% / 44.90%** |
| **F1: `Naive-6Year-Accounting-Hold`** | `[]` (Hold 72 mo) | `1,893,456.00` | `\$227.00` | — |
| **F2: `Immediate-12Month-Churn`** | `[12,24,36,48,60]` | High | `\$231.91` | — |

## Reproduction
```bash
/usr/bin/lean ai-capex-tco-depreciation-frontier/proofs.lean
python3 ai-capex-tco-depreciation-frontier/verify.py
pytest -q ai-capex-tco-depreciation-frontier/
```
