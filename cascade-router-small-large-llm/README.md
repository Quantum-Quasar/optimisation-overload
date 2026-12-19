# Confidence-Calibrated Multi-Tier LLM Cascade Routing (`cascade-router-small-large-llm`)

**Wave 59 — Lab 1**: Confidence-calibrated 3-tier LLM cascade routing (`8B -> 70B -> 405B`) using PAVA isotonic calibration + exact backward Bellman dynamic programming deferral thresholds and conformal risk control, cutting serving cost by **4.0x–6.1x** at **<0.5% quality loss**.

## Problem Statement

Serving 100% of production queries on a 405B frontier model (`$5.00/M tok`) wastes compute on easy/medium queries that 8B (`$0.10/M tok`) or 70B (`$0.80/M tok`) answer accurately. However, raw softmax confidence scores from small models are systematically overconfident on hard reasoning queries (ECE `0.1083`), causing naive threshold cascades to miss hard queries and violate `<0.5%` quality-loss SLAs.

## Headline Results (`seed=42`, `N_test=6,000` queries)

| Policy | Verdict | Accuracy | Quality Loss vs 405B | Cost ($/M tok) | Cost Reduction | Avg Latency | Tier Shares (8B/70B/405B) | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Calibrated-DP-Cascade-Router` | `[PROMISING]` | `97.37%` | `0.00%` | `$0.82` | **`6.10x`** | `54.4 ms` | `54.6% / 38.3% / 7.1%` | `0.0132` |
| `Risk-Controlled-Conformal-Cascade` | `[PROMISING]` | `97.97%` | `0.00%` | `$1.24` | **`4.03x`** | `67.8 ms` | `54.6% / 29.9% / 15.6%` | `0.0132` |
| `Always-405B-Frontier` | Reference | `97.32%` | `0.00%` | `$5.00` | `1.00x` | `160.0 ms` | `0.0% / 0.0% / 100.0%` | `0.0000` |
| `Uncalibrated-Raw-Threshold-Cascade` | `[NOT PROMISING]` | `91.72%` | `5.60%` | `$0.63` | `7.89x` | `40.7 ms` | `81.0% / 11.4% / 7.6%` | `0.1083` |
| `Static-2Tier-Length-Heuristic` | `[NOT PROMISING]` | `82.25%` | `15.07%` | `$3.01` | `1.66x` | `102.2 ms` | `40.7% / 0.0% / 59.3%` | `0.1083` |
| `Always-70B-Uniform` | `[NOT PROMISING]` | `91.38%` | `5.93%` | `$0.80` | `6.25x` | `55.0 ms` | `0.0% / 100.0% / 0.0%` | `0.0000` |

## Reproduction

```bash
python3 cascade-router-small-large-llm/verify.py
pytest -q cascade-router-small-large-llm/
/usr/bin/lean cascade-router-small-large-llm/proofs.lean
```
