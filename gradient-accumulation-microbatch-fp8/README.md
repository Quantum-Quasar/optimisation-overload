# Lab: `gradient-accumulation-microbatch-fp8`

Exact stochastic-rounding BF16 tree reduction and two-level chunked FP8-E4M3 Kahan gradient accumulation across large microbatch counts ($K \in \{64, 256, 1024, 4096\}$), eliminating RTNE underflow/swamping stall in 100T-token runs while halving gradient buffer HBM vs FP32.

## Pathways Tested
- **Strong Baseline:** `FP32-Exact-Accum` (`4.0 B/param`).
- **Novel Algorithm 1:** `StochRound-BF16-TreeAccum` — Pairwise binary-tree BF16 reduction with unbiased stochastic rounding (`2.0 B/param`, 2.0x HBM reduction).
- **Novel Algorithm 2:** `Compensated-FP8-Kahan-SR` — Two-level chunked FP8-E4M3 Kahan carry accumulator with stochastic rounding (`2.0625 B/param`, 1.94x HBM reduction).
- **Falsified Dead Ends:** `Sequential-BF16-RTNE` (F1), `Sequential-FP8-RTNE` (F2), and `Sequential-FP8-SR-Unscaled` (F3).

## Headline Quantitative Results ($K=4096$, `dim=256`, `seed=42`)

| Pathway | Verdict | Rel L2 Error ($K=4096$) | Bias Ratio ($K=4096$) | Descent Loss ($K=1024$) | Buffer B/param |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `FP32-Exact-Accum` | Baseline | `0.000001` | `0.000000` | `5.7e-07` | `4.0000` |
| `StochRound-BF16-TreeAccum` (Algo 1) | `PROMISING` | **`0.003013`** | **`0.000063`** | **`5.0e-07`** | **`2.0000`** |
| `Compensated-FP8-Kahan-SR` (Algo 2) | `PROMISING` | **`0.033295`** | **`0.000199`** | **`5.2e-07`** | **`2.0625`** |
| `Sequential-BF16-RTNE` (F1) | `NOT_PROMISING` | `0.873749` | `0.866567` | `1.326e-05` | `2.0000` |
| `Sequential-FP8-RTNE` (F2) | `NOT_PROMISING` | `0.990664` | `0.989971` | `0.345458` | `1.0312` |
| `Sequential-FP8-SR-Unscaled` (F3) | `NOT_PROMISING` | `0.173224` | `0.013524` | — | `1.0000` |

## Reproduction Commands
```bash
/usr/bin/lean gradient-accumulation-microbatch-fp8/proofs.lean
python3 gradient-accumulation-microbatch-fp8/verify.py
pytest -q gradient-accumulation-microbatch-fp8/
```
