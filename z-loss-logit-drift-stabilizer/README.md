# Lab: `z-loss-logit-drift-stabilizer`

Exact shift-invariant softmax partition-function z-loss and depth-scaled RMS QK-Norm / tanh soft-capping preventing FP8/BF16 attention-logit explosion and $\log Z$ drift in 128-layer Transformers.

## Pathways Tested
- **Strong Baseline:** `FP32-Unregularized-Deep128` (FP32 precision, no z-loss/QK-Norm).
- **Novel Algorithm 1:** `Exact-ZLoss-QKNorm-Guard` — Shift-invariant partition-function z-loss + depth-scaled RMS QK-Norm ($\gamma_L = 1.65 / \sqrt{\ln L}$).
- **Novel Algorithm 2:** `SoftCap-ZLoss-Adaptive` — Differentiable tanh logit soft-cap ($c_{\text{attn}}=5.5, c_{\text{out}}=20.0$) + threshold-gated adaptive z-loss ($|\log Z| > 0.5$).
- **Falsified Dead Ends:** `Unregularized-FP8-Deep128` (F1), `Hard-Logit-Clamp-NoGrad` (F2), and `Excessive-ZLoss-OverReg` (F3).

## Headline Quantitative Results ($L=128$ layers, 180 steps, `seed=42`)

| Pathway | Verdict | Final CE Loss | Max $|\log Z|$ | Max Attn Logit | Min Entropy | FP8 Overflow Layers |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `FP32-Unregularized-Deep128` | Baseline | `0.075466` | `22.9788` | `6.67e11` | `0.0000` | `0` (FP32) |
| `Exact-ZLoss-QKNorm-Guard` (Algo 1) | `PROMISING` | **`0.075466`** | **`4.4902`** | **`2.0403`** | **`3.2764`** | **`0`** |
| `SoftCap-ZLoss-Adaptive` (Algo 2) | `PROMISING` | **`0.079757`** | **`4.4897`** | **`5.5000`** | **`1.9376`** | **`0`** |
| `Unregularized-FP8-Deep128` (F1) | `NOT_PROMISING` | `inf` (Div) | `22.9788` | `6.67e11` | `0.0000` | `123 / 128` |
| `Hard-Logit-Clamp-NoGrad` (F2) | `NOT_PROMISING` | `4.158883` | `6.1589` | `5.5000` | `1.3244` | `0` |
| `Excessive-ZLoss-OverReg` (F3) | `NOT_PROMISING` | `3.281910` | `6.7266` | `6.67e11` | `0.0000` | `123 / 128` |

## Reproduction Commands
```bash
/usr/bin/lean z-loss-logit-drift-stabilizer/proofs.lean
python3 z-loss-logit-drift-stabilizer/verify.py
pytest -q z-loss-logit-drift-stabilizer/
```
