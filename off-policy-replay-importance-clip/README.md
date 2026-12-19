# Prioritized Off-Policy Experience Replay & Exact Clipped IS Bias-Variance Bounds

Asynchronous RL post-training decouples rollout actors from policy learners, introducing trajectory staleness $\text{KL}(\pi_\theta \| \pi_{\text{old}}) = \sigma^2 / 2$. Unclipped importance sampling suffers exponential variance explosion ($e^{\sigma^2} - 1$), while fixed tight PPO clipping ($c = 1.2$) induces a crippling bias floor.

## Pathways Tested

| Pathway | Verdict | Headline Result |
| :--- | :--- | :--- |
| **Algo 1: `ExactClip-BV-Optimizer`** | `[PROMISING]` | Exact closed-form $c^*(\sigma=2, N=1024) = 70.33$ (`MSE = 0.0182`), cutting MSE **2.87x** vs F1 (unclipped) and **23.44x** vs F2 (PPO $c=1.2$); `3.32e-14` quadrature FP64 parity |
| **Algo 2: `Staleness-Aware-PER-Clip`** | `[PROMISING]` | Inverse-variance staleness-tiered PER + optimal clipping achieves **206.94x** lower MSE than uniform unclipped replay and **424.09x** lower MSE than F3, raising Kish ESS from `18.94%` to `74.09%` |
| **F1: Unclipped Off-Policy IS ($c=\infty$)** | `[NOT PROMISING]` | Variance explodes to `53.60` at $\sigma=2.0$ (`MSE = 0.0523`, **2.87x** worse than Algo 1); uniform replay ESS collapses to `18.94%` |
| **F2: Fixed Tight PPO Clip ($c = 1.2$)** | `[NOT PROMISING]` | Irreducible bias `0.6532` at $\sigma=2.0$ causes **23.44x** higher MSE (`0.4268` vs `0.0182`) |
| **F3: Uncorrected Advantage-Only PER** | `[NOT PROMISING]` | Over-samples stale noisy outliers without IS/PER debiasing, yielding **424.09x** higher MSE (`0.8944` vs `0.00211`) |

## Reproduction

```bash
/usr/bin/lean off-policy-replay-importance-clip/proofs.lean
python3 off-policy-replay-importance-clip/verify.py
pytest -q off-policy-replay-importance-clip/
```
