# Adaptive KL-Barrier + Ensemble-Verifier Gating for Long-Horizon RLVR

**Wave 34 Lab 2** — Prevents reward hacking in long-horizon RLVR (`T=300` natural-policy-gradient / GRPO steps) without stalling true-reward progress or collapsing exploration entropy.

## Headline Results (`K=32` modes, `M=5` verifiers, `T=300` steps, `D_max=1.60`)

| Pathway | Final True Reward | True Gain vs Ref | Gain vs F2 | Hack Mass | Max KL | Final Entropy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **F1: `ZeroKL_SingleVerifier_RLVR`** | 0.040 | -0.491 | — | **100.0%** | 5.521 | 1.386 |
| **F2: `StaticHighKL_RLVR`** | 0.557 | +0.025 | 1.00x | 0.98% | 0.009 | 3.351 |
| **F3: `NaiveMeanEnsemble_NoGating`** | 0.147 | -0.385 | — | **88.1%** | 4.685 | 1.783 |
| **Algo 1: `AdaptivePerTrajectoryKLBarrier`** | 0.810 | +0.279 | **11.05x** | 2.43% | 0.611 | 2.723 |
| **Algo 2: `EnsembleVerifierGatedRLVR`** | **0.876** | **+0.344** | **13.64x** | **0.005%** | 0.841 | 2.390 |

## Reproduction

```bash
/usr/bin/lean rlvr-reward-hacking-kl-barrier/proofs.lean
python3 rlvr-reward-hacking-kl-barrier/verify.py
pytest -q rlvr-reward-hacking-kl-barrier/
```
