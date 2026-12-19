# Zero-Overhead DP-SGD via Fused Ghost-Clipping & Microbatch-LoRA (`zero-overhead-dp-sgd-ghost-clip/`)

Memory-optimal Differentially Private SGD (DP-SGD) eliminating the $O(B \cdot d_{\text{out}} \cdot d_{\text{in}})$ per-sample gradient memory wall via exact Ghost Gram norm computation, adaptive Gram-vs-Direct crossover, microbatch-decoupled LoRA virtual batching, and exact Poisson-subsampled Rényi-DP (RDP) accounting.

## Pathways Tested

| Pathway | Verdict | Headline Result | Exact? |
| :--- | :--- | :--- | :--- |
| **Algo 1: `FusedGhostClip-AdaptiveNorm`** | `[PROMISING]` | **512x** single-layer / **65,536x** 7B-stack HBM reduction at $T=128, B=64$ (512.0 GB $\to$ 8.0 MB); auto-switches to direct mode at $2T^2 \ge d_{\text{out}} d_{\text{in}}$ | Exact FP64 (`max_abs_err = 2.78e-17`) |
| **Algo 2: `Microbatch-LoRA-GhostDP` + `ExactRDP`** | `[PROMISING]` | **1,048,576x** HBM reduction vs F1 stack at $T=128$ (0.50 MB) and **1,024x** vs F2 at $T=2048$ (2.00 MB); **64.38x** lower noise variance than F4 at $\varepsilon=3.0, \delta=10^{-5}$ | Exact FP64 (`max_abs_err = 1.39e-17`) |
| **F1: Naive Per-Sample Materialization** | `[NOT PROMISING]` | **512.0 GB** per-sample gradient stack at $B=64, d=4096, L=32$ (exceeds 80 GB HBM3e by $6.4\times$) | Exact reference |
| **F2: Unbounded Sequence Ghost Gram** | `[NOT PROMISING]` | Regime inversion at $2T^2 > r(d_{\text{in}}+d_{\text{out}})$ ($T \ge 257$ for LoRA $r=16, d=4096$); **64x** per-sample / **1,024x** total blowup at $T=2048$ (2.0 GB vs 2.0 MB) | Exact |
| **F3: Per-Microbatch Noise Injection** | `[NOT PROMISING]` | Injecting noise per microbatch ($K=16$) inflates effective gradient noise variance by **16.12x** empirical (**16.0x** exact) | Exact variance blowup |
| **F4: Strong-Composition Accounting** | `[NOT PROMISING]` | Overestimates $\varepsilon$ at $\sigma=1.0, q=0.01, S=10^4$ ($51{,}491$ vs $6.72$); requires $\sigma=13.36$ vs $1.66$ for $\varepsilon=3.0$ (**64.38x** noise variance tax) | Loose bound |

## Reproduction

```bash
/usr/bin/lean zero-overhead-dp-sgd-ghost-clip/proofs.lean
python3 zero-overhead-dp-sgd-ghost-clip/verify.py
pytest -q zero-overhead-dp-sgd-ghost-clip/
```
