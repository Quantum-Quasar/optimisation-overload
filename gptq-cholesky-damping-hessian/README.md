# `gptq-cholesky-damping-hessian`

**Wave 72 — GPTQ Cholesky Damping & Hessian Inverse Stability Under Low-Rank Calibration**

## Problem Statement
GPTQ relies on Cholesky inversion of the activation Hessian $H = \frac{2}{N} X X^T + \lambda I$. Under small-sample or collinear calibration ($N < d$), $H$ is strictly rank-deficient ($\operatorname{nullity} \ge d - N$): zero damping crashes Cholesky or blows up error feedback, while aggressive over-damping ($\lambda = 1.0\,\bar{h}$) wipes out off-diagonal curvature and degrades GPTQ toward RTN.

## Pathways Tested
- **Novel Algorithm 1 (`GPTQ-SpectralAdaptive-Damp`)**: Uses effective rank $r_{\text{eff}} = (\operatorname{tr} H)^2 / \|H\|_F^2$ to adapt damping $\lambda \propto \sqrt{d / r_{\text{eff}}}$ with a guaranteed SPD Cholesky retry ladder.
- **Novel Algorithm 2 (`GPTQ-Woodbury-LowRank-ExactInv`)**: Exploits $N < d$ via the exact Sherman-Morrison-Woodbury identity on the $N \times N$ Gram matrix ($O(N^2 d)$ vs $O(d^3)$) with tight spectral-floor damping (`0.01 * mean_diag`), achieving `< 1.4e-13` FP64 inverse parity against dense inversion.
- **Dead End D1 (`GPTQ-ZeroDamp-NaiveCholesky`)**: Zero damping ($\lambda = 0$) — crashes Cholesky on 100% of low-rank workloads ($\kappa > 10^{10}$ under jitter).
- **Dead End D2 (`GPTQ-OverDamp-100pct`)**: Excessive damping ($\lambda = 1.0\,\bar{h}$) — stable, but erases off-diagonal error feedback.
- **Dead End D3 (`RTN-4bit-NoHessian`)**: Ignores Hessian curvature entirely.

## Headline Quantitative Results
| Workload ($d=128$) | `A1: SpectralAdaptive` | `A2: Woodbury-ExactInv` (inv err) | `D1: ZeroDamp` | `D2: OverDamp-100%` | `D3: RTN-4bit` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lowrank_n32_d128_corr` | `26.67 dB` | **`28.22 dB`** (`1.3e-13`) | `CHOL FAIL` | `23.11 dB` | `16.11 dB` |
| `lowrank_n24_d128_collinear` | `27.61 dB` | **`28.48 dB`** (`1.3e-13`) | `CHOL FAIL` | `22.87 dB` | `15.08 dB` |
| `lowrank_n48_d128_heavy_tail` | `25.85 dB` | **`26.61 dB`** (`1.3e-13`) | `CHOL FAIL` | `21.76 dB` | `14.80 dB` |

- `GPTQ-Woodbury-LowRank-ExactInv` achieves exact FP64 inverse parity (`<= 1.34e-13`), beats `OverDamp-100%` by `+4.85` to `+5.61 dB`, and beats `RTN-4bit` by `+11.81` to `+13.40 dB` output SQNR.
- **Lean 4.36.0 (`proofs.lean`)**: `10` theorems verified (`Init` only, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean gptq-cholesky-damping-hessian/proofs.lean
python3 gptq-cholesky-damping-hessian/verify.py
pytest -q gptq-cholesky-damping-hessian/
```
