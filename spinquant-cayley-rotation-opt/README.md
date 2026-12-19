# `spinquant-cayley-rotation-opt`

**Wave 72 — SpinQuant Cayley-Transform Orthogonal Rotation Optimization for 4-bit Activation Outliers**

## Problem Statement
Under W4A4 quantization, structured channel outliers ($15\times$–$35\times$) crush per-token 4-bit activation quantization. Diagonal smoothing (SmoothQuant) hits an AM-GM barrier whenever weights and activations share aligned outlier channels, and fixed Walsh-Hadamard rotations (QuaRot) suffer constructive interference when outlier subspaces align with Hadamard modes.

## Pathways Tested
- **Novel Algorithm 1 (`SpinQuant-Cayley-RiemannianGD`)**: Riemannian gradient descent on $SO(d)$ minimizing joint activation+weight $L_4$ kurtosis via exact Cayley retraction $R_{t+1} = (I + \frac{\eta}{2} A_t)^{-1}(I - \frac{\eta}{2} A_t) R_t$. Preserves $\|R^T R - I\|_F \le 2.66 \times 10^{-14}$ and exact FP64 invariance.
- **Novel Algorithm 2 (`SpinQuant-BlockCayley-Fast`)**: Factorizes $R = Q_{\text{block}} H$ with $b=16$ block-diagonal Cayley rotations composed with Walsh-Hadamard $H$, reducing Cayley-solve FLOPs by $16\times$ at $d=64$ ($64\times$ at $d=128$) while matching full Cayley within `0.23–0.61 dB`.
- **Reference Baseline (`QuaRot-FixedHadamard`)**: Static orthogonal Walsh-Hadamard rotation.
- **Dead End D1 (`W4A4-NoRotation-RTN`)**: Unrotated W4A4 symmetric quantization.
- **Dead End D2 (`W4A4-Unconstrained-SGD-NoRetract`)**: Euclidean SGD on $R$ without Cayley retraction — drifts off $O(d)$ (`||R^T R - I||_F > 1.7`), breaking computational invariance.
- **Dead End D3 (`W4A4-DiagonalSmooth-Only`)**: SmoothQuant diagonal scaling — blocked by AM-GM barrier on aligned $X, W$ outliers.

## Headline Quantitative Results
| Workload ($d=64$) | `A1: Cayley-RGD` | `A2: BlockCayley` | `Ref: Hadamard` | `D1: NoRot` | `D2: UnconstSGD` | `D3: SmoothQuant` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hadamard_aligned_outliers` | **`32.81 dB`** | `32.58 dB` | `24.38 dB` | `24.66 dB` | `0.15 dB` | `23.23 dB` |
| `dual_subspace_spikes` | **`29.85 dB`** | `29.26 dB` | `22.15 dB` | `21.62 dB` | `0.07 dB` | `21.62 dB` |
| `extreme_channel_outliers` | **`30.44 dB`** | `29.83 dB` | `23.66 dB` | `21.27 dB` | `0.04 dB` | `21.42 dB` |

- `SpinQuant-Cayley-RiemannianGD` beats `QuaRot-FixedHadamard` by `+6.78` to `+8.43 dB`, `NoRotation` by `+8.15` to `+9.17 dB`, and `DiagonalSmooth` by `+8.23` to `+9.58 dB` while maintaining `||R^T R - I||_F <= 2.66e-14`.
- **Lean 4.36.0 (`proofs.lean`)**: `10` theorems verified (`Init` only, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean spinquant-cayley-rotation-opt/proofs.lean
python3 spinquant-cayley-rotation-opt/verify.py
pytest -q spinquant-cayley-rotation-opt/
```
