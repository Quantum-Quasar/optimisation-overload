# Joint Activation-Weight Salience Migration (`JointSalience-AWQ`)

Unifies **SmoothQuant** per-channel activation-to-weight migration ($\alpha$) with **AWQ** activation-salient weight scaling ($\beta$) and formal **calibration-shift robustness bounds** $[s_{\min}, s_{\max}]$ for W4A8 and W8A8 quantization under both in-distribution (ID) and out-of-distribution (OOD) activation outlier shifts.

## Core Mechanism
1. **Bitwidth-Aware Joint Calibration Search:** Grid-searches unified SmoothQuant/AWQ exponents $(\alpha, \beta)$ directly against quantized output MSE for the target bitwidth (`W4A8` vs `W8A8`), respecting the $18.1\times$ grid-level asymmetry between INT4 weights ($q_{\max}=7$) and INT8 activations ($q_{\max}=127$).
2. **Calibration-Shift Robustness Clamping ($s_j \in [s_{\min}, s_{\max}]$):**
   - Lower clamp $s_{\min} = 1.0$ guarantees OOD spikes on calibration-quiet channels are never amplified ($|X_j / s_j| \le |X_j|$).
   - Bitwidth-aware upper clamp ($s_{\max} = 6.0$ for W4A8, $24.0$ for W8A8) prevents 4-bit weight group dynamic-range collapse.
3. **Lightweight OOD Spike Guard:** Triggers only when a live channel exceeds $2.5\times$ its calibrated peak, smoothly protecting novel OOD outlier channels while remaining strictly within $[s_{\min}, s_{\max}]$.

## Verified Benchmark Metrics (`seed=42`, `128x512 @ 512x256`, `group_size=128`)

FP64 exact diagonal equivalence error: $\|(X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W) - XW\|_\infty = 1.421 \times 10^{-14}$.

| Regime | Method | MSE | Rel L2 | SQNR (dB) | Cos Sim | Scale Range $[s_{\min}, s_{\max}]$ |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **W4A8 ID** | Naive RTN | `0.30804` | `0.1304` | `17.70` | `0.99159` | `[1.00, 1.00]` |
| **W4A8 ID** | SmoothQuant ($\alpha=0.5$) | `0.12131` | `0.0818` | `21.74` | `0.99667` | `[0.82, 14.51]` |
| **W4A8 ID** | Uncalibrated AWQ | `0.12045` | `0.0815` | `21.77` | `0.99669` | `[0.37, 6.49]` |
| **W4A8 ID** | Unclamped SQ ($\alpha=1.0$) | `0.58350` | `0.1794` | `14.92` | `0.98380` | `[0.17, 56.96]` |
| **W4A8 ID** | **`JointSalience-AWQ`** | **`0.08115`** | **`0.0669`** | **`23.49`** | **`0.99777`** | **`[1.00, 3.03]`** |
| **W4A8 OOD** | Naive RTN | `0.80998` | `0.1249` | `18.07` | `0.99229` | `[1.00, 1.00]` |
| **W4A8 OOD** | SmoothQuant ($\alpha=0.5$) | `8.87211` | `0.4134` | `7.67` | `0.91536` | `[0.82, 14.51]` |
| **W4A8 OOD** | Uncalibrated AWQ | `9.22317` | `0.4215` | `7.50` | `0.91148` | `[0.37, 6.49]` |
| **W4A8 OOD** | Unclamped SQ ($\alpha=1.0$) | `51.91011` | `1.0000` | `0.00` | `0.00000` | `[0.17, 56.96]` |
| **W4A8 OOD** | `JointSalience-Static` (clamp only) | `0.74120` | `0.1195` | `18.45` | `0.99297` | `[1.00, 3.03]` |
| **W4A8 OOD** | **`JointSalience-AWQ`** | **`0.26946`** | **`0.0720`** | **`22.85`** | **`0.99742`** | **`[1.00, 3.59]`** |
| **W8A8 ID** | Naive RTN | `0.06885` | `0.0616` | `24.20` | `0.99811` | `[1.00, 1.00]` |
| **W8A8 ID** | SmoothQuant ($\alpha=0.5$) | `0.00404` | `0.0149` | `36.52` | `0.99989` | `[0.82, 14.51]` |
| **W8A8 ID** | Uncalibrated AWQ | `0.00304` | `0.0130` | `37.75` | `0.99992` | `[0.37, 6.49]` |
| **W8A8 ID** | **`JointSalience-AWQ`** | **`0.00272`** | **`0.0122`** | **`38.24`** | **`0.99993`** | **`[1.00, 9.05]`** |
| **W8A8 OOD** | Naive RTN | `0.11311` | `0.0467` | `26.62` | `0.99891` | `[1.00, 1.00]` |
| **W8A8 OOD** | SmoothQuant ($\alpha=0.5$) | `1.05986` | `0.1429` | `16.90` | `0.98993` | `[0.82, 14.51]` |
| **W8A8 OOD** | Uncalibrated AWQ | `1.14126` | `0.1483` | `16.58` | `0.98911` | `[0.37, 6.49]` |
| **W8A8 OOD** | `JointSalience-Static` (clamp only) | `0.29516` | `0.0754` | `22.45` | `0.99716` | `[1.00, 9.05]` |
| **W8A8 OOD** | **`JointSalience-AWQ`** | **`0.00640`** | **`0.0111`** | **`39.09`** | **`0.99994`** | **`[1.00, 12.20]`** |

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `exact_diagonal_equivalence_scalar`: Exact scalar cancellation $(x / s)(s \cdot w) = x \cdot w$ for $s > 0$.
2. `exact_diagonal_equivalence_dot`: Arbitrary-length inner product equivalence $(X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W) = XW$.
3. `optimal_migration_scale_homogeneity`: Multiplicative scale invariance of optimal migration ratio under uniform layer rescaling.
4. `balanced_migration_equalizes_ranges`: At balanced $\alpha = 1/2$, migrated activation and weight peaks satisfy $(a/s)^2 = (s \cdot w)^2$.
5. `salient_channel_error_dominance`: Channel with larger activation salience dominates output error under equal weight quantization step.
6. `salient_scale_reduces_weight_error`: Scaling a salient channel by $s > 1$ strictly reduces its post-quantization error contribution.
7. `calibration_shift_lower_clamp_bound`: Enforcing $s \ge 1$ bounds OOD migrated activation peak by the unmigrated OOD peak.
8. `calibration_shift_upper_clamp_bound`: Enforcing $s \le s_{\max}$ caps migrated weight magnitude at $s_{\max} \cdot w$.
9. `w4a8_asymmetric_grid_bound`: Proves $18 \cdot (2^3 - 1) < 2^7 - 1$, quantifying INT4 vs INT8 grid-level asymmetry.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean smoothquant-awq-activation-salience/proofs.lean
python3 smoothquant-awq-activation-salience/verify.py
python3 -m pytest -q smoothquant-awq-activation-salience/
```
