# `MuP-CoordTransfer`: Maximal Update Parameterization (µP) Width-Scaling Transfer & Coordinate Checks

Formalizes and empirically verifies width-invariant feature-learning scaling rules (`init_var`, `lr ~ 1/N`, `attn_scale = 1/d_head`) across widths $N \in [64, 2048]$ (and symbolic scaling to $N \in [128, 8192]$), contrasting **µP** against **Standard Parameterization (SP)**, **NTK Lazy Regime**, and **Partial-µP**.

## Scaling Rules (Adam µP)
| Layer / Component | Init Std | Forward Mult | Adam LR Scaling | Update Scaling ($\Delta h / \Delta f / \Delta A$) |
| :--- | :--- | :--- | :--- | :--- |
| Input / Embedding ($W_1$) | $1/\sqrt{d_{\text{in}}}$ | $1$ | $\eta_0$ | $\Delta h_1 = \Theta(1)$ |
| Hidden ($W_2$) | $1/\sqrt{N}$ | $1$ | $\eta_0 \cdot (N_{\text{base}} / N)$ | $\Delta h_2 = \Theta(1)$ |
| Readout / LM Head ($W_3$) | $1/N$ (or $0$) | $1$ | $\eta_0 \cdot (N_{\text{base}} / N)$ | $\Delta f = \Theta(1)$ |
| Attention Logits ($Q K^\top$) | — | $1/d_{\text{head}}$ | — | $\Delta A = \Theta(1)$ |

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`, Pure `Init` Only)
10 theorems verified with `/home/spark/.elan/bin/lean proofs.lean` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`):
1. `mup_hidden_update_theta_one` — Adam µP hidden update exponent equals `0` ($\Delta h_2 = \Theta(1)$).
2. `mup_readout_update_theta_one_and_bounded_init` — Adam µP readout update is $\Theta(1)$ with non-exploding $O(N^{-1/2})$ initial logits.
3. `sp_adam_update_blowup` — SP with fixed Adam LR suffers strict positive update blowup ($\Theta(N)$).
4. `mup_vs_sp_attention_logit_scaling` — `1/d_head` attention yields $\Theta(1)$ logit updates while `1/sqrt(d_head)` blows up as $\Theta(\sqrt{d_{\text{head}}})$.
5. `ntk_lazy_feature_collapse` — NTK hidden feature updates strictly collapse as $\Theta(N^{-1/2})$.
6. `mup_lr_transfer_invariance` — Exact width-invariant effective step size $N \cdot (\eta_{\text{base}} N_{\text{base}} / N) = \eta_{\text{base}} N_{\text{base}}$.
7. `sp_optimal_lr_shrinks_inversely` — Under SP, scaling width by $k\times$ forces the stable LR ceiling down by $1/k$.
8. `sp_sqrt_blowup_strict_monotone` — SP logit blowup is strictly monotone increasing in width.
9. `ntk_lazy_decay_strict_monotone` — NTK feature-learning decay is strictly monotone decreasing in width.
10. `mup_proxy_hp_transfer_compute_savings` — Tuning $k \ge 2$ HPs on a proxy model ($r\times$ narrower) + 1 target run strictly beats $k$ target-width sweeps.

## Verified Empirical Metrics (`sim.py`)

### 1. MLP Coordinate Check (`widths = 64..2048`)
| Parameterization | `slope(Delta h2)` | `slope(Delta f)` | `dh2(64) -> dh2(2048)` | `df(64) -> df(2048)` | Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **µP (`mup`)** | **+0.006** | **-0.007** | `0.499 -> 0.507` | `1.015 -> 0.989` | Width-invariant $\Theta(1)$ |
| **SP (`sp`)** | +0.248 | +0.802 | `0.494 -> 1.114` | `1.006 -> 11.35` | Logit blowup (`11.3×`) |
| **NTK (`ntk`)** | -0.535 | -0.040 | `1.06e-2 -> 1.43e-3` | `5.38e-2 -> 3.85e-2` | Lazy collapse (`7.45×`) |
| **Partial-µP** | -0.046 | +0.478 | `0.494 -> 0.399` | `1.006 -> 4.591` | Readout blowup (`4.56×`) |

### 2. Attention Scale Check (`d_head = 32..2048`)
| Scaling | `slope(Delta A)` | `dA(32) -> dA(2048)` | Softmax Entropy `H(2048)` |
| :--- | :---: | :---: | :---: |
| **µP `1/d_head`** | **-0.004** | `0.383 -> 0.367` | **2.772** (max $\ln 16 = 2.773$) |
| **SP `1/sqrt(d_head)`** | +0.496 | `2.166 -> 16.611` | 2.175 (collapsed) |

### 3. Zero-Shot LR Transfer (`width = 64 -> 1024`, 20 steps)
| Parameterization | `lr*(64) -> lr*(1024)` | LR Shift | Transfer Loss (`N=1024`) | Oracle Gap | Relative Loss vs µP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **µP (`mup`)** | `0.03125 -> 0.03125` | **1.0×** | **3.3306e-02** | **1.00×** | **1.00×** |
| **SP (`sp`)** | `0.03125 -> 0.03125` | 1.0× | 2.7673e-01 | 1.00× | 8.31× worse |
| **NTK (`ntk`)** | `0.50000 -> 0.50000` | 1.0× | 7.5690e-01 | 1.00× | 22.73× worse |

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 -m pytest -q
python3 verify.py
```
