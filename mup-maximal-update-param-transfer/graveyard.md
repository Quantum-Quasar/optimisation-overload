# Falsification Graveyard — `MuP-CoordTransfer`

Documented naive parameterization and scaling designs tested and rejected because they violate width-invariant feature learning ($\Delta h_\ell = \Theta(1)$) or break zero-shot hyperparameter transfer.

---

## 1. `[NOT PROMISING]` Standard Parameterization (SP) with Fixed Adam LR
- **Design:** PyTorch default initialization (`std = 1/sqrt(fan_in)` on all layers) with a width-independent Adam learning rate $\eta = \Theta(1)$.
- **Theoretical Failure:** Because Adam normalizes elementwise updates to $\Delta W_{ij} = \Theta(\eta)$, a hidden-to-hidden or readout matmul over $N$ correlated coordinates produces $\Delta h = \Theta(N \eta) = \Theta(N)$ (`sp_adam_update_blowup`).
- **Observed Quantitative Failure (`sim.py`, widths `64 -> 2048`):**
  - Log-log coordinate slopes: `slope(Delta h2) = +0.248`, `slope(Delta f) = +0.802`.
  - Readout update RMS explodes `11.3×` from `1.006` (`N=64`) to `11.35` (`N=2048`).
  - At `N=1024` zero-shot transfer, SP achieves loss `2.7673e-01` — **`8.31×` worse** than µP (`3.3306e-02`).
- **Breaks at:** Any width scaling ratio $N_{\text{target}} / N_{\text{proxy}} \ge 4\times$ without re-sweeping $\eta \propto 1/N$.

## 2. `[NOT PROMISING]` NTK / Lazy-Regime Parameterization on Feature-Learning Tasks
- **Design:** `W_l ~ N(0, 1)` with `1/sqrt(fan_in)` forward multipliers and fixed SGD learning rate $\eta = \Theta(1)$ (Jacot et al. infinite-width kernel limit).
- **Theoretical Failure:** Hidden activation updates vanish as $\Delta h_\ell = \Theta(N^{-1/2})$ (`ntk_lazy_feature_collapse`, `ntk_lazy_decay_strict_monotone`). Representations freeze at initialization as width grows, preventing nonlinear feature learning.
- **Observed Quantitative Failure (`sim.py`, widths `64 -> 2048`):**
  - Hidden coordinate slope: `slope(Delta h2) = -0.535` (matching theoretical `-0.500`).
  - `||Delta h2||_rms` collapses `7.45×` from `1.062e-02` (`N=64`) down to `1.425e-03` (`N=2048`).
  - On the nonlinear low-rank teacher task at `N=1024`, NTK stalls at loss `7.5690e-01` — **`22.73×` worse** than µP (`3.3306e-02`).
- **Breaks at:** Any nonlinear representation-learning task as width $N \ge 256$.

## 3. `[NOT PROMISING]` Standard $1/\sqrt{d_{\text{head}}}$ Attention Scaling Under Feature Learning
- **Design:** Keep Transformer dot-product attention scaling at $1/\sqrt{d_{\text{head}}}$ while scaling head dimension $d_{\text{head}}$ under feature-learning updates $\Delta Q, \Delta K = \Theta(1)$.
- **Theoretical Failure:** While $1/\sqrt{d_{\text{head}}}$ keeps *initial* i.i.d. logits $Q_0 K_0^\top / \sqrt{d_{\text{head}}} = \Theta(1)$, correlated feature-learning updates $\Delta Q \Delta K^\top$ sum coherently across $d_{\text{head}}$ coordinates, causing attention logit updates to blow up as $\Theta(\sqrt{d_{\text{head}}})$ (`mup_vs_sp_attention_logit_scaling`).
- **Observed Quantitative Failure (`sim.py`, `d_head = 32 -> 2048`):**
  - Log-log logit-update slope: `slope(dA) = +0.496` (vs `-0.004` for `1/d_head`).
  - `||Delta A||_rms` explodes `7.67×` from `2.166` (`d_head=32`) to `16.611` (`d_head=2048`).
  - Softmax attention entropy collapses to `H(2048) = 2.175` (vs `2.772` for `1/d_head`, where max entropy for `seq_len=16` is $\ln 16 = 2.773$).
- **Breaks at:** `d_head >= 128` under non-trivial feature learning, causing premature softmax saturation and vanishing attention gradients.

## 4. `[NOT PROMISING]` Partial µP (Hidden `lr ~ 1/N` Without Readout Scaling)
- **Design:** Apply µP Adam learning-rate scaling ($\eta_{\text{hidden}} \propto 1/N$) to hidden matrices only, while leaving the unembedding/readout layer at PyTorch default SP (`std = 1/sqrt(N)`, fixed $\eta_{\text{readout}} = \Theta(1)$).
- **Theoretical Failure:** Although hidden layers remain stable (`slope(Delta h2) ≈ 0`), the unscaled readout layer accumulates correlated hidden-to-logit updates of order $\Theta(N^{1/2})$ to $\Theta(N)$, violating the readout half of `mup_readout_update_theta_one_and_bounded_init`.
- **Observed Quantitative Failure (`sim.py`, widths `64 -> 2048`):**
  - Hidden slope looks deceptively healthy: `slope(Delta h2) = -0.046`.
  - Readout logit slope blows up: `slope(Delta f) = +0.478` (`df` grows `4.56×` from `1.006` to `4.591`).
- **Breaks at:** Every width step when readout initialization (`1/N` or `0`) and readout LR (`1/N`) are omitted — illustrating why full coordinate checks must inspect *every* layer including logits.
