# Proofs: Reference-Model-Free SimPO/ORPO Memory & Margin Stability Bounds

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms).

## 1. Exact 50% Model-Weight HBM Reduction & Compute Savings (Theorems 1–4, 9–10)
Standard DPO holds both $\pi_\theta$ and frozen $\pi_{\text{ref}}$ in HBM ($2W$ static weight memory) and runs a full reference forward pass every step ($t_{\text{fwd}} + t_{\text{bwd}} + t_{\text{ref}} \approx 4 t_{\text{fwd}}$). Reference-free SimPO/ORPO removes $\pi_{\text{ref}}$ completely:
- Exact `50.0%` static model-weight HBM reduction: $W = \frac{1}{2}(2W)$ (`ref_free_cuts_weight_hbm_50pct`, `llama_70b_tp8_hbm_savings`).
- Exact `25%` step-FLOP reduction (`1.33x` speedup): $3 t_{\text{fwd}}$ vs $4 t_{\text{fwd}}$ (`ref_free_cuts_step_flops_by_25pct`).

## 2. Exact Length-Normalized Margin Stability Bounds (Theorems 5–8)
For $\mathcal{L}_{\text{SimPO}} = -\log \sigma\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l|x) - \gamma\right)$:
- Because $0 < \sigma(-m) < 1$, the gradient with respect to average per-token log-probability satisfies $\left|\frac{\partial \mathcal{L}_{\text{SimPO}}}{\partial \bar{\ell}_w}\right| \le \beta$ unconditionally, independent of sequence length $|y|$.
- By contrast, unnormalized reference-free DPO (D2) scales the per-token gradient by $\beta |y| > \beta$ (`unnormalized_grad_exceeds_normalized`, `unnormalized_256_token_blowup`), causing $> 50\times$ gradient blowup under length skew.
- Positive target margin $\gamma > 0$ enforces strict reward separation (`positive_gamma_enforces_strict_separation`), and adding the ORPO SFT NLL anchor $-\bar{\ell}_w$ with gradient clipping (`clipped_grad_bounded`) prevents the chosen log-probability collapse observed in D3 ($\gamma = 0$, unanchored).
