# Ledger: Inference-Optimal Over-Training Scaling Laws Under Quantization & MoE Sparsity
- **Directory:** `inference-optimal-chinchilla-v2/`
- **Audit Section(s):** `Section 4.7.2`
- **Verification Contract:** `python3 inference-optimal-chinchilla-v2/verify.py` (`PASS`)
- **Last Updated:** Wave 21 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algorithm 1: `QuantAware-LifeOpt-Scale`** (Log-Space GP Solver + Closed-Form KKT Law) | `[PROMISING]` | Cuts lifetime USD & Energy (kWh) vs 8-bit Chinchilla by **6.75×** at $10^{14}$ tokens (\$15.92M vs \$107.40M) and **9.46×** at $10^{15}$ tokens (\$112.83M vs \$1,067.44M); max KKT residual `9.02e-9` | Exact GP global opt (`<1e-8` KKT; `<1e-10` USD/kWh/FLOPs invariance) + 9 Lean 4 theorems | Valid for any target loss $L_{\text{target}} > E$; detects exact feasibility wall $N_{\min}(L_{\text{target}}, b)$ where quantization penalty overtakes data scaling |
| **Algorithm 2: `Pareto-Regime-Router`** (Joint Bitwidth × QAT/PTQ × MoE Active-Ratio Frontier) | `[PROMISING]` | Cuts lifetime USD & Energy vs 8-bit Chinchilla by **8.38×** at $10^{14}$ (\$12.82M, `b=6 QAT, rho=0.125`) and **10.52×** at $10^{15}$ (\$101.44M, `b=8 QAT, rho=0.25`); exact crossover $I^*_{4\text{v}8} = 5.88 \times 10^{11}$ (PTQ) / $2.79 \times 10^9$ (QAT) | Exact discrete-continuous GP enumeration | MoE wins at $B_{\text{dec}} = 1$ (`0.27×` dense) and $B_{\text{dec}} \ge 64$ (`0.66×`–`0.44×`), but loses in the mid-batch coupon-collector trough $B_{\text{dec}} = 16$ (`1.05×` dense) |
| **Dead End 1: Classical Chinchilla ($D/N=20$) on Production Serving** (`chinchilla_dn20_prod_serving`) | `[NOT PROMISING]` | Wastes **6.75×–9.46×** (dense) and **8.38×–10.52×** (MoE) lifetime CapEx/Energy at $10^{14}\text{--}10^{15}$ tokens (9.81×–13.79× for BF16 Chinchilla) | Exact calibrated roofline + Lean 4 theorem | Ignores $I_{\text{inf}}$; breaks past demand crossover $I^* \approx 5.88 \times 10^{11}$ (PTQ) / $2.79 \times 10^9$ (QAT) |
| **Dead End 2: Extreme Over-Training ($D/N > 1{,}000$) + 2-bit/3-bit PTQ** (`extreme_overtrain_lowbit_ptq`) | `[NOT PROMISING]` | At 4.0 GB weight budget and $D/N = 1{,}200$, 2-bit PTQ (16B) collapses to **4.101 nats** ($\Delta L_q = +2.195$) and 3-bit PTQ (10.67B) to **2.485 nats** ($\Delta L_q = +0.549$) vs same-byte 4-bit (8B, $D/N=300$, **2.061 nats**); iso-loss cost **8.21× / 2.42×** worse than 4-bit | Exact scaling evaluation + Lean 4 iso-byte theorem | Breaks past reversal barrier $\beta B D^{-\beta} \le \gamma c_q (D/N)^\gamma / 2^{2b}$, where adding tokens *increases* quantized loss |
| **Dead End 3: KV-Cache-Blind Inference-Optimal Sizing** (`kv_cache_blind_sizing`) | `[NOT PROMISING]` | At 128K context ($b=8, I_{\text{inf}}=10^{13}$), oversizes $N^*$ by **1.74×** (9.20B vs 5.29B), underestimates lifetime USD by **13.0×**, and wastes **+28.3%** excess lifetime cost (+11.6% at 32K ctx) | Exact KKT comparison + Lean 4 theorem | Breaks in long-context serving ($S_{\text{ctx}} \ge 32\text{K}$) whenever $N^*$ is not pinned to a low-bit PTQ quantization floor |

## Reusable Verified Primitives (For Other Problems)
- **`QuantAware-LifeOpt-Scale` 1D Convex GP Reduction (`inference-optimal-chinchilla-v2/solvers.py`)**: Exact reduction of 2D posynomial lifetime cost + quantized iso-loss optimization to a strictly monotone scalar derivative $\Phi'(u) = 0$ on $(u_{\min}, \infty)$, achieving `< 1e-8` KKT residual in `< 1 ms` with exact USD/kWh/FLOPs invariance.
- **`min_feasible_n_eff(l_target, bitwidth, mode)` (`inference-optimal-chinchilla-v2/solvers.py`)**: Exact feasibility wall $N_{\min}(L_{\text{target}}, b)$ derived from $D_{\min}(N_{\text{eff}}, b) = (\beta B / (\gamma q_b))^{1/(\beta+\gamma)} N_{\text{eff}}^{\gamma/(\beta+\gamma)}$; usable by any quantization or data-budget planner to detect impossible $(L_{\text{target}}, b)$ targets before training.
- **MoE Coupon-Collector Decode Bandwidth Multiplier $M_{\text{cc}}(\rho, B_{\text{dec}})$ (`inference-optimal-chinchilla-v2/scaling_model.py`)**: Closed-form expected expert-activation bandwidth amplification $(1 - (1-\rho)^{B_{\text{dec}}})/\rho$ predicting the mid-batch MoE trough ($B_{\text{dec}} \approx 16$).
- **Pure Lean 4.36.0 Core Scaling & Economics Proofs (`inference-optimal-chinchilla-v2/proofs.lean`)**: 9 zero-`sorry`, zero-Mathlib theorems covering AM-GM log-convexity, demand crossover $I^*$, `4x/bit` rate-distortion scaling, iso-byte 4-bit dominance, KV-cache small-$N$ strengthening, and MoE HBM capacity scaling.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `chinchilla_dn20_prod_serving` — Sizing production LLMs using classical Chinchilla ($D/N = 20$) to minimize pre-training FLOPs.
  - **`breaks_at`:** Lifetime inference demand $I_{\text{inf}} > I^* \approx 5.88 \times 10^{11}$ tokens (vs 4-bit PTQ) or $2.79 \times 10^9$ tokens (vs 4-bit QAT); at $I_{\text{inf}} = 10^{14}\text{--}10^{15}$ tokens, wastes **6.75×–10.52×** total lifetime USD and Energy (kWh).
  - **`salvage`:** Classical Chinchilla remains exact at $I_{\text{inf}} = 0$ (verified to `< 1e-12` KKT residual) and serves as the upper-bound $N^*$ anchor for research-only models with negligible serving volume.
  - **`closeness`:** Still optimal when $I_{\text{inf}} \ll D_{\text{train}}$ (one-off benchmark/research runs or internal teacher models used only for short distillation).

- **`kind`:** `counterexample`
  - **`strategy`:** `extreme_overtrain_lowbit_ptq` — Pushing extreme over-training ($D/N > 1{,}000$) combined with post-hoc 2-bit or 3-bit PTQ to minimize serving weight bytes.
  - **`breaks_at`:** Past the reversal barrier $\beta B D^{-\beta} \le \gamma c_q (D/N)^\gamma / 2^{2b}$; at $D/N = 1{,}200$ and 4.0 GB weights, 2-bit PTQ degrades by $+2.195$ nats (`4.101` total) and 3-bit PTQ by $+0.549$ nats (`2.485` total), losing by `> 2.04` / `> 0.42` nats to a same-byte 4-bit model (`2.061` nats) and costing `8.21×` / `2.42×` more at iso-loss $L = 1.95$.
  - **`salvage`:** The exact `min_loss_for_n_eff` reversal formula identifies the maximum safe $D/N$ for any bitwidth $b$ before over-training turns harmful.
  - **`closeness`:** Revivable only by switching from PTQ ($c_q = 0.35$) to native QAT / ternary-aware training ($c_q \le 0.08$, or bit-level trellis/VQ quantization reducing $c_q$ by $4\times\text{--}10\times$) or capping $D/N \le 35$ for 3-bit PTQ.

- **`kind`:** `false_step`
  - **`strategy`:** `kv_cache_blind_sizing` — Optimizing inference-optimal $(N^*, D^*)$ using only weight FLOPs/bandwidth ($c_{\text{inf,w}} N_{\text{act}} I_{\text{inf}}$) while omitting KV-cache HBM bandwidth ($c_{\text{kv}} N_{\text{act}}^{2/3} I_{\text{inf}}$).
  - **`breaks_at`:** Long-context serving ($S_{\text{ctx}} \ge 32\text{K}\text{--}128\text{K}$) whenever $N^*$ is not pinned to a low-bit PTQ quantization floor; at 128K context ($b=8, I_{\text{inf}}=10^{13}$), oversizes $N^*$ by **1.74×** (9.20B vs 5.29B), underestimates lifetime USD by **13.0×**, and wastes **+28.3%** excess lifetime dollars.
  - **`salvage`:** Weight-only sizing remains accurate within `< 2%` excess cost when $S_{\text{ctx}} \le 4\text{K}$ or when aggressive MLA/KV-compression shrinks $c_{\text{kv}}$ by $> 10\times$.
  - **`closeness`:** Fixed cleanly by including the posynomial term $c_{\text{kv}} N_{\text{act}}^{\psi} I_{\text{inf}}$ inside `QuantAware-LifeOpt-Scale`, which preserves strict log-convexity at zero extra algorithmic complexity.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `QuantAware-LifeOpt-Scale` to multi-epoch data-constrained corpora (composing with `data-mixing-scaling-laws` Muennighoff $R_D^*$ decay) when $D^* > D_{\text{unique}}$.
- [ ] Couple `Pareto-Regime-Router` with Multi-Head Latent Attention (MLA) and trellis/VQ rate-distortion curves (`trellis-rate-distortion`) to quantify exact $c_q$ reductions needed for 2-bit/3-bit over-training viability.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.7.2:** `[Empirical Note — Promising]` Joint pre-training + lifetime inference scaling under quantization-overtraining penalty $c_q(D/N)^\gamma / 2^{2b}$ and KV-cache cost $c_{\text{kv}} N^{2/3} I_{\text{inf}}$ reduces to a strictly convex Geometric Program (`QuantAware-LifeOpt-Scale`, max KKT residual `9.02e-9`, 9 pure Lean 4 theorems), cutting lifetime USD/kWh vs 8-bit Chinchilla by **6.75×–9.46×** (dense) and **8.38×–10.52×** (MoE) at $10^{14}\text{--}10^{15}$ tokens while characterizing the exact quantization reversal where 4-bit PTQ flips $N^*$ upward `7.11×` vs 8-bit at $10^{15}$ tokens.
- **Section 4.7.2:** `[Empirical Note — Not Promising / Falsified]` Three dead ends falsified: (1) Chinchilla $D/N=20$ wastes `6.75×–10.52×` lifetime USD/kWh on $10^{14}\text{--}10^{15}$-token serving; (2) $D/N=1{,}200$ with 2-bit/3-bit PTQ suffers `+2.195/+0.549` nats penalty and loses decisively to same-byte 4-bit (`2.061` vs `4.101/2.485` nats); (3) KV-cache-blind sizing at 128K context oversizes $N^*$ by `1.74×` and wastes `+28.3%` lifetime USD.
