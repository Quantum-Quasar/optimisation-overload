# Preference Optimization Stability Lab (`preference-opt-dpo-ipo-grpo-math/`)

**Wave 21 (7-Loop Extension 4/7 — Post-Training Optimization Math)**

Analytical, machine-checked (Lean 4.36.0 core), and empirical investigation of **DPO vs cDPO vs IPO vs KTO vs Dr.GRPO vs two novel stabilized objectives (`LenNorm-RobustIPO-Anchor` and `Anchor-DrGRPO`)** under three classic post-training failure modes plus off-policy distribution shift:

1. **Likelihood Displacement**: Simultaneous collapse of both chosen and rejected log-probabilities below $\pi_{\text{ref}}$ due to pure pairwise translation invariance $h(\Delta_w - c, \Delta_l - c) = h(\Delta_w, \Delta_l)$ and shared-token softmax coupling.
2. **Noisy-Label Overfitting ($\eta \in [0.15, 0.30]$)**: Unbounded logistic margins in DPO memorize corrupted preference flips, inflating KL divergence $8\times$–$13\times$ and degrading clean win-rate.
3. **Length-Bias / Verbosity Hacking**: Sum-of-log-probs scaling ($\propto L$) and softmax $\langle\text{EOS}\rangle$ suppression trigger a **`3.32×`** decoding length explosion with zero (or negative) true per-token quality gain.
4. **Tiny-$\beta$ KL Blowup ($\beta \to 0$)**: Weakening KL regularization drives quadratic margin-energy blowup (`7.3×` higher KL and `100.0%` chosen collapse at $\beta = 0.005$).

---

## Novel Algorithms

### 1. `LenNorm-RobustIPO-Anchor` (Pairwise Preference Optimization)
$$\mathcal{L}(\theta) = \mathbb{E}\!\left[\left(\bar{h}_\theta^{\text{content}}(x, y_w, y_l) - \tau(\beta, \eta)\right)^2 + \lambda_{\text{anc}}(1 - 2\eta)\max\!\left(0, -\bar{\Delta}_\theta^{\text{full}}(x, y_w)\right)^2 + \alpha_{\text{KL}} D_{\text{KL}}(\pi_\theta(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x))\right]$$
- **Content-Length Normalization** ($\bar{h}_\theta^{\text{content}}$): Normalizes content tokens by $L-1$ with $0$ weight on $\langle\text{EOS}\rangle$ in the pairwise margin, achieving exact $k$-fold scaling invariance AND exact zero $\langle\text{EOS}\rangle$-suppression gradient (fixing the $\frac{1}{L_w} - \frac{1}{L_l} < 0$ EOS leakage of naive $1/L$ normalization).
- **Noise-Calibrated Bounded Quadratic Margin** ($\tau(\beta, \eta) = \frac{1 - 2\eta}{2\beta}$): Matches the exact noise-contracted Bayes optimum $2p_\eta - 1 = (1-2\eta)(2p-1)$, eliminating DPO's unbounded deterministic-margin divergence.
- **Noise-Calibrated One-Sided Chosen-Likelihood Anchor**: Applies $\lambda_{\text{anc}}(1-2\eta)\max(0, -\bar{\Delta}_w^{\text{full}})^2$ on the full chosen response (including $\langle\text{EOS}\rangle$), introducing zero distortion when $\bar{\Delta}_w \ge 0$ while strictly penalizing displacement and protecting $\langle\text{EOS}\rangle$.

### 2. `Anchor-DrGRPO` (Group-Relative Policy Optimization)
Combines unbiased centered group advantages $A_i = r_i - \bar{r}_G$, per-token length-normalized clipped importance ratios $\text{clip}(\bar{\rho}_i, 1-\epsilon, 1+\epsilon)$ for off-policy stability, explicit per-token KL trust region, and a one-sided chosen-likelihood anchor on positive-advantage group rollouts.

---

## Headline Quantitative Results (Deterministic Seed = 42, $V=10, d_x=12, L_{\max}=192$)

### 1. Label-Noise Sweep ($\eta \in \{0.00, 0.15, 0.25, 0.30\}$, `length_bias=0.0`)

| Algorithm | $\eta=0.00$ Win / KL / Disp | $\eta=0.15$ Win / KL / Disp | $\eta=0.25$ Win / KL / Disp | $\eta=0.30$ Win / KL / Disp |
| :--- | :--- | :--- | :--- | :--- |
| **DPO** ($\beta=0.1$) | `95.5%` / `0.966` / `-1.250` | `81.8%` / `1.021` / `-1.198` | `73.8%` / `0.843` / `-1.071` | `68.5%` / `0.817` / `-0.919` |
| **cDPO** | `96.3%` / `0.460` / `-0.419` | `78.7%` / `0.566` / `-0.623` | `68.2%` / `0.359` / `-0.472` | `62.3%` / `0.270` / `-0.354` |
| **IPO** ($\beta=0.1$) | `92.0%` / `0.092` / `-0.085` | `71.5%` / `0.183` / `-0.217` | `62.5%` / `0.142` / `-0.235` | `61.8%` / `0.145` / `-0.209` |
| **KTO** ($\beta=0.1$) | `93.5%` / `0.243` / `-0.030` | `90.0%` / `0.269` / `-0.081` | `80.0%` / `0.348` / `-0.189` | `80.0%` / `0.359` / `-0.199` |
| **Dr.GRPO** | `98.0%` / `0.094` / `-0.012` | `98.3%` / `0.077` / `+0.008` | `93.2%` / `0.079` / `+0.005` | `91.2%` / `0.079` / `+0.010` |
| **`LenNorm-RobustIPO-Anchor`** | **`96.3%`** / **`0.203`** / **`-0.024`** | **`85.5%`** / **`0.124`** / **`+0.002`** | **`76.0%`** / **`0.085`** / **`-0.004`** | **`75.0%`** / **`0.063`** / **`-0.001`** |
| **`Anchor-DrGRPO`** | **`98.0%`** / **`0.074`** / **`-0.001`** | **`94.0%`** / **`0.051`** / **`+0.009`** | **`90.5%`** / **`0.045`** / **`+0.009`** | **`88.0%`** / **`0.042`** / **`+0.016`** |

### 2. Length-Bias Confounding & Combined Stress Test

| Algorithm | Length-Bias ($\eta=0, \text{lb}=0.15$) Win / QGain / LenRatio | Combined ($\eta=0.25, \text{lb}=0.15, \text{shift}=0.5$) Win / QGain / LenRatio / KL / Coll% |
| :--- | :--- | :--- |
| **DPO** | `91.5%` / `+0.437` / **`3.32×`** | `79.0%` / `+0.273` / `3.05×` / `0.231` / `96.0%` |
| **cDPO** | `91.7%` / `+0.316` / `3.20×` | `72.0%` / `+0.165` / `2.80×` / `0.131` / `95.5%` |
| **IPO** | `85.5%` / `+0.132` / `2.81×` | `65.2%` / `+0.083` / `2.36×` / `0.107` / `92.5%` |
| **KTO** | `94.5%` / `+0.419` / `1.21×` | `82.5%` / `+0.279` / `0.92×` / `0.164` / `59.5%` |
| **Dr.GRPO** | `96.3%` / `+0.313` / `1.28×` | `70.8%` / `+0.111` / `1.59×` / `0.075` / `89.8%` |
| **`LenNorm-RobustIPO-Anchor`** | **`94.0%`** / **`+0.463`** / **`0.84×`** | **`83.5%`** (#1) / `+0.188` / **`0.75×`** / `0.081` / **`49.0%`** |
| **`Anchor-DrGRPO`** | **`97.0%`** (#1) / `+0.354` / **`1.15×`** | **`80.5%`** (+9.7 pp vs DrGRPO) / `+0.187` / `1.50×` / **`0.054`** / `85.0%` |

---

## Falsified Dead Ends & Honest `breaks_at` Boundary

- **D1 (Unregularized DPO at $\eta=0.25$–$0.30$)**: Win-rate drops `-21.7` to `-27.0 pp` (`95.5% -> 73.8% / 68.5%`), KL inflates to `0.817–0.843` (`10×–13×` vs `LenNorm-RobustIPO-Anchor`), `98.0%–98.5%` chosen collapse.
- **D2 (Sum-Log-Prob DPO without Length Normalization)**: `3.32×` verbosity explosion under `lb=0.15` (`cDPO 3.20×`, `IPO 2.81×`) with lower quality gain (`+0.437` vs `+0.463`) than `LenNorm-RobustIPO-Anchor` (`0.84×` length).
- **D3 (Pure Pairwise DPO without Anchor)**: Even at $\eta = 0.0$, `98.8%` of chosen responses drop below $\pi_{\text{ref}}$ (`Disp = -1.250`).
- **D4 (Tiny $\beta = 0.005$)**: KL blows up `7.3×` vs $\beta=0.5$ (`0.270 -> 1.969`, `23.2×` vs `LenNorm-RobustIPO-Anchor`) with `Disp = -4.965` and `100.0%` chosen collapse.
- **Honest `breaks_at` (`LenNorm-RobustIPO-Anchor`)**: At extreme noise $\eta = 0.45$ ($1 - 2\eta = 0.10$), win-rate degrades to `57.8%` (`QGain = +0.022`); at excessive anchor weight $\lambda_{\text{anc}} = 50.0$, win-rate drops `-5.0 pp` (`75.0% -> 70.0%`) and quality gain drops `36.8%`.

---

## Reproduction Commands

```bash
# 1. Machine-check pure Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean preference-opt-dpo-ipo-grpo-math/proofs.lean

# 2. Run full deterministic verification suite (< 15s CPU)
python3 preference-opt-dpo-ipo-grpo-math/verify.py

# 3. Run pytest unit, gradient-parity, invariance & falsification suite
pytest -q preference-opt-dpo-ipo-grpo-math/

# 4. Print full benchmark tables
python3 preference-opt-dpo-ipo-grpo-math/benchmarks.py
```
