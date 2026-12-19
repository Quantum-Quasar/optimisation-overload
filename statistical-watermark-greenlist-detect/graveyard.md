# Falsification Graveyard: Rejected Naive Watermarking Designs

Four naive or regime-violating LLM watermarking designs falsified quantitatively by `sim.py` and formalized in `proofs.lean`:

## 1. Fixed High-Delta KGW (`delta = 4.0` Applied Blindly to All Tokens)
- **Failure Mode (`regime_inversion` / factual & code perplexity collapse):** Adding `delta = 4.0` (`e^4 = 54.6×` logit boost) to random green tokens regardless of token entropy overrides the single correct token on low-entropy factual/code steps (`H ~ 0.12 nats`) whenever the correct token lands in the red list (`1 - gamma = 75%` of the time).
- **Quantitative Breakdown:** Low-entropy perplexity explodes **`8.11×–8.78×`** vs. unwatermarked (`1.0000×` for `GreenDetect-WM`), and low-entropy top-1 factual accuracy collapses dramatically even though detection TPR is `100%`.

## 2. Low-Entropy Collapse (`delta = 1.5` on `95%` Low-Entropy Code/Factual Text)
- **Failure Mode (`known_barrier` / insufficient entropy floor):** On deterministic/near-deterministic distributions (`H ~ 0.12 nats`), moderate bias `delta = 1.5` (`e^{1.5} = 4.48×`) cannot overcome a `~97%` top-1 logit gap, so the green-list probability boost `p'_G - gamma` collapses toward `0`.
- **Quantitative Breakdown:** At `T = 200`, `FPR = 1e-3`, empirical detection TPR collapses to **`6.0%`** at `0%` edit and **`0.0%`** at `20%` and `40%` substitution attacks.

## 3. Ultra-Short Snippets Under Heavy Paraphrase (`T = 20`, `40%` Substitution)
- **Failure Mode (`known_barrier` / finite-sample z-score ceiling):** Because squared z-score scales linearly with token length `T` (proven in `z_score_squared_grows_with_length`) and adversarial edits erode green margin by `c * E` (proven in `paraphrase_attack_break_threshold`), very short outputs (`T = 20`, only `~14` high-entropy tokens) lack statistical power to clear `z >= 3.09` under `40%` edits.
- **Quantitative Breakdown:** Even `GreenDetect-WM` drops below **`65%` TPR** at `T = 20` under `40%` token substitution (vs. **`100.0%`** at `T = 200`).

## 4. Naive Unwatermarked Baseline (`delta = 0`, No Watermark Key)
- **Failure Mode (`known_barrier` / null-hypothesis floor):** Without logit bias or Gumbel key coupling, green-list hits follow `Binomial(T, gamma)` with exact mean `gamma * T` and variance `T * gamma * (1 - gamma)` (proven in `null_expectation_and_variance_max_bound`).
- **Quantitative Breakdown:** **`0.0%` TPR** across all edit rates `0%–40%` (`mean_z ~ 0.0`).
