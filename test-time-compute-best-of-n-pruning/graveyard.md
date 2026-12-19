# Falsification Graveyard: Rejected Naive Test-Time Compute Designs

All quantitative failure modes below are deterministically reproduced by `sim.py` (`600` prompts: `200` Easy / `200` Medium / `200` Hard, $L = 512$ tokens, prefix $p = 160$) and verified by `verify.py`.

## 1. Uncalibrated Majority Voting / Self-Consistency (`majority_voting`)
- **Failure Kind:** `known_barrier` / `counterexample`
- **Strategy:** Roll out $N$ full chains uniformly and select the modal answer without verifier scoring.
- **Breaks At:** Any Hard reasoning prompt with a systematic wrong-answer trap mode whose probability exceeds base accuracy ($b_{\text{trap}} = 0.28 > p_{\text{hard}} = 0.05$; proved in Lean 4: `majority_voting_systematic_trap_failure`). As $N$ scales from `4` to `128`, Hard accuracy **monotonically collapses** from `7.0%` $\to$ `2.5%` ($N=16$) $\to$ **`0.0%`** ($N \ge 64$), capping overall accuracy at `65.67%` even at `65,536` tokens/prompt.
- **Salvage:** Strong zero-verifier consensus on Easy prompts (`100.0%` at $N \ge 8$).
- **Closeness:** Requires pairing with a calibrated verifier (`CalibPrune-TTC` thresholded verifier-weighted voting).

## 2. Uncalibrated High-Noise Verifier Best-of-N (`noisy_verifier_bon`, $\sigma_{\text{orm}} = 3.5$)
- **Failure Kind:** `counterexample` (Goodhart's Law / Reward Hacking)
- **Strategy:** Select $\arg\max s_{\text{final}}$ across $N$ rollouts using a noisy, uncalibrated outcome reward model ($\sigma_{\text{orm}} = 3.5$).
- **Breaks At:** High sample counts $N \in \{32, 64, 128\}$ where the maximum of $N$ noisy false-positive wrong chains outscores true solutions. Even at $N = 128$ (`65,536` tokens), overall accuracy stalls at **`61.17%`** (`18.5%` Hard, vs `98.50%` / `95.5%` Hard for `CalibPrune-TTC`).
- **Salvage:** Works only when verifier separation-to-noise ratio satisfies the noise crossover threshold (`verifier_noise_crossover_threshold`).
- **Closeness:** Requires Platt/temperature calibration and thresholded confidence voting.

## 3. Naive Aggressive Greedy Prefix Pruning (`naive_greedy_pruning`, top-12.5% cutoff)
- **Failure Kind:** `false_step`
- **Strategy:** Uniformly prune `87.5%` of chains at prefix $p = 160$ tokens without difficulty-adaptive budget reallocation.
- **Breaks At:** Low-to-mid compute budgets ($N \in \{8, 16, 32\}$) on Hard prompts where true solutions have noisy intermediate prefixes: Hard accuracy drops by **`21.5%–27.5%`** below `CalibPrune-TTC` (`17.5%` vs `39.0%` at $N=8$; `31.5%` vs `59.0%` at $N=16$; `50.0%` vs `74.0%` at $N=32$).
- **Salvage:** Prefix-pruning token savings formula (`early_pruning_token_savings_bound`) cuts token usage by `60%`.
- **Closeness:** Revived by reallocating Easy-prompt early-stopping savings into $2.2\times$ wider Hard candidate beams (`CalibPrune-TTC`).

## 4. Unthresholded Raw Verifier-Weighted Voting (`w = p^2` without confidence floor)
- **Failure Kind:** `regime_inversion`
- **Strategy:** Sum raw squared verifier probabilities $p_i^2$ across all surviving chains on Hard prompts without a minimum confidence floor.
- **Breaks At:** High $N$ ($N = 128$) on Hard prompts with $b_{\text{trap}} = 0.28$: ~30 low-confidence trap chains accumulate enough residual weight to outvote 1–2 certified correct chains, dropping $N=128$ Hard accuracy from **`95.5%`** down to **`87.5%`** (`95.83%` vs `98.50%` overall).
- **Salvage:** Calibrated probability weighting boosts medium/easy consensus.
- **Closeness:** Fixed completely by applying a calibrated confidence floor (`p >= 0.60`, `w = p^3`, fallback to `argmax ORM`), restoring `95.5%` Hard / `98.50%` overall accuracy.
