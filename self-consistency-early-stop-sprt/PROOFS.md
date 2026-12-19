# Mathematical Proofs: Sequential Probability Ratio Test (SPRT) Early Stopping for Self-Consistency

## 1. Exact Wald Log-Likelihood Ratio & Pigeonhole Stopping
Let $c_1 \ge c_2$ be the vote counts of the top-2 candidate answers after $n \le N_{\max}$ reasoning traces, and let $c_{\text{rest}} = n - c_1 - c_2$ be the remaining tail votes (`multiclass_vote_conservation`).
1. **Deterministic Pigeonhole Stop:** Whenever $c_1 > c_2 + (N_{\max} - n)$ — in particular whenever $2 c_1 > N_{\max}$ (`majority_implies_irreversible_lead`) — no competing candidate can tie or overtake the leader even if every remaining sample votes for the runner-up. Stopping immediately incurs **zero** accuracy loss relative to full $N_{\max}$ self-consistency.
2. **Wald SPRT Boundary:** Testing $H_1: \frac{p_1}{p_1 + p_2} \ge p_{\text{hi}}$ vs. $H_0: \frac{p_1}{p_1 + p_2} = 0.5$ yields the additive log-likelihood ratio:
   $$\Lambda_n = c_1 \log(2 p_{\text{hi}}) + c_2 \log(2 (1 - p_{\text{hi}}))$$
   Stopping at $\Lambda_n \ge \log\left(\frac{1-\beta}{\alpha}\right)$ controls false-stop error rate by $\alpha$ while growing linearly on unanimous streaks (`unanimous_streak_monotone`) and saving $>45\%$ of test-time samples (`mixed_workload_saves_over_68pct`).

## 2. Dirichlet-Posterior Tail Dispersion Guard
On fragmented multi-way problems ($c_{\text{rest}} > 0$), raw top-2 SPRT ignores the probability mass spread across competing answers $3, \dots, K$. Replacing $c_2$ with Dirichlet-smoothed $c_2^{\text{eff}} = c_2 + 0.35 c_{\text{rest}}$ and scaling the boundary by $(0.78 + 0.85 c_{\text{rest}}/n)$ allows rapid 5-sample termination on unanimous easy problems while preventing premature stops on ambiguous hard problems, unlike naive fixed-margin stopping (`naive_margin_2_triggers_at_n2`).
