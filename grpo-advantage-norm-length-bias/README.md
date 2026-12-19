# GRPO Group-Relative Advantage Normalization & Dr.GRPO Length-Bias Elimination

## Problem Statement
Group Relative Policy Optimization (GRPO) eliminates the critic network in RLVR post-training by computing group-relative advantages $\hat{A}_i = (r_i - \bar{r}_G) / \sigma_G$ and normalizing per-response loss by response length $1/|o_i|$. However, these two normalizations introduce coupled optimization pathologies:
1. **Wrong-Trace Length Bias ($1/|o_i|$):** Long incorrect responses receive weaker per-token penalties than short incorrect responses, causing progressive verbosity inflation on unsolved problems.
2. **Difficulty Variance Inflation ($1/\sigma_G$):** Easy ($p \approx 0.9$) and ultra-hard ($p \approx 0.1$) strata have small $\sigma_G$, inflating gradient variance by $>2.7\times$ relative to medium-difficulty questions.

## Pathways Tested
- **Novel Algorithm 1 (`DrGRPO-Constant-Norm`):** Constant $1/L_{\max}$ normalization + unscaled centered advantage $A_i = r_i - \bar{r}_G$. Eliminates length bias and difficulty variance inflation with exact FP64 unbiasedness parity (`<1e-13`).
- **Novel Algorithm 2 (`Token-Level-DrGRPO-ZeroVarSkip`):** Global active-token normalization + exact zero-variance group skipping (all-correct / all-wrong groups skipped from backward pass). Preserves zero length bias while cutting backward token FLOPs by `20–45%`.
- **Dead End D1 (`Vanilla-GRPO-StdLenNorm`):** Standard $1/|o_i|$ and $1/\sigma_G$ normalization; suffers wrong-trace length inflation and cross-difficulty gradient variance spikes.
- **Dead End D2 (`Unnormalized-Raw-Reward-PG`):** Raw reward with no group baseline subtraction; fails with high gradient variance and degraded accuracy.
- **Dead End D3 (`Hard-Length-Penalty-GRPO`):** Fixed linear penalty $-\lambda |o_i|$ before std-norm; truncates legitimate long CoT on hard problems, collapsing hard-stratum accuracy.

## Reproduction
```bash
python3 grpo-advantage-norm-length-bias/verify.py
/usr/bin/lean grpo-advantage-norm-length-bias/proofs.lean
pytest -q grpo-advantage-norm-length-bias/
```
