# `best-of-n-weighted-majority-vote`

**Wave 68 Research Lab:** Optimal compute allocation between Best-of-N sampling, PRM-weighted voting, and iterative self-refinement under fixed inference FLOPs.

## Problem Statement
Given a fixed test-time inference FLOPs budget $B$, allocating 100% of compute to raw majority voting fails under wrong-mode dominance, pure PRM argmax gets hijacked by Goodhart reward-hacking spikes at large $N$, and pure sequential self-refinement collapses without parallel diversity.

## Tested Pathways
- **Novel Algorithm 1 (`FLOP-Optimal-PRM-Weighted-Vote`):** Allocates $N = \lfloor B / (1 + c_{\text{prm}}) \rfloor$ samples with lightweight PRM scoring and aggregates via log-sum-exp stabilized temperature-calibrated weighted voting.
- **Novel Algorithm 2 (`Adaptive-Hybrid-Refine-Vote`):** Runs a lightweight initial probe ($N_1 = \max(6, N/4)$), early-stops on high-consensus problems to save FLOPs, and splits remaining budget on hard problems between PRM-guided self-refinement and diverse exploration.
- **Dead End D1 (`Unweighted-Majority-Vote`):** Fails whenever a wrong distractor mode exceeds correct single-sample probability (`p_wrong_mode > p_correct`).
- **Dead End D2 (`Pure-BestOfN-Argmax-PRM`):** Degrades under PRM Goodhart false-positive spikes as $N$ grows.
- **Dead End D3 (`Pure-Sequential-SelfRefine`):** Single-chain refinement suffers sycophantic self-doubt flips and zero parallel diversity.

## Reproduction
```bash
python3 best-of-n-weighted-majority-vote/verify.py
/usr/bin/lean best-of-n-weighted-majority-vote/proofs.lean
pytest -q best-of-n-weighted-majority-vote/
```
