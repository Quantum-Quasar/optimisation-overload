# Rejection Sampling `pass@k` Compute Allocation Across Problem Difficulty Strata

## Problem Statement
In rejection sampling fine-tuning (RFT / STaR) and verifiable test-time search, generating a uniform $k$ samples per problem wastes compute on easy problems that solve in 1–2 tries while under-allocating to medium-hard problems. Conversely, heuristic $1/p$ inverse-difficulty allocation dumps the entire budget onto near-impossible frontier problems.

## Pathways Tested
- **Novel Algorithm 1 (`Waterfill-Concave-PassAtK`):** Exact discrete marginal-gain water-filling (`argmax_i p_i (1 - p_i)^{k_i}`), globally optimal for static allocation (`<1e-13` parity vs exhaustive DP).
- **Novel Algorithm 2 (`Online-Empirical-Bayes-PassAtK`):** Unknown-difficulty online allocator combining a lightweight probe, Empirical Bayes posterior ranking, immediate verified early-stopping, and dynamic recycling of freed samples—beating even the offline static water-fill oracle!
- **Dead End D1 (`Uniform-K-Allocation`):** Equal $k$ per problem; wastes samples on saturated easy strata.
- **Dead End D2 (`Inverse-Difficulty-Greedy`):** Allocates proportional to $1/p_s$; starves medium-hard strata by dumping budget into ultra-hard ($p \le 0.004$) problems.
- **Dead End D3 (`Easy-First-Proportional`):** Allocates proportional to $p_s$; dumps compute into already-solved easy strata.

## Reproduction
```bash
python3 rejection-sampling-pass-at-k-opt/verify.py
/usr/bin/lean rejection-sampling-pass-at-k-opt/proofs.lean
pytest -q rejection-sampling-pass-at-k-opt/
```
