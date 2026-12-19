# Expert-Choice vs Token-Choice MoE Routing: Padding Waste & Causal Leakage Bounds

## Problem Statement
Standard Token-Choice MoE (TC-MoE) suffers an inherent trade-off under Zipfian routing skew: at capacity factor $\gamma = 1.0$, hot experts overflow (dropping tokens) while cold experts pad unused slots; at $\gamma = 2.0$, over $50\%$ of expert FLOPs are wasted on zero-padding. Expert-Choice MoE (EC-MoE) achieves $0\%$ padding waste and exact $1.00\times$ load balance, but vanilla sequence-axis EC-MoE leaks future token logits into past token routing decisions, breaking autoregressive causality.

## Algorithms & Baselines
- **Novel Algorithm 1 (`CrossBatch-Causal-ExpertChoice`):** Runs Expert-Choice strictly across the batch dimension at each synchronized causal step $t$, achieving `0.0%` causal leakage and `0.0%` padding waste.
- **Novel Algorithm 2 (`PrefixChunk-Bounded-Causal-EC`):** Extends causal cross-batch EC with a `k_max` per-token cap and donor-swap rescue pass, achieving `0.0%` causal leakage, `0.0%` padding waste, and `0.0%` zero-expert token starvation.
- **Dead End D1 (`Vanilla-Sequence-ExpertChoice`):** Sequence-axis EC-MoE; falsified by `>= 30%` prefix causal leakage under suffix perturbation.
- **Dead End D2 (`FixedCapacity-TokenChoice-CF1`):** TC-MoE at $\gamma = 1.0$; falsified by `>= 15%` token drop rate and `>= 15%` padding waste.
- **Dead End D3 (`OverProvisioned-TokenChoice-CF2`):** TC-MoE at $\gamma = 2.0$; falsified by `>= 50%` padding waste.

## Reproduction
```bash
/usr/bin/lean moe-expert-choice-padding-waste/proofs.lean
python3 moe-expert-choice-padding-waste/verify.py
pytest -q moe-expert-choice-padding-waste/
```
