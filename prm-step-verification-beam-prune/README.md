# Process Reward Model Step-Level Beam Pruning & Compute-Optimal Branching Factor

## Problem Statement
Multi-step reasoning chains suffer exponential success decay ($\prod_{d=1}^D p_d$) under terminal-only Best-of-$N$ sampling, while unpruned tree search blows up as $O(b^D)$ and greedy step-wise search ($W=1$) is fatally vulnerable to Process Reward Model (PRM) false-positive spikes. Under a fixed step-FLOPs budget $B$, how should beam width $W$ and branching factor $b$ be allocated across reasoning steps?

## Pathways Tested
- **Novel Algorithm 1 (`Compute-Optimal-Step-Beam-PRM`):** Selects compute-optimal $(W^*, b^*)$ under budget $B$ with exact FP64 log-product PRM prefix scoring, balancing step-level error recovery against PRM spike survival.
- **Novel Algorithm 2 (`Adaptive-Threshold-Step-Prune`):** Dynamically shrinks beam width on high-margin easy steps and reallocates saved step-FLOPs to wider branching at bottleneck steps.
- **Dead End D1 (`Greedy-Step-Beam-W1`):** Step-wise greedy ($W=1$); a single PRM Goodhart spike irrecoverably eliminates the valid prefix.
- **Dead End D2 (`ORM-Terminal-Only-BestOfN`):** Terminal-only Outcome Reward Model Best-of-$N$; wastes compute finishing doomed early-error prefixes.
- **Dead End D3 (`Exhaustive-Unpruned-Tree`):** Unpruned BFS ($b=3$); exhausts budget mid-tree (`0%` completion rate on $D \ge 8$).

## Reproduction
```bash
python3 prm-step-verification-beam-prune/verify.py
/usr/bin/lean prm-step-verification-beam-prune/proofs.lean
pytest -q prm-step-verification-beam-prune/
```
