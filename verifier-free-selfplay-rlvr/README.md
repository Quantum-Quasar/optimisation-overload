# Self-Play Verifiable RLVR (`verifier-free-selfplay-rlvr`)

**Wave 18 (7-Loop Extension 1/7 — Algorithmic & Reasoning Frontiers):** Investigating asymmetric **Proposer–Solver Co-Evolution with Programmatic/Test-Case Verification** — specifically how to achieve open-ended OOD reasoning scaling while preventing **zero-advantage gradient starvation**, **single-template mode collapse**, and **verifier reward hacking / shared hallucinations**.

## Problem Statement

Human-curated RLVR datasets saturate rapidly: once a Solver reaches $>90\%$ Pass@1 on fixed human prompts, most GRPO groups return all-correct rewards ($A_i = r_i - \hat{p} = 0$), starving policy gradients and capping OOD generalization. Asymmetric Proposer–Solver self-play removes the human-data bottleneck by having a Proposer synthesize tasks paired with executable unit-test/math verifiers—but naive self-play collapses along four distinct failure axes:

1. **D1 (Adversarial-Failure Proposer, $R_P = 1 - \hat{p}$):** Emits unsolvable/malformed tasks ($p \to 0$) $\implies$ `0.0%` active GRPO groups.
2. **D2 (Cooperative-Success Proposer, $R_P = \hat{p}$):** Collapses to trivial 1-step templates ($p \to 1$) $\implies$ `0.1%` Hard OOD Pass@1.
3. **D3 (No Diversity Regularization, $\lambda_{\text{div}} = 0$):** Locks onto a single easily calibrated cluster (mode collapse, normalized entropy `0.249`), leaving other domains unlearned.
4. **D4 (Unverified Majority Voting, no executable verifier):** Triggers Condorcet inversion for $p < 0.5$, amplifying systematic misconceptions into `100.0%` shared-hallucination rewards and crashing OOD Pass@1 below the initial checkpoint.

## Novel Algorithms

1. **`ZoneOpt-SelfPlay-RLVR` (`algorithms.py`, `coevolution_sim.py`):**
   - Rewards the Proposer with the exact variance-maximizing learnability frontier $4\hat{p}(1-\hat{p})$ (uniquely maximized at $p^* = 1/2$, with exact quadratic regret $\frac{1}{4} - p(1-p) = (p - \frac{1}{2})^2$) plus an entropy/novelty anti-collapse bonus $\lambda_{\text{div}}(-\log q_t(c) / \log K)$.
   - Continuously tracks Solver competence $\theta_{t,c}$ per domain so difficulty advances smoothly along the $p^* = 0.5$ frontier without saturation.
2. **`DualAudit-Verifier-Gate` (`algorithms.py`):**
   - Zero-human-label 3-stage programmatic audit run before admitting any Proposer task $(x, V_x)$ into Solver GRPO:
     1. **Witness Execution Check:** Requires Proposer witness $w_x$ with $V_x(w_x) = 1$ (eliminates unsolvable garbage).
     2. **$m$-Mutant Anti-Tautology Probe:** Runs $m$ independent semantic/AST mutations $\tilde{w}_1, \dots, \tilde{w}_m$ and requires $V_x(\tilde{w}_j) = 0$ for all $j$ (suppresses weak/hackable verifiers exponentially: leakage $\le (1 - p_{\text{catch}})^m \le 2^{-m}$).
     3. **Determinism Re-Execution Check:** Rejects flaky/non-deterministic test harnesses.

## Headline Quantitative Results (300 Iterations, $K=16$ Domains, 80 Held-Out OOD Tasks)

### GRPO Group Size $G = 8$
| Pathway | OOD Pass@1 | Hard OOD ($d \ge 6$) | OOD Gain | Diversity Ent | Active GRPO% | Eff. SNR | Final Hack% | Final $\bar{p}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1: Static-Human-Dataset-RLVR** | 39.8% | 5.8% | +33.7% | 1.000 | 36.2% | 3.66 | 0.00% | 0.919 |
| **N1+N2: `ZoneOpt + DualAudit` ($m=6$)** | **73.0%** | **55.0%** | **+66.9%** | **0.982** | **91.0%** | **6.20** | **0.00%** | **0.548** |
| **M1: `ZoneOpt-WeakAudit` ($m=2$, adv)** | 69.4% | 49.1% | +63.3% | 0.980 | 93.1% | 4.24 | 2.72% | 0.539 |
| **D1: Adversarial-Failure Proposer** | 6.7% | 0.0% | +0.6% | 0.000 | 0.0% | 0.04 | 0.00% | 0.000 |
| **D2: Cooperative-Success Proposer** | 9.8% | 0.1% | +3.7% | 0.000 | 5.6% | 0.47 | 0.00% | 0.993 |
| **D3: No-Diversity `ZoneOpt` ($\lambda=0$)** | 36.9% | 19.5% | +30.8% | 0.249 | 89.5% | 5.85 | 0.00% | 0.653 |
| **D4: Unverified Majority Vote** | 0.0% | 0.0% | -6.1% | 0.981 | 92.8% | 0.00 | 100.00% | 0.722 |

### GRPO Group Size $G = 16$
- **`ZoneOpt + DualAudit` ($m=6$)** reaches **78.0% OOD Pass@1** (**63.3% Hard OOD Pass@1**, **9.6×** higher than Static Human's 6.6%), **0.988** diversity entropy, **98.1%** active GRPO groups, **12.89** effective SNR (1.93× Static Human's 6.69), and **0.00%** final hack rate.

### Honest `breaks_at` Boundary (`DualAudit` Mutant Sweep Under 65% Persistent Hack Pressure, $G=8$)
| Mutant Probes $m$ | OOD Pass@1 | Hard OOD@1 | Final Hack% | Audit Leakage% | Eff. SNR | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `m = 0` | 0.0% | 0.0% | 96.29% | 79.25% | 0.07 | Collapsed (`breaks_at`) |
| `m = 1` | 0.2% | 0.0% | 43.17% | 33.56% | 0.25 | Collapsed (`breaks_at`) |
| `m = 2` | 69.4% | 49.1% | 2.72% | 12.40% | 4.24 | `[MIXED]` degraded SNR |
| `m = 4` | 72.4% | 54.1% | 0.21% | 1.21% | 6.01 | `[PROMISING]` recovered |
| `m = 6` | **72.8%** | **54.8%** | **0.00%** | **0.06%** | **6.20** | `[PROMISING]` optimal |

## Machine-Checked Lean 4 Proofs

`verifier-free-selfplay-rlvr/proofs.lean` formalizes **9 core theorems + 6 helper lemmas (15 declarations)** in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms). See `PROOFS.md` for mathematical statements and correspondence.

## Reproduction

```bash
/usr/bin/lean verifier-free-selfplay-rlvr/proofs.lean
python3 verifier-free-selfplay-rlvr/verify.py
pytest -q verifier-free-selfplay-rlvr/tests/
```
