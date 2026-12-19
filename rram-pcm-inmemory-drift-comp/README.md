# ReRAM/PCM Analog Crossbar Conductance-Drift Compensation & Refresh Co-Optimization (`rram-pcm-inmemory-drift-comp`)

## Problem Statement
Analog in-memory computing (AIMC) with PCM/ReRAM crossbars suffers from state-dependent power-law conductance drift $G(t) = G_0 (t/t_0)^{-\nu(G_0)}$, where low-conductance amorphous states drift $3.4\times$ faster than high-conductance states. Naive periodic reprogramming destroys finite cell endurance ($10^6$ cycles), while global scalar drift compensation leaves large state-dependent residuals.

## Pathways & Headline Results
| Pathway | Verdict | 24h Rel. MVM Error | 5-Year Writes / Lifetime | Key Mechanism |
| :--- | :--- | ---: | :--- | :--- |
| **Algo1: Banded-Affine-GDC** | `[PROMISING]` | **2.22%** | — | 4-band pilot-cell piecewise-affine inverse (**12.94x** lower error than F2, **21.40x** vs F1) |
| **Algo2: EnduranceAware-CoOpt-Refresh** | `[PROMISING]` | **$\le$ 3.00% peak** | **20 writes (0.002% end., 5.0 yr)** | Geometric log-time bisection finds $T_{\text{opt}} = 8.11\times 10^6\,\text{s}$ (`93.9` days) |
| **F1: Uncompensated-Static-Crossbar** | `[NOT PROMISING]` | 47.60% | 1 write | Uncompensated drift destroys inference within minutes |
| **F2: Global-Scalar-Only-GDC** | `[NOT PROMISING]` | 28.80% | 1 write | Single scalar $\alpha(t)$ fails under state-dependent $\nu(G) \in [0.032, 0.108]$ |
| **F3: Aggressive-10s-Refresh** | `[NOT PROMISING]` | < 3.00% | **15.78M writes (0.317 yr death)** | Exhausts $10^6$-cycle endurance by `1577.9%` in 3.8 months |

## Reproduction
```bash
/usr/bin/lean rram-pcm-inmemory-drift-comp/proofs.lean
python3 rram-pcm-inmemory-drift-comp/verify.py
pytest -q rram-pcm-inmemory-drift-comp/
```
