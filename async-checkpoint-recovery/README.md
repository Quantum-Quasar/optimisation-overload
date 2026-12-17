# Async/In-Memory Checkpointing & Elastic Straggler-Free Fault Recovery

Analytical renewal-reward theory and 30-day discrete-event Monte-Carlo reliability simulator for 1K–100K GPU frontier LLM training (Audit **Section 4.12**).

## Quick Reproduction
```bash
# Fast deterministic verification suite (8/8 checks, < 3s)
python3 async-checkpoint-recovery/verify.py

# Full analytical + 30-day Monte-Carlo sweep (writes results.json, ~9s)
python3 async-checkpoint-recovery/run_benchmarks.py
```

## Core Theory (`analytical_model.py`)
Under cluster Poisson failure rate $\lambda_c = N_{\text{GPU}} / \text{MTBF}_{\text{GPU}}$, useful compute interval $\tau$, exposed checkpoint stall $\delta$, and recovery time $R = t_{\text{restart}} + t_{\text{load}}$ (including nested failures during recovery):

$$\text{ETTR}_{\text{exact}}(\tau; \delta, R, \lambda_c) = \frac{\lambda_c \tau}{e^{\lambda_c R}\left(e^{\lambda_c(\tau + \delta)} - 1\right)}$$

The exact optimal checkpoint interval maximizing $\text{ETTR}_{\text{exact}}$ is given in closed form by the principal Lambert-$W$ branch $W_0$:

$$\tau^*_{\text{exact}} = \frac{1}{\lambda_c}\left(1 + W_0\!\left(-e^{-(1 + \lambda_c \delta)}\right)\right)$$

At $100\text{K}$ GPUs ($\text{MTBF}_c = 30\text{ min}$), first-order Young–Daly overestimates Sync PFS Goodput by **`+6.35 pp`** (`45.12%` vs. `38.77%`) because it omits $O(\lambda_c^2)$ nonlinearities and nested recovery-failure cascades ($e^{\lambda_c R}$).

## 30-Day Monte-Carlo Effective Goodput (`ETTR`, % of Cluster-GPU-Hours)
*12 TB deduplicated AdamW state, 80 GB/s base PFS, $\text{MTBF}_{\text{GPU}} = 50\text{K h}$, 7% rail-switch flaps, 3% correlated rack/power outages, 0.65× thermal/ECC-retry stragglers (1.45× slowdown).*

| $N_{\text{GPU}}$ | Cluster MTBF | Sync PFS | Async 2-Stage | In-Mem P2P (+PFS) | Elastic + Hot-Spare ($\rho^*$) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3,000.0 min | 95.43% | 99.19% | **99.38%** | 99.17% (0.50%) |
| 8,000 | 375.0 min | 85.99% | 95.44% | 96.65% | **98.30%** (0.75%) |
| 16,000 | 187.5 min | 77.66% | 90.89% | 93.32% | **98.00%** (0.50%) |
| 32,000 | 93.8 min | 65.49% | 81.75% | 87.22% | **96.93%** (0.50%) |
| 100,000 | 30.0 min | 32.43% | 46.69% | 61.81% | **92.66%** (0.50%) |

## Files
- `analytical_model.py`: Exact Renewal-Reward ETTR, Lambert-$W$ $\tau^*$, Young–Daly baseline, async backpressure wall, two-tier P2P, and optimal hot-spare fraction $\rho^*$.
- `simulator.py`: 30-day discrete-event Monte-Carlo simulator (Poisson + Weibull $\beta \in \{0.7, 1.0, 1.3\}$, correlated rack/rail faults, thermal stragglers) + weight-tearing and elastic-shrink convergence micro-simulators.
- `run_benchmarks.py`: Executes all sweeps and writes `results.json`.
- `verify.py`: 8 deterministic verification checks covering exactness, all 4 architectures, and all 5 `[NOT PROMISING]` dead ends.
- `claim.json`: Machine-readable verification contract.
