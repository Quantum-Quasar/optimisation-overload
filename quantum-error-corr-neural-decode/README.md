# `quantum-error-corr-neural-decode/`

Low-latency transformer/GNN surface-code quantum error correction (QEC) syndrome decoder meeting sub-microsecond cryogenic FPGA/ASIC cycle budgets (Wave 48–49).

## Problem Statement
Superconducting surface codes produce stabilizer syndromes every $\tau_{\text{cycle}} \approx 1000\,\text{ns}$ ($1\,\mu\text{s}$). Any real-time decoder with latency $\tau_{\text{dec}} > \tau_{\text{cycle}}$ ($\rho > 1$) triggers exponential syndrome backlog growth during non-Clifford magic-state / T-gate teleportation. Dense global attention transformers and unwindowed global MWPM violate the $1\,\mu\text{s}$ cycle budget, while naive local greedy decoders break code distance.

## Pathways Tested
1. **`Windowed-LUT-GNN-ASIC` (`[PROMISING]`)**: 1-cycle (`2 ns`) exact CAM/LUT bypass for weight-0/1 syndromes (`100.0%` hit rate on 2000 rounds at $d=5, p=10^{-3}$, `100.0%` syndrome clearing) + fixed-depth $L=3$, degree-4 local INT4 GNN (`376 ns` WCET at $d=7$, $\rho = 0.376 < 1$, `18 mW < 50 mW` 4K budget). Exact FP64 sparse-vs-dense GNN parity (`1.11e-15`).
2. **`SlidingWindow-Parallel-Syndrome-Merge` (`[PROMISING]`)**: Fixed-width $W=d$ overlapping temporal window decoder ($C=\lceil d/2\rceil=3$) achieving $O(d)$ depth-independent latency and `0` seam mismatches across 50 rounds (17 windows).
3. **`Dense-Global-Transformer-QEC` (`[NOT PROMISING]`)**: All-to-all $O((d^2 W)^2)$ attention takes `23,400 ns` at $d=7$ ($\rho = 23.4$, `62.2x` slower than `Windowed-LUT-GNN-ASIC` WCET), causing exponential backlog divergence.
4. **`Global-Unwindowed-MWPM` (`[NOT PROMISING]`)**: Waits for end-of-circuit $T=100$ rounds (`104,500 ns`, $\rho = 104.5$), stalling real-time T-gate feedback.
5. **`Naive-Greedy-Nearest-Defect` (`[NOT PROMISING]`)**: Fails on a correctable weight-2 error on $d=5$ (induces weight-5 logical $X$ flip, `greedy_logical_err=1` vs. `optimal_logical_err=0`), breaking code distance $d=5 \to d_{\text{eff}}=3$.

## Reproduction
```bash
/usr/bin/lean quantum-error-corr-neural-decode/proofs.lean
python3 quantum-error-corr-neural-decode/verify.py
pytest -q quantum-error-corr-neural-decode/
```
