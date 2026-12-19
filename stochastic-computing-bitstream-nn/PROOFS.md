# Formal Proofs: Low-Discrepancy Sobol Stochastic-Computing Bitstream MACs

All 9 theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `stochastic-computing-bitstream-nn/proofs.lean`.

## 1. Bipolar XNOR Algebra & Correlation Collapse
- **Theorem 1–2 (`bipolar_xnor_exact_algebra`, `xnor_involution`)**: For independent bipolar streams with $p = (1+x)/2$ and $q = (1+w)/2$, XNOR outputs `1` with probability $pq + (1-p)(1-q)$, decoding exactly to $2(pq + (1-p)(1-q)) - 1 = (2p-1)(2q-1) = x \cdot w$.
- **Theorem 3 (`correlated_xnor_counterexample`)**: When both operands share the same Sobol dimension ($\text{SCC} = +1$), XNOR computes $1 - |x - w|$ instead of $x \cdot w$. At $x = +1/2, w = -1/2$, the true product is $-1/4$ while correlated XNOR outputs `0.0` (Dead End D2).

## 2. Quasi-Monte-Carlo Convergence, Prefix Nesting & 28nm Edge Roofline
- **Theorem 4 & 8 (`sobol_vs_lfsr_cycle_ratio`, `sobol_prefix_power_of_two_nesting`)**: A 2D Sobol $(0, m, 2)$-net is nested at every power-of-two prefix $L \in \{16, 32, 64\}$, enabling zero-restart progressive early-exit inference while achieving $32\times$ fewer cycles (`L=64` vs `L=2048`) than LFSR's $O(1/\sqrt{L})$ Monte Carlo decay.
- **Theorem 5–7 & 9 (`sobol_gate_area_5x_reduction`, `edge_energy_roofline_ordering`, `early_exit_energy_gain_vs_int8`, `lfsr_energy_wall_exceeds_20x_int8`)**: Proves `5.0x` NAND2 gate reduction vs Binary INT8 (`84` vs `420` gates), `> 3.3x` energy reduction for Progressive Early-Exit Sobol (`83.2 fJ` vs `280.0 fJ`), and the `> 20x` LFSR iso-accuracy energy wall (`5734.4 fJ`).
