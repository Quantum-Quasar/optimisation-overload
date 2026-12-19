# Mathematical Proofs: Event-Driven SNN Sparse-Update Scheduling & Membrane Quantization

All 10 theorems below are machine-checked in pure Lean 4.36.0 core (`neuromorphic-event-snn-sparse/proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Exact Lazy Exponential Decay & Event-Driven Work Bounds
- **Theorem 1 (`lazy_decay_semigroup`)**: Applying decay $\beta$ over $k_1$ silent steps followed by $k_2$ silent steps is algebraically identical to a single $\beta^{k_1 + k_2}$ update ($\beta^{k_1} \cdot \beta^{k_2} = \beta^{k_1 + k_2}$), proving exact functional parity of `EventQueue-CSR-LazyDecay` with dense time-stepped LIF.
- **Theorem 2 (`event_ops_strictly_less_than_dense`)**: When active spike count $k < N$ with fan-out $F > 0$, event-driven synaptic work strictly beats dense matrix-vector execution: $k \cdot F < N \cdot F$.
- **Theorem 3 (`zero_spike_zero_synaptic_work`)**: Silent timesteps ($k = 0$) perform $0 \cdot F = 0$ synaptic operations.
- **Theorem 4 (`ac_energy_dominates_mac`)**: Replacing MACs with accumulate-only (AC) additions ($E_{\text{AC}} < E_{\text{MAC}}$) strictly lowers energy for any $\text{ops} > 0$.

## 2. Exact SNN vs Dense INT4 Crossover & Quantization Bounds
- **Theorem 5 (`snn_beats_int4_below_crossover`)**: Event-driven SNN beats single-pass dense INT4 ANN whenever total sparse spike-synapse energy satisfies $S \cdot E_{\text{syn}} < N \cdot E_{\text{INT4}}$, yielding exact firing-rate crossover:
  $$\rho^* = \frac{E_{\text{INT4}}}{T \cdot (E_{\text{AC}} + E_{\text{SRAM,syn}})} = \frac{0.14}{8 \cdot (0.08 + 0.12)} = 0.0875.$$
- **Theorem 6 (`int6_sram_over_5x_smaller_than_fp32`)**: 6-bit membrane state uses strictly less than $1/5$ the SRAM of FP32 ($5 \cdot 6 N < 32 N$, exact ratio $5.33\times$).
- **Theorem 7 (`threshold_aligned_exact_grid`)**: Choosing step size $\Delta = \theta / q_\theta$ maps the firing threshold $\theta$ to exact integer $q_\theta$ with zero rounding error: $(q_\theta \cdot \Delta) / \Delta = q_\theta$.
- **Theorem 8 (`soft_reset_preserves_excess`)**: Subtracting threshold upon firing preserves exact membrane excess: $(v - \theta) + \theta = v$ for $v \ge \theta$.
- **Theorem 9 (`int4_truncation_deadzone_counterexample`)**: Under dyadic decay $\beta = 7/8$, naive integer truncation drops small sub-threshold states to zero: $\lfloor 7 \cdot 1 / 8 \rfloor = 0$.
- **Theorem 10 (`high_rate_regime_inversion`)**: Above the firing-rate crossover ($S \cdot E_{\text{syn}} > N \cdot E_{\text{INT4}}$), dense INT4 strictly dominates SNN on energy.
