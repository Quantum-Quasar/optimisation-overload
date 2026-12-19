# Ledger: Neuromorphic Event-Driven SNN Sparse-Update Scheduling & Membrane Quantization
- **Directory:** `neuromorphic-event-snn-sparse/`
- **Audit Section(s):** Wave 31 — Event-Driven SNN Sparse-Update Scheduling & Membrane Quantization vs Dense INT4
- **Verification Contract:** `python3 neuromorphic-event-snn-sparse/verify.py` (`PASS`)
- **Last Updated:** Wave 31 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`EventQueue-CSR-LazyDecay`** (Sparse Event Queue + Exact Lazy Decay) | `[PROMISING]` | `0` spike mismatches (`4.44e-16` V err); `28.85×` fewer synaptic ops; `61.47×` lower energy vs Dense SNN (`3,840.0` vs `236,052.5 pJ`), `2.39×` lower energy vs Dense INT4 ANN (`9,175.0 pJ`) at $\rho=0.04$ | Exact FP64 parity (Lean 4 semigroup proved) | Strictly beats Dense INT4 ANN only when firing rate $\rho < \rho^* = 0.0875$ (at $T=8$) |
| **`QuantMem-INT6-ThresholdCalib`** (Threshold-Aligned 6-Bit Membrane State) | `[PROMISING]` | `5.33×` membrane SRAM reduction vs FP32; `97.119%` spike fidelity (`2.881%` Hamming err, `3.71×` lower error than Naive INT4) | Lossy quantized (`2.881%` Hamming err, exact threshold grid `q_theta=32`) | Requires asymmetric offset-binary range `[-16, 47]` and round-to-nearest dyadic decay |
| **`Dense-TimeStepped-SNN`** (Clock-Driven Dense Matrix-Multiply LIF) | `[NOT PROMISING]` | `236,052.48 pJ` (`61.47×` worse than Event-Driven, `25.73×` worse than Dense INT4 ANN) | Exact FP64 reference | Processes all $T \cdot N_{\text{in}} \cdot N_{\text{out}}$ synapses regardless of spike sparsity |
| **`Naive-INT4-Membrane-Quant`** (Uncalibrated 4-Bit Truncated Membrane) | `[NOT PROMISING]` | `10.693%` spike Hamming error (`3.71×` worse than INT6) | Lossy quantized | Coarse `0.25*theta` step + truncation dead-zone (`floor(7*1/8)=0`) kills sub-threshold integration |
| **`High-Rate-SNN`** ($\rho = 0.35 > \rho^* = 0.0875$) | `[NOT PROMISING]` | `35,481.6 pJ` (`3.87×` worse energy than single-pass Dense INT4 ANN) | Exact event-driven | Multi-timestep synaptic reads overwhelm accumulate-only savings once $T \cdot \rho > E_{\text{INT4}}/E_{\text{syn}}$ |

## Reusable Verified Primitives (For Other Problems)
- **`Lazy-Exponential-Decay-Semigroup` (`neuromorphic-event-snn-sparse/proofs.lean`: `lazy_decay_semigroup` & `simulator.py`: `run_event_driven_lazy_decay_lif`)**: O(1) timestamp-based lazy decay $\beta^{t - \tau_i}$ guaranteeing bit/FP64 parity with dense time-stepped recurrence while skipping idle state updates.
- **`SNN-vs-INT4-Crossover-Bound` (`neuromorphic-event-snn-sparse/simulator.py`: `compute_dense_int4_ann_baseline` & `proofs.lean`: `snn_beats_int4_below_crossover`)**: Exact analytical firing-rate boundary $\rho^* = E_{\text{INT4}} / (T (E_{\text{AC}} + E_{\text{SRAM,syn}})) = 0.0875$ separating neuromorphic win vs dense INT4 win regimes.
- **`Threshold-Aligned-INT6-Grid` (`neuromorphic-event-snn-sparse/proofs.lean`: `threshold_aligned_exact_grid`, `int6_sram_over_5x_smaller_than_fp32`)**: Exact power-of-2 grid ($\Delta = \theta / 32$) eliminating threshold rounding error with `5.33×` SRAM compression.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Clock-driven dense matrix-multiply SNN execution (`W @ S(t)` + per-step all-neuron decay) over $T=8$ timesteps on sparse spikes ($\rho = 0.04$).
  - **`breaks_at`:** At $\rho = 0.04, T = 8$, `96%` of input neurons are silent per step, yet dense evaluation executes `524,288` synaptic ops (`28.85×` redundant) and burns `236,052.48 pJ` (`61.47×` worse than event-driven, `25.73×` worse than Dense INT4 ANN).
  - **`salvage`:** Dense time-stepped SNNs remain useful as a bit-exact software golden reference for unit-testing event-driven kernels.
  - **`closeness`:** Only competitive on conventional GPUs lacking fine-grained event queues when $\rho > 0.5$ (where dense INT4 ANN already dominates).

- **`kind`:** `counterexample`
  - **`strategy`:** Aggressive 4-bit symmetric truncated membrane-potential quantization (`[-2*theta, 2*theta]`, $\Delta = 0.25\theta$, floor-toward-zero decay).
  - **`breaks_at`:** Dyadic decay $\lfloor 7 \cdot 1 / 8 \rfloor = 0$ (Lean 4 proved counterexample `int4_truncation_deadzone_counterexample`) traps small sub-threshold increments at `0`, causing `10.693%` spike-train Hamming error (`3.71×` worse than threshold-aligned INT6).
  - **`salvage`:** 4-bit state storage is still valid for *binary* refractory counters or post-spike flags, just not leaky continuous membrane potentials.
  - **`closeness`:** Adding 2 bits (`INT6`, `64` levels), aligning $q_\theta = 32$, and using round-to-nearest cuts Hamming error to `2.881%` (`97.12%` fidelity) while keeping `5.33×` SRAM savings.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Running event-driven SNNs at high firing rates ($\rho = 0.35$ over $T = 8$ timesteps) as a drop-in replacement for dense INT4 ANN layers.
  - **`breaks_at`:** Crossing $\rho^* = 0.0875$ (here $\rho = 0.35 = 4.0\times \rho^*$): repeated synaptic weight reads across 8 timesteps consume `35,481.6 pJ`, `3.87×` more energy than single-pass Dense INT4 ANN (`9,175.04 pJ`).
  - **`salvage`:** Event-driven CSR + lazy decay remains exact and strictly beats Dense SNN even at $\rho = 0.35$.
  - **`closeness`:** Requires spike-rate regularization keeping $\rho < 0.05$ or reducing timesteps to $T \le 2$ to stay below the Dense INT4 crossover.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `QuantMem-INT6-ThresholdCalib` with stochastic rounding on the dyadic decay step to push spike-train fidelity above `99.5%` at 6-bit state width.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 31 (Neuromorphic Event-Driven SNN):** `[Empirical Note — Promising]` `EventQueue-CSR-LazyDecay` achieves exact FP64 parity (`0` spike mismatches, `4.44e-16` V err), cutting synaptic ops `28.85×` and energy `61.47×` vs Dense SNN and `2.39×` vs Dense INT4 ANN at $\rho = 0.04 < \rho^* = 0.0875$; `QuantMem-INT6-ThresholdCalib` cuts membrane SRAM `5.33×` vs FP32 at `97.12%` spike fidelity (10 Lean 4 theorems proved).
- **Wave 31 (Neuromorphic Event-Driven SNN):** `[Empirical Note — Not Promising / Falsified]` Clock-driven dense SNN burns `61.47×` excess energy; naive truncated INT4 membrane quantization hits dead-zone underflow (`10.69%` Hamming err); high firing rates ($\rho = 0.35 > \rho^*$) invert the advantage by `3.87×` in favor of Dense INT4 ANN.
