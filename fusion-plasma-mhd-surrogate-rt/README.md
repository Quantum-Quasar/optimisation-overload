# `fusion-plasma-mhd-surrogate-rt/`

Sub-millisecond real-time tokamak plasma disruption prediction & MHD magnetic-control neural surrogate with hard latency certificates (Wave 48–49).

## Problem Statement
Tokamak vertical displacement events (VDEs) and MHD tearing-mode disruptions evolve on $1\text{--}10\,\text{ms}$ timescales. Real-time Plasma Control Systems (PCS, 1 kHz / $1000\,\mu\text{s}$ cycle) require deterministic worst-case execution time (WCET) certificates, zero dynamic allocation jitter, and hard physical safety guarantees on poloidal field (PF) coil commands and wall clearance.

## Pathways Tested
1. **`StaticDAG-INT8-MHD-Surrogate` (`[PROMISING]`)**: Zero-allocation diagonal-SSM + MLP surrogate (INT16 recurrent input + per-channel INT8 MLP) with certified WCET `126.5 us` (`>7.9x` below `1000 us` PCS deadline). Exact FP64 recurrent parity (`1.55e-15` commands, `2.22e-16` disruption prob), `1.09%` mixed-INT8 relative L2 error, and `100%` disruption recall (`0%` false alarms, `18 ms` min lead time).
2. **`CBF-QP-Projected-CoilControl` (`[PROMISING]`)**: Closed-form $O(M)$ Control Barrier Function safety projection for $M=12$ PF coils (`4.5 us` WCET), guaranteeing `0` wall breaches (`max |Z_p| = 0.0099 m < 0.08 m`) and `0` coil violations across 1000 closed-loop 1 kHz MHD ticks under $3\sigma$ ELM perturbations.
3. **`Full-GradShafranov-FEM-RT` (`[NOT PROMISING]`)**: Iterative nonlinear Grad-Shafranov FEM solver takes `18,400 us` (`18.4 ms`), missing the `1000 us` hard deadline by `18.4x`.
4. **`DynamicBatch-Autoregressive-Transformer` (`[NOT PROMISING]`)**: Unbounded $O(W^2)$ attention + dynamic KV allocation incurs `2,650 us` tail latency (`2.65x` over deadline).
5. **`Unconstrained-OpenLoop-NN-Control` (`[NOT PROMISING]`)**: Raw neural PF coil controller without CBF projection suffers `12` wall breaches (`max |Z_p| = 0.0851 m > 0.08 m`) and `2` coil limit violations across 1000 ticks.

## Reproduction
```bash
/usr/bin/lean fusion-plasma-mhd-surrogate-rt/proofs.lean
python3 fusion-plasma-mhd-surrogate-rt/verify.py
pytest -q fusion-plasma-mhd-surrogate-rt/
```
