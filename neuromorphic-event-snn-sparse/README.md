# Neuromorphic Event-Driven SNN Sparse-Update Scheduling & Membrane Quantization

Evaluates event-driven Leaky Integrate-and-Fire (LIF) SNN execution (`256×256` layer, `T=8` timesteps, $\beta = 7/8$, $\theta = 1.0$) with lazy exponential membrane decay and threshold-aligned INT6 membrane quantization against clock-driven dense SNNs, naive INT4 membrane quantization, and single-pass dense INT4 ANN baselines.

## Pathways & Headline Results ($\rho = 0.04$, Seed `42`)

| Pathway | Verdict | Energy (pJ) | Synaptic Ops Reduction | Spike Fidelity / Error | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`EventQueue-CSR-LazyDecay`** | `[PROMISING]` | **3,840.0** | **28.85×** vs Dense SNN | **100.0%** (`0` mismatches, `4.44e-16` V err) | `61.47×` lower energy vs Dense SNN, `2.39×` vs Dense INT4 ANN (`9,175.04 pJ`) |
| **`QuantMem-INT6-ThresholdCalib`** (`q_theta=32`) | `[PROMISING]` | **3,692.16** | **28.85×** | **97.119%** (`2.881%` Hamming err) | `5.33×` SRAM reduction vs FP32, `3.71×` lower error than Naive INT4 |
| `Dense-TimeStepped-SNN` | `[NOT PROMISING]` | 236,052.48 | 1.0× | 100.0% (reference) | Wastes `96%` of synaptic fetches on zero spikes (`61.47×` energy penalty) |
| `Naive-INT4-Membrane-Quant` (truncation) | `[NOT PROMISING]` | 3,667.58 | 28.85× | 89.307% (`10.693%` Hamming err) | Dead-zone leak underflow + coarse threshold drift (`3.71×` worse error) |
| `High-Rate-SNN` ($\rho = 0.35 > \rho^* = 0.0875$) | `[NOT PROMISING]` | 35,481.6 | 2.86× | 100.0% | Regime inversion: `3.87×` higher energy than Dense INT4 ANN |

## Reproduction

```bash
/usr/bin/lean neuromorphic-event-snn-sparse/proofs.lean
python3 neuromorphic-event-snn-sparse/verify.py
pytest -q neuromorphic-event-snn-sparse/tests/
```
