# `fp4-e2m1-stochastic-rounding-grad`

**Wave 72 — FP4 E2M1 Stochastic Rounding Variance Bounds for Backward Gradient Accumulation**

## Problem Statement
In FP4 E2M1 (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) backward-pass gradient accumulation over $T = 64$ micro-batches, deterministic Round-to-Nearest (RTN) suffers 100% dead-zone stagnation on small-signal gradients below $0.25 \cdot s$, leaving a permanent $O(1)$ bias that never vanishes with $T$. Meanwhile, per-tensor stochastic rounding without microscaling blocks suffers quadratic ($k^2$) variance blowup under sparse $18\times$–$24\times$ gradient spikes.

## Pathways Tested
- **Novel Algorithm 1 (`FP4-E2M1-BlockSR-Accum`)**: Microscaled ($B=32$, `4.25` bits/elem) FP4 E2M1 i.i.d. stochastic rounding with FP32 master accumulation. Unbiased ($\mathbb{E}[\operatorname{SR}(g)] = g$) and empirically obeys the Lean-proved $\Delta^2 / (4T)$ variance bound.
- **Novel Algorithm 2 (`FP4-E2M1-StratifiedSR-VR`)**: Microscaled ($B=32$) FP4 E2M1 **Stratified Permuted-Dither Stochastic Rounding** — assigns each coordinate a randomly shifted stratified grid $u_{t,i} = ((t + \text{shift}_i) \bmod T + \xi_{t,i}) / T$. Marginally exact $\operatorname{Uniform}(0,1)$ (zero bias) while slashing accumulation variance by $> 20\times$ (`>= +15.76 dB` over i.i.d. BlockSR).
- **Dead End D1 (`FP4-E2M1-RTN-Deterministic`)**: Block-scaled deterministic RTN — `100%` small-gradient stagnation (`small_grad_rel_bias = 1.000`).
- **Dead End D2 (`FP4-E2M1-PerTensor-SR-NoBlock`)**: Global per-tensor SR without microscaling blocks — $O(k^2)$ outlier variance blowup.
- **Dead End D3 (`FP4-E2M1-NaiveClip99-RTN`)**: 99th-percentile clipped deterministic RTN — clips large true gradients while still stagnating small gradients.

## Headline Quantitative Results
| Workload ($T=64, N=4096$) | `A1: BlockSR` (sbias) | `A2: StratifiedSR-VR` (sbias) | `D1: RTN` (sbias) | `D2: PerTensor-SR` | `D3: Clip99-RTN` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bwd_mlp_small_signal_t64` | `32.37 dB` (`0.232`) | **`48.43 dB`** (`0.086`) | `20.76 dB` (`1.000`) | `24.51 dB` | `1.02 dB` |
| `bwd_layernorm_spike_t64` | `32.81 dB` (`0.233`) | **`48.57 dB`** (`0.095`) | `21.02 dB` (`1.000`) | `25.18 dB` | `0.78 dB` |
| `bwd_moe_router_sparse_t64` | `33.21 dB` (`0.231`) | **`49.42 dB`** (`0.076`) | `21.23 dB` (`1.000`) | `24.88 dB` | `0.88 dB` |

- `FP4-E2M1-StratifiedSR-VR` beats i.i.d. `BlockSR` by `+15.76` to `+16.21 dB` (`> 20x` lower variance), `RTN` by `+27.55` to `+28.19 dB`, `PerTensor-SR` by `+23.39` to `+24.54 dB`, and `Clip99-RTN` by `+47.41` to `+48.54 dB`.
- **Lean 4.36.0 (`proofs.lean`)**: `10` theorems verified (`Init` only, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean fp4-e2m1-stochastic-rounding-grad/proofs.lean
python3 fp4-e2m1-stochastic-rounding-grad/verify.py
pytest -q fp4-e2m1-stochastic-rounding-grad/
```
