# Low-Discrepancy Sobol-Sequence Stochastic-Computing Bitstream MACs

Wave 51 research lab evaluating 2D Sobol low-discrepancy $(0, m, 2)$-net bitstreams with 1-gate XNOR multipliers and Accumulative Parallel Counters (APC) for ultra-low-power 28nm sensor-edge inference.

## Pathways Tested
1. **Novel Algorithm 1 — `Sobol-LD-Bipolar-XNOR-APC` (`[PROMISING]`):** Independent 2D Sobol bitstreams ($L=64$) + 1-gate XNOR + APC dot product.
2. **Novel Algorithm 2 — `Progressive-EarlyExit-Sobol-SC` (`[PROMISING]`):** Exploits $(0, m, 2)$-net prefix uniformity to exit confident sensor frames at $L \in \{16, 32, 64\}$ without restarting the stream.
3. **Dead End D1 — `LFSR-Pseudorandom-SC-MAC` (`[NOT PROMISING]`):** Traditional Galois LFSR bitstreams limited by $O(1/\sqrt{L})$ Monte Carlo variance.
4. **Dead End D2 — `SameSeed-Correlated-Sobol-XNOR` (`[NOT PROMISING]`):** Sharing Sobol dim 0 across both operands ($\text{SCC}=+1$), collapsing XNOR multiplication into $1 - |x - w|$.

## Headline Quantitative Results (Deterministic `seed=2026`)
| Pathway | $L=64$ Dot RMSE | NAND2 Gates (28nm) | Avg Cycles | Energy/MAC (fJ) | Sensor Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Sobol-LD-Bipolar-XNOR-APC` (C1)** | **`0.18181`** (`5.51x` < LFSR) | **`84`** (`5.0x` < INT8) | `64` | **`204.8`** | `94.17%` |
| **`Progressive-EarlyExit-Sobol` (C2)** | — | **`88`** | **`27.47`** (`2.33x` faster) | **`83.2`** (`3.37x` < INT8) | **`93.33%`** |
| `Binary-INT8-MAC` (Baseline) | `0.00` (8-bit) | `420` | `1` | `280.0` | `100%` |
| `LFSR-Pseudorandom-SC` (D1) | `1.00254` | `76` | `2048` (iso-acc) | `5734.4` (`20.5x` INT8) | — |
| `SameSeed-Correlated-Sobol` (D2) | `6.0057` (`33.0x` worse) | `80` | `64` | `192.0` | Broken |

## Reproduction
```bash
/usr/bin/lean stochastic-computing-bitstream-nn/proofs.lean
python3 stochastic-computing-bitstream-nn/verify.py
pytest -q stochastic-computing-bitstream-nn/
```
