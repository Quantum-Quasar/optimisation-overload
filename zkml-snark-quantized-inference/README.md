# Lookup-Argument (Halo2/Lasso) Quantized Fixed-Point Neural Inference Proving

**Wave 34 Lab 4** — Proves quantized fixed-point 2-layer MLP inference over prime field $\mathbb{F}_{2^{61}-1}$ using $c$-limb Lasso subtable lookups and computes the exact bit-width vs prover-time Pareto frontier.

## Headline Results (`B=8, d_in=64, d_hid=128, d_out=16`, target rel L2 err $\le 1\%$)

| Pathway | Bit-Width / Limbs | Table Rows | FFT Domain | Prover Speedup | Rel L2 Err vs FP64 | Witness Violations |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Algo 1 & 2: `LassoChunkedLookup` (`b=16, c=2`)** | 16-bit, 2 limbs | **512** (128x) | **16,384** | **9.20x vs F1 / 4.40x vs F2** | **0.11%** (`1.10e-3`) | **0** |
| **F1: `NaiveBitDecompR1CS` (`b=16`)** | 16-bit bool decomp | 0 | 131,072 | 1.00x (ref) | 0.11% | 0 |
| **F2: `MonolithicHalo2Lookup16Bit`** | 16-bit, 1 table | **65,536** | 65,536 | 2.09x vs F1 | 0.11% | 0 |
| **F3: `UnscaledInt4NoRescale` (`b=4`)** | 4-bit, 1 table | 16 | 8,192 | — | **106.76%** (fails) | 0 |

## Reproduction

```bash
/usr/bin/lean zkml-snark-quantized-inference/proofs.lean
python3 zkml-snark-quantized-inference/verify.py
pytest -q zkml-snark-quantized-inference/
```
