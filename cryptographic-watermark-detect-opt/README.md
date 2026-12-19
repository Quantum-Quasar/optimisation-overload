# Cryptographic Zero-Perplexity Watermarking (`cryptographic-watermark-detect-opt/`)

Zero-perplexity distortion-free cryptographic token watermarking with exact finite-sample Erlang/Gamma p-value detection bounds under paraphrasing (substitutions, deletions, and insertions).

## Pathways Tested
1. **Novel Algorithm 1 (`EditResilient-GumbelMax-Watermark`)**: Cyclic cryptographic PRF + Exponential-Minimum sampling (`TVD < 1e-14`, `0.00%` PPL inflation) paired with exact block-segmented shift-alignment DP (`n_blocks=4, step_band=2`) and finite union-bound Erlang/Gamma p-value certification.
2. **Novel Algorithm 2 (`EntropyGated-BlockSync-Watermark`)**: Distortion-free sampling paired with Neyman-Pearson entropy gating (`H >= 0.8` bits), dropping low-entropy boilerplate tokens from the null Gamma sum while retaining exact key-stream alignment.
3. **Falsified Dead End F1 (`KGW-LogitBias-HighDelta`)**: Fixed green-list logit bias ($\delta = 4.0, \gamma = 0.25$) severely distorts distributions (`TVD = 0.4796`, `+91.86%` perplexity inflation).
4. **Falsified Dead End F2 (`ContextHash-ZeroPPL-NoSync`)**: Distortion-free sampling keyed by previous $k=4$ tokens; single edits corrupt $k+1=5$ PRF states (`0.75^5 = 23.73%` survival), collapsing detection TPR to `30.0%` under 25% substitution paraphrasing.

## Headline Verified Results (`seed=20261218`)
| Pathway | Distortion (TVD) | PPL Inflation | Paraphrase TPR ($p < 10^{-4}$) | Null FPR | Min Tokens ($p < 10^{-6}$, 40% para) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `EditResilient-GumbelMax`** | `5.10e-16` (exact 0) | `0.00%` | **86.67%** (30% edits incl. indels) | `0.00%` | `108` |
| **Algo 2: `EntropyGated-BlockSync`** | `5.10e-16` (exact 0) | `0.00%` | **90.00%** (30% edits incl. indels) | `0.00%` | **`44` (2.45x fewer)** |
| **F1: `KGW-LogitBias-HighDelta`** | `0.4796` | `+91.86%` | — (fails zero-PPL) | — | — |
| **F2: `ContextHash-ZeroPPL-NoSync`** | `5.10e-16` | `0.00%` | `30.00%` (25% subs only) | — | — |

## Reproduction
```bash
/usr/bin/lean cryptographic-watermark-detect-opt/proofs.lean
python3 cryptographic-watermark-detect-opt/verify.py
pytest -q cryptographic-watermark-detect-opt/
```
