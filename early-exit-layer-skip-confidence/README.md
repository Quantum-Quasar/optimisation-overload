# Conformal-Calibrated Dynamic Early-Exit & KV-Cache State-Filling

## Problem Statement
Dynamic early-exit LLMs promise $2\times$–$3\times$ decode speedups by skipping deep transformer layers on easy tokens, but fail in production for three reasons: (1) raw softmax confidence thresholds break under shallow-head overconfidence/temperature shift; (2) skipping layers leaves **KV-cache holes** for subsequent deeper tokens; and (3) static layer pruning destroys accuracy on hard reasoning tokens.

## Pathways Tested
- **Algo 1 (`ConformalCalibratedEarlyExit`)**: Split-conformal risk-controlled early exit calibrated on per-token worst wrong-layer confidence ($\alpha = 0.05$).
- **Algo 2 (`StateFilledKVSkipDecoder`)**: Conformal early exit paired with projected KV-cache state-filling across all $L - l_t$ skipped layers (0 KV holes).
- **F1 (`UncalibratedConfidenceThreshold`)**: Fixed raw softmax threshold $\tau = 0.80$ under shallow-head overconfidence ($T = 0.45$).
- **F2 (`ZeroFilledMissingKVSkip`)**: Early-exit decoding leaving uncomputed deeper-layer KV slots zeroed.
- **F3 (`StaticUniformLayerPruning`)**: Uniformly capping every token at $16 / 32$ layers regardless of difficulty.

## Headline Quantitative Results ($L=32$, 400 cal / 400 test tokens, 25% hard tokens, $\alpha=0.05$)
| Pathway | Mean Depth | Speedup | Overall Err | Hard-Token Err | KV Holes (128 tok) | Deep Attn L1 Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Algo 1: `ConformalCalibratedEarlyExit`** | `13.607 / 32` | `2.352x` | `5.75%` | `21.10%` | `0` | — |
| **Algo 2: `StateFilledKVSkipDecoder`** | `13.607 / 32` | `2.352x` | `5.75%` | `21.10%` | `0` | `0.04969` (**16.03x** lower vs F2) |
| **F1: `UncalibratedConfidenceThreshold`** | shallow | — | `24.00%` | `85.32%` | — | Risk violation (`4.8x` over $\alpha$) |
| **F2: `ZeroFilledMissingKVSkip`** | `13.607 / 32` | `2.352x` | `5.75%` | `21.10%` | `2,331` | `0.79672` (corrupted) |
| **F3: `StaticUniformLayerPruning`** | `16.000 / 32` | `2.000x` | `15.25%` | `55.96%` | `0` | Hard-token collapse |

## Reproduction
```bash
/usr/bin/lean early-exit-layer-skip-confidence/proofs.lean
python3 early-exit-layer-skip-confidence/verify.py
pytest -q early-exit-layer-skip-confidence/
```
