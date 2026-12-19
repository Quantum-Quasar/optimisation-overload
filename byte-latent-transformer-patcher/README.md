# `byte-latent-transformer-patcher/` — Entropy-Driven Dynamic Byte Patching & Ragged Load Balancing

## Problem Statement
Static BPE tokenizers suffer from severe multilingual fertility inflation (`6.62x` on CJK/Devanagari/Cyrillic vs English) and large embedding tables, while naive byte-level models incur either UTF-8 boundary corruption (fixed stride) or `63.98%` wasted compute when padding ragged dynamic patches across heterogeneous batches. This lab implements two UTF-8-safe BLT dynamic patchers paired with LPT ragged-batch CTA schedulers and falsifies three dead-end baselines.

## Pathways & Headline Results ($N=64$ mixed English/code/multilingual/log streams, $M=8$ CTAs)
| Pathway | Verdict | Recon Errs | UTF-8 Splits | Pad Waste | CTA / Compute Balance | Entropy Recall | Mean Bytes/Patch |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Algo 1: `EntropyDynamicPatcherLPTPacker`** | `[PROMISING]` | `0` | `0` | `0.00%` | `1.0060x` | `0.7690` | `3.666` |
| **Algo 2: `MonotonicSpikeCappedRaggedScheduler`** | `[PROMISING]` | `0` | `0` | `0.00%` | `1.0057x` | `0.6119` | `5.607` |
| **F1: `FixedStrideBytePatching`** ($P=4$) | `[NOT PROMISING]` | `0` | `1,915` | `0.00%` | `1.005x` | `0.2809` | `3.997` |
| **F2: `NaiveMaxLenPaddedRaggedBatch`** | `[NOT PROMISING]` | `0` | `0` | `63.98%` | `1.0000x` | `0.7690` | `3.666` |
| **F3: `EnglishCentricStaticBPE`** | `[NOT PROMISING]` | `0` | `0` | `0.00%` | — | `0.0000` | `6.62x` ML fertility |

## Reproduction
```bash
/usr/bin/lean byte-latent-transformer-patcher/proofs.lean
python3 byte-latent-transformer-patcher/verify.py
pytest -q byte-latent-transformer-patcher/
```
