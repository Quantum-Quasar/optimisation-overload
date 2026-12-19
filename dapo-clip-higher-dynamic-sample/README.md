# `dapo-clip-higher-dynamic-sample/`

**Wave 47 Research Lab** — DAPO (Decoupled Clip & Dynamic Sampling) zero-gradient-group filtering + token-level policy-gradient weighting and soft-overlong reward shaping for long-CoT RLVR stability.

## Problem Statement
Standard GRPO/PPO for long Chain-of-Thought (CoT) RLVR suffers three coupled instability walls:
1. **Entropy collapse** under symmetric tight clipping ($\varepsilon_{\text{low}} = \varepsilon_{\text{high}} = 0.20$), which clips upward probability jumps on rare exploration tokens.
2. **Zero-gradient-group dilution** in static batches as prompt accuracy saturates ($k = 0$ or $k = G$), wasting update compute and collapsing batch gradient SNR.
3. **Length-bias skew & truncation cliffs** under sample-level $1/L_i$ normalization and discontinuous $-1$ hard truncation at $L_{\max}$.

## Algorithms & Baselines
- **Novel Algorithm 1 (`DAPO-ClipHigher-DynamicSample`)**: Asymmetric clip $[0.80, 1.28]$ + dynamic filtering of $k \in \{0, G\}$ degenerate groups.
- **Novel Algorithm 2 (`TokenLevel-SoftOverlong-PG`)**: Token-level $1/\sum_i L_i$ loss weighting + continuous linear soft-overlong penalty over $[L_{\max}-L_{\text{cache}}, L_{\max}]$.
- **Falsified Baselines**: F1 (symmetric $\varepsilon=0.20$ clip), F2 (static unfiltered batching), F3 (sample-level $1/L_i$ + hard truncation cliff).

## Headline Results
| Metric | DAPO (Algo 1 + Algo 2) | Falsified Baseline | Gain |
| :--- | :---: | :---: | :---: |
| Unclipped exploration tokens | `83.75%` | `36.13%` (F1) | **2.32x** |
| 60-step entropy retention | `0.7425` | `0.1132` (F1) | **6.56x** |
| Active non-degenerate groups | `100.0%` | `52.72%` (F2) | **+47.28 pp** |
| Batch gradient SNR | `578.94` | `59.38` (F2) | **9.75x** |
| Per-token length weight skew ($128$ vs $1024$) | `1.0x` | `8.0x` (F3) | **8.0x eliminated** |
| Overlong boundary reward cliff jump | `0.00391` | `1.000` (F3) | **256.0x smoother** |

## Reproduction
```bash
/usr/bin/lean dapo-clip-higher-dynamic-sample/proofs.lean
python3 dapo-clip-higher-dynamic-sample/verify.py
pytest -q dapo-clip-higher-dynamic-sample/
```
