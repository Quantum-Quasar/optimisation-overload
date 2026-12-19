# `async-grad-compress-powersgd-v2/` — Error-Feedback PowerSGD v2 + Top-K Sparsification over 100GbE WAN

## Problem Statement
Geo-distributed training of 7B+ models across 8 sites linked by 100GbE WAN (12.5 GB/s, 40 ms RTT) is completely communication-bound under uncompressed FP16 AllReduce (`F1`: 5.08% MFU). Naive memoryless low-rank compression (`F2`) reduces wire traffic but introduces persistent bias on ill-conditioned objectives with sparse heavy-tailed outliers, stalling at an 8.19x higher loss floor.

## Tested Pathways
- **A1 (Novel — PROMISING):** `EF21-PowerSGD-v2-HybridTopK` — 2-step warm-start orthogonal PowerSGD v2 + $0.5\%$ residual Top-$K$ wrapped in exact Error Feedback; achieves **56.14x** compression, improves contraction $\delta$ from `0.321` to `0.474`, and matches exact GD convergence (`7.7150` vs `7.7145`).
- **A2 (Novel — PROMISING):** `Async-Pipelined-Delayed-EF-WAN` — Bounded-staleness ($\tau=1$) pipelined WAN overlap with staleness-damped step size; boosts 100GbE WAN MFU to **76.48%** (**15.04x** faster than F1, **1.79x** faster than sync A1).
- **F1 (Falsified — NOT PROMISING):** `Uncompressed-FP16-WAN-AllReduce` — `2240 ms` WAN comm vs `120 ms` compute (`2360 ms` step, `5.08%` MFU).
- **F2 (Falsified — NOT PROMISING):** `Memoryless-PowerSGD-NoEF` — Drops error residual; stalls at `63.1715` loss (**8.19x** worse than A1).

## Headline Quantitative Results
| Pathway | Compression | 100GbE Step (ms) | WAN MFU | Speedup vs F1 | Final Loss ($\kappa=100$ + outliers) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `F1: Uncompressed FP16 WAN` | 1.00x | 2360.00 | 5.08% | 1.00x | 7.7145 (Exact GD) |
| `F2: Memoryless PowerSGD` | 128.0x | — | — | — | **63.1715** (Stalled, 8.19x worse) |
| `A1: EF21-PowerSGD-v2-HybridTopK` | **56.14x** | 281.41 | 42.64% | **8.39x** | **7.7150** (Exact EF parity) |
| `A2: Async-Pipelined-Delayed-EF` | **56.14x** | **156.91** | **76.48%** | **15.04x** | **10.5876** (Convergent) |

- **Exactness:** Error-feedback gradient mass conservation `2.84e-13` max abs error over 250 steps.
- **Formal Proofs:** 9 theorems verified in pure Lean 4.36.0 (`proofs.lean`, 0 `sorry`, 0 custom axioms).

## Reproduction
```bash
/usr/bin/lean async-grad-compress-powersgd-v2/proofs.lean
python3 async-grad-compress-powersgd-v2/verify.py
pytest -q async-grad-compress-powersgd-v2/
```
