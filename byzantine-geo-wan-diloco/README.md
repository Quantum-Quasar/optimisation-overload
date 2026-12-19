# `byzantine-geo-wan-diloco`

Wave 15 / Loop 1 of 12 — addressing Audit v2 Frontier #5: **Byzantine- & Heterogeneity-Resilient Geo-WAN Training Beyond $\tau = 1$**.

## Problem Statement
`DC-StreamDiLoCo` (Loop 2) hid WAN communication at $\tau=1$ with low skew, but broke at staleness $\tau \ge 2$, non-IID skew $\ge 0.40$, and offered no defense against Byzantine workers or intermittent regional disconnects. This lab introduces **`ByzGuard-DelayDiLoCo`**, combining:
1. Staleness-aware outer damping $\eta(\tau) = \eta_0 / (1 + \alpha \tau)$.
2. SCAFFOLD-style outer control-variate drift correction for non-IID minority-domain preservation.
3. Norm clipping + trimmed-mean anchor + cosine-similarity EMA reputation gating + hybrid trimmed-mean / geometric-median aggregation.

## Headline Results
- **Combined stress ($\tau=4$, skew $=0.6$, $f/n=0.25$ sign-flip):** `ByzGuard-DelayDiLoCo` reaches loss `0.0451` (ratio `0.0008`, `byz_rep=0.000`, `honest_rep=0.898`), while `DC-StreamDiLoCo` and `UnweightedAsync` diverge and `CoordMedian` stalls.
- **Staleness sweep (skew $=0.6$, $f/n=0$):** At $\tau=4$, `ByzGuard-DelayDiLoCo` achieves `0.0042` vs `39.61` (`DC-StreamDiLoCo`); at $\tau=8$, `0.2110` vs `2.06e7` divergence (`UnweightedAsync`).
- **Non-IID skew $=0.7$:** Minority-domain error `0.0074` vs `0.5224` (`CoordMedian`, `70.6×` lower) and `0.9422` (`DC-StreamDiLoCo`, `127.3×` lower).
- **Byzantine scaled attack ($\tau=2$, skew $=0.4$):** Resists $f/n=0.40$ (`final=0.0735`, `byz_rep=0.000`); hits the classical impossibility cliff at $f/n=0.51$ (`4.59e9`).
- **WAN wall-clock hiding (7B INT8, 1 Gbps / 180 ms RTT):** `89.1%` WAN hiding, `67.0%` effective MFU, `609.3×` speedup vs `SyncDDP`.
- **Lean 4 proofs:** `11` pure `Init` theorems (`0 sorry`, `0` custom axioms).

## Reproduction
```bash
python3 byzantine-geo-wan-diloco/verify.py
python3 -m pytest byzantine-geo-wan-diloco/
lean byzantine-geo-wan-diloco/proofs.lean
```
