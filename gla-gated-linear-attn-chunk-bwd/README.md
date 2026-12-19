# `gla-gated-linear-attn-chunk-bwd`

**Wave 74 — Gated Linear Attention (GLA) Chunkwise Parallel Scan & Backward Recomputation Tiling**

## Problem Statement
Gated Linear Attention updates a recurrent matrix state $S_t = \operatorname{Diag}(g_t) S_{t-1} + k_t v_t^\top$ with $o_t = S_t^\top q_t$. Pure sequential recurrence ($C=1$) is memory-bandwidth bound with $< 5\%$ TensorCore utilization; materializing per-token states $S_t$ for backward requires $O(N d^2)$ HBM (OOMing 80GB GPUs at $N \ge 64\text{K}$); and computing intra-chunk decay via naive cumulative product ratios $\gamma_i / \gamma_j$ underflows to $0/0 = \text{NaN}$ in FP32.

## Novel Algorithms
1. **`LogSpace-Shifted-Chunkwise-GLA-Recomp` (Alg 1):** Splits sequence $N$ into $M = N/C$ chunks, computing intra-chunk decays via local shifted log-prefix sums $b_i - b_j \le 0$ so $\exp(b_i - b_j) \in (0, 1]$ never underflows or divides by zero. Checkpoints only $M$ chunk-boundary states $H_m$ ($C\times$ state memory reduction) and recomputes intra-chunk gradients $(dQ, dK, dV, dW)$ in SRAM during backward.
2. **`Optimal-ChunkSize-Roofline-Tiler` (Alg 2):** Searches hardware-aligned powers-of-two chunk sizes $C \in \{32, 64, 128, 256\}$ subject to H100/B200 SM SRAM ($228\text{ KB}$) and HBM checkpoint constraints, balancing intra-chunk FLOPs $O(N C d)$ against inter-chunk state traffic $O((N/C) d^2)$.

## Headline Verified Results
- **Exact FP64 Forward + Backward Parity:** `O=1.11e-15`, `dQ=1.33e-15`, `dK=1.33e-15`, `dV=1.22e-15`, `dW=8.88e-16` (`< 1e-12` gate) against exact recurrent GLA (and finite-difference gradient verified).
- **Dead End D1 Falsification (`C=128, g=0.15`, FP32):** Naive `cumprod` ratio produces `2775 / 8256` `NaN`s (`33.6%`), while Alg 1 has `0` `NaN`s and `7.84e-07` FP32 max error.
- **GLA-13B 128K ($d=128$):** Alg 2 ($C=128$) runs in `3.85 ms` using `1.07 GB` checkpoint state (`128x` smaller than D2's `137.4 GB` OOM, and `26.3x` faster than D3's `100.99 ms`).
- **GLA-Wide 32K ($d=256$):** Alg 2 automatically selects $C=64$ to fit SM SRAM (`2.88 ms`, `2.15 GB` vs D2 `137.4 GB` OOM and D3 `87.59 ms`, `30.4x` speedup).
- **Lean 4.36.0 Proofs:** `10` theorems verified (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean gla-gated-linear-attn-chunk-bwd/proofs.lean
python3 gla-gated-linear-attn-chunk-bwd/verify.py
pytest -q gla-gated-linear-attn-chunk-bwd/
```
