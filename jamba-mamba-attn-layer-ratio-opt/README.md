# `jamba-mamba-attn-layer-ratio-opt`

**Wave 74 — Hybrid Mamba-Transformer Layer Interleaving Ratio for KV-Memory vs Recall Pareto**

## Problem Statement
Pure Transformers ($L_{\text{attn}} = L$) deliver perfect associative recall (`100%`) but explode KV-cache memory at long context ($137.4\text{ GB}$ at $64\text{L}, 128\text{K}, B=4 \implies$ HBM OOM). Pure Mamba/SSM models ($L_{\text{attn}} = 0$) keep $O(1)$ constant state memory independent of sequence length $N$, but collapse on Multi-Query Associative Recall (`32.8%`) once key-value pairs exceed SSM state capacity ($M > d_{\text{state}}$). Even with a fixed hybrid attention budget $k$, **layer placement** critically determines worst-case consecutive SSM chain length.

## Novel Algorithms
1. **`Information-Capacity-Pareto-Ratio-Opt` (Alg 1):** Jointly optimizes attention-layer count $k^* \in \{1, \dots, L\}$ (with uniform strided placement) under HBM state-capacity and MQAR recall ($\ge 99\%$) constraints, selecting the minimum-memory Pareto-optimal hybrid ratio ($1:15$, i.e., $k=2/32$ or $k=4/64$).
2. **`Uniform-Strided-Anchor-Placement` (Alg 2):** Partitions the $L - k$ SSM layers into $k + 1$ balanced buckets, minimizing maximum consecutive SSM-only gap to $\lfloor L / (k+1) \rfloor$ (`6` for `32L/k=4`, `7` for `64L/k=8`) vs clustered top-only placement (`28` and `56`), preserving `100.0%` MQAR recall at identical KV memory.

## Headline Verified Results
- **Jamba-32L-128K-B4:** Alg 1 (`k=2/32`, `4.33 GB`, `100.0%` recall) cuts memory by `15.9x` vs D2 (`68.7 GB` OOM); Alg 2 (`1:7`, `gap=6`, `8.63 GB`, `100.0%` recall) beats D3 (`gap=28`, `64.1%` recall) by `+35.9%` at identical memory; D1 (Pure SSM) collapses to `32.8%`.
- **Jamba-64L-128K-B4 & 256K-B2:** Alg 1 (`k=4/64`, `8.67 GB`, `100.0%` recall) cuts memory by `15.8x` vs D2 (`137.4 GB` OOM); Alg 2 (`1:7`, `gap=7`, `17.25 GB`, `100.0%` recall) beats D3 (`gap=56`, `6.2%` recall) by `+93.8%`.
- **Lean 4.36.0 Proofs:** `10` theorems verified (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean jamba-mamba-attn-layer-ratio-opt/proofs.lean
python3 jamba-mamba-attn-layer-ratio-opt/verify.py
pytest -q jamba-mamba-attn-layer-ratio-opt/
```
