# MLA vs. NSA vs. GQA / Sliding-Window Attention Lab (`mla-nsa-attention-lab/`)

Deterministic mathematical parity, H100/B200 roofline modeling, and long-context NIAH stress-test suite comparing exact and hardware-aligned sparse attention architectures for 4K–512K+ decode.

## Implemented Architectures (`src/`)
- **`src/baselines.py`**: Grouped-Query Attention (**GQA**, 64 Q / 8 KV heads) and **Sliding-Window Attention (SWA)** baselines.
- **`src/mla.py`**: DeepSeek-V2/V3 **Multi-Head Latent Attention (MLA)** with low-rank KV compression ($c_t^{KV} \in \mathbb{R}^{d_c}$) and decoupled RoPE ($k_t^R \in \mathbb{R}^{d_h^R}$):
  - **Exact Matrix Absorption** ($\tilde{q}_{t,i}^C = c_t^Q (W_i^{UQ} (W_i^{UK})^\top)$ and $\tilde{W}_i^{VO} = W_i^{UV} W_i^O$) vs. **Naive Materialized KV Expansion** (`fp64 max_abs_err = 8.33e-16`, `fp32 max_abs_err = 1.67e-07 < 1e-5`).
  - **Coupled-RoPE Negative Control**: Proves why standard (un-decoupled) RoPE fails to commute with $W_i^{UK}$ (relative Frobenius commutator error `1.0921`, logit error `2.93–3.99`).
- **`src/nsa.py`**: **Native Sparse Attention (NSA)** 3-branch hardware-aligned architecture:
  1. Coarse block compression (`cmp`, $l=32, d=16$),
  2. GQA-group-shared blockwise top-$n$ selection (`slc`, $l'=64, n=16$),
  3. Local sliding window (`win`, $w=512$),
  plus the **Per-Head Ungrouped GQA Ablation** (`5.85x–7.15x` HBM block-load amplification).
- **`src/hybrid_mla_nsa.py`**: **Hybrid MLA + NSA** composition combining compressed latent KV storage (`1,224 B/tok/layer`, `3.35x` smaller than GQA-8) with 3-branch sparse decode directly in latent space (`1-group` 64h and `4-subgroup` $4 \times 16$h variants).
- **`src/roofline.py`**: Analytical H100-SXM5-80GB (`989 TFLOPS`, `3.35 TB/s`) and B200-SXM-192GB (`2250 TFLOPS`, `8.0 TB/s`) decode roofline simulator across $L \in \{4\text{K}, 32\text{K}, 128\text{K}, 512\text{K}\}$ and $B \in \{1, 8, 32, 128\}$.
- **`src/niah_benchmark.py`**: Out-of-window Needle-in-a-Haystack (NIAH) retrieval, attention-mass capture, and multi-needle subgroup ablation.

## Quick Verification & Benchmarks

```bash
cd mla-nsa-attention-lab
python3 verify.py
python3 -m pytest -q tests/test_attention_lab.py
python3 run_benchmarks.py
```

All verification checks and 7/7 pytest tests complete deterministically in `<0.5s`.

## Key Verified Numbers (64Q / 8KV GQA, $d_h=128$, $d_c=512$, $d_h^R=64$, BF16)

| Architecture | KV B/tok/layer | 64L KV @ 128K, B=8 | Attn AI (F/B) | H100 Attn Speedup vs GQA-8 (128K) | Out-of-Window NIAH Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **MHA (64 KV)** | 32,768 | 2,199.0 GB | 1.0 | 0.12x | 1.00 |
| **GQA-8 (8 KV)** | 4,096 | 274.9 GB | 8.0 | 1.00x | 1.00 |
| **SWA-4K (W=4096)** | 128 (eff.) | 8.6 GB | 8.0 | 32.00x | **0.00** (`[NOT PROMISING]`) |
| **MLA-Absorbed** | 1,152 | 77.3 GB | **120.9** | **3.56x** (exact) | 1.00 |
| **MLA-Naive-Materialized** | 1,152 | 77.3 GB | 14,599.1 (compute) | **0.07x** (`[NOT PROMISING]`) | 1.00 |
| **NSA-GQA8 (Group-Shared)** | 4,352 | 292.1 GB | 8.0 | **13.48x** | 1.00 (`0.9999` cos) |
| **NSA-GQA8-Ungrouped** | 4,352 | 292.1 GB | 5.5 (2.9 @ 4K) | 9.34x (0.84x @ 4K) | 1.00 (`[NOT PROMISING]`) |
| **Hybrid MLA+NSA (1G)** | **1,224** | **82.1 GB** | **120.9** | **47.91x** (54.34x @ 512K) | **1.00** (`0.9915` cos) |
| **Hybrid MLA+NSA (4G)** | **1,224** | **82.1 GB** | 101.6 | **40.28x** (51.57x @ 512K) | **1.00** (multi-needle) |
