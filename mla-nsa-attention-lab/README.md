# MLA vs. NSA vs. GQA / Sliding-Window Attention Lab (`mla-nsa-attention-lab/`)

Deterministic mathematical parity, H100/B200 roofline & Hopper register/SMEM kernel modeling, long-context multi-needle retrieval, novel research-grade sparse attention algorithms (`AdaGroup-MLA-NSA`, `RoPE-Bound-NSA`), and Lean 4 machine-checked proofs for 4K–1M context decode.

## Implemented Architectures & Loop-2 Novel Algorithms (`src/`)

### Loop 1 (Core Baselines, MLA Absorption, NSA, Hybrid MLA+NSA)
- **`src/baselines.py`**: Grouped-Query Attention (**GQA**, 64 Q / 8 KV heads) and **Sliding-Window Attention (SWA)** baselines.
- **`src/mla.py`**: DeepSeek-V2/V3 **Multi-Head Latent Attention (MLA)** with exact matrix absorption (`fp64 max_abs_err = 8.33e-16`, `fp32 max_abs_err = 1.67e-07`) and **Coupled-RoPE Negative Control** (commutator rel. Frobenius err `1.0921`, logit error `2.93–3.99`).
- **`src/nsa.py`**: **Native Sparse Attention (NSA)** 3-branch hardware-aligned architecture (`l=32, d=16, l'=64, n=16, w=512`) + **Per-Head Ungrouped GQA Ablation** (`5.85x–7.15x` HBM load amplification).
- **`src/hybrid_mla_nsa.py`**: **Hybrid MLA + NSA** (`1,224 B/tok/layer`, `3.35x` smaller than GQA-8; `1G` and `4G` variants).
- **`src/roofline.py`** & **`src/niah_benchmark.py`**: H100/B200 decode roofline (`4K–512K`, `B=1..128`) and out-of-window NIAH stress suite.

### Loop 2 (Hardware-Aligned Kernel Fusion, Novel Algorithms, Formal Proofs)
- **`src/fused_kernel_model.py`**:
  - **Exact Tiled Online-Softmax Absorbed MLA+NSA** (`BLOCK_M=64/128, BLOCK_N=64`): `fp64 max_abs_err = 7.22e-16` (output), `8.88e-16` (LSE), `1.44e-15` (sparse latent); `fp32 max_abs_err = 8.36e-07 < 1e-5`.
  - **Hopper/Blackwell Register & SMEM Resource Model (`128K–1M`)**: Proves 2-Stage sequential-accumulate fusion stays at **`116.0 regs/thread`** (`< 168` Hopper cliff, `0 B` spills) and **`128.0 KB` SMEM** (`< 228 KB`), hitting **`39.90x` (128K) to `47.92x` (1M)** speedup vs GQA-8; falsifies **Naive Single-Kernel 3-Branch Fusion** (`310.7 regs/thread`, `224 B/thread` spills, `392.0 KB` SMEM, `7.9x` slower).
- **`src/adagroup_mla_nsa.py`** (**Novel Method 1 — `AdaGroup-MLA-NSA`**):
  - Spectral-energy-guided head clustering on absorbed queries $Q_{\text{abs}}$ + union-aware KKT water-filling subgroup budget routing.
  - Achieves **`1.00` recall on 4-, 8-, and 16-needle retrieval** in **`5, 9, 17` unique HBM blocks**, cutting HBM block reads by **`26.1%–54.5%`** vs `Fixed-4G/8G/16G` at equal `1.00` recall.
  - Falsifies unclamped clustering ($G > G^*=16$) on isotropic queries (`58.5x` HBM blowup and `6.25%` WGMMA efficiency at $G=64$).
- **`src/rope_bound_nsa.py`** (**Novel Method 2 — `RoPE-Bound-NSA`**):
  - Exact Cauchy-Schwarz / $SO(2)$-phase-invariant frequency-band block upper bound $U_h(t, \mathcal{B})$.
  - **`0` upper-bound violations** across all checked `(head, block)` pairs, **`1.00` recall (`0.00` FN)** across $B \in \{16, 32, 64, 128, 256\}$ with only **`0.531 B/tok` (`0.0461%`)** metadata overhead at $B=64$, while standard `MeanPool` suffers `98.20%–99.41%` Dirichlet phase cancellation and drops to `0.62` ($B=64$) / `0.50` ($B=128, 256$) recall.
- **`PROOFS.md`** & **`proofs.lean`**: Formal mathematical derivations (Theorems 1–4) plus **pure Lean 4 core machine-checked proofs** (zero Mathlib, zero `sorry`, zero custom axioms).

## Quick Verification & Benchmarks

```bash
python3 mla-nsa-attention-lab/verify.py
pytest -q mla-nsa-attention-lab/tests/
lean mla-nsa-attention-lab/proofs.lean
```

All Loop-1 + Loop-2 verification checks, 14/14 pytest tests, and Lean 4 machine-checked proofs pass deterministically in `<10s`.

## Key Verified Numbers (64Q / 8KV GQA, $d_h=128$, $d_c=512$, $d_h^R=64$, BF16)

| Architecture / Method | KV B/tok/layer | Regs / SMEM (H100) | H100 Attn Speedup vs GQA-8 | Multi-Needle / RoPE-Stress Recall |
| :--- | ---: | :--- | ---: | :--- |
| **GQA-8 (8 KV)** | 4,096 | — | 1.00x | 1.00 (dense) |
| **MLA-Absorbed** | 1,152 | — | 3.56x (exact) | 1.00 (dense) |
| **Hybrid MLA+NSA (1G / 4G)** | 1,224 | — | 47.91x / 40.28x (128K) | 1.00 (4-needle @ 4G) |
| **Fused 2-Stage MLA+NSA + AdaGroup** | 1,224.5 | **116.0 regs / 128 KB** | **39.90x (128K) / 47.92x (1M)** | **1.00** (4/8/16-needle, **26–55% fewer HBM blocks**) |
| **RoPE-Bound-NSA ($B=64..256, F=8$)** | +0.53 B/tok (`0.046%`) | — | — | **1.00** (`0` FN, `0` UB violations) |
| **MeanPool-NSA ($B \ge 64$)** | 1,224 | — | — | `0.62` ($B=64$), `0.50` ($B=128..256$) (`[NOT PROMISING]`) |
| **Naive 3-Branch Single-Kernel** | 1,224 | **310.7 regs / 392 KB** (`SPILL`) | `5.03x` (`7.9x` slower vs Fused) | `[NOT PROMISING]` (exceeds 168 cliff & 255 HW limit) |
