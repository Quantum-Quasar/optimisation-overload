# Byte-Latent Tokenizer Lab (`byte-latent-tokenizer-lab/`)

Algorithmic and compute-efficiency research comparing **Byte-Level BPE**, **SuperBPE** (two-stage cross-whitespace superword merges), **Fixed-Stride Byte Patching**, and **Byte Latent Transformer (BLT)** dynamic entropy patching across multi-domain corpora, high/low-entropy stress streams, and 1B / 3B / 8B / 70B H100-SXM5 BF16 compute/latency rooflines.

## Files
- `corpora.py`: Deterministic 4-domain corpora (English prose, Python/C++ code, Math/LaTeX, Multilingual UTF-8 Indic/CJK/Cyrillic/Latin), 5 stress streams (compressed JSON, base64, SHA-256 hex, high-entropy UTF-8, boilerplate code), and structural accuracy probes.
- `tokenizers.py`: Runnable lossless `ByteLevelBPE` & two-stage `SuperBPE`, character/arithmetic/code-edit probes, and untied BF16 vocab+LM-head HBM/FLOPs accounting ($V \in \{32\text{K}, 128\text{K}, 256\text{K}, 512\text{K}\}$).
- `blt_patcher.py`: Deterministic interpolated Witten-Bell variable-order byte entropy model (`ByteEntropyModel`) plus `patch_fixed_stride`, `patch_global_threshold`, `patch_monotonic_relative`, and floor/cap guarded adaptive patching.
- `compute_pareto.py`: Exact per-byte FLOPs, KV-cache, and H100-SXM5 BF16 decode latency roofline simulator + closed-form BLT vs. BPE crossover theorem ($\bar{P}^*$).
- `benchmark.py`: End-to-end experiment runner producing `results.json`.
- `verify.py` & `tests/test_lab.py`: Fast (<5s), deterministic verification and unit test suite.
- `claim.json`: Machine-readable verification contract.

## Reproduction
```bash
python3 benchmark.py
python3 verify.py && python3 -m pytest -q
```

## Key Verified Results
- **Exact BLT vs. BPE Crossover Theorem ($\bar{P}^*$)**: Verified to `5.97e-16` relative error across 1B/8B/70B. At 70B vs. BPE-128K ($c=4.2$), $\bar{P}^* = 4.21$; at 1B vs. BPE-256K ($c=4.5$), $\bar{P}^* = 3.95$ (BLT wins even at shorter patches because BPE-256K's LM head consumes 35.0% of 1B FLOPs).
- **70B BLT Dynamic Patching (`[PROMISING]`)**: At $\bar{P}=6.0$ (prose) vs. BPE-128K ($c=4.2$), BLT cuts FLOPs/byte by **$1.45\times$**, KV-cache/byte by **$1.40\times$**, and batch=1 decode latency by **$1.42\times$** (and **$1.94\times$** FLOPs / **$1.88\times$** latency at $\bar{P}=8.0$ on low-entropy code), while preserving 100% character visibility and exact digit alignment.
- **SuperBPE (`[MIXED]`)**: At $V=128\text{K}$ ($c=5.3$), cuts 70B FLOPs/byte by **$1.28\times$** at zero extra vocab HBM, but Stage-2 cross-whitespace merges introduce **12.5%** arithmetic digit-operator contamination and break **12.5%** of single-identifier code edit prefix caches (0% for BPE).
- **Graveyard Dead Ends (`[NOT PROMISING]`)**:
  1. *Fixed-stride byte patching ($P=6$)*: breaks **50.8%** of multilingual UTF-8 patches mid-codepoint and wastes 11 global patches on pure code whitespace.
  2. *Global-threshold BLT ($\theta_g=1.80$)*: collapses to $\bar{P}=1.12\text{--}1.21$ on base64/hex/JSON, causing a **$4.78\times$ FLOP** and **$8.44\times$ batch=64 latency** blowup on 70B. Salvaged by **Monotonic-Relative + Floor Guard (`min=3, max=16`)**, holding $\bar{P}=4.42\text{--}5.35$ ($3.33\times$ FLOP recovery).
  3. *Ultra-large vocab ($V=512\text{K}$) on 1B–3B*: consumes **3.91 GB** (68.3% of 1B params) and **51.9%** of 1B FLOPs, making 1B FLOPs/byte **$+37.5\%$ worse** and batch=1 decode **$+51.3\%$ slower** than $V=32\text{K}$.
