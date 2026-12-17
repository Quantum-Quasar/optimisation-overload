# Problem 7: KV-Cache Compression Stress Lab

Empirical stress-testing of training-free KV-cache compression methods from Sections **4.2.1–4.2.3** of `docs/AI Compute Optimization Audit.md`:
- **Pathway A (`kv_lab/harness.py`)**: Adversarial long-context attention simulator (8K–32K tokens) modeling persistent per-channel Key outliers (`~16.1x` outlier-to-clean RMS), heavy-tailed per-token Value variance (`~20–22x` p99/p10 norm ratio), attention sinks, tunable cross-layer subspace alignment ($\rho$), buried NIAH needles, and multi-turn topic-shift clusters.
- **Pathway B (`kv_lab/eviction.py`)**: Permanent eviction (**StreamingLLM**, **H2O**, **SnapKV**) vs. recoverable query-aware page selection (**Quest**).
- **Pathway C (`kv_lab/quantization.py`)**: Asymmetric sub-4-bit KV quantization (**KIVI-2bit/3bit**, **KVQuant-style 2-bit + 1% sparse**) vs. **Uniform per-token INT2/INT4**.
- **Pathway D (`kv_lab/cross_layer_hybrid.py`)**: Online cross-layer SVD (**xKV**) and **Hybrid KIVI + Quest** with zero-extra-metadata envelope fusion.

---

## Key Empirical Findings

### 1. Pathway B — Permanent Eviction vs. Quest (`N=8192` & `N=32768`, Token Budget = 1024)

| Method | Regime | N=8K Recall | N=8K CosSim | N=32K Recall | N=32K CosSim | HBM Cap Saved (32K) | HBM BW Saved (32K) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **StreamingLLM** | `local_decay` | 1.00 | 0.9688 | 1.00 | 0.9960 | **+96.88%** | **+96.88%** |
| **H2O** | `local_decay` | 1.00 | 0.9952 | 1.00 | 0.9972 | **+96.88%** | **+96.88%** |
| **SnapKV** | `local_decay` | 1.00 | 0.9937 | 1.00 | 0.9972 | **+96.88%** | **+96.88%** |
| **StreamingLLM** | `niah` | **0.00** | **0.0331** | **0.00** | **0.0979** | +96.88% | +96.88% |
| **H2O** | `niah` | **0.25** | **0.5929** | **0.00** | **-0.0492** | +96.88% | +96.88% |
| **SnapKV** | `niah` | **0.00** | **0.0107** | **0.00** | **-0.0578** | +96.88% | +96.88% |
| **Quest (`P=16`)** | `niah` | **1.00** | **1.0000** | **1.00** | **0.9999** | **-6.25%** | **+90.62%** |
| **Quest (`P=32`)** | `niah` | **1.00** | **1.0000** | **1.00** | **0.9999** | **-3.12%** | **+93.75%** |
| **StreamingLLM / H2O / SnapKV** | `topic_shift` | **0.00** | -0.09–0.06 | **0.00–0.02** | 0.12–0.74 | +96.88% | +96.88% |
| **Quest (`P=16`)** | `topic_shift` | **0.92** | **0.9991** | **0.65** | **0.9977** | -6.25% | +90.62% |
| **Quest (`P=128`)** | `topic_shift` | **0.62** | 0.9937 | **0.38** | 0.9900 | -0.78% | +96.09% |

**Regime Boundaries:**
- Permanent eviction (**StreamingLLM**, **H2O**, **SnapKV**) is strictly `[NOT PROMISING]` for NIAH or multi-turn topic-shift workloads: once a token with low Turn-1 / observation-window attention (`0.00035` mass) is dropped, it is irrecoverable (`0.00` recall at 32K).
- **Quest** is `[PROMISING]` for decode HBM *bandwidth* (`+90.6%–93.8%` saved at 32K with `1.00` NIAH recall), but has **negative HBM capacity savings** (`-3.12%` to `-6.25%`) and suffers **envelope bloat** at large page sizes (`P=128` drops topic-shift recall from `0.92` to `0.62` at 8K and `0.65` to `0.38` at 32K).

---

### 2. Pathway C — Asymmetric 2-Bit KV Quantization (`N=32768`, `G=64`, `Residual=128`)

| Method | Compression | HBM Cap Saved | Local Logit RMSE | NIAH Rel L2 | NIAH CosSim | 8-Digit Passkey | 64-Sym Dense Passkey (8K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uniform-INT4 (per-token)** | 3.56x | 71.88% | 0.6328 | 0.2405 | 0.9708 | 100.0% | 83.3% |
| **Uniform-INT2 (per-token)** | 6.40x | 84.38% | **3.8404** | **2.3641** | **0.3980** | **50.0% (Fail)** | **16.7% (Collapse)** |
| **KIVI-2bit (no sink/res)** | 6.40x | 84.38% | 0.4273 | 0.4441 | 0.9141 | 100.0% | 83.3% |
| **KIVI-2bit (full)** | **6.26x** | **84.03%** | **0.4266** | 0.4593 | 0.9131 | 100.0% | 83.3% |
| **KIVI-3bit (full)** | **4.51x** | **77.81%** | **0.1817** | **0.2061** | **0.9799** | 100.0% | **91.7% (= FP16)** |
| **KVQuant-2bit (1% sparse)** | 5.57x | 82.04% | 0.4242 | 0.4597 | 0.9030 | 100.0% | 83.3% |

**Regime Boundaries:**
- **Uniform Per-Token INT2** is `[NOT PROMISING]`: persistent Key channel outliers (`16.2x` RMS) expand per-token dynamic range so 4 quantization levels crush clean semantic channels (`9.0x` worse logit RMSE than KIVI-2bit; `16.7%` dense passkey accuracy).
- **KIVI-2bit (full)** is `[PROMISING]` for general long-context capacity (`6.26x` compression, `0.4266` logit RMSE), while **KIVI-3bit (full)** (`4.51x` compression) is the safe knee when strict dense-vocabulary exact copying is required (`91.7%`, matching FP16).

---

### 3. Pathway D1 — Cross-Layer Online SVD (`xKV`, `L=8`, `d=128`, `N=8192`)

| Alignment ($\rho$) | Rank $r$ | Compression | Cap Saved | Unfused Per-Layer BW Saved | Local Rel L2 | NIAH CosSim | 1-Token Rare Needle Mass Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.92 (High)** | 512 | 1.78x | 43.75% | **-306.25%** | 0.2239 | 0.9874 | 0.548 |
| **0.92 (High)** | 256 | 3.56x | 71.88% | **-103.12%** | 0.2778 | 0.9734 | 0.256 |
| **0.92 (High)** | 128 | **7.11x** | **85.94%** | **-1.56%** | 0.3083 | 0.9642 | **0.152** |
| **0.92 (High)** | 64 | 14.22x | 92.97% | +49.22% | 0.3165 | 0.9541 | **0.065** |
| **0.35 (Low)** | 128 | 7.11x | 85.94% | -1.56% | **0.8383** | **0.4501** | — |

**Three Failure Regimes Mapped for `xKV`:**
1. **Cross-Layer Alignment Collapse:** In low-alignment layer groups ($\rho=0.35$), `r=128` drops NIAH cosine to `0.4501`.
2. **Unfused Decode Bandwidth Inversion:** Unless layers execute in a cross-layer fused kernel (or $r < d$), reading shared $A \in \mathbb{R}^{N \times r}$ per layer *increases* decode HBM bandwidth by `+103%` to `+306%` for $r \in \{256, 512\}$.
3. **Rare 1-Token Needle Frobenius Washout:** Even at high alignment ($\rho=0.92$), global Frobenius-optimal truncated SVD washes out a single-token moderate-norm needle (`NeedleMassRatio` drops to `0.152` at `r=128` and `0.065` at `r=64`).

---

### 4. Pathway D2 — Hybrid KIVI + Quest (Zero-Extra-Metadata Fusion, `P=32`, Budget = 1024)

**Key Architectural Insight:** Aligning KIVI's per-channel Key group size $G$ with Quest's page size $P$ ($G = P = 32$) means KIVI's existing FP16 `(k_min, scale)` metadata algebraically encodes Quest's exact `(k_min, k_max = k_min + (2^b - 1) * scale)` upper-bound envelope with **0 extra metadata bytes**.

| Method (`N=32768`, `P=32`) | Compression | HBM Cap Saved | HBM BW Saved | NIAH Recall | NIAH CosSim | Topic-Shift CosSim | 8-Digit Passkey |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Quest (`P=32`) Standalone** | 0.97x | **-3.12%** | 93.75% | 1.00 | 0.9999 | 0.9903 | 100.0% |
| **KIVI-2bit Standalone** | 6.26x | 84.03% | 84.03% | 1.00 | 0.9131 | — | 100.0% |
| **Hybrid KIVI-2b + Quest (`P=32`)** | **5.71x** | **+82.48%** | **+96.11%** | **1.00** | **0.9037** | **0.9807** | **100.0%** |
| **Hybrid KIVI-3b + Quest (`P=32`)** | **4.21x** | **+76.25%** | **+95.95%** | **1.00** | **0.9827** | **0.9914** | **100.0%** |

Hybrid **KIVI-3bit + Quest (`P=32`)** strictly dominates standalone Quest on HBM capacity (`+76.25%` vs. `-3.12%`) and standalone KIVI on decode bandwidth (`+95.95%` vs. `+77.81%`) while preserving `1.00` NIAH recall and `0.9827–0.9914` cosine fidelity.

---

## Reproduction

```bash
cd kv-eviction-quant-lab
python3 -m pytest -v
python3 run_benchmarks.py
```

Raw results are saved to `results/benchmark_results.json`.
