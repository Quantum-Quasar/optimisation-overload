# `rabitq-seismic-retrieval`: Next-Gen Vector, Learned Sparse & Multi-Vector Retrieval Lab (Loop 1 + Loop 2)

Empirical algorithmic, C++20 AVX-512 systems, and formally verified (Lean 4) research lab covering Audit **Sections 4.9.1–4.9.4**:
1. **RaBitQ & Extended Multi-Bit RaBitQ** (`rabitq.py`) vs. **IVF-PQ (4-bit / 8-bit)** & **Unrotated 1-Bit BQ** (`baselines_dense.py`).
2. **Matryoshka Representation Learning (MRL)** prefix truncation + full-dim binary/FP32 rescoring (`baselines_dense.py`).
3. **Seismic** clustered-summary inverted index vs. **Exact WAND** and **Sparse Brute-Force** (`seismic.py`).
4. **MUVERA** Fixed-Dimensional Encodings vs. **Exact ColBERT MaxSim** (`muvera.py`).
5. **Loop-2 Compiled C++20 AVX-512 SIMD Kernels** (`simd_kernel.cpp`, `simd_bridge.py`): `VPSHUFB` 1-bit FastScan, 4-bit RaBitQ refinement, AVX-512 FP32 brute-force, IVF-PQ 4-bit FastScan, and AVX-512 Seismic inverted-block scoring (compiled on-the-fly in `/tmp` and auto-cleaned).
6. **Loop-2 Novel Method 1 — Anisotropic Residual-Subspace RaBitQ (`AR-RaBitQ`)** (`ar_rabitq.py`, `PROOFS.md`, `proofs.lean`): Energy-allocated split-precision RaBitQ projecting top-$r$ principal directions to unbiased stochastic-rounded INT8 while applying Haar-random 1-bit RaBitQ strictly on the orthogonal complement $\mathcal{S}_r^\perp$.
7. **Loop-2 Novel Method 2 — Certified Joint `Seismic-RaBitQ-Hybrid` Upper-Bound Pruning** (`hybrid_seismic_rabitq.py`, `PROOFS.md`, `proofs.lean`): Two-stage block + certified per-doc RaBitQ upper-bound pruning for linear-combination hybrid retrieval without reading FP32 dense vectors on skipped blocks/docs.

## Quick Reproduction

```bash
# 1. Canonical deterministic verification (Lean 4 + Loop 1 + Loop 2 C++20 AVX-512, ~15s, EXIT 0)
python3 rabitq-seismic-retrieval/verify.py

# 2. Run pytest verification & parity test suite (9/9 PASS)
pytest -v rabitq-seismic-retrieval/test_verification.py

# 3. Standalone Lean 4 formal proof check (7 theorems, 0 sorry, 0 custom axioms)
lean rabitq-seismic-retrieval/proofs.lean

# 4. Full Loop-1 end-to-end benchmark across all 4 workloads
python3 rabitq-seismic-retrieval/benchmark.py
```

## Key Verified Results

### Loop 2 — Compiled C++20 AVX-512 Kernels & Novel Algorithms
- **C++20 AVX-512 FastScan & Seismic (`simd_kernel.cpp`, Xeon Platinum 8481C):** Exact FP32 parity (`<= 5.96e-8` max abs err on 1-bit FastScan & 4-bit refinement; `0` top-$k$ mismatches on Seismic). At `N=10,000, D=768`, 1-bit `VPSHUFB` FastScan hits **`85.6 µs`** vs AVX-512 FP32 brute-force **`3,324.1 µs`** (**`38.86×` speedup**; **`25.52×`** with 4-bit refine@150; **`29.12×`** with FP32 rerank@100). AVX-512 Seismic achieves **`47.7×–54.9×`** speedup over Python (`0.077 ms/q`).
- **Novel Method 1 (`AR-RaBitQ`):** At strictly fewer bits than uniform 2-bit RaBitQ (`1.984` vs `2.00 bits/dim`: `r=108` INT8 + `660×1-bit`), `AR-RaBitQ` cuts RMSE **`5.93×–6.19×`** (`0.000728` vs `0.004506`), lifts Recall@10 **`+5.7` to `+10.5 pp`** (`0.960–0.9625` vs `0.8575–0.9033`), preserves exact unbiasedness (`|bias| <= 2.53e-6`), and obeys certified deterministic-plus-Lévy bounds (`0.0000` viol at $c_0=3.0$).
- **Novel Method 2 (`Seismic-RaBitQ-Hybrid`):** Achieves **`1.0000` Recall@10** (zero recall loss) while cutting FP32 dense vector reads **`31.1×–36.1×`** vs Seismic-Only (`31.4–38.3` vs `978.8–1,382.3` reads/query; **`98.4%–99.0%`** FP32 skip vs corpus) at $c_0 = 3.0$.
- **Lean 4 Machine-Checked Proofs (`proofs.lean`):** 7 core theorems (`ar_rabitq_bit_budget_general`, `ar_rabitq_768_beats_2bit_budget`, `fastscan_uint16_no_overflow`, `fastscan_768_uint16_no_overflow`, `centroid_residual_ip_decomposition_exact`, `ar_rabitq_orthogonal_split_exact`, `hybrid_upper_bound_pruning_soundness`) verified by Lean 4.36.0 with **0 `sorry`** and **0 custom axioms**.
- **Loop-2 Adversarial Falsifications (`breaks_at`):**
  - `AR-RaBitQ` on **isotropic Gaussian** ($\eta_{108} = 0.297 < 0.548$ theoretical crossover) loses to uniform 2-bit RaBitQ (`RMSE 0.0200–0.0208` vs `0.0133`, Recall@10 `0.486` vs `0.622`); using **`b_hi=4`** principal quantization inflates RMSE to `0.0095–0.0100` (worse than uniform 2-bit).
  - **Uncalibrated Hybrid Pruning ($c_0 = 0.0$)** under high-variance dense residuals drops hybrid Recall@10 by **`-6.6` to `-9.0 pp`** (`0.850 -> 0.760`, `0.810 -> 0.744`).
  - **SIMD Rerank Memory-Bandwidth Ceiling:** Random AVX-512 FP32 rerank@K collapses total speedup from **`31.4×`** (`K=150`, `0.44 MiB` in L2) to **`13.2×`** (`K=1024`, `3.0 MiB > 2 MiB L2`) and **`0.85×–1.02×`** (`K=4800–8192`, erasing FastScan).

### Loop 1 — Core Algorithmic Baselines
- **RaBitQ vs. IVF-PQ & Unrotated BQ:** 1-bit RaBitQ hits **0.690** Recall@10 vs. IVF-PQ8's **0.263** and Unrotated BQ's **0.207** (`82.35%` sign collision). 4-bit MSB-first hits **0.936** at **402 B/doc** without touching FP32 vectors.
- **MRL First-Stage Recall Ceiling:** Naive `d=128` collapses to **0.030** tail Recall@10 (caps at **0.441** even with FP32 top-150 rescoring).
- **Seismic vs. WAND:** Exact WAND hits **100.0%** parity (`0` mismatches); balanced Seismic skips **70.4%** of blocks (`0.999` head / `0.980` tail) at **4.49×** RAM overhead; over-pruned `L=40, alpha=0.10` collapses to **0.406** head / **0.576** tail.
- **MUVERA vs. Exact MaxSim:** `d_FDE=1024` + MaxSim rerank@50 hits **0.955** Recall@10 (**5.69× p50 speedup**); `d_FDE=32` collapses to **0.190** (`r=0.342`).
