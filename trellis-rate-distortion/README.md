# Problem 8: Breaking the Scalar Rate-Distortion Wall — Trellis-Coded Quantization (QTIP/CurveTQ) vs. E8 Lattice (QuIP#) vs. Scalar (MXFP4/NF4/AWQ)

**Audit Reference:** Section 5.2.1 (`docs/AI Compute Optimization Audit.md`)  
**Date:** 2026-12-18  
**Summary Figure:** `rate_distortion_analysis.png` | **Raw Data:** `results.json`

---

## Executive Verdicts

| Pathway | Verdict | Headline Quantitative Finding | Exact? | Regime / Boundary Condition |
| :--- | :--- | :--- | :--- | :--- |
| **A. Shannon Rate-Distortion Wall & E8 Baseline** | **`[PROMISING]`** (Wall Verified) | Optimal 4-bit Lloyd-Max scalar caps at **$K_{\text{eff}} = 3.359$** ($D = 0.009501$, **$2.43\times$ Shannon MSE**); OCP MXFP4 (4.25 bpw) hits only **$K_{\text{eff}} = 3.114$** ($4.83\times$ Shannon). E8 lattice breaks the wall at all rates ($K_{\text{eff}} = 1.797 / 2.664 / 3.526$ at $K=2/3/4$). | Analytical + $10^6$ empirical | Holds universally for i.i.d. Gaussian / Hadamard-incohered weights. |
| **B. Lookup-Free Bitshift TCQ (QTIP-style)** | **`[PROMISING]`** (Static Weights) | $L=8$ lookup-free `3INST`/`CUBIC` hits **$K_{\text{eff}} = 1.842 / 2.812 / 3.796$** at $K=2/3/4$ (within **0.006 bits** of ideal $\Phi^{-1}$ LUT, **$1.83\times$ lower MSE than Lloyd-Max** and **$2.57\times$ lower than MXFP4** at 4 bits) with **4–5 GPU SASS instructions** and zero LUT traffic. | Exact Viterbi + bit-exact roundtrip | **Offline-only:** $L=8, K=4$ takes **664 s / 11 min per $4096^2$ layer** on 1 CPU core ($2^{L+K}=4096$ ACS ops/weight). Naive single-IMAD hash without high-to-low bit mixing collapses at $L=4$. |
| **C. Hessian-Weighted Viterbi (CurveTQ) vs. Hadamard** | **`[MIXED]`** (Regime-Dependent) | On **activation-outlier** & **correlated-$H$** regimes (R1, R2 at $K=2$), zero-rotation `CurveTQ-LDL` achieves **$2.33\times\text{--}3.09\times$ lower proxy loss** than `Hadamard+TCQ` while saving online FWHT (0.05–7.18 ms/layer for $B=1\text{--}128$ at $d=4096$). On **extreme weight outliers** (R3, $1\%$ at $\pm 12\sigma$), `CurveTQ-LDL` **fails catastrophically** ($25.1\times$ worse than `Hadamard+TCQ` at $K=4$). | Exact $H$-proxy + exact LDLQ | Curvature weighting substitutes for runtime rotation **only when weights lack extreme kurtosis ($\lesssim 4\sigma$)**. Heavy-tailed weights clip against the bounded Gaussian trellis codebook and still require Hadamard incoherence or sparse outlier extraction. |
| **D. Small-Model Pareto Frontier Check** | **`[NOT PROMISING]`** (2-bit Small/Steep Regimes) | At equal total byte budget (16–192 KB, incl. scale/state metadata) on a 2-factor linear bottleneck, **4-bit TCQ wins 20/20 cells**; 2-bit Scalar RTN wins **0/20**; 2-bit TCQ loses to NF4/TCQ4 in **20/20** and to MXFP4 in **19/20** cells (only winning at $\alpha=0.50, 16\text{ KB}$). | Exact SVD projection MSE | Compounded 2-layer quantization noise ($2D - D^2 \approx 0.170$ for TCQ2 vs. $0.027$ for MXFP4) requires doubling rank to capture $>14.4\%$ residual energy ($>7.5\%$ per single layer). 2-bit PTQ is Pareto-dominated in small/steep-spectrum models. |

---

## Pathway A: Information-Theoretic Baseline & Proof

For an i.i.d. Gaussian source $X \sim \mathcal{N}(0, 1)$, Shannon's rate-distortion bound is $D_{\text{Shannon}}(K) = 4^{-K}$, defining effective bit-rate $K_{\text{eff}} = -\log_4 D$. High-rate scalar quantization is asymptotically bounded by Panter-Dite:
$$D_{\text{PD}}(K) = \frac{\sqrt{3}\pi}{2} \cdot 4^{-K} \approx 2.7207 \cdot 4^{-K} \implies \Delta K_{\text{PD}} = \log_4\!\left(\frac{\sqrt{3}\pi}{2}\right) = 0.7220\text{ bits/weight } (4.35\text{ dB}).$$

Using exact truncated-Gaussian conditional moments for Lloyd-Max and exact Conway-Sloane nearest-point quantization with $E_8$ theta-series shell counts ($N_{E_8}(2M) = 1 + 240\sum_{m=1}^M \sigma_3(m)$), verified on $10^6$ i.i.d. $\mathcal{N}(0, 1)$ samples (`pathway_a_rate_distortion.py`):

| $K$ | Method | Actual BPW | MSE ($\mathcal{N}(0,1)$) | $K_{\text{eff}}$ | Gap (bits) | MSE / Shannon |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: |
| 2 | Shannon Bound ($4^{-2}$) | 2.00 | 0.062500 | 2.000 | 0.000 | 1.00× |
| 2 | Lloyd-Max Optimal Scalar (4-lvl) | 2.00 | 0.117482 | 1.545 | 0.455 | 1.88× |
| 2 | Uniform INT2 (optimal clip) | 2.00 | 0.118846 | 1.536 | 0.464 | 1.90× |
| 2 | Uniform INT2 RTN (blk-128, FP16 scale) | 2.13 | 0.306033 | 0.854 | 1.271 | 5.82× |
| 2 | **E8 Lattice (QuIP#-style, $M=5$ shell)** | **1.97** | **0.082836** | **1.797** | **0.178** | **1.28×** |
| 3 | Shannon Bound ($4^{-3}$) | 3.00 | 0.015625 | 3.000 | 0.000 | 1.00× |
| 3 | Lloyd-Max Optimal Scalar (8-lvl) | 3.00 | 0.034548 | 2.428 | 0.572 | 2.21× |
| 3 | Uniform INT3 (optimal clip) | 3.00 | 0.037440 | 2.370 | 0.630 | 2.40× |
| 3 | Uniform INT3 RTN (blk-128) | 3.13 | 0.075419 | 1.864 | 1.261 | 5.74× |
| 3 | **E8 Lattice (QuIP#-style)** | **3.00** | **0.024887** | **2.664** | **0.335** | **1.59×** |
| 4 | Shannon Bound ($4^{-4}$) | 4.00 | 0.003906 | 4.000 | 0.000 | 1.00× |
| 4 | **Lloyd-Max Optimal Scalar (16-lvl)** | **4.00** | **0.009501** | **3.359** | **0.641** | **2.43×** |
| 4 | Uniform INT4 (optimal clip) | 4.00 | 0.011543 | 3.218 | 0.782 | 2.95× |
| 4 | Uniform INT4 RTN (blk-128) | 4.13 | 0.013814 | 3.089 | 1.036 | 4.21× |
| 4 | FP4 E2M1 (optimal global scale) | 4.00 | 0.012685 | 3.150 | 0.850 | 3.25× |
| 4 | OCP MXFP4 (blk-32 E8M0) | 4.25 | 0.013342 | 3.114 | 1.136 | 4.83× |
| 4 | NVFP4 (blk-16 FP8 E4M3) | 4.50 | 0.009060 | 3.393 | 1.107 | 4.64× |
| 4 | NF4 (optimal global scale) | 4.00 | 0.009899 | 3.329 | 0.671 | 2.53× |
| 4 | NF4 (blk-64 absmax) | 4.25 | 0.008476 | 3.441 | 0.809 | 3.07× |
| 4 | **E8 Lattice (QuIP#-style)** | **3.99** | **0.007532** | **3.526** | **0.468** | **1.91×** |

**Key Proof:** Section 5.2.1's claim ($K_{\text{eff}} \le 3.36$, wasting $>0.64$ bits/weight and $>2.4\times$ MSE) is **exact to 3 decimal places** for optimal 4-bit scalar quantization ($3.359$ bits, $2.43\times$ MSE). Hardware microscaled formats (NVFP4, NF4 blk-64) only exceed $K_{\text{eff}} = 3.36$ by spending $4.25\text{--}4.50$ actual bpw, widening their true Shannon gap to $0.81\text{--}1.14$ bits/weight ($3.07\times\text{--}4.83\times$ MSE).

---

## Pathway B: Lookup-Free Bitshift Trellis-Coded Quantization (QTIP-style)

Implemented in C++17 (`tcq_core.cpp`, `bench_decode.cpp`) with exact Viterbi encoding ($2^L$ states, $2^K$ symbols, block length $T=256$) and parallel random-access sliding-$(L+K)$-bit window decoding:
- **`3INST`**: Bit-mixed LCG hash + Irwin-Hall $n=4$ signed byte sum (`IMAD` + `SHF/XOR` + `DP4A` + `I2F` + `FMUL` $\approx 4\text{--}5$ GPU SASS instructions, 14 scalar x86-64 instructions, **0 memory loads**).
- **`CUBIC`**: Adds 1 `FMUL` + 1 `FFMA` cubic tail correction $y = z(0.9285 + 0.0245 z^2)$ to match $\mathcal{N}(0, 1)$ kurtosis $3.0$.
- **`LUT_GAUSS`**: Exact $\Phi^{-1}(u)$ Gaussian hash table upper bound.

| $K$ | $L$ | Mode | Stream BPW | MSE | $K_{\text{eff}}$ | Gap (nom.) | MSE / Sh | Enc (MW/s) | $4096^2$ Time (1 core) |
| :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 2 | 4 | 3INST | 2.016 | 0.107533 | 1.609 | 0.391 | 1.72× | 1.393 | 12.1 s |
| 2 | 6 | 3INST | 2.023 | 0.087633 | 1.756 | 0.244 | 1.40× | 0.404 | 41.5 s |
| 2 | 8 | 3INST | 2.031 | 0.077817 | **1.842** | **0.158** | **1.25×** | 0.077 | 217.2 s |
| 2 | 8 | LUT_GAUSS | 2.031 | 0.077217 | 1.847 | 0.153 | 1.24× | 0.113 | 148.0 s |
| 3 | 6 | 3INST | 3.023 | 0.023115 | 2.718 | 0.282 | 1.48× | 0.189 | 88.7 s |
| 3 | 8 | CUBIC | 3.031 | 0.020276 | **2.812** | **0.188** | **1.30×** | 0.031 | 537.5 s |
| 3 | 8 | LUT_GAUSS | 3.031 | 0.020067 | 2.820 | 0.180 | 1.28× | 0.031 | 533.5 s |
| 4 | 6 | 3INST | 4.023 | 0.006233 | 3.663 | 0.337 | 1.60× | 0.096 | 173.9 s |
| 4 | 8 | 3INST | 4.031 | 0.005251 | 3.787 | 0.213 | 1.34× | 0.025 | 666.8 s |
| 4 | 8 | CUBIC | 4.031 | 0.005182 | **3.796** | **0.204** | **1.33×** | 0.025 | 664.0 s |
| 4 | 8 | LUT_GAUSS | 4.031 | 0.005140 | 3.802 | 0.198 | 1.32× | 0.025 | 673.7 s |

**Key Findings:**
1. **Zero-LUT Parity:** Properly bit-mixed `3INST`/`CUBIC` matches ideal $\Phi^{-1}$ LUT-TCQ within **0.005–0.008 effective bits** across all $K \in \{2, 3, 4\}$ while decoding at **0.26–0.55 GWeights/s** on a single scalar CPU core (`bench_decode`).
2. **Hash-Mixing Failure Mode:** A naive single-`IMAD` hash without high-to-low bit mixing (`h ^= h >> 16`) leaves adjacent trellis edges correlated in their upper bytes, collapsing $L=4$ performance ($K_{\text{eff}} = 1.202$ at $K=2$, $1.961$ at $K=4$). One shift-XOR bit-mixer completely eliminates this artifact.
3. **Offline Compute Wall:** Viterbi scales as $O(2^{L+K})$ per weight; $L=8, K=4$ requires 4,096 ACS ops/weight (**664 s per $4096^2$ layer** on 1 CPU core), confirming TCQ is strictly offline static-weight only.

---

## Pathway C: Hessian-Weighted Viterbi (CurveTQ) vs. Hadamard Rotation

Evaluated exact layer proxy loss $\text{tr}((W - \hat{W}) H (W - \hat{W})^T) / \text{tr}(W H W^T)$ on $256 \times 256$ matrices ($L=6$ CUBIC TCQ) across 3 synthetic LLM regimes (`pathway_c_curvetq_vs_hadamard.py`):

| Regime | $K$ | AWQ Scalar | Unrot. TCQ | CurveTQ-Diag (No Rot) | CurveTQ-LDL (No Rot) | Hadamard+TCQ (Rot) | Hadamard+E8 (Rot) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **R1: Activation Outliers** ($2\%$ at $100\times H_{jj}$) | 2 | 0.19865 | 0.09034 | 0.03543 | **0.02890** | 0.08932 | 0.08426 |
| **R1: Activation Outliers** ($2\%$ at $100\times H_{jj}$) | 4 | 0.00878 | 0.00688 | 0.00267 | **0.00218** | 0.00646 | 0.00933 |
| **R2: Correlated $H$ + Student-$t$ $W$** | 2 | 0.71804 | 0.11268 | 0.08095 | **0.04088** | 0.09523 | 0.09418 |
| **R2: Correlated $H$ + Student-$t$ $W$** | 4 | 0.02636 | 0.01798 | 0.01597 | 0.01074 | **0.00718** | 0.01015 |
| **R3: Extreme Weight Outliers** ($1\%$ at $\pm 12\sigma$) | 2 | 1.55070 | 0.27687 | 0.24864 | 0.22669 | 0.08877 | **0.07632** |
| **R3: Extreme Weight Outliers** ($1\%$ at $\pm 12\sigma$) | 4 | 0.03206 | 0.18413 | 0.17556 | 0.15945 | **0.00635** | 0.00859 |

**Runtime Rotation Cost (C++ FWHT, $d=4096$, 1 CPU core):** `0.054 ms` ($B=1$), `0.490 ms` ($B=8$), `1.809 ms` ($B=32$), `7.182 ms` ($B=128$).

**Key Findings:**
- **When CurveTQ Wins:** Under anisotropic activation Hessians (R1) or correlated $H$ at 2-bit (R2), folding LDL curvature into Viterbi beats Hadamard+TCQ by **$2.33\times\text{--}3.09\times$** with **zero runtime rotation**, because Viterbi performs reverse water-filling onto high-curvature channels instead of smearing them uniformly.
- **When CurveTQ Breaks:** When **weights themselves** have extreme outliers ($\pm 12\sigma$, R3), a bounded Gaussian lookup-free trellis codebook ($\text{support} \approx [-3.8\sigma, +3.8\sigma]$) hard-clips the outliers regardless of $D_{jj}$ weighting—causing `CurveTQ-LDL` to fail **$25.1\times$ worse** than `Hadamard+TCQ` at $K=4$.

---

## Pathway D: Small-Model Pareto Frontier Check ("Small-Model Pareto Trap")

At equal total byte budget (16–192 KB, strictly charging scale + trellis state metadata), we approximate a $512 \times 512$ teacher matrix $W^*$ ($\sigma_k \propto k^{-\alpha}$) via quantized balanced SVD bottleneck factors $\hat{U}_r \hat{V}_r^T$ (2-bit gets $r_2 \approx 2 r_4$):

| $\alpha$ | Budget | INT2 RTN (2.13 bpw) | TCQ2 L=6 (2.09 bpw) | MXFP4 (4.25 bpw) | NF4 (4.25 bpw) | TCQ4 L=6 (4.09 bpw) | Winner |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| 0.50 | 16 KB | 0.79246 | 0.42944 | 0.43033 | 0.42379 | **0.41670** | `TCQ4_L6` |
| 0.50 | 64 KB | 0.73821 | 0.26064 | 0.23428 | 0.22565 | **0.21650** | `TCQ4_L6` |
| 0.75 | 16 KB | 0.69305 | 0.22580 | 0.13202 | 0.12344 | **0.11730** | `TCQ4_L6` |
| 0.75 | 64 KB | 0.67902 | 0.18372 | 0.06268 | 0.05335 | **0.04774** | `TCQ4_L6` |
| 1.00 | 64 KB | 0.65300 | 0.17097 | 0.03118 | 0.02057 | **0.01585** | `TCQ4_L6` |
| 1.25 | 64 KB | 0.64286 | 0.16914 | 0.02768 | 0.01710 | **0.01240** | `TCQ4_L6` |

**Exact Crossover Condition:** Across two sequential quantized matrices (e.g., FFN `W_down @ W_up`), distortion compounds as $2D - D^2$ ($0.170$ for TCQ2 vs. $0.027$ for MXFP4 vs. $0.013$ for TCQ4). Thus 2-bit beats 4-bit at equal bytes **only** when doubling capacity captures $>14.4\%$ additional spectral energy across a 2-layer block ($>7.5\%$ per single layer). In small or steep-spectrum models, **2-bit PTQ is strictly `[NOT PROMISING]`**—4-bit TCQ/NF4 dominates.

---

## Reproduction

```bash
cd trellis-rate-distortion
g++ -O3 -march=native -std=c++17 -shared -fPIC tcq_core.cpp -o libtcq.so
g++ -O3 -march=native -std=c++17 bench_decode.cpp -o bench_decode
python3 -m pytest -v test_trellis.py
python3 run_all.py
```
