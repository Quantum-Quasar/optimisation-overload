# Graveyard: Rejected Naive Low-Bit KV Quantization Designs (`QJL` & `TurboQuant`)

All rejected designs below are quantitatively verified in `sim.py`, `verify.py`, and `test_qjl_polarquant.py` (`d = 128`, 10σ LLM KV-cache outlier channels, 1500 Monte Carlo trials).

## 1. Naive Unrotated 1-Bit / 2-Bit Uniform Quantization
- **Strategy:** Quantize each key vector directly in coordinate space using per-key `mean(|k|)` (1-bit) or `[min(k), max(k)]` affine bins (2-bit) without randomized Hadamard rotation or JL sign projection.
- **Quantitative Failure Mode:**
  - On 10σ outlier channels, `naive_1bit_uniform` suffers **`93.90%` relative inner-product bias** (`1.20` vs `19.69` true dot), and `naive_2bit_uniform` suffers **`26.81%` bias** (`24.97` vs `19.69`) because the 10σ outlier stretches the 4 uniform bins and crushes 99% of normal channels.
  - Attention cosine similarity collapses to **`0.6466`** (`1.263` RelL2) for `naive_2bit_uniform` despite spending `2.25 bits/coord`.
- **Fix:** Apply randomized Hadamard rotation (`O(d log d)`, exact inner-product invariance) + Lloyd-Max + 1-bit QJL residual (`TurboQuant`).

## 2. Uncalibrated QJL (Omitting the $\sqrt{\pi/2}$ Gaussian Expectation Factor)
- **Strategy:** Estimate $\langle q, k \rangle$ directly via $\frac{\|k\|_2}{d} \langle S q, \operatorname{sign}(S k) \rangle$ without the $\sqrt{\pi/2}$ factor.
- **Quantitative Failure Mode:**
  - Because $\mathbb{E}[|\mathcal{N}(0, 1)|] = \sqrt{2/\pi} \approx 0.7979$, omitting $\sqrt{\pi/2}$ induces a systematic **`-22.10%` multiplicative shrinkage bias** (`15.34` vs `19.69`), flattening softmax attention distributions.

## 3. Symmetric 1-Bit QJL (Quantizing Both Query $q$ and Key $k$ to Signs)
- **Strategy:** Quantize both `q` and `k` to 1-bit signs (`<sign(Sq), sign(Sk)>`) for pure XNOR-popcount arithmetic.
- **Quantitative Failure Mode:**
  - Destroys estimator linearity in `q`, producing a nonlinear $\frac{2}{\pi}\arcsin(\cos\theta)$ distortion; on aligned queries/keys, systematic bias exceeds **`>20%`** (verified in `test_graveyard_symmetric_1bit_query_introduces_bias`).
- **Fix:** Keep QJL **asymmetric** (full-precision `S q` against 1-bit `sign(S k)`), which preserves exact linearity and zero bias with zero extra KV-cache storage.

## 4. Single-Stage 1-Bit QJL Alone on High-Precision Attention (`d = 128`)
- **Strategy:** Use pure 1-bit QJL (`14.22×` compression) with no Stage-1 Polar/Lloyd-Max base quantization.
- **Quantitative Failure Mode:**
  - Although mathematically unbiased (`z < 1`), its variance scales with the **full key energy** $\|k\|_2^2$ (`EmpVar = 492.82`), yielding `LogitRMSE = 1.225` and `AttnCos = 0.576` on `d = 128` heads.
- **Fix:** Two-Stage **TurboQuant** applies 1-bit or 2-bit Lloyd-Max after Hadamard rotation first, shrinking residual energy $\|r\|_2^2 / \|k\|_2^2$ to `34.0%` (2-bit) or `10.3%` (3-bit) — cutting QJL variance by **`2.87×`** and **`10.0×`** while preserving exact zero bias!
